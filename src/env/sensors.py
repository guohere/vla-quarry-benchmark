"""Multi-sensor quarry perception suite for MuJoCo (RGB-D + 3D LiDAR + 4D Radar + 3D GT).

Models realistic, *both-sided* physical trade-offs across modalities so fusion gains are
earned rather than tautological:

- **RGB Cameras (overhead & cabin):** High semantic resolution (distinguishes grey rocks
  vs. red ore and yellow vs. blue hoppers), calibrated intrinsics ``K`` and extrinsics
  ``T_cam_to_world``, but degrades severely under ``low_light``, ``dense_dust``, and
  ``dust_low_light``.
- **16-Channel Cabin-Roof 3D LiDAR (``mj_multiRay``):** High metric accuracy
  (``sigma_r = 1.2 cm``, 2,880 rays/scan), immune to ``low_light``, **blind to rock color**
  (identical rock intensity for grey rock and red ore), and vulnerable in quarry dust to
  Beer-Lambert range dropout and airborne dust backscatter clutter (inspired by
  *LiDARDustX*).
- **77 GHz Cabin-Roof 4D mmWave Radar:** Penetrates dense quarry dust and pitch darkness
  and measures radial Doppler velocity ``v_r``, **but** explicitly suffers real radar
  weaknesses in *all* weather (including ``clean``): ~10x sparser returns, coarse azimuth
  (``2.5 deg``) and elevation (``5.5 deg``) jitter, larger range noise (``4.5 cm``),
  metallic multipath ghost clutter near hoppers/loader, and no color semantics.

Also auto-generates exact metric 3D ground truth from MuJoCo state:
- ``occupancy_3d``: ``(16, 64, 64)`` ``uint8`` 5 cm isotropic voxel grid ``(Z, Y, X)``
- ``bev_semantic``: ``(64, 64)`` ``uint8`` top-down semantic map
- ``boxes_3d``: ``(5, 8)`` ``float32`` ``[cx, cy, cz, dx, dy, dz, yaw, class_id]``
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

from src.env.perturbations import WEATHER_MODES

# Semantic taxonomy for 3D occupancy, point segmentation, and BEV perception
CLASS_FREE = 0
CLASS_GROUND = 1
CLASS_GREY_ROCK = 2
CLASS_RED_ORE = 3
CLASS_LEFT_HOPPER = 4
CLASS_RIGHT_HOPPER = 5
CLASS_LOADER = 6

NUM_SEMANTIC_CLASSES = 7

CLASS_NAMES: Tuple[str, ...] = (
    "free",
    "ground",
    "grey_rock",
    "red_ore",
    "left_hopper",
    "right_hopper",
    "loader",
)

# RGB visualization palette for semantic classes (0..6)
CLASS_COLORS_RGB: np.ndarray = np.array(
    [
        [18, 22, 28],      # 0: free (dark slate background)
        [135, 118, 96],    # 1: ground (quarry tan)
        [175, 182, 192],   # 2: grey_rock (light aggregate grey)
        [224, 66, 48],     # 3: red_ore (iron ore crimson)
        [235, 180, 32],    # 4: left_hopper (amber yellow)
        [46, 138, 224],    # 5: right_hopper (cobalt blue)
        [72, 214, 132],    # 6: loader (mint green for high contrast)
    ],
    dtype=np.uint8,
)

# Detection box categories (5 operational quarry entities)
DETECTION_CLASS_NAMES: Tuple[str, ...] = (
    "grey_rock_pile",
    "red_ore_pile",
    "left_hopper",
    "right_hopper",
    "bucket",
)
DETECTION_SEMANTIC_IDS: Tuple[int, ...] = (
    CLASS_GREY_ROCK,
    CLASS_RED_ORE,
    CLASS_LEFT_HOPPER,
    CLASS_RIGHT_HOPPER,
    CLASS_LOADER,
)


@dataclass(frozen=True)
class BEVGridSpec:
    """Metric 3D voxel & BEV grid specification in worksite/ego coordinates.

    Axis convention:
        - ``W`` (X): ``[-0.64, +2.56] m`` (64 bins, 5 cm resolution, +X forward)
        - ``H`` (Y): ``[-1.60, +1.60] m`` (64 bins, 5 cm resolution, +Y left)
        - ``Z`` (Z): ``[0.00, +0.80] m`` (16 bins, 5 cm resolution, +Z up)
    """

    x_min: float = -0.64
    x_max: float = 2.56
    y_min: float = -1.60
    y_max: float = 1.60
    z_min: float = 0.00
    z_max: float = 0.80
    nx: int = 64
    ny: int = 64
    nz: int = 16

    @property
    def dx(self) -> float:
        return (self.x_max - self.x_min) / self.nx

    @property
    def dy(self) -> float:
        return (self.y_max - self.y_min) / self.ny

    @property
    def dz(self) -> float:
        return (self.z_max - self.z_min) / self.nz

    @property
    def shape_zyx(self) -> Tuple[int, int, int]:
        return (self.nz, self.ny, self.nx)

    @property
    def shape_yx(self) -> Tuple[int, int]:
        return (self.ny, self.nx)

    def world_to_grid(self, points_xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert ``(N, 3)`` world coordinates into integer ``(iz, iy, ix)`` and in-bounds mask."""
        pts = np.asarray(points_xyz, dtype=np.float64)
        ix = np.floor((pts[:, 0] - self.x_min) / self.dx).astype(np.int32)
        iy = np.floor((pts[:, 1] - self.y_min) / self.dy).astype(np.int32)
        iz = np.floor((pts[:, 2] - self.z_min) / self.dz).astype(np.int32)
        valid = (
            (ix >= 0) & (ix < self.nx)
            & (iy >= 0) & (iy < self.ny)
            & (iz >= 0) & (iz < self.nz)
        )
        return iz, iy, ix, valid

    def voxel_centers(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return 1D voxel center coordinate arrays ``(xs, ys, zs)``."""
        xs = self.x_min + (np.arange(self.nx, dtype=np.float64) + 0.5) * self.dx
        ys = self.y_min + (np.arange(self.ny, dtype=np.float64) + 0.5) * self.dy
        zs = self.z_min + (np.arange(self.nz, dtype=np.float64) + 0.5) * self.dz
        return xs, ys, zs


@dataclass(frozen=True)
class LidarConfig:
    """16-beam cabin-roof spinning 3D LiDAR with physics-based dust degradation."""

    n_channels: int = 16
    n_azimuth: int = 180
    elev_min_deg: float = -38.0
    elev_max_deg: float = 6.0
    min_range: float = 0.22
    max_range: float = 5.00
    range_noise_std: float = 0.012
    angle_noise_deg: float = 0.08
    # Sensor mast offset in turret local frame (just above operator cab roof)
    mount_local_pos: Tuple[float, float, float] = (0.02, 0.11, 0.48)


@dataclass(frozen=True)
class RadarConfig:
    """77 GHz cabin-roof 4D mmWave radar with realistic sparsity, angular jitter & multipath."""

    n_channels: int = 4
    n_azimuth: int = 72
    elev_min_deg: float = -33.0
    elev_max_deg: float = -3.0
    min_range: float = 0.25
    max_range: float = 5.50
    range_noise_std: float = 0.045
    azimuth_noise_deg: float = 2.5
    elevation_noise_deg: float = 5.5
    doppler_noise_std: float = 0.05
    # Detection probabilities by surface type (realistic lower RCS on small rocks)
    p_detect_metal: float = 0.92
    p_detect_rock: float = 0.72
    p_detect_ground: float = 0.42
    # Multipath / metallic ghost clutter present even in clean weather
    multipath_prob: float = 0.16
    ambient_clutter_range: Tuple[int, int] = (8, 16)
    mount_local_pos: Tuple[float, float, float] = (0.04, 0.11, 0.46)


def _call_multi_ray(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    origin: np.ndarray,
    dirs_flat: np.ndarray,
    body_exclude: int,
    geomid: np.ndarray,
    dist: np.ndarray,
    n_rays: int,
    cutoff: float,
) -> None:
    """Version-safe wrapper around ``mujoco.mj_multiRay`` (supports MuJoCo 3.2 and 3.3+/4.x)."""
    pnt = np.ascontiguousarray(origin, dtype=np.float64).reshape(3)
    vec = np.ascontiguousarray(dirs_flat, dtype=np.float64).reshape(-1)
    try:
        mujoco.mj_multiRay(
            model,
            data,
            pnt,
            vec,
            None,          # geomgroup (all groups)
            True,          # flg_static
            body_exclude,
            geomid,
            dist,
            None,          # normal (not needed)
            n_rays,
            float(cutoff),
        )
    except TypeError:
        # Fallback for MuJoCo 3.2 signature without (normal, cutoff)
        mujoco.mj_multiRay(
            model,
            data,
            pnt,
            vec,
            None,
            1,
            body_exclude,
            geomid,
            dist,
            n_rays,
        )


def classify_geom_name(name: str) -> int:
    """Map a MuJoCo geom name to one of the 7 semantic classes."""
    if not name:
        return CLASS_FREE
    if name.startswith("grey_rock_"):
        return CLASS_GREY_ROCK
    if name.startswith("red_ore_"):
        return CLASS_RED_ORE
    if name.startswith("lh_"):
        return CLASS_LEFT_HOPPER
    if name.startswith("rh_"):
        return CLASS_RIGHT_HOPPER
    if name in ("ground", "grey_zone_pad", "red_zone_pad") or name.startswith(
        ("berm_", "loader_rail_")
    ):
        return CLASS_GROUND
    if name.startswith(
        ("track_", "undercarriage_", "slew_", "turret_", "counterweight", "cab_", "boom_", "stick_", "bucket_")
    ):
        return CLASS_LOADER
    return CLASS_GROUND


def get_camera_calibration(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera_name: str,
    image_height: int,
    image_width: int,
) -> Dict[str, np.ndarray]:
    """Compute exact pinhole intrinsics ``K`` and CV-frame extrinsics ``T_cam_to_world``.

    Converts MuJoCo's OpenGL camera axes (``+X right, +Y up, -Z forward``) into standard
    computer-vision pinhole camera axes (``+X right, +Y down, +Z forward``).
    """
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise ValueError(f"Unknown MuJoCo camera: {camera_name!r}")

    fovy_rad = np.deg2rad(float(model.cam_fovy[cam_id]))
    fy = 0.5 * float(image_height) / np.tan(0.5 * fovy_rad)
    fx = fy  # MuJoCo uses square pixels
    cx = 0.5 * float(image_width)
    cy = 0.5 * float(image_height)

    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    # MuJoCo cam_xmat columns are [right, up, back]; flip Y and Z for CV [right, down, forward]
    R_gl_to_world = data.cam_xmat[cam_id].reshape(3, 3).astype(np.float64)
    gl_to_cv = np.diag([1.0, -1.0, -1.0])
    R_cv_to_world = R_gl_to_world @ gl_to_cv
    t_cam = data.cam_xpos[cam_id].astype(np.float64)

    T_cam_to_world = np.eye(4, dtype=np.float32)
    T_cam_to_world[:3, :3] = R_cv_to_world.astype(np.float32)
    T_cam_to_world[:3, 3] = t_cam.astype(np.float32)

    T_world_to_cam = np.eye(4, dtype=np.float32)
    R_inv = R_cv_to_world.T
    T_world_to_cam[:3, :3] = R_inv.astype(np.float32)
    T_world_to_cam[:3, 3] = (-R_inv @ t_cam).astype(np.float32)

    return {
        "K": K,
        "T_cam_to_world": T_cam_to_world,
        "T_world_to_cam": T_world_to_cam,
        "fovy_deg": np.float32(model.cam_fovy[cam_id]),
    }


def unproject_depth_to_world(
    depth_m: np.ndarray,
    K: np.ndarray,
    T_cam_to_world: np.ndarray,
    max_depth: float = 8.0,
    stride: int = 1,
) -> np.ndarray:
    """Unproject a MuJoCo metric depth image ``(H, W)`` into ``(N, 3)`` world coordinates."""
    h, w = depth_m.shape
    vs = np.arange(0, h, stride, dtype=np.float32) + 0.5
    us = np.arange(0, w, stride, dtype=np.float32) + 0.5
    uu, vv = np.meshgrid(us, vs)
    zz = depth_m[::stride, ::stride].astype(np.float32)

    valid = np.isfinite(zz) & (zz > 0.05) & (zz < max_depth)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32)

    z = zz[valid]
    x = (uu[valid] - K[0, 2]) * z / K[0, 0]
    y = (vv[valid] - K[1, 2]) * z / K[1, 1]
    pts_cam = np.stack([x, y, z], axis=-1)
    pts_world = pts_cam @ T_cam_to_world[:3, :3].T + T_cam_to_world[:3, 3]
    return pts_world.astype(np.float32)


class QuarrySensorSuite:
    """Synchronized RGB-D + 3D LiDAR + 4D Radar simulator and exact 3D GT generator."""

    def __init__(
        self,
        model: mujoco.MjModel,
        grid_spec: Optional[BEVGridSpec] = None,
        lidar_cfg: Optional[LidarConfig] = None,
        radar_cfg: Optional[RadarConfig] = None,
    ) -> None:
        self.model = model
        self.grid = grid_spec or BEVGridSpec()
        self.lidar_cfg = lidar_cfg or LidarConfig()
        self.radar_cfg = radar_cfg or RadarConfig()

        # Cache body IDs for sensor mount and detection targets
        self._turret_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "turret")
        self._bucket_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bucket")
        self._bucket_center_site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "bucket_center"
        )
        self._grey_body_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"grey_rock_{i}") for i in range(4)
        ]
        self._red_body_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"red_ore_{i}") for i in range(4)
        ]
        self._left_hopper_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "left_hopper"
        )
        self._right_hopper_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "right_hopper"
        )

        # Precompute semantic class lookup for every MuJoCo geom
        self._geom_classes = np.zeros(model.ngeom, dtype=np.uint8)
        self._geom_names: List[str] = []
        self._occ_geom_ids: List[int] = []
        for gid in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            self._geom_names.append(name)
            cls_id = classify_geom_name(name)
            self._geom_classes[gid] = cls_id
            # Skip non-physical ground decals (pad/rail/windshield) from 3D occupancy
            if name not in ("grey_zone_pad", "red_zone_pad", "loader_rail_left", "loader_rail_right", "cab_windshield"):
                self._occ_geom_ids.append(gid)

        # Precompute unit ray directions in sensor local frame for LiDAR & Radar
        self._lidar_local_dirs, self._lidar_az, self._lidar_el = self._build_ray_fan(
            self.lidar_cfg.n_channels,
            self.lidar_cfg.n_azimuth,
            self.lidar_cfg.elev_min_deg,
            self.lidar_cfg.elev_max_deg,
        )
        self._radar_local_dirs, self._radar_az, self._radar_el = self._build_ray_fan(
            self.radar_cfg.n_channels,
            self.radar_cfg.n_azimuth,
            self.radar_cfg.elev_min_deg,
            self.radar_cfg.elev_max_deg,
        )

        # Precompute 1D voxel center coordinates for fast occupancy rasterization
        self._xs, self._ys, self._zs = self.grid.voxel_centers()

    @staticmethod
    def _build_ray_fan(
        n_channels: int,
        n_azimuth: int,
        elev_min_deg: float,
        elev_max_deg: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        elevs = np.deg2rad(np.linspace(elev_min_deg, elev_max_deg, n_channels, dtype=np.float64))
        azims = np.linspace(-np.pi, np.pi, n_azimuth, endpoint=False, dtype=np.float64)
        el_grid, az_grid = np.meshgrid(elevs, azims, indexing="ij")
        el_flat = el_grid.reshape(-1)
        az_flat = az_grid.reshape(-1)
        cos_el = np.cos(el_flat)
        dirs = np.stack(
            [cos_el * np.cos(az_flat), cos_el * np.sin(az_flat), np.sin(el_flat)],
            axis=-1,
        )
        return np.ascontiguousarray(dirs, dtype=np.float64), az_flat, el_flat

    def _get_sensor_pose(
        self, data: mujoco.MjData, local_offset: Tuple[float, float, float]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(origin_world, R_sensor_to_world, T_sensor_to_world)`` on the turret roof."""
        R_turret = data.xmat[self._turret_body_id].reshape(3, 3).astype(np.float64)
        t_turret = data.xpos[self._turret_body_id].astype(np.float64)
        origin = t_turret + R_turret @ np.asarray(local_offset, dtype=np.float64)
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R_turret.astype(np.float32)
        T[:3, 3] = origin.astype(np.float32)
        return origin, R_turret, T

    # ------------------------------------------------------------------
    # 1. 3D Spinning LiDAR Simulation (with LiDARDustX-style dust physics)
    # ------------------------------------------------------------------
    def simulate_lidar(
        self,
        data: mujoco.MjData,
        weather_mode: str = "clean",
        severity: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, Any]:
        """Simulate a 16-beam cabin-roof 3D LiDAR scan in worksite world coordinates."""
        if weather_mode not in WEATHER_MODES:
            raise ValueError(f"Unknown weather_mode={weather_mode!r}")
        rng = rng if rng is not None else np.random.default_rng()

        cfg = self.lidar_cfg
        origin, R_s2w, T_s2w = self._get_sensor_pose(data, cfg.mount_local_pos)

        # Tiny realistic angular jitter per scan
        ang_std = np.deg2rad(cfg.angle_noise_deg)
        az = self._lidar_az + rng.normal(0.0, ang_std, size=self._lidar_az.shape)
        el = self._lidar_el + rng.normal(0.0, ang_std, size=self._lidar_el.shape)
        cos_el = np.cos(el)
        dirs_local = np.stack([cos_el * np.cos(az), cos_el * np.sin(az), np.sin(el)], axis=-1)
        dirs_world = dirs_local @ R_s2w.T

        n_rays = dirs_world.shape[0]
        geomid = np.full(n_rays, -1, dtype=np.int32)
        dist = np.full(n_rays, -1.0, dtype=np.float64)
        _call_multi_ray(
            self.model,
            data,
            origin,
            dirs_world.reshape(-1),
            self._turret_body_id,
            geomid,
            dist,
            n_rays,
            cfg.max_range,
        )

        hit_mask = (geomid >= 0) & (dist >= cfg.min_range) & (dist <= cfg.max_range)
        hit_indices = np.nonzero(hit_mask)[0]
        if hit_indices.size == 0:
            return {
                "points": np.zeros((0, 4), dtype=np.float32),
                "semantic_labels": np.zeros((0,), dtype=np.uint8),
                "is_clutter": np.zeros((0,), dtype=bool),
                "T_sensor_to_world": T_s2w,
                "stats": {"n_rays": n_rays, "n_valid": 0, "n_clutter": 0, "dropout_rate": 1.0},
            }

        hit_dirs = dirs_world[hit_indices]
        hit_dist = dist[hit_indices]
        hit_geom = geomid[hit_indices]
        hit_cls = self._geom_classes[hit_geom].copy()

        # Material-agnostic reflectance intensity (grey_rock & red_ore share IDENTICAL intensity!)
        intensity = np.full(hit_indices.size, 0.28, dtype=np.float64)
        intensity[hit_cls == CLASS_GROUND] = 0.24
        intensity[(hit_cls == CLASS_GREY_ROCK) | (hit_cls == CLASS_RED_ORE)] = 0.36
        intensity[(hit_cls == CLASS_LEFT_HOPPER) | (hit_cls == CLASS_RIGHT_HOPPER)] = 0.72
        intensity[hit_cls == CLASS_LOADER] = 0.68
        intensity = np.clip(intensity + rng.normal(0.0, 0.055, size=intensity.shape), 0.05, 1.0)

        # Dust physics parameters (active 905 nm laser is unaffected by low_light alone)
        if weather_mode == "dust_haze":
            alpha_ext = 0.32 * severity
            p_scatter = min(0.55, 0.14 * severity)
            r_std = cfg.range_noise_std * (1.0 + 0.8 * severity)
        elif weather_mode in ("dense_dust", "dust_low_light"):
            alpha_ext = 0.92 * severity
            p_scatter = min(0.70, 0.42 * severity)
            r_std = cfg.range_noise_std * (1.0 + 2.2 * severity)
        else:
            alpha_ext = 0.0
            p_scatter = 0.0
            r_std = cfg.range_noise_std

        is_clutter = np.zeros(hit_indices.size, dtype=bool)
        keep_mask = np.ones(hit_indices.size, dtype=bool)

        if alpha_ext > 0.0 or p_scatter > 0.0:
            # 1) Airborne dust backscatter (phantom near-field returns before true target)
            scatter_mask = rng.random(hit_indices.size) < p_scatter
            if np.any(scatter_mask):
                max_d = np.minimum(hit_dist[scatter_mask], 2.15)
                min_d = np.minimum(0.28, max_d * 0.6)
                # Concentrate dust plume returns between loader cab and rock piles (0.35..1.6 m)
                u = rng.beta(1.8, 2.6, size=int(np.sum(scatter_mask)))
                hit_dist[scatter_mask] = min_d + u * (max_d - min_d)
                intensity[scatter_mask] = np.clip(
                    rng.normal(0.14, 0.045, size=int(np.sum(scatter_mask))), 0.02, 0.32
                )
                hit_cls[scatter_mask] = CLASS_FREE
                is_clutter[scatter_mask] = True

            # 2) Beer-Lambert range attenuation / dropout on non-backscattered rays
            non_scatter = ~scatter_mask
            if np.any(non_scatter):
                p_drop = 1.0 - np.exp(-alpha_ext * np.maximum(0.0, hit_dist[non_scatter] - 0.30))
                dropped = rng.random(int(np.sum(non_scatter))) < p_drop
                non_scatter_idx = np.nonzero(non_scatter)[0]
                keep_mask[non_scatter_idx[dropped]] = False

        # Apply Gaussian range noise and project to world coordinates
        noisy_dist = np.clip(
            hit_dist[keep_mask] + rng.normal(0.0, r_std, size=int(np.sum(keep_mask))),
            cfg.min_range,
            cfg.max_range,
        )
        pts_world = origin[None, :] + hit_dirs[keep_mask] * noisy_dist[:, None]
        pts_out = np.concatenate(
            [pts_world, intensity[keep_mask, None]], axis=-1
        ).astype(np.float32)

        cls_out = hit_cls[keep_mask].astype(np.uint8)
        clutter_out = is_clutter[keep_mask]
        n_valid = int(np.sum(~clutter_out))
        n_clutter = int(np.sum(clutter_out))
        dropout_rate = float(1.0 - keep_mask.mean())

        return {
            "points": pts_out,
            "semantic_labels": cls_out,
            "is_clutter": clutter_out,
            "T_sensor_to_world": T_s2w,
            "stats": {
                "n_rays": n_rays,
                "n_hits_raw": int(hit_indices.size),
                "n_valid": n_valid,
                "n_clutter": n_clutter,
                "dropout_rate": dropout_rate,
            },
        }

    # ------------------------------------------------------------------
    # 2. 4D Millimeter-Wave Radar Simulation (dust-invariant, sparse & noisy)
    # ------------------------------------------------------------------
    def simulate_radar(
        self,
        data: mujoco.MjData,
        weather_mode: str = "clean",
        severity: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, Any]:
        """Simulate a sparse, noisy 77 GHz cabin-roof 4D mmWave radar scan.

        Explicitly models radar's physical *limitations* in all weather (sparsity,
        coarse azimuth/elevation noise, multipath metallic ghosts, no rock-color signal)
        alongside its physical *strengths* (dust/darkness penetration + Doppler velocity).
        """
        if weather_mode not in WEATHER_MODES:
            raise ValueError(f"Unknown weather_mode={weather_mode!r}")
        rng = rng if rng is not None else np.random.default_rng()

        cfg = self.radar_cfg
        origin, R_s2w, T_s2w = self._get_sensor_pose(data, cfg.mount_local_pos)
        dirs_world = self._radar_local_dirs @ R_s2w.T

        n_rays = dirs_world.shape[0]
        geomid = np.full(n_rays, -1, dtype=np.int32)
        dist = np.full(n_rays, -1.0, dtype=np.float64)
        _call_multi_ray(
            self.model,
            data,
            origin,
            dirs_world.reshape(-1),
            self._turret_body_id,
            geomid,
            dist,
            n_rays,
            cfg.max_range,
        )

        hit_mask = (geomid >= 0) & (dist >= cfg.min_range) & (dist <= cfg.max_range)
        hit_indices = np.nonzero(hit_mask)[0]

        # Sensor translational velocity in world frame for true radial Doppler velocity
        sensor_vel6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model, data, mujoco.mjtObj.mjOBJ_BODY, self._turret_body_id, sensor_vel6, 0
        )
        sensor_v = sensor_vel6[3:6]  # world linear velocity

        pts_list: List[np.ndarray] = []
        cls_list: List[np.ndarray] = []
        clutter_list: List[np.ndarray] = []

        # Tiny (<3%) attenuation even in extreme quarry dust (77 GHz lambda ~ 3.9 mm)
        dust_atten = 0.03 * severity if weather_mode in ("dense_dust", "dust_low_light") else 0.0

        if hit_indices.size > 0:
            hit_geom = geomid[hit_indices]
            hit_cls = self._geom_classes[hit_geom]
            hit_dist = dist[hit_indices]
            hit_az = self._radar_az[hit_indices]
            hit_el = self._radar_el[hit_indices]

            # RCS-dependent detection probability (rocks are much harder to detect than steel)
            p_det = np.full(hit_indices.size, cfg.p_detect_ground, dtype=np.float64)
            is_rock = (hit_cls == CLASS_GREY_ROCK) | (hit_cls == CLASS_RED_ORE)
            is_metal = (
                (hit_cls == CLASS_LEFT_HOPPER)
                | (hit_cls == CLASS_RIGHT_HOPPER)
                | (hit_cls == CLASS_LOADER)
            )
            p_det[is_rock] = cfg.p_detect_rock
            p_det[is_metal] = cfg.p_detect_metal
            p_det = np.clip(p_det * (1.0 - dust_atten), 0.1, 0.99)

            det_mask = rng.random(hit_indices.size) < p_det
            if np.any(det_mask):
                det_idx = hit_indices[det_mask]
                det_geom = hit_geom[det_mask]
                det_cls = hit_cls[det_mask]
                det_dist = hit_dist[det_mask]
                det_az = hit_az[det_mask]
                det_el = hit_el[det_mask]
                det_dirs_true = dirs_world[det_idx]

                # Compute true radial Doppler velocity per hit body
                unique_bodies: Dict[int, np.ndarray] = {}
                doppler_vr = np.zeros(det_idx.size, dtype=np.float64)
                for k in range(det_idx.size):
                    bid = int(self.model.geom_bodyid[det_geom[k]])
                    if bid not in unique_bodies:
                        v6 = np.zeros(6, dtype=np.float64)
                        mujoco.mj_objectVelocity(
                            self.model, data, mujoco.mjtObj.mjOBJ_BODY, bid, v6, 0
                        )
                        unique_bodies[bid] = v6[3:6]
                    rel_v = unique_bodies[bid] - sensor_v
                    doppler_vr[k] = float(np.dot(rel_v, det_dirs_true[k]))
                doppler_vr += rng.normal(0.0, cfg.doppler_noise_std, size=doppler_vr.shape)

                # Material-agnostic RCS proxy (grey_rock & red_ore share IDENTICAL RCS!)
                rcs = np.full(det_idx.size, 0.20, dtype=np.float64)
                rcs[(det_cls == CLASS_GREY_ROCK) | (det_cls == CLASS_RED_ORE)] = 0.34
                rcs[(det_cls == CLASS_LEFT_HOPPER) | (det_cls == CLASS_RIGHT_HOPPER)] = 0.82
                rcs[det_cls == CLASS_LOADER] = 0.78
                rcs = np.clip(rcs + rng.normal(0.0, 0.10, size=rcs.shape), 0.05, 1.0)

                # Apply coarse radar range, azimuth, and especially elevation measurement noise
                noisy_r = np.clip(
                    det_dist + rng.normal(0.0, cfg.range_noise_std, size=det_dist.shape),
                    cfg.min_range,
                    cfg.max_range,
                )
                noisy_az = det_az + rng.normal(
                    0.0, np.deg2rad(cfg.azimuth_noise_deg), size=det_az.shape
                )
                noisy_el = det_el + rng.normal(
                    0.0, np.deg2rad(cfg.elevation_noise_deg), size=det_el.shape
                )
                cos_el = np.cos(noisy_el)
                noisy_dirs_local = np.stack(
                    [cos_el * np.cos(noisy_az), cos_el * np.sin(noisy_az), np.sin(noisy_el)],
                    axis=-1,
                )
                noisy_dirs_world = noisy_dirs_local @ R_s2w.T
                pts_det = origin[None, :] + noisy_dirs_world * noisy_r[:, None]

                pts_list.append(
                    np.concatenate([pts_det, doppler_vr[:, None], rcs[:, None]], axis=-1)
                )
                cls_list.append(det_cls.astype(np.uint8))
                clutter_list.append(np.zeros(det_idx.size, dtype=bool))

                # Metallic multipath ghosts (bounce reflections behind/near hoppers & loader arm)
                metal_mask = (
                    (det_cls == CLASS_LEFT_HOPPER)
                    | (det_cls == CLASS_RIGHT_HOPPER)
                    | (det_cls == CLASS_LOADER)
                )
                ghost_sel = metal_mask & (rng.random(det_idx.size) < cfg.multipath_prob)
                if np.any(ghost_sel):
                    n_g = int(np.sum(ghost_sel))
                    g_r = np.clip(det_dist[ghost_sel] + rng.uniform(0.10, 0.45, size=n_g), cfg.min_range, cfg.max_range)
                    g_az = det_az[ghost_sel] + rng.normal(0.0, np.deg2rad(8.5), size=n_g)
                    g_el = det_el[ghost_sel] + rng.normal(0.0, np.deg2rad(8.0), size=n_g)
                    g_cos = np.cos(g_el)
                    g_dirs = np.stack([g_cos * np.cos(g_az), g_cos * np.sin(g_az), np.sin(g_el)], axis=-1) @ R_s2w.T
                    g_pts = origin[None, :] + g_dirs * g_r[:, None]
                    g_vr = rng.normal(0.0, 0.12, size=n_g)
                    g_rcs = rng.uniform(0.28, 0.68, size=n_g)
                    pts_list.append(np.concatenate([g_pts, g_vr[:, None], g_rcs[:, None]], axis=-1))
                    cls_list.append(np.full(n_g, CLASS_FREE, dtype=np.uint8))
                    clutter_list.append(np.ones(n_g, dtype=bool))

        # Ambient ground/multipath false-positive clutter (present in ALL weather modes)
        n_amb = int(rng.integers(cfg.ambient_clutter_range[0], cfg.ambient_clutter_range[1] + 1))
        if n_amb > 0:
            amb_x = rng.uniform(self.grid.x_min + 0.15, self.grid.x_max - 0.15, size=n_amb)
            amb_y = rng.uniform(self.grid.y_min + 0.15, self.grid.y_max - 0.15, size=n_amb)
            amb_z = rng.uniform(0.02, 0.55, size=n_amb)
            amb_vr = rng.normal(0.0, 0.15, size=n_amb)
            amb_rcs = rng.uniform(0.15, 0.52, size=n_amb)
            pts_list.append(np.stack([amb_x, amb_y, amb_z, amb_vr, amb_rcs], axis=-1))
            cls_list.append(np.full(n_amb, CLASS_FREE, dtype=np.uint8))
            clutter_list.append(np.ones(n_amb, dtype=bool))

        if pts_list:
            pts_out = np.concatenate(pts_list, axis=0).astype(np.float32)
            cls_out = np.concatenate(cls_list, axis=0).astype(np.uint8)
            clutter_out = np.concatenate(clutter_list, axis=0)
        else:
            pts_out = np.zeros((0, 5), dtype=np.float32)
            cls_out = np.zeros((0,), dtype=np.uint8)
            clutter_out = np.zeros((0,), dtype=bool)

        return {
            "points": pts_out,
            "semantic_labels": cls_out,
            "is_clutter": clutter_out,
            "T_sensor_to_world": T_s2w,
            "stats": {
                "n_rays": n_rays,
                "n_valid": int(np.sum(~clutter_out)),
                "n_clutter": int(np.sum(clutter_out)),
            },
        }

    # ------------------------------------------------------------------
    # 3. Exact 3D Semantic Occupancy Grid & 3D Oriented Bounding Boxes
    # ------------------------------------------------------------------
    def compute_occupancy_3d(self, data: mujoco.MjData) -> np.ndarray:
        """Rasterize exact MuJoCo scene geometry onto the ``(16, 64, 64)`` 5 cm voxel grid.

        Writes in ascending semantic priority so rocks and hoppers cleanly overwrite ground
        in shared boundary voxels. Runs in ~1–2 ms on CPU.
        """
        occ = np.zeros(self.grid.shape_zyx, dtype=np.uint8)
        # Mark ground plane cleanly in lowest slice (z = 0..5 cm) before foreground geoms overwrite
        occ[0, :, :] = CLASS_GROUND

        # Rasterize foreground geoms in priority order: ground/berms -> loader -> hoppers -> rocks
        priority_order = {
            CLASS_GROUND: 0,
            CLASS_LOADER: 1,
            CLASS_LEFT_HOPPER: 2,
            CLASS_RIGHT_HOPPER: 2,
            CLASS_GREY_ROCK: 3,
            CLASS_RED_ORE: 3,
        }
        sorted_gids = sorted(
            self._occ_geom_ids,
            key=lambda g: priority_order.get(int(self._geom_classes[g]), 0),
        )

        xs, ys, zs = self._xs, self._ys, self._zs
        g = self.grid

        for gid in sorted_gids:
            gtype = int(self.model.geom_type[gid])
            if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue

            cls_id = int(self._geom_classes[gid])
            pos = data.geom_xpos[gid]
            rot = data.geom_xmat[gid].reshape(3, 3)
            size = self.model.geom_size[gid]

            # Conservative world-space AABB half-extents for fast local slicing
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                half_local = size[:3]
            elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                half_local = size[:3]
            elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                half_local = np.array([size[0], size[0], size[0]], dtype=np.float64)
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                half_local = np.array([size[0], size[0], size[1]], dtype=np.float64)
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                half_local = np.array([size[0], size[0], size[1] + size[0]], dtype=np.float64)
            else:
                continue

            # World AABB half-extent of rotated box = |R| @ half_local
            half_world = np.abs(rot) @ half_local + 0.005  # tiny padding so thin plates rasterize
            ix0 = max(0, int(np.floor((pos[0] - half_world[0] - g.x_min) / g.dx)))
            ix1 = min(g.nx, int(np.ceil((pos[0] + half_world[0] - g.x_min) / g.dx)))
            iy0 = max(0, int(np.floor((pos[1] - half_world[1] - g.y_min) / g.dy)))
            iy1 = min(g.ny, int(np.ceil((pos[1] + half_world[1] - g.y_min) / g.dy)))
            iz0 = max(0, int(np.floor((pos[2] - half_world[2] - g.z_min) / g.dz)))
            iz1 = min(g.nz, int(np.ceil((pos[2] + half_world[2] - g.z_min) / g.dz)))

            if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
                continue

            # Build subgrid coordinates and transform to geom local frame
            zz, yy, xx = np.meshgrid(zs[iz0:iz1], ys[iy0:iy1], xs[ix0:ix1], indexing="ij")
            rel = np.stack([xx - pos[0], yy - pos[1], zz - pos[2]], axis=-1)
            local = rel @ rot  # (Nz', Ny', Nx', 3); rot columns are local axes in world

            # Pad thin rock/plate primitives slightly by half-voxel so 7 cm rocks are crisp
            pad = 0.012 if cls_id in (CLASS_GREY_ROCK, CLASS_RED_ORE) else 0.006

            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                inside = (
                    (np.abs(local[..., 0]) <= size[0] + pad)
                    & (np.abs(local[..., 1]) <= size[1] + pad)
                    & (np.abs(local[..., 2]) <= size[2] + pad)
                )
            elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                sx = max(size[0] + pad, 1e-4)
                sy = max(size[1] + pad, 1e-4)
                sz = max(size[2] + pad, 1e-4)
                inside = (
                    (local[..., 0] / sx) ** 2
                    + (local[..., 1] / sy) ** 2
                    + (local[..., 2] / sz) ** 2
                ) <= 1.0
            elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                r = size[0] + pad
                inside = np.sum(local ** 2, axis=-1) <= r * r
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                r = size[0] + pad
                inside = (
                    (local[..., 0] ** 2 + local[..., 1] ** 2 <= r * r)
                    & (np.abs(local[..., 2]) <= size[1] + pad)
                )
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                r = size[0] + pad
                dz_clamped = np.maximum(0.0, np.abs(local[..., 2]) - size[1])
                inside = (local[..., 0] ** 2 + local[..., 1] ** 2 + dz_clamped ** 2) <= r * r
            else:
                continue

            sub = occ[iz0:iz1, iy0:iy1, ix0:ix1]
            sub[inside] = cls_id

        return occ

    @staticmethod
    def occupancy_to_bev_semantic(occ_3d: np.ndarray) -> np.ndarray:
        """Project ``(Z, H, W)`` 3D semantic occupancy to a top-down ``(H, W)`` BEV map.

        Uses highest-priority foreground class per column so rock piles remain clearly
        represented even at low elevation while preserving hoppers and loader geometry.
        """
        bev = np.zeros(occ_3d.shape[1:], dtype=np.uint8)
        # Write in ascending importance so foreground overrides ground/free
        for cls_id in (
            CLASS_GROUND,
            CLASS_LOADER,
            CLASS_LEFT_HOPPER,
            CLASS_RIGHT_HOPPER,
            CLASS_GREY_ROCK,
            CLASS_RED_ORE,
        ):
            present = np.any(occ_3d == cls_id, axis=0)
            bev[present] = cls_id
        return bev

    def compute_boxes_3d(self, data: mujoco.MjData) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Compute exact 3D bounding boxes ``(5, 8)`` ``[cx, cy, cz, dx, dy, dz, yaw, cls]``.

        Entities (fixed order matching ``DETECTION_CLASS_NAMES``):
            0. ``grey_rock_pile`` (class 2)
            1. ``red_ore_pile`` (class 3)
            2. ``left_hopper`` (class 4)
            3. ``right_hopper`` (class 5)
            4. ``bucket`` (class 6)
        """
        boxes = np.zeros((5, 8), dtype=np.float32)

        def _pile_box(body_ids: List[int], cls_id: int) -> Tuple[np.ndarray, np.ndarray]:
            pts = np.array([data.xpos[bid] for bid in body_ids], dtype=np.float64)
            # Tight box around the 4 boulders (each radius ~0.04 m)
            p_min = pts.min(axis=0) - 0.042
            p_max = pts.max(axis=0) + 0.042
            p_min[2] = max(0.0, p_min[2])
            center = 0.5 * (p_min + p_max)
            extent = np.maximum(p_max - p_min, 0.12)
            box = np.array(
                [center[0], center[1], center[2], extent[0], extent[1], extent[2], 0.0, float(cls_id)],
                dtype=np.float32,
            )
            return box, pts.mean(axis=0).astype(np.float32)

        boxes[0], grey_center = _pile_box(self._grey_body_ids, CLASS_GREY_ROCK)
        boxes[1], red_center = _pile_box(self._red_body_ids, CLASS_RED_ORE)

        # Hoppers (outer wall extent ~0.68 x 0.68 x 0.42 m)
        lh_pos = data.xpos[self._left_hopper_body_id].astype(np.float32)
        boxes[2] = np.array(
            [lh_pos[0], lh_pos[1], 0.21, 0.68, 0.68, 0.42, 0.0, float(CLASS_LEFT_HOPPER)],
            dtype=np.float32,
        )
        rh_pos = data.xpos[self._right_hopper_body_id].astype(np.float32)
        boxes[3] = np.array(
            [rh_pos[0], rh_pos[1], 0.21, 0.68, 0.68, 0.42, 0.0, float(CLASS_RIGHT_HOPPER)],
            dtype=np.float32,
        )

        # Loader scoop bucket (oriented with turret_yaw)
        b_pos = data.site_xpos[self._bucket_center_site_id].astype(np.float32)
        R_turret = data.xmat[self._turret_body_id].reshape(3, 3)
        turret_yaw = float(np.arctan2(R_turret[1, 0], R_turret[0, 0]))
        boxes[4] = np.array(
            [b_pos[0], b_pos[1], b_pos[2], 0.30, 0.36, 0.19, turret_yaw, float(CLASS_LOADER)],
            dtype=np.float32,
        )

        centers = {
            "grey_rock": grey_center,
            "red_ore": red_center,
            "left_hopper": np.array([lh_pos[0], lh_pos[1], 0.20], dtype=np.float32),
            "right_hopper": np.array([rh_pos[0], rh_pos[1], 0.20], dtype=np.float32),
            "bucket": b_pos,
        }
        return boxes, centers

    # ------------------------------------------------------------------
    # 4. Synchronized Multi-Sensor Capture Packet
    # ------------------------------------------------------------------
    def capture(
        self,
        env: Any,
        weather_mode: Optional[str] = None,
        severity: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
        include_depth: bool = True,
        include_gt: bool = True,
    ) -> Dict[str, Any]:
        """Capture a synchronized multimodal sensor frame + exact 3D ground truth."""
        mode = weather_mode if weather_mode is not None else env.perturb_mode
        sev = float(severity if severity is not None else env.perturb_severity)
        rng = rng if rng is not None else env._perturb_rng

        # RGB (+ optional metric depth) & exact calibration for both cameras
        cameras: Dict[str, Dict[str, Any]] = {}
        for short_name, cam_name in (("overhead", "overhead_cam"), ("cabin", "cabin_cam")):
            rgb = env.render_camera(
                cam_name,
                apply_perturbation=(mode != "clean"),
                perturb_mode=mode,
                severity=sev,
                rng=rng,
            )
            calib = get_camera_calibration(
                env.model, env.data, cam_name, env.image_height, env.image_width
            )
            cam_dict: Dict[str, Any] = {"rgb": rgb, **calib}
            if include_depth:
                cam_dict["depth"] = env.render_depth(cam_name)
            cameras[short_name] = cam_dict

        lidar = self.simulate_lidar(env.data, weather_mode=mode, severity=sev, rng=rng)
        radar = self.simulate_radar(env.data, weather_mode=mode, severity=sev, rng=rng)

        packet: Dict[str, Any] = {
            "weather_mode": mode,
            "severity": sev,
            "cameras": cameras,
            "lidar": lidar,
            "radar": radar,
            "state": np.concatenate([env.get_joint_qpos(), env.get_joint_qvel()]).astype(np.float32),
            "grid_spec": self.grid,
        }

        if include_gt:
            occ_3d = self.compute_occupancy_3d(env.data)
            bev_sem = self.occupancy_to_bev_semantic(occ_3d)
            boxes_3d, centers = self.compute_boxes_3d(env.data)
            packet["ground_truth"] = {
                "occupancy_3d": occ_3d,
                "bev_semantic": bev_sem,
                "boxes_3d": boxes_3d,
                "centers": centers,
            }

        return packet


# ----------------------------------------------------------------------
# Sanity-Check Visualization CLI (runs locally on CPU in < 3 seconds)
# ----------------------------------------------------------------------
def render_sensor_sanity_figure(
    output_path: Path | str,
    seed: int = 42,
    weather_modes: Tuple[str, ...] = ("clean", "dense_dust", "low_light"),
) -> Path:
    """Render a multi-row sensor comparison plot showing both-sided trade-offs across weather."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.env.quarry_env import QuarryLoaderEnv

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env = QuarryLoaderEnv(control_hz=10, max_steps=250, render_cameras=True)
    suite = QuarrySensorSuite(env.model)
    try:
        env.reset(seed=seed, options={"task": 0, "perturb_mode": "clean"})
        # Move arm partway forward so bucket is moving & Doppler velocity is non-zero!
        step_act = env.normalize_action(np.array([0.12, 0.25, 0.35, -1.05, 0.30]))
        for _ in range(8):
            env.step(step_act)

        n_rows = len(weather_modes)
        fig, axes = plt.subplots(n_rows, 4, figsize=(16, 4.0 * n_rows), dpi=140)
        if n_rows == 1:
            axes = axes[None, :]

        g = suite.grid
        for row, mode in enumerate(weather_modes):
            pkt = suite.capture(
                env,
                weather_mode=mode,
                severity=1.0,
                rng=np.random.default_rng(seed + row * 101),
                include_depth=False,
                include_gt=True,
            )

            # Col 0: Cabin RGB
            ax0 = axes[row, 0]
            ax0.imshow(pkt["cameras"]["cabin"]["rgb"])
            ax0.set_title(f"[{mode}] Cabin RGB", fontsize=11, fontweight="bold")
            ax0.axis("off")

            # Col 1: 3D LiDAR BEV (valid vs dust backscatter clutter)
            ax1 = axes[row, 1]
            l_pts = pkt["lidar"]["points"]
            l_clut = pkt["lidar"]["is_clutter"]
            l_stats = pkt["lidar"]["stats"]
            ax1.set_facecolor("#12161c")
            if l_pts.shape[0] > 0:
                valid_pts = l_pts[~l_clut]
                clut_pts = l_pts[l_clut]
                if valid_pts.shape[0] > 0:
                    ax1.scatter(
                        valid_pts[:, 1],
                        valid_pts[:, 0],
                        c=valid_pts[:, 2],
                        cmap="viridis",
                        vmin=0.0,
                        vmax=0.65,
                        s=3.5,
                        alpha=0.9,
                        label="Valid",
                    )
                if clut_pts.shape[0] > 0:
                    ax1.scatter(
                        clut_pts[:, 1],
                        clut_pts[:, 0],
                        c="#ff5252",
                        s=5.0,
                        alpha=0.65,
                        marker="x",
                        label="Dust Clutter",
                    )
            ax1.set_xlim(g.y_max, g.y_min)  # +Y LEFT to match overhead/cabin view
            ax1.set_ylim(g.x_min, g.x_max)
            ax1.set_aspect("equal")
            ax1.set_title(
                f"3D LiDAR (valid={l_stats['n_valid']}, clutter={l_stats['n_clutter']})",
                fontsize=10,
                fontweight="bold",
            )
            ax1.tick_params(labelsize=7)

            # Col 2: 4D Radar BEV (sparse, noisy + multipath ghosts, colored by Doppler v_r)
            ax2 = axes[row, 2]
            r_pts = pkt["radar"]["points"]
            r_clut = pkt["radar"]["is_clutter"]
            r_stats = pkt["radar"]["stats"]
            ax2.set_facecolor("#12161c")
            if r_pts.shape[0] > 0:
                r_valid = r_pts[~r_clut]
                r_ghost = r_pts[r_clut]
                if r_valid.shape[0] > 0:
                    ax2.scatter(
                        r_valid[:, 1],
                        r_valid[:, 0],
                        c=r_valid[:, 3],
                        cmap="coolwarm",
                        vmin=-0.6,
                        vmax=0.6,
                        s=18.0 * np.clip(r_valid[:, 4] + 0.3, 0.3, 1.3),
                        alpha=0.9,
                        edgecolors="white",
                        linewidths=0.3,
                    )
                if r_ghost.shape[0] > 0:
                    ax2.scatter(
                        r_ghost[:, 1],
                        r_ghost[:, 0],
                        c="#ffb74d",
                        s=16.0,
                        marker="^",
                        alpha=0.75,
                    )
            ax2.set_xlim(g.y_max, g.y_min)
            ax2.set_ylim(g.x_min, g.x_max)
            ax2.set_aspect("equal")
            ax2.set_title(
                f"4D Radar (valid={r_stats['n_valid']}, ghosts={r_stats['n_clutter']})",
                fontsize=10,
                fontweight="bold",
            )
            ax2.tick_params(labelsize=7)

            # Col 3: Exact 3D Ground Truth BEV Semantic Map + 3D Boxes
            ax3 = axes[row, 3]
            bev_sem = pkt["ground_truth"]["bev_semantic"]
            bev_rgb = CLASS_COLORS_RGB[bev_sem]
            # Transpose so X is vertical (upward) and +Y is LEFT, matching plots 1 & 2
            # bev_sem shape is (ny, nx): axis 0 = y (y_min..y_max), axis 1 = x (x_min..x_max)
            # Transpose -> (nx, ny), then flip X vertically (origin='lower') & flip Y so +Y is LEFT
            img_bev = np.transpose(bev_rgb, (1, 0, 2))[:, ::-1, :]
            ax3.imshow(
                img_bev,
                origin="lower",
                extent=[g.y_max, g.y_min, g.x_min, g.x_max],
            )
            for box in pkt["ground_truth"]["boxes_3d"]:
                cx, cy, _, dx, dy, _, yaw, cls_id = box
                c, s = np.cos(yaw), np.sin(yaw)
                corners = np.array(
                    [[-dx / 2, -dy / 2], [dx / 2, -dy / 2], [dx / 2, dy / 2], [-dx / 2, dy / 2], [-dx / 2, -dy / 2]]
                )
                rot_c = corners @ np.array([[c, s], [-s, c]])
                ax3.plot(cy + rot_c[:, 1], cx + rot_c[:, 0], color="white", linewidth=1.3)
            ax3.set_xlim(g.y_max, g.y_min)
            ax3.set_ylim(g.x_min, g.x_max)
            ax3.set_aspect("equal")
            occ_nonfree = int(np.sum(pkt["ground_truth"]["occupancy_3d"] > CLASS_GROUND))
            ax3.set_title(f"GT 3D Occupancy & Boxes ({occ_nonfree} fg vox)", fontsize=10, fontweight="bold")
            ax3.tick_params(labelsize=7)

        fig.suptitle(
            "Quarry Multi-Sensor Suite: RGB + 16-Beam 3D LiDAR + 4D mmWave Radar + 3D Occupancy GT",
            fontsize=13,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
    finally:
        env.close()

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & visualize the multi-sensor quarry suite.")
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("outputs/sensor_sanity.png"),
        help="Path to save the 4-panel multi-weather sensor sanity visualization.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Environment random seed.")
    args = parser.parse_args()

    saved = render_sensor_sanity_figure(args.output_path, seed=args.seed)
    print(f"[sensors] Saved multi-sensor sanity visualization -> {saved}")


if __name__ == "__main__":
    main()
