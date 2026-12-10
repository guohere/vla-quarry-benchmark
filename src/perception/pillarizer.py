"""Vectorized pillarization (LiDAR & 4D Radar) and geometric Camera-to-BEV projection grids.

Produces fixed-shape tensors so the downstream ``QuarryBEVFusionNet`` is 100% static-shape
and cleanly exportable to ONNX / TensorRT FP16 without custom ragged scatter CUDA ops:

- ``lidar_bev``: ``(14, 64, 64)`` float32
    ``[log_count, z_mean, z_max, z_min, z_std, int_mean, int_max, z_bin_occ(7)]``
- ``radar_bev``: ``(10, 64, 64)`` float32
    ``[log_count, z_mean, z_max, vr_mean, vr_abs_max, rcs_mean, rcs_max,
       has_return, elev_spread, local_density]``
- ``cam_proj_grid``: ``(16, 64, 64, 2)`` float32 normalized ``[-1, 1]`` coordinates for
  ``torch.nn.functional.grid_sample`` + ``cam_proj_valid`` ``(16, 64, 64)`` float32 mask.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from src.env.sensors import BEVGridSpec

LIDAR_PILLAR_CHANNELS = 14
RADAR_PILLAR_CHANNELS = 10


def pillarize_lidar(
    points: np.ndarray,
    grid: BEVGridSpec,
) -> np.ndarray:
    """Convert raw ``(N, 4)`` LiDAR ``[x, y, z, intensity]`` into ``(14, ny, nx)`` float32.

    Channels:
        0: ``log1p(count) / 3.0``
        1: normalized ``z_mean`` in ``[0, 1]``
        2: normalized ``z_max`` in ``[0, 1]``
        3: normalized ``z_min`` in ``[0, 1]``
        4: normalized ``z_std`` (clipped to ``[0, 1]``)
        5: ``intensity_mean``
        6: ``intensity_max``
        7..13: 7-bin vertical occupancy histogram across ``[z_min, z_max]`` (captures
               ground vs. low rock piles vs. mid-air dust backscatter vs. tall hoppers)
    """
    feat = np.zeros((LIDAR_PILLAR_CHANNELS, grid.ny, grid.nx), dtype=np.float32)
    if points.size == 0:
        return feat

    pts = np.asarray(points, dtype=np.float32)
    ix = np.floor((pts[:, 0] - grid.x_min) / grid.dx).astype(np.int32)
    iy = np.floor((pts[:, 1] - grid.y_min) / grid.dy).astype(np.int32)
    in_bounds = (
        (ix >= 0) & (ix < grid.nx)
        & (iy >= 0) & (iy < grid.ny)
        & (pts[:, 2] >= grid.z_min - 0.05)
        & (pts[:, 2] <= grid.z_max + 0.10)
    )
    if not np.any(in_bounds):
        return feat

    ix = ix[in_bounds]
    iy = iy[in_bounds]
    z_norm = np.clip((pts[in_bounds, 2] - grid.z_min) / (grid.z_max - grid.z_min), 0.0, 1.0)
    inten = np.clip(pts[in_bounds, 3], 0.0, 1.0)

    flat_idx = iy * grid.nx + ix
    n_cells = grid.ny * grid.nx

    count = np.bincount(flat_idx, minlength=n_cells).astype(np.float32)
    occ_mask = count > 0
    denom = np.maximum(count, 1.0)

    z_sum = np.bincount(flat_idx, weights=z_norm, minlength=n_cells).astype(np.float32)
    z_sq_sum = np.bincount(flat_idx, weights=z_norm * z_norm, minlength=n_cells).astype(np.float32)
    int_sum = np.bincount(flat_idx, weights=inten, minlength=n_cells).astype(np.float32)

    z_mean = np.where(occ_mask, z_sum / denom, 0.0)
    z_var = np.where(occ_mask, np.maximum(0.0, z_sq_sum / denom - z_mean * z_mean), 0.0)
    z_std = np.sqrt(z_var)
    int_mean = np.where(occ_mask, int_sum / denom, 0.0)

    # Exact per-cell max/min via np.maximum.at / np.minimum.at
    z_max = np.zeros(n_cells, dtype=np.float32)
    z_min = np.ones(n_cells, dtype=np.float32)
    int_max = np.zeros(n_cells, dtype=np.float32)
    np.maximum.at(z_max, flat_idx, z_norm)
    np.minimum.at(z_min, flat_idx, z_norm)
    np.maximum.at(int_max, flat_idx, inten)
    z_min = np.where(occ_mask, z_min, 0.0)

    feat[0] = (np.log1p(count) / 3.0).reshape(grid.ny, grid.nx)
    feat[1] = z_mean.reshape(grid.ny, grid.nx)
    feat[2] = z_max.reshape(grid.ny, grid.nx)
    feat[3] = z_min.reshape(grid.ny, grid.nx)
    feat[4] = np.clip(z_std * 3.0, 0.0, 1.0).reshape(grid.ny, grid.nx)
    feat[5] = int_mean.reshape(grid.ny, grid.nx)
    feat[6] = int_max.reshape(grid.ny, grid.nx)

    # 7 vertical height bins (channels 7..13)
    n_zbins = 7
    z_bin = np.clip(np.floor(z_norm * n_zbins).astype(np.int32), 0, n_zbins - 1)
    for b in range(n_zbins):
        bm = z_bin == b
        if np.any(bm):
            bc = np.bincount(flat_idx[bm], minlength=n_cells).astype(np.float32)
            feat[7 + b] = np.clip(np.log1p(bc) / 2.0, 0.0, 1.0).reshape(grid.ny, grid.nx)

    return feat


def pillarize_radar(
    points: np.ndarray,
    grid: BEVGridSpec,
) -> np.ndarray:
    """Convert raw ``(M, 5)`` 4D Radar ``[x, y, z, doppler_vr, rcs]`` into ``(10, ny, nx)``.

    Channels:
        0: ``log1p(count) / 2.0``
        1: normalized ``z_mean``
        2: normalized ``z_max``
        3: signed ``doppler_vr_mean`` (scaled by 1.0 m/s, clipped ``[-1, 1]``)
        4: ``|doppler_vr|_max`` (motion saliency for moving arm/bucket)
        5: ``rcs_mean``
        6: ``rcs_max``
        7: binary ``has_return`` indicator
        8: elevation spread (``z_max - z_min``)
        9: 3x3 smoothed local return density (helps suppress isolated multipath ghosts!)
    """
    feat = np.zeros((RADAR_PILLAR_CHANNELS, grid.ny, grid.nx), dtype=np.float32)
    if points.size == 0:
        return feat

    pts = np.asarray(points, dtype=np.float32)
    ix = np.floor((pts[:, 0] - grid.x_min) / grid.dx).astype(np.int32)
    iy = np.floor((pts[:, 1] - grid.y_min) / grid.dy).astype(np.int32)
    in_bounds = (
        (ix >= 0) & (ix < grid.nx)
        & (iy >= 0) & (iy < grid.ny)
        & (pts[:, 2] >= grid.z_min - 0.15)
        & (pts[:, 2] <= grid.z_max + 0.25)
    )
    if not np.any(in_bounds):
        return feat

    ix = ix[in_bounds]
    iy = iy[in_bounds]
    z_norm = np.clip((pts[in_bounds, 2] - grid.z_min) / (grid.z_max - grid.z_min), 0.0, 1.0)
    vr = np.clip(pts[in_bounds, 3], -1.5, 1.5)
    rcs = np.clip(pts[in_bounds, 4], 0.0, 1.0)

    flat_idx = iy * grid.nx + ix
    n_cells = grid.ny * grid.nx

    count = np.bincount(flat_idx, minlength=n_cells).astype(np.float32)
    occ_mask = count > 0
    denom = np.maximum(count, 1.0)

    z_mean = np.where(occ_mask, np.bincount(flat_idx, weights=z_norm, minlength=n_cells) / denom, 0.0)
    vr_mean = np.where(occ_mask, np.bincount(flat_idx, weights=vr, minlength=n_cells) / denom, 0.0)
    rcs_mean = np.where(occ_mask, np.bincount(flat_idx, weights=rcs, minlength=n_cells) / denom, 0.0)

    z_max = np.zeros(n_cells, dtype=np.float32)
    z_min = np.ones(n_cells, dtype=np.float32)
    vr_abs_max = np.zeros(n_cells, dtype=np.float32)
    rcs_max = np.zeros(n_cells, dtype=np.float32)
    np.maximum.at(z_max, flat_idx, z_norm)
    np.minimum.at(z_min, flat_idx, z_norm)
    np.maximum.at(vr_abs_max, flat_idx, np.abs(vr))
    np.maximum.at(rcs_max, flat_idx, rcs)
    z_min = np.where(occ_mask, z_min, 0.0)

    has_ret = occ_mask.astype(np.float32).reshape(grid.ny, grid.nx)
    local_density = cv2.boxFilter(has_ret, ddepth=-1, ksize=(3, 3), normalize=True)

    feat[0] = np.clip(np.log1p(count) / 2.0, 0.0, 1.0).reshape(grid.ny, grid.nx)
    feat[1] = z_mean.reshape(grid.ny, grid.nx)
    feat[2] = z_max.reshape(grid.ny, grid.nx)
    feat[3] = np.clip(vr_mean, -1.0, 1.0).reshape(grid.ny, grid.nx)
    feat[4] = np.clip(vr_abs_max, 0.0, 1.0).reshape(grid.ny, grid.nx)
    feat[5] = rcs_mean.reshape(grid.ny, grid.nx)
    feat[6] = rcs_max.reshape(grid.ny, grid.nx)
    feat[7] = has_ret
    feat[8] = np.where(occ_mask, z_max - z_min, 0.0).reshape(grid.ny, grid.nx)
    feat[9] = local_density
    return feat


def compute_voxel_projection_grid(
    K: np.ndarray,
    T_world_to_cam: np.ndarray,
    image_height: int,
    image_width: int,
    grid: BEVGridSpec,
    z_stride: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project 3D BEV voxel centers into normalized camera image coordinates for ``grid_sample``.

    Uses exact pinhole projection ``p_cam = T_world_to_cam @ p_world`` and ``[u, v, 1] ~ K @ p_cam``.
    Samples ``nz // z_stride`` vertical planes (default: 8 height planes across ``[0, 0.80 m]``)
    at every ``(64, 64)`` BEV cell for fast, ONNX/TensorRT-native Simple-BEV feature lifting.

    Returns:
        - ``sample_grid``: ``(nz_s, ny, nx, 2)`` float32 in ``[-1, 1]`` for ``F.grid_sample``
        - ``valid_mask``: ``(nz_s, ny, nx)`` float32 in ``{0.0, 1.0}``
    """
    xs, ys, zs = grid.voxel_centers()
    zs_sub = zs[::z_stride]
    zz, yy, xx = np.meshgrid(zs_sub, ys, xs, indexing="ij")
    pts_w = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3).astype(np.float64)

    R = np.asarray(T_world_to_cam[:3, :3], dtype=np.float64)
    t = np.asarray(T_world_to_cam[:3, 3], dtype=np.float64)
    pts_c = pts_w @ R.T + t[None, :]

    z_c = pts_c[:, 2]
    in_front = z_c > 0.10
    z_safe = np.where(in_front, z_c, 1.0)

    u = K[0, 0] * (pts_c[:, 0] / z_safe) + K[0, 2]
    v = K[1, 1] * (pts_c[:, 1] / z_safe) + K[1, 2]

    in_img = in_front & (u >= 0.0) & (u <= float(image_width - 1)) & (v >= 0.0) & (v <= float(image_height - 1))

    # Normalize to PyTorch grid_sample align_corners=False convention: [-1, 1]
    u_norm = 2.0 * (u / float(image_width)) - 1.0
    v_norm = 2.0 * (v / float(image_height)) - 1.0
    u_norm = np.where(in_img, u_norm, -2.0)
    v_norm = np.where(in_img, v_norm, -2.0)

    nz_s = len(zs_sub)
    sample_grid = np.stack([u_norm, v_norm], axis=-1).reshape(nz_s, grid.ny, grid.nx, 2).astype(np.float32)
    valid_mask = in_img.reshape(nz_s, grid.ny, grid.nx).astype(np.float32)
    return sample_grid, valid_mask
