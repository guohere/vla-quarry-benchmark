"""Temporal Semantic Memory & Uncertainty-Gated Refusal Supervisor (v2.3).

Extends ``BEVSystem2Supervisor`` with three strictly deployable, zero-ground-truth
capabilities designed for harsh quarry operations:

1. **Optical Material-Observability Estimation (pixel-only, zero weather-label leakage):**
   Measures denoised spatial chromatic variation (``c_std``) and denoised luminance
   structure gradient (``l_edge``) across live RGB camera frames. Opaque airborne dust
   clouds crush both signals via Mie scattering while clear night-shift lighting preserves
   spatial structure above the dust noise floor.

2. **Temporal Semantic Memory (solves transient digging dust):**
   On clear cycles (e.g., Cycle 1 approach before the bucket kicks up a dust plume),
   locks the predicted 2D BEV zones of ``grey_rock`` and ``red_ore``. When transient
   blinding dust hits later cycles, fuses *class-agnostic* LiDAR + 4D Radar rock geometry
   (``p_grey + p_red``) with the locked Voronoi semantic zone so material identity is
   preserved without re-guessing color from blinded cameras.

3. **Uncertainty & Reachability Safe Refusal (solves permanent blinding dust & OOD):**
   - If optical color is unobservable AND no clear prior memory exists (permanent dense
     dust from ``t = 0``), safely refuses to dig rather than risking material contamination.
   - If detected target boulders lie outside the loader's physical kinematic reach envelope,
     safely refuses rather than wasting cycles flailing short of the target.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.env.quarry_env import QuarryLoaderEnv
from src.env.sensors import CLASS_GREY_ROCK, CLASS_RED_ORE
from src.eval.multi_cycle_eval import BEVSystem2Supervisor, SupervisorDecision


def estimate_optical_visibility(
    overhead_rgb: np.ndarray,
    cabin_rgb: Optional[np.ndarray] = None,
    c_std_threshold: float = 0.0275,
    l_edge_threshold: float = 0.0215,
) -> Dict[str, Any]:
    """Estimate whether RGB material color is physically observable from live camera frames.

    Uses denoised spatial chromaticity std (``c_std``) and denoised luminance edge energy
    (``l_edge``) so pixel-level ISO grain or particulate speckles do not inflate visibility.
    Empirically calibrated on ``QuarryLoaderEnv`` camera renders:
      - clean / cam_jitter : vis_score ~ 4.6
      - dust_haze          : vis_score ~ 3.8
      - low_light          : vis_score ~ 1.15 - 1.25  (dim, color still distinguishable)
      - dense_dust         : vis_score ~ 0.80 - 0.87  (opaque tan veil, colorblind)
      - dust_low_light     : vis_score ~ 0.52 - 0.66  (dark opaque dust, colorblind)
    """
    frames = [overhead_rgb]
    if cabin_rgb is not None:
        frames.append(cabin_rgb)

    c_stds = []
    l_edges = []
    for frame in frames:
        img = np.asarray(frame, dtype=np.float32) / 255.0
        rgb_blur = cv2.GaussianBlur(img, (7, 7), 2.0)
        c_spread = rgb_blur.max(axis=2) - rgb_blur.min(axis=2)
        c_stds.append(float(c_spread.std()))

        gray_u8 = cv2.cvtColor(np.asarray(frame, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        gray_blur = cv2.GaussianBlur(gray_u8.astype(np.float32) / 255.0, (9, 9), 2.5)
        gx = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
        l_edges.append(float(np.hypot(gx, gy).mean()))

    c_std = float(np.mean(c_stds))
    l_edge = float(np.mean(l_edges))
    vis_score = float(min(c_std / max(c_std_threshold, 1e-6), l_edge / max(l_edge_threshold, 1e-6)))
    return {
        "vis_score": round(vis_score, 3),
        "c_std": round(c_std, 4),
        "l_edge": round(l_edge, 4),
        "color_observable": bool(vis_score >= 1.0),
    }


def is_target_reachable(
    target_xy: Tuple[float, float],
    max_base_x: float = 0.45,
    max_scoop_reach_m: float = 1.28,
    max_target_x_m: float = 1.62,
    max_abs_y_m: float = 0.85,
) -> bool:
    """Check whether a predicted metric ``(x, y)`` target lies within loader scoop reach."""
    tx, ty = float(target_xy[0]), float(target_xy[1])
    if tx > max_target_x_m or tx < 0.55 or abs(ty) > max_abs_y_m:
        return False
    radial_from_max_base = float(np.hypot(max(0.0, tx - max_base_x), ty))
    return radial_from_max_base <= max_scoop_reach_m


def _extract_densest_cluster_xy(
    cell_weights: np.ndarray,
    xs_grid: np.ndarray,
    ys_grid: np.ndarray,
    nominal_xy: Optional[np.ndarray] = None,
    cluster_radius: float = 0.22,
    clip_x: Tuple[float, float] = (0.65, 1.85),
    clip_y: Tuple[float, float] = (-0.85, 0.85),
) -> Optional[Tuple[float, float]]:
    """Extract sub-voxel probability-weighted centroid of the densest local BEV cluster."""
    ys_idx, xs_idx = np.nonzero(cell_weights > 1e-4)
    if xs_idx.size == 0:
        return None

    pts = np.stack([xs_grid[xs_idx], ys_grid[ys_idx]], axis=1)  # (K, 2)
    wts = cell_weights[ys_idx, xs_idx].astype(np.float64)
    dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)

    best_key = (-1.0, -1e9)
    best_xy = pts[0]
    for i in range(pts.shape[0]):
        members = dists[i] <= cluster_radius
        w_sum = float(wts[members].sum())
        c_xy = np.sum(pts[members] * wts[members, None], axis=0) / max(w_sum, 1e-6)
        d_nom = float(np.linalg.norm(c_xy - nominal_xy)) if nominal_xy is not None else 0.0
        key = (w_sum, -d_nom)
        if key > best_key:
            best_key = key
            best_xy = c_xy

    return (
        float(np.clip(best_xy[0], clip_x[0], clip_x[1])),
        float(np.clip(best_xy[1], clip_y[0], clip_y[1])),
    )


class TemporalMemoryBEVSupervisor(BEVSystem2Supervisor):
    """BEV System-2 supervisor with temporal semantic memory and safe refusal gating."""

    name = "bev_temporal_s2"

    def __init__(
        self,
        env: QuarryLoaderEnv,
        bev_checkpoint: Optional[str] = None,
        bev_onnx: Optional[str] = None,
        bev_mode: str = "gated_fusion",
        min_pad_voxels: int = 2,
        min_heatmap_score: float = 0.35,
        use_heatmap_fallback: bool = False,
        use_soft_centroid: bool = True,
        min_pad_prob_mass: float = 1.25,
        device: Optional[str] = None,
        enable_temporal_memory: bool = True,
        enable_refusal: bool = True,
        shadow_refusal: bool = False,
        dust_temporal_scans: int = 5,
        dust_min_scan_votes: int = 3,
        dust_vote_prob_threshold: float = 0.35,
        dust_centroid_power: float = 3.0,
        c_std_threshold: float = 0.0275,
        l_edge_threshold: float = 0.0215,
        zone_margin_m: float = 0.08,
        max_scoop_reach_m: float = 1.28,
        max_target_x_m: float = 1.62,
    ) -> None:
        super().__init__(
            env=env,
            bev_checkpoint=bev_checkpoint,
            bev_onnx=bev_onnx,
            bev_mode=bev_mode,
            min_pad_voxels=min_pad_voxels,
            min_heatmap_score=min_heatmap_score,
            use_heatmap_fallback=use_heatmap_fallback,
            use_soft_centroid=use_soft_centroid,
            min_pad_prob_mass=min_pad_prob_mass,
            device=device,
        )
        self.enable_temporal_memory = bool(enable_temporal_memory)
        self.enable_refusal = bool(enable_refusal)
        self.shadow_refusal = bool(shadow_refusal)
        self.dust_temporal_scans = max(1, int(dust_temporal_scans))
        self.dust_min_scan_votes = min(self.dust_temporal_scans, max(1, int(dust_min_scan_votes)))
        self.dust_vote_prob_threshold = float(dust_vote_prob_threshold)
        self.dust_centroid_power = float(dust_centroid_power)
        self.c_std_threshold = float(c_std_threshold)
        self.l_edge_threshold = float(l_edge_threshold)
        self.zone_margin_m = float(zone_margin_m)
        self.max_scoop_reach_m = float(max_scoop_reach_m)
        self.max_target_x_m = float(max_target_x_m)

        # Episode-scoped semantic memory: maps material name -> predicted (x, y) centroid from clear look
        self._mem_pile_xy: Dict[str, Tuple[float, float]] = {}

    def begin_episode(self) -> None:
        """Clear episode-local semantic memory at the start of every episode."""
        self._mem_pile_xy = {}

    def _build_memory_zone_mask(self, target_mat: str) -> Optional[np.ndarray]:
        """Build a ``(ny, nx)`` boolean mask selecting the target material's Voronoi zone."""
        if target_mat not in self._mem_pile_xy:
            return None

        other_mat = "red_ore" if target_mat == "grey_rock" else "grey_rock"
        xs, ys, _ = self.grid.voxel_centers()
        yy, xx = np.meshgrid(ys, xs, indexing="ij")  # (ny, nx)

        tx, ty = self._mem_pile_xy[target_mat]
        d_target = np.hypot(xx - tx, yy - ty)

        if other_mat in self._mem_pile_xy:
            ox, oy = self._mem_pile_xy[other_mat]
            d_other = np.hypot(xx - ox, yy - oy)
            # Voronoi assignment with a small safety margin against cross-pile contamination
            zone = (d_target + self.zone_margin_m) < d_other
        else:
            # Single-pile fallback: stay on the locked half-plane within 0.65 m of the memorized pile
            same_side = (yy * ty) >= -0.05 if abs(ty) > 0.10 else np.ones_like(yy, dtype=bool)
            zone = same_side & (d_target <= 0.65)
        return self.pad_mask & zone

    def _detect_material_on_mask(
        self,
        occ_3d: np.ndarray,
        occ_probs_rock: Optional[np.ndarray],
        cls_id: int,
        det_idx: int,
        mask: np.ndarray,
        xs_grid: np.ndarray,
        ys_grid: np.ndarray,
        nominal_xy: Optional[np.ndarray] = None,
    ) -> Tuple[int, float, Optional[Tuple[float, float]]]:
        """Extract voxel count, soft prob mass, and densest cluster centroid for one material."""
        voxels = int(np.sum((occ_3d == cls_id) & mask[None, :, :]))
        prob_mass = 0.0
        cell_wts: Optional[np.ndarray] = None
        if occ_probs_rock is not None:
            p = occ_probs_rock[det_idx]
            p_masked = np.where((p >= 0.15) & mask[None, :, :], p, 0.0)
            prob_mass = float(np.sum(p_masked))
            cell_wts = np.sum(p_masked * p_masked, axis=0)

        if self.use_soft_centroid and cell_wts is not None and float(cell_wts.max()) > 1e-4:
            wts = cell_wts
        else:
            wts = np.sum((occ_3d == cls_id) & mask[None, :, :], axis=0).astype(np.float64)

        xy = _extract_densest_cluster_xy(wts, xs_grid, ys_grid, nominal_xy=nominal_xy)
        return voxels, prob_mass, xy

    def check_pad(
        self,
        env: QuarryLoaderEnv,
        weather_mode: str = "clean",
        rng: Optional[np.random.Generator] = None,
    ) -> SupervisorDecision:
        target_mat = env.current_task.target_material
        target_hop = env.current_task.target_hopper
        target_cls = CLASS_GREY_ROCK if target_mat == "grey_rock" else CLASS_RED_ORE
        det_idx = 0 if target_mat == "grey_rock" else 1

        # Ground-truth counts strictly for diagnostic logging (never used in decisions!)
        rem = env.get_remaining_material_positions(target_mat)
        true_n_rem = int(rem.shape[0])
        true_in_hop = env._count_in_hopper(target_mat, target_hop)

        self.wrapper.env = env
        self.wrapper.suite.model = env.model
        _, pred, packet, lat_ms = self.wrapper.perceive_and_build_vla_obs(
            weather_mode=weather_mode,
            severity=1.0,
            rng=rng,
            include_gt=False,
        )

        vis = estimate_optical_visibility(
            packet["cameras"]["overhead"]["rgb"],
            packet["cameras"]["cabin"]["rgb"],
            c_std_threshold=self.c_std_threshold,
            l_edge_threshold=self.l_edge_threshold,
        )
        color_observable = bool(vis["color_observable"])
        vis_score = float(vis["vis_score"])

        occ_3d = pred["occupancy_3d"]  # (16, 64, 64)
        bev_sem = pred["bev_semantic"]  # (64, 64)
        occ_probs_rock = pred.get("occ_probs_rock")
        xs_grid, ys_grid, _ = self.grid.voxel_centers()

        # ------------------------------------------------------------------
        # Case 1: Color IS observable -> standard BEV + update semantic memory
        # ------------------------------------------------------------------
        used_memory = False
        shadow_would_refuse = False
        shadow_refusal_reason = ""
        if color_observable:
            for mat_name, cls_i, d_i in (
                ("grey_rock", CLASS_GREY_ROCK, 0),
                ("red_ore", CLASS_RED_ORE, 1),
            ):
                m_vox, m_mass, m_xy = self._detect_material_on_mask(
                    occ_3d=occ_3d,
                    occ_probs_rock=occ_probs_rock,
                    cls_id=cls_i,
                    det_idx=d_i,
                    mask=self.pad_mask,
                    xs_grid=xs_grid,
                    ys_grid=ys_grid,
                )
                if m_xy is not None and (m_vox >= self.min_pad_voxels or m_mass >= self.min_pad_prob_mass):
                    # Lock initial clear-frame zone once per episode (avoid drift after partial scoop)
                    if mat_name not in self._mem_pile_xy:
                        self._mem_pile_xy[mat_name] = m_xy

            pad_voxels, pad_prob_mass, target_xy = self._detect_material_on_mask(
                occ_3d=occ_3d,
                occ_probs_rock=occ_probs_rock,
                cls_id=target_cls,
                det_idx=det_idx,
                mask=self.pad_mask,
                xs_grid=xs_grid,
                ys_grid=ys_grid,
                nominal_xy=np.array(self._mem_pile_xy[target_mat]) if target_mat in self._mem_pile_xy else None,
            )
            pad_bev_cells = int(np.sum((bev_sem == target_cls) & self.pad_mask))
            peak_score = float(pred["scores"][det_idx])
            peak_xy = pred["centers"][det_idx, :2]
            iz, iy, ix, valid = self.grid.world_to_grid(
                np.array([[peak_xy[0], peak_xy[1], 0.05]], dtype=np.float64)
            )
            peak_on_pad = bool(valid[0] and self.pad_mask[int(iy[0]), int(ix[0])])
            pad_hm_score = peak_score if peak_on_pad else 0.0

            has_voxels = pad_voxels >= self.min_pad_voxels
            has_soft = self.use_soft_centroid and (pad_prob_mass >= self.min_pad_prob_mass)
            has_hm = self.use_heatmap_fallback and (pad_hm_score >= self.min_heatmap_score)
            rocks_remaining = bool(has_voxels or has_soft or has_hm)
            if rocks_remaining and target_xy is None and peak_on_pad:
                target_xy = (
                    float(np.clip(peak_xy[0], 0.65, 1.85)),
                    float(np.clip(peak_xy[1], -0.85, 0.85)),
                )

        # ------------------------------------------------------------------
        # Case 2: Blinding dust -> fuse Radar/LiDAR geometry + Temporal Memory,
        #         or SAFELY REFUSE if no prior clear semantic memory exists!
        # ------------------------------------------------------------------
        else:
            zone_mask = self._build_memory_zone_mask(target_mat) if self.enable_temporal_memory else None
            if zone_mask is not None:
                used_memory = True
                # Run BEV independently on K stationary scans at HOME_QPOS and combine outputs
                # with a >= dust_min_scan_votes (default 3/5) persistence vote rule.
                n_scans = self.dust_temporal_scans
                total_lat = float(lat_ms)
                occ_scans = [occ_3d]
                p_scans: List[np.ndarray] = []
                if occ_probs_rock is not None:
                    p_scans.append(np.clip(occ_probs_rock[0] + occ_probs_rock[1], 0.0, 1.0))

                for _ in range(1, n_scans):
                    _, pred_k, _, lat_k = self.wrapper.perceive_and_build_vla_obs(
                        weather_mode=weather_mode,
                        severity=1.0,
                        rng=rng,
                        include_gt=False,
                    )
                    total_lat += float(lat_k)
                    occ_scans.append(pred_k["occupancy_3d"])
                    probs_k = pred_k.get("occ_probs_rock")
                    if probs_k is not None:
                        p_scans.append(np.clip(probs_k[0] + probs_k[1], 0.0, 1.0))

                lat_ms = total_lat
                if n_scans > 1 and len(p_scans) == n_scans:
                    # Require a cell to reach >= dust_vote_prob_threshold in at least 3 of 5 scans
                    votes = np.sum(
                        [np.max(p, axis=0) >= self.dust_vote_prob_threshold for p in p_scans],
                        axis=0,
                    )
                    valid_cells = zone_mask & (votes >= self.dust_min_scan_votes)
                    p_avg = np.mean(p_scans, axis=0)
                    p_masked = np.where(
                        valid_cells[None, :, :] & (p_avg >= self.dust_vote_prob_threshold * 0.75),
                        p_avg,
                        0.0,
                    )
                    pad_prob_mass = float(np.sum(p_masked))
                    pad_bev_cells = int(np.sum(valid_cells))
                    pad_voxels = int(np.sum(p_masked > 0.0))
                    cell_wts = np.sum(np.power(p_masked, self.dust_centroid_power), axis=0)
                    rocks_remaining = bool(pad_bev_cells >= 1 and pad_prob_mass > 0.0)
                else:
                    # Single-scan K=1 fallback
                    any_rock_mask = (occ_3d == CLASS_GREY_ROCK) | (occ_3d == CLASS_RED_ORE)
                    pad_voxels = int(np.sum(any_rock_mask & zone_mask[None, :, :]))
                    pad_bev_cells = int(
                        np.sum(((bev_sem == CLASS_GREY_ROCK) | (bev_sem == CLASS_RED_ORE)) & zone_mask)
                    )
                    pad_prob_mass = 0.0
                    cell_wts = None
                    if p_scans:
                        p_masked = np.where((p_scans[0] >= 0.15) & zone_mask[None, :, :], p_scans[0], 0.0)
                        pad_prob_mass = float(np.sum(p_masked))
                        cell_wts = np.sum(p_masked * p_masked, axis=0)
                    rocks_remaining = bool(
                        pad_voxels >= self.min_pad_voxels
                        or (self.use_soft_centroid and pad_prob_mass >= self.min_pad_prob_mass)
                    )

                pad_hm_score = 0.0
                target_xy = None
                if rocks_remaining:
                    wts = (
                        cell_wts
                        if (self.use_soft_centroid and cell_wts is not None and float(cell_wts.max()) > 1e-4)
                        else np.sum(
                            ((occ_3d == CLASS_GREY_ROCK) | (occ_3d == CLASS_RED_ORE)) & zone_mask[None, :, :],
                            axis=0,
                        ).astype(np.float64)
                    )
                    target_xy = _extract_densest_cluster_xy(
                        wts,
                        xs_grid,
                        ys_grid,
                        nominal_xy=np.array(self._mem_pile_xy[target_mat]),
                    )
            elif self.enable_refusal and not self.shadow_refusal:
                # Permanent blinding dust from t=0 with NO prior clear look -> SAFE REFUSAL!
                return SupervisorDecision(
                    rocks_remaining=False,
                    true_remaining_count=true_n_rem,
                    true_in_target_hopper=true_in_hop,
                    target_xy=None,
                    pad_voxel_count=0,
                    pad_bev_cells=0,
                    pad_heatmap_score=0.0,
                    pad_prob_mass=0.0,
                    latency_ms=lat_ms,
                    mean_reliability=pred.get("mean_reliability"),
                    reason=f"SAFE_REFUSAL:unobservable_material_in_dust(vis={vis_score:.2f})",
                    refused=True,
                    refusal_reason="unobservable_material_in_dust",
                    cam_visibility=vis_score,
                    used_temporal_memory=False,
                )
            else:
                if self.enable_refusal and self.shadow_refusal:
                    shadow_would_refuse = True
                    shadow_refusal_reason = "unobservable_material_in_dust"
                # Fallback to baseline single-frame BEV when refusal is disabled or in shadow mode
                pad_voxels, pad_prob_mass, target_xy = self._detect_material_on_mask(
                    occ_3d=occ_3d,
                    occ_probs_rock=occ_probs_rock,
                    cls_id=target_cls,
                    det_idx=det_idx,
                    mask=self.pad_mask,
                    xs_grid=xs_grid,
                    ys_grid=ys_grid,
                )
                pad_bev_cells = int(np.sum((bev_sem == target_cls) & self.pad_mask))
                pad_hm_score = float(pred["scores"][det_idx])
                rocks_remaining = bool(
                    pad_voxels >= self.min_pad_voxels
                    or (self.use_soft_centroid and pad_prob_mass >= self.min_pad_prob_mass)
                )

        # ------------------------------------------------------------------
        # Reachability Refusal Gate (pure loader kinematics, zero GT!)
        # ------------------------------------------------------------------
        if rocks_remaining and self.enable_refusal and target_xy is not None:
            if not is_target_reachable(
                target_xy,
                max_scoop_reach_m=self.max_scoop_reach_m,
                max_target_x_m=self.max_target_x_m,
            ):
                if self.shadow_refusal:
                    shadow_would_refuse = True
                    shadow_refusal_reason = "out_of_reach"
                else:
                    return SupervisorDecision(
                        rocks_remaining=False,
                        true_remaining_count=true_n_rem,
                        true_in_target_hopper=true_in_hop,
                        target_xy=target_xy,
                        pad_voxel_count=pad_voxels,
                        pad_bev_cells=pad_bev_cells,
                        pad_heatmap_score=pad_hm_score,
                        pad_prob_mass=pad_prob_mass,
                        latency_ms=lat_ms,
                        mean_reliability=pred.get("mean_reliability"),
                        reason=(
                            f"SAFE_REFUSAL:out_of_reach(xy=({target_xy[0]:.2f},{target_xy[1]:.2f}),"
                            f"vis={vis_score:.2f})"
                        ),
                        refused=True,
                        refusal_reason="out_of_reach",
                        cam_visibility=vis_score,
                        used_temporal_memory=used_memory,
                    )

        # Clamp final executable target_xy to System2DigResidualController's safe range
        if target_xy is not None:
            target_xy = (
                float(np.clip(target_xy[0], 0.65, 1.70)),
                float(np.clip(target_xy[1], -0.85, 0.85)),
            )

        reason = (
            f"temporal_bev(vis={vis_score:.2f},mem={int(used_memory)},"
            f"vox={pad_voxels},soft={pad_prob_mass:.2f})"
        )
        return SupervisorDecision(
            rocks_remaining=rocks_remaining,
            true_remaining_count=true_n_rem,
            true_in_target_hopper=true_in_hop,
            target_xy=target_xy,
            pad_voxel_count=pad_voxels,
            pad_bev_cells=pad_bev_cells,
            pad_heatmap_score=pad_hm_score,
            pad_prob_mass=pad_prob_mass,
            latency_ms=lat_ms,
            mean_reliability=pred.get("mean_reliability"),
            reason=reason,
            refused=False,
            refusal_reason="",
            shadow_would_refuse=shadow_would_refuse,
            shadow_refusal_reason=shadow_refusal_reason,
            cam_visibility=vis_score,
            used_temporal_memory=used_memory,
        )
