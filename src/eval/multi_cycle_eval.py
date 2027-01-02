"""Stage 1 Hierarchical System-2 / System-1 Multi-Cycle Clearing Diagnostic Harness.

Unites v1 SmolVLA (System-1 continuous 10 Hz scoop-and-dump skill) with v2 3D BEV
perception (System-2 supervisor checking whether target material remains on the pad) to
clear all 4/4 target boulders across repeated dig-haul-dump cycles.

Key design guardrails:
1. Self-contained System-2 modes:
   - ``oracle``: exact MuJoCo remaining-rock supervisor (isolates System-1 control errors)
   - ``bev``: existing v2 ``BEVPerceptionWrapper`` (``src/perception/bev_vla_bridge.py``)
     masking out both dump-hopper footprints so already-dumped rocks are never miscounted.
2. Explicit System-1 policy reset (``runner.reset(env, cycle_seed)``) after smooth
   2-phase ``return_to_home(env)`` so zero leftover Cycle-1 action chunks bleed into Cycle 2+.
3. Granular Cycle-2 failure taxonomy:
   - ``out_of_range_scatter``: remaining rocks rolled outside the ±0.12 m training spawn box
   - ``sparse_pile_stall``: remaining 1-2 rocks stayed in-distribution, yet System-1 stalled/missed
   - ``s2_early_stop``: System-2 falsely predicted pad empty while rocks remained (FN)
   - ``s2_false_loop``: tracked separately whenever System-2 continues after 4/4 cleared (FP)
   - ``cycle1_failed`` / ``contamination``: clean accounting for every non-4/4 episode.
"""

from __future__ import annotations

import argparse
import json
import time
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.env.quarry_env import CANONICAL_TASKS, QuarryLoaderEnv
from src.env.sensors import (
    BEVGridSpec,
    CLASS_GREY_ROCK,
    CLASS_RED_ORE,
)
from src.eval.evaluate_vla import (
    BasePolicyRunner,
    ExpertPolicyRunner,
    SmolVLARunner,
)


def _smoothstep(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return 0.5 * (1.0 - float(np.cos(np.pi * t)))


@dataclass
class SupervisorDecision:
    """Output of a System-2 check on whether target boulders remain on the quarry pad."""

    rocks_remaining: bool
    true_remaining_count: int
    true_in_target_hopper: int
    target_xy: Optional[Tuple[float, float]] = None
    pad_voxel_count: int = -1
    pad_bev_cells: int = -1
    pad_heatmap_score: float = -1.0
    pad_prob_mass: float = -1.0
    latency_ms: float = 0.0
    mean_reliability: Optional[Dict[str, float]] = None
    reason: str = ""
    refused: bool = False
    refusal_reason: str = ""
    shadow_would_refuse: bool = False
    shadow_refusal_reason: str = ""
    cam_visibility: float = 1.0
    used_temporal_memory: bool = False


class BaseSystem2Supervisor(ABC):
    """High-level System-2 supervisor deciding whether to execute another scoop-dump cycle."""

    name: str = "base_s2"

    def begin_episode(self) -> None:
        """Optional hook called once at the start of every episode (e.g. to reset memory)."""

    @abstractmethod
    def check_pad(
        self,
        env: QuarryLoaderEnv,
        weather_mode: str = "clean",
        rng: Optional[np.random.Generator] = None,
    ) -> SupervisorDecision:
        """Inspect the quarry pad (with loader at HOME_QPOS) and decide if rocks remain."""


class OracleSystem2Supervisor(BaseSystem2Supervisor):
    """Exact ground-truth System-2 supervisor used to isolate System-1 control errors."""

    name = "oracle_s2"

    def check_pad(
        self,
        env: QuarryLoaderEnv,
        weather_mode: str = "clean",
        rng: Optional[np.random.Generator] = None,
    ) -> SupervisorDecision:
        t0 = time.perf_counter()
        target_mat = env.current_task.target_material
        target_hop = env.current_task.target_hopper
        rem = env.get_remaining_material_positions(target_mat)
        in_hop = env._count_in_hopper(target_mat, target_hop)
        n_rem = int(rem.shape[0])
        target_xy: Optional[Tuple[float, float]] = None
        if n_rem > 0:
            active_xyz = env.get_active_pile_center(target_mat)
            target_xy = (float(active_xyz[0]), float(active_xyz[1]))
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return SupervisorDecision(
            rocks_remaining=(n_rem > 0),
            true_remaining_count=n_rem,
            true_in_target_hopper=in_hop,
            target_xy=target_xy,
            latency_ms=lat_ms,
            reason=f"oracle_remaining={n_rem}",
        )


def build_quarry_pad_mask(
    grid: BEVGridSpec,
    hopper_margin_m: float = 0.38,
    min_pad_x_m: float = 0.35,
) -> np.ndarray:
    """Build a ``(ny, nx)`` boolean mask covering ONLY the quarry scoop pad (excluding hoppers).

    Prevents rocks already dumped inside ``left_hopper`` or ``right_hopper`` from being
    miscounted as remaining material on the pad.
    """
    xs, ys, _ = grid.voxel_centers()
    yy, xx = np.meshgrid(ys, xs, indexing="ij")  # (ny, nx)

    mask = xx >= min_pad_x_m
    for center in QuarryLoaderEnv.HOPPER_CENTERS.values():
        in_hop_box = (
            (np.abs(xx - float(center[0])) <= hopper_margin_m)
            & (np.abs(yy - float(center[1])) <= hopper_margin_m)
        )
        mask &= ~in_hop_box
    return mask


class BEVSystem2Supervisor(BaseSystem2Supervisor):
    """v2 3D BEV perception supervisor reusing ``BEVPerceptionWrapper`` (no external models)."""

    name = "bev_s2"

    def __init__(
        self,
        env: QuarryLoaderEnv,
        bev_checkpoint: Optional[Path | str] = None,
        bev_onnx: Optional[Path | str] = None,
        bev_mode: str = "gated_fusion",
        min_pad_voxels: int = 3,
        min_heatmap_score: float = 0.35,
        use_heatmap_fallback: bool = False,
        use_soft_centroid: bool = True,
        min_pad_prob_mass: float = 1.25,
        device: Optional[str] = None,
    ) -> None:
        from src.perception.bev_vla_bridge import BEVPerceptionWrapper

        self.wrapper = BEVPerceptionWrapper(
            env=env,
            checkpoint_path=bev_checkpoint,
            onnx_path=bev_onnx,
            mode=bev_mode,
            device=device,
        )
        self.grid = self.wrapper.grid
        self.pad_mask = build_quarry_pad_mask(self.grid)
        self.min_pad_voxels = int(min_pad_voxels)
        self.min_heatmap_score = float(min_heatmap_score)
        self.use_heatmap_fallback = bool(use_heatmap_fallback)
        self.use_soft_centroid = bool(use_soft_centroid)
        self.min_pad_prob_mass = float(min_pad_prob_mass)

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

        # Ground-truth counts strictly for diagnostic logging (never used in BEV decision!)
        rem = env.get_remaining_material_positions(target_mat)
        true_n_rem = int(rem.shape[0])
        true_in_hop = env._count_in_hopper(target_mat, target_hop)

        # Ensure wrapper & sensor suite match active env's MjModel/MjData
        self.wrapper.env = env
        self.wrapper.suite.model = env.model
        _, pred, _, lat_ms = self.wrapper.perceive_and_build_vla_obs(
            weather_mode=weather_mode,
            severity=1.0,
            rng=rng,
            include_gt=False,
        )

        occ_3d = pred["occupancy_3d"]  # (16, 64, 64)
        bev_sem = pred["bev_semantic"]  # (64, 64)
        pad_voxels = int(np.sum((occ_3d == target_cls) & self.pad_mask[None, :, :]))
        pad_bev_cells = int(np.sum((bev_sem == target_cls) & self.pad_mask))

        # Soft per-voxel rock probability mass on the hopper-masked pad (rescues small 7 cm boulders)
        occ_probs_rock = pred.get("occ_probs_rock")
        pad_prob_mass = 0.0
        soft_cell_weights: Optional[np.ndarray] = None
        if occ_probs_rock is not None:
            p_target = occ_probs_rock[det_idx]  # (16, 64, 64)
            p_masked = np.where((p_target >= 0.15) & self.pad_mask[None, :, :], p_target, 0.0)
            pad_prob_mass = float(np.sum(p_masked))
            # Squared probability weights sharpen sub-voxel local centroids against background bleed
            soft_cell_weights = np.sum(p_masked * p_masked, axis=0)  # (64, 64)

        # Check whether the CenterPoint detection peak also lies on the pad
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

        # Extract predicted metric 3D (x, y) target cluster centroid purely from BEV (zero GT!)
        target_xy: Optional[Tuple[float, float]] = None
        if rocks_remaining:
            if self.use_soft_centroid and soft_cell_weights is not None and float(soft_cell_weights.max()) > 1e-4:
                cell_wts = soft_cell_weights
            else:
                cell_wts = np.sum((occ_3d == target_cls) & self.pad_mask[None, :, :], axis=0).astype(np.float64)
            ys_idx, xs_idx = np.nonzero(cell_wts > 1e-4)
            if xs_idx.size > 0:
                xs_grid, ys_grid, _ = self.grid.voxel_centers()
                pts = np.stack([xs_grid[xs_idx], ys_grid[ys_idx]], axis=1)  # (K, 2)
                wts = cell_wts[ys_idx, xs_idx].astype(np.float64)
                # Densest local cluster within one bucket width (0.22 m) so we never aim between rocks
                dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
                nominal = (
                    QuarryLoaderEnv.GREY_NOMINAL_XY
                    if target_mat == "grey_rock"
                    else QuarryLoaderEnv.RED_NOMINAL_XY
                )
                best_key = (-1.0, -1e9)
                best_xy = pts[0]
                for i in range(pts.shape[0]):
                    members = dists[i] <= 0.22
                    w_sum = float(wts[members].sum())
                    c_xy = np.sum(pts[members] * wts[members, None], axis=0) / max(w_sum, 1e-6)
                    d_nom = float(np.linalg.norm(c_xy - nominal))
                    key = (w_sum, -d_nom)
                    if key > best_key:
                        best_key = key
                        best_xy = c_xy
                target_xy = (
                    float(np.clip(best_xy[0], 0.65, 1.70)),
                    float(np.clip(best_xy[1], -0.85, 0.85)),
                )
            elif peak_on_pad:
                target_xy = (
                    float(np.clip(peak_xy[0], 0.65, 1.70)),
                    float(np.clip(peak_xy[1], -0.85, 0.85)),
                )

        reason = (
            f"bev_pad_voxels={pad_voxels}(thr={self.min_pad_voxels}),"
            f"soft_mass={pad_prob_mass:.2f},pad_cells={pad_bev_cells},hm={pad_hm_score:.2f}"
        )
        return SupervisorDecision(
            rocks_remaining=rocks_remaining,
            true_remaining_count=true_n_rem,
            true_in_target_hopper=true_in_hop,
            target_xy=target_xy,
            pad_voxel_count=pad_voxels,
            pad_bev_cells=pad_bev_cells,
            pad_heatmap_score=pad_hm_score,
            latency_ms=lat_ms,
            mean_reliability=pred.get("mean_reliability"),
            reason=reason,
        )


class System2DigResidualController:
    """Zero-retrain System-2 3D ``(x, y)`` dig-phase residual steering for System-1 SmolVLA.

    Computes the exact radial-preserving loader pose ``(base_x, turret_yaw)`` that centers
    SmolVLA's nominal scoop arc onto System-2's predicted 3D target ``(x, y)`` centroid,
    blends ``(base_x, turret_yaw)`` smoothly during the ground-level dig phase, and fades
    strictly to ``0.0`` (with a one-way latch) once the bucket lifts or slews toward a hopper.
    """

    NOMINAL_SCOOP_RADIUS_M = 1.177  # hypot(1.20 - 0.10, 0.42)

    def __init__(
        self,
        target_xy: Tuple[float, float],
        ramp_steps: int = 15,
        lower_threshold_z: float = 0.25,
        lift_fade_start_z: float = 0.28,
        lift_fade_end_z: float = 0.48,
        boom_haul_threshold: float = 0.90,
        yaw_fade_start: float = 0.65,
        yaw_fade_end: float = 0.95,
    ) -> None:
        self.target_xy = (float(target_xy[0]), float(target_xy[1]))
        self.target_base_x, self.target_yaw = self.compute_target_base_yaw(self.target_xy)
        self.ramp_steps = max(1, int(ramp_steps))
        self.lower_threshold_z = float(lower_threshold_z)
        self.lift_fade_start_z = float(lift_fade_start_z)
        self.lift_fade_end_z = float(lift_fade_end_z)
        self.boom_haul_threshold = float(boom_haul_threshold)
        self.yaw_fade_start = float(yaw_fade_start)
        self.yaw_fade_end = float(yaw_fade_end)

        self.has_lowered: bool = False
        self.entered_haul: bool = False
        self.max_weight: float = 0.0
        self.last_weight: float = 0.0

    @classmethod
    def compute_target_base_yaw(cls, target_xy: Tuple[float, float]) -> Tuple[float, float]:
        """Map world target ``(x, y)`` to ``(base_x, turret_yaw)`` preserving nominal scoop reach."""
        tx, ty = float(target_xy[0]), float(target_xy[1])
        r2 = cls.NOMINAL_SCOOP_RADIUS_M ** 2
        dx_needed = float(np.sqrt(max(0.40, r2 - ty * ty)))
        base_x = float(np.clip(tx - dx_needed, -0.20, 0.45))
        dx_actual = max(0.35, tx - base_x)
        turret_yaw = float(np.clip(np.arctan2(ty, dx_actual), -0.85, 0.85))
        return base_x, turret_yaw

    def apply(
        self,
        env: QuarryLoaderEnv,
        raw_action: np.ndarray,
        step_idx: int,
    ) -> Tuple[np.ndarray, float]:
        """Apply dig-phase residual to a normalized System-1 action, returning ``(action, weight)``."""
        q_cmd = env.unnormalize_action(raw_action)
        bucket_z = float(env.get_bucket_center_pos()[2])

        if bucket_z <= self.lower_threshold_z:
            self.has_lowered = True

        # One-way latch once bucket lifts out of dig or slews toward a hopper -> residual stays 0.0
        if (
            self.has_lowered
            and (bucket_z >= self.lift_fade_end_z or float(q_cmd[2]) >= self.boom_haul_threshold)
        ) or abs(float(q_cmd[1])) >= self.yaw_fade_end:
            self.entered_haul = True

        if self.entered_haul:
            w_dig = 0.0
        else:
            w_entry = _smoothstep(step_idx / float(self.ramp_steps))
            if self.has_lowered:
                w_lift = 1.0 - _smoothstep(
                    (bucket_z - self.lift_fade_start_z)
                    / max(1e-6, self.lift_fade_end_z - self.lift_fade_start_z)
                )
            else:
                w_lift = 1.0
            w_yaw = 1.0 - _smoothstep(
                (abs(float(q_cmd[1])) - self.yaw_fade_start)
                / max(1e-6, self.yaw_fade_end - self.yaw_fade_start)
            )
            w_dig = float(w_entry * w_lift * w_yaw)

        self.last_weight = w_dig
        if w_dig > self.max_weight:
            self.max_weight = w_dig

        if w_dig <= 1e-6:
            return raw_action, 0.0

        q_out = q_cmd.copy()
        q_out[0] = (1.0 - w_dig) * q_cmd[0] + w_dig * self.target_base_x
        q_out[1] = (1.0 - w_dig) * q_cmd[1] + w_dig * self.target_yaw
        q_out = np.clip(q_out, env.ctrl_low, env.ctrl_high)
        return env.normalize_action(q_out), w_dig


def return_to_home(
    env: QuarryLoaderEnv,
    lift_steps: int = 12,
    slew_steps: int = 20,
    lower_steps: int = 10,
    settle_steps: int = 6,
) -> Dict[str, Any]:
    """Smooth 3-phase physical retract back to ``HOME_QPOS`` clearing hopper walls.

    Phase A: Lift boom high and pull stick in while keeping ``base_x`` & ``turret_yaw`` fixed
             so the bucket clears the flared hopper rim (z=0.42 m) vertically.
    Phase B: Slew turret & base smoothly to ``yaw=0, base_x=0`` at high clearance.
    Phase C: Lower boom/stick smoothly to ``HOME_QPOS`` and settle velocities.
    """
    q_start = env.get_joint_qpos()
    q_home = env.HOME_QPOS.copy()

    # Phase A: straight vertical lift clear of hopper rim & beacon
    q_lift = np.array(
        [
            float(q_start[0]),
            float(q_start[1]),
            max(float(q_start[2]), 1.20),
            min(float(q_start[3]), -1.55),
            0.65,
        ],
        dtype=np.float64,
    )
    q_lift = np.clip(q_lift, env.ctrl_low, env.ctrl_high)

    total_steps = 0
    for i in range(1, lift_steps + 1):
        alpha = _smoothstep(i / lift_steps)
        q_t = (1.0 - alpha) * q_start + alpha * q_lift
        env.step(env.normalize_action(q_t))
        total_steps += 1

    # Phase B: slew turret & base to neutral while maintaining high boom clearance
    q_slew_start = env.get_joint_qpos()
    q_high_home = np.array(
        [float(q_home[0]), float(q_home[1]), 1.15, -1.50, float(q_home[4])],
        dtype=np.float64,
    )
    q_high_home = np.clip(q_high_home, env.ctrl_low, env.ctrl_high)
    for i in range(1, slew_steps + 1):
        alpha = _smoothstep(i / slew_steps)
        q_t = (1.0 - alpha) * q_slew_start + alpha * q_high_home
        env.step(env.normalize_action(q_t))
        total_steps += 1

    # Phase C: lower from high clearance to HOME_QPOS
    q_lower_start = env.get_joint_qpos()
    for i in range(1, lower_steps + 1):
        alpha = _smoothstep(i / lower_steps)
        q_t = (1.0 - alpha) * q_lower_start + alpha * q_home
        env.step(env.normalize_action(q_t))
        total_steps += 1

    # Settle joint velocities near zero before System-2 observes the pad
    home_act = env.normalize_action(q_home)
    for _ in range(settle_steps):
        env.step(home_act)
        total_steps += 1

    final_err = float(np.linalg.norm(env.get_joint_qpos() - q_home))
    return {"return_steps": total_steps, "home_qpos_err": final_err}


def _compute_scatter_metrics(
    env: QuarryLoaderEnv, material: str
) -> Dict[str, Any]:
    """Measure whether remaining target boulders rolled outside the ±0.12 m training spawn box."""
    rem = env.get_remaining_material_positions(material)
    nominal_xy = env.get_nominal_pile_xy(material)
    if rem.shape[0] == 0:
        return {
            "n_remaining": 0,
            "centroid_max_axis_offset_m": 0.0,
            "max_rock_axis_offset_m": 0.0,
            "centroid_outside_spawn_box": False,
            "any_rock_outside_envelope": False,
            "out_of_range_scatter": False,
            "remaining_xy": [],
        }

    # Training distribution: pile center jitter = ±0.12 m; rock cluster offsets = ±0.055 ± 0.012 m (~0.07 m)
    centroid_xy = rem[:, :2].mean(axis=0)
    centroid_axis_off = float(np.max(np.abs(centroid_xy - nominal_xy)))
    rock_axis_offs = np.max(np.abs(rem[:, :2] - nominal_xy[None, :]), axis=1)
    max_rock_axis_off = float(np.max(rock_axis_offs))

    centroid_outside = centroid_axis_off > env.PILE_JITTER_M
    any_rock_outside = max_rock_axis_off > (env.PILE_JITTER_M + 0.08)

    return {
        "n_remaining": int(rem.shape[0]),
        "centroid_max_axis_offset_m": centroid_axis_off,
        "max_rock_axis_offset_m": max_rock_axis_off,
        "centroid_outside_spawn_box": bool(centroid_outside),
        "any_rock_outside_envelope": bool(any_rock_outside),
        "out_of_range_scatter": bool(centroid_outside or any_rock_outside),
        "remaining_xy": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in rem],
    }


@dataclass
class CycleTrace:
    cycle_index: int
    s2_decision: Dict[str, Any]
    policy_reset_called: bool
    steps_executed: int
    rocks_before: int
    rocks_after: int
    rocks_added: int
    contamination_after: int
    bucket_travel_m: float
    scatter_at_start: Dict[str, Any]
    end_reason: str
    return_steps: int = 0
    bev_loc_err_cm: Optional[float] = None
    weather_at_cycle: str = ""


@dataclass
class MultiCycleEpisodeResult:
    episode_index: int
    seed: int
    task_id: int
    task_prompt: str
    supervisor_name: str
    policy_name: str
    weather_mode: str
    cleared_all_4: bool
    final_target_rocks: int
    final_contamination: int
    cycles_executed: int
    total_env_steps: int
    s2_early_stopped: bool
    s2_false_loop_count: int
    s2_total_checks: int
    s2_correct_checks: int
    failure_category: str
    failure_detail: str
    cycle2_scatter_cm: float
    cycle2_bucket_travel_m: float
    mean_s2_latency_ms: float
    mean_s1_latency_ms: float
    mean_s2_reliability: Dict[str, float] = field(default_factory=dict)
    cycles: List[CycleTrace] = field(default_factory=list)
    s2_refused: bool = False
    refusal_reason: str = ""
    used_temporal_memory_cycles: int = 0
    failure_state_audit: Dict[str, Any] = field(default_factory=dict)
    shadow_refusal_events: List[Dict[str, Any]] = field(default_factory=list)


class CycleResidualHook:
    """No-op base class for policies that add a residual on top of the System-1/System-2 command."""

    def begin_episode(self, env: QuarryLoaderEnv, weather_mode: str, max_steps_per_cycle: int) -> None:
        """Called once after ``env.reset``."""

    def begin_cycle(self, env: QuarryLoaderEnv, decision: SupervisorDecision, cycle_index: int) -> None:
        """Called after System-2 requests a cycle, before System-1 is reset."""

    def apply(self, env: QuarryLoaderEnv, base_action: np.ndarray, step_idx: int) -> np.ndarray:
        """Return the normalized action to execute at ``step_idx`` of the current cycle."""
        return base_action

    def end_cycle(self, env: QuarryLoaderEnv) -> None:
        """Called after ``return_to_home`` has settled the scene."""

    def end_episode(self, env: QuarryLoaderEnv) -> None:
        """Called once when no further cycle will run."""


def run_multi_cycle_episode(
    env: QuarryLoaderEnv,
    runner: BasePolicyRunner,
    supervisor: BaseSystem2Supervisor,
    seed: int,
    task_id: int,
    episode_index: int = 0,
    max_cycles: int = 4,
    max_steps_per_cycle: int = 220,
    settled_steps: int = 10,
    weather_mode: str = "clean",
    use_s2_residual: bool = False,
    residual_hook: Optional[CycleResidualHook] = None,
    swap_piles: bool = False,
    env_reset_options: Optional[Dict[str, Any]] = None,
    cycle_weather_fn: Optional[Callable[[int], str]] = None,
    s1_weather_fn: Optional[Callable[[int], str]] = None,
    oracle_target_override: bool = False,
) -> MultiCycleEpisodeResult:
    """Execute one complete multi-cycle episode under Hierarchical System-2 / System-1 control.

    ``residual_hook`` (Step 2 residual RL) sees and may modify every System-1 command after the
    System-2 dig residual. RL training, validation and this benchmark all run this one function.
    """
    from src.perception.temporal_supervisor import is_target_reachable

    def _build_rock_audit(
        at_cycle: int,
        trigger: str,
        dec: Optional[SupervisorDecision],
    ) -> Dict[str, Any]:
        rem = env.get_remaining_material_positions(target_mat)
        rem_xy = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in rem]
        any_reach = any(is_target_reachable((float(p[0]), float(p[1]))) for p in rem)
        gt_xy: Optional[List[float]] = None
        gt_reach = False
        if rem.shape[0] > 0:
            c = env.get_active_pile_center(target_mat)
            gt_xy = [round(float(c[0]), 3), round(float(c[1]), 3)]
            gt_reach = bool(is_target_reachable((float(c[0]), float(c[1]))))
        bev_xy = (
            [round(float(dec.target_xy[0]), 3), round(float(dec.target_xy[1]), 3)]
            if (dec is not None and dec.target_xy is not None)
            else None
        )
        loc_err_cm: Optional[float] = None
        if bev_xy is not None and gt_xy is not None:
            loc_err_cm = round(
                float(np.linalg.norm(np.array(bev_xy) - np.array(gt_xy))) * 100.0, 2
            )
        return {
            "at_cycle": int(at_cycle),
            "trigger": trigger,
            "true_remaining_count": int(rem.shape[0]),
            "true_remaining_xy": rem_xy,
            "true_active_target_xy": gt_xy,
            "true_any_reachable": bool(any_reach),
            "true_active_reachable": bool(gt_reach),
            "bev_pred_target_xy": bev_xy,
            "bev_loc_err_cm": loc_err_cm,
            "bev_pad_voxels": int(dec.pad_voxel_count) if dec is not None else -1,
            "bev_soft_mass": round(float(dec.pad_prob_mass), 3) if dec is not None else -1.0,
            "cam_visibility": round(float(dec.cam_visibility), 3) if dec is not None else -1.0,
            "refusal_reason": dec.refusal_reason if dec is not None else "",
            "was_false_reach_refusal": bool(
                dec is not None
                and (dec.refusal_reason == "out_of_reach" or dec.shadow_refusal_reason == "out_of_reach")
                and any_reach
            ),
        }

    initial_s2_weather = cycle_weather_fn(1) if cycle_weather_fn is not None else weather_mode
    initial_s1_weather = s1_weather_fn(1) if s1_weather_fn is not None else initial_s2_weather
    reset_opts: Dict[str, Any] = {
        "task": task_id,
        "perturb_mode": initial_s1_weather,
        "swap_piles": "random" if swap_piles else False,
    }
    if env_reset_options:
        reset_opts.update(env_reset_options)
    obs, _ = env.reset(seed=seed, options=reset_opts)
    supervisor.begin_episode()
    target_mat = env.current_task.target_material
    s2_rng = np.random.default_rng(seed + 4242)

    cycles: List[CycleTrace] = []
    s1_latencies: List[float] = []
    s2_latencies: List[float] = []
    s2_reliabilities: List[Dict[str, float]] = []
    s2_early_stopped = False
    s2_refused = False
    refusal_reason = ""
    used_temporal_memory_cycles = 0
    s2_false_loop_count = 0
    s2_total_checks = 0
    s2_correct_checks = 0
    total_env_steps = 0
    failure_state_audit: Dict[str, Any] = {}
    shadow_refusal_events: List[Dict[str, Any]] = []
    last_decision: Optional[SupervisorDecision] = None
    if residual_hook is not None:
        residual_hook.begin_episode(env, initial_s1_weather, max_steps_per_cycle)

    for cycle_idx in range(1, max_cycles + 1):
        active_s2_weather = cycle_weather_fn(cycle_idx) if cycle_weather_fn is not None else weather_mode
        active_s1_weather = s1_weather_fn(cycle_idx) if s1_weather_fn is not None else active_s2_weather
        env.perturb_mode = active_s2_weather

        # Step 1: System-2 inspects unoccluded quarry pad from HOME_QPOS
        decision = supervisor.check_pad(env, weather_mode=active_s2_weather, rng=s2_rng)

        # Optional 2x2 causal ablation: replace BEV's predicted presence/target with GT while
        # keeping BEV's dusty inputs and identical refusal gate behavior.
        if oracle_target_override:
            rem_gt = env.get_remaining_material_positions(target_mat)
            n_rem_gt = int(rem_gt.shape[0])
            gt_target_xy: Optional[Tuple[float, float]] = None
            if n_rem_gt > 0:
                c_gt = env.get_active_pile_center(target_mat)
                gt_target_xy = (float(c_gt[0]), float(c_gt[1]))
            # Keep permanent-dust visibility refusal from BEV; re-evaluate reach refusal identically on true target
            if decision.refused and decision.refusal_reason == "out_of_reach":
                if gt_target_xy is not None and is_target_reachable(gt_target_xy):
                    decision.refused = False
                    decision.refusal_reason = ""
            if not decision.refused:
                decision.rocks_remaining = bool(n_rem_gt > 0)
                decision.target_xy = gt_target_xy
                if (
                    decision.rocks_remaining
                    and gt_target_xy is not None
                    and getattr(supervisor, "enable_refusal", False)
                    and not getattr(supervisor, "shadow_refusal", False)
                    and not is_target_reachable(gt_target_xy)
                ):
                    decision.rocks_remaining = False
                    decision.refused = True
                    decision.refusal_reason = "out_of_reach"

        last_decision = decision
        s2_latencies.append(decision.latency_ms)
        if decision.mean_reliability:
            s2_reliabilities.append(decision.mean_reliability)
        if decision.used_temporal_memory:
            used_temporal_memory_cycles += 1
        s2_total_checks += 1

        if decision.shadow_would_refuse:
            shadow_refusal_events.append(
                _build_rock_audit(
                    at_cycle=len(cycles),
                    trigger=f"shadow_refusal:{decision.shadow_refusal_reason}",
                    dec=decision,
                )
            )

        if decision.refused:
            s2_refused = True
            refusal_reason = decision.refusal_reason or "refused"
            failure_state_audit = _build_rock_audit(
                at_cycle=len(cycles),
                trigger=f"refusal:{refusal_reason}",
                dec=decision,
            )
            break

        true_has_remaining = decision.true_remaining_count > 0
        if decision.rocks_remaining == true_has_remaining:
            s2_correct_checks += 1
        elif (not decision.rocks_remaining) and true_has_remaining:
            # False Negative: S2 thinks pad is clear while rocks remain!
            s2_early_stopped = True
            failure_state_audit = _build_rock_audit(
                at_cycle=len(cycles),
                trigger="s2_early_stop",
                dec=decision,
            )
            break
        elif decision.rocks_remaining and (not true_has_remaining):
            # False Positive: S2 wants another cycle even though 4/4 are already cleared!
            s2_false_loop_count += 1

        if not decision.rocks_remaining:
            # Clean stop: pad is genuinely cleared
            break

        # Switch environment camera mode to active_s1_weather before System-1 observes & acts
        env.perturb_mode = active_s1_weather

        # Record rock scatter geometry & exact S2 localization error at start of this cycle
        scatter_start = _compute_scatter_metrics(env, target_mat)
        cycle_loc_err_cm: Optional[float] = None
        if decision.target_xy is not None and scatter_start["n_remaining"] > 0:
            gt_c_start = env.get_active_pile_center(target_mat)[:2]
            cycle_loc_err_cm = round(
                float(np.linalg.norm(np.array(decision.target_xy) - gt_c_start)) * 100.0, 2
            )

        if residual_hook is not None:
            residual_hook.begin_cycle(env, decision, cycle_idx)

        # Guardrail #2: Explicitly reset System-1 action queue / policy state before EVERY cycle!
        cycle_seed = seed + cycle_idx * 997
        runner.reset(env, seed=cycle_seed)
        policy_reset_called = True

        # Refresh observation from HOME_QPOS after reset
        obs = env._get_obs()
        status_before = env.evaluate_status()
        rocks_before = int(status_before["target_in_target_hopper"])

        # Step 2: Execute System-1 closed-loop scoop-and-dump cycle
        residual_ctrl: Optional[System2DigResidualController] = None
        if use_s2_residual and decision.target_xy is not None:
            residual_ctrl = System2DigResidualController(target_xy=decision.target_xy)

        prev_bucket_pos = env.get_bucket_center_pos()
        bucket_travel_m = 0.0
        stable_new_rocks = 0
        steps_exec = 0
        end_reason = "cycle_timeout"

        for step_in_cycle in range(max_steps_per_cycle):
            action, lat_ms = runner.predict(obs)
            s1_latencies.append(lat_ms)
            if residual_ctrl is not None:
                action, _ = residual_ctrl.apply(env, action, step_idx=step_in_cycle)
            if residual_hook is not None:
                action = residual_hook.apply(env, action, step_idx=step_in_cycle)
            obs, _, _, _, info = env.step(action)
            steps_exec += 1
            total_env_steps += 1

            cur_bucket_pos = env.get_bucket_center_pos()
            bucket_travel_m += float(np.linalg.norm(cur_bucket_pos - prev_bucket_pos))
            prev_bucket_pos = cur_bucket_pos

            cur_rocks = int(info["target_in_target_hopper"])
            if cur_rocks > rocks_before:
                stable_new_rocks += 1
                if stable_new_rocks >= settled_steps:
                    end_reason = "cleared_4of4" if cur_rocks >= 4 else "new_rocks_settled"
                    break
            else:
                stable_new_rocks = 0

            # Scripted expert ends cleanly once its planned trajectory completes
            if runner.is_finished():
                end_reason = "expert_trajectory_done"
                break

        status_after = env.evaluate_status()
        rocks_after = int(status_after["target_in_target_hopper"])
        contam_after = int(status_after["contamination_count"])

        # Step 3: Smooth physical retract back to HOME_QPOS before next System-2 inspection
        ret_info = return_to_home(env)
        total_env_steps += int(ret_info["return_steps"])

        # Re-read settled status after retract (handles rocks still falling at cycle boundary)
        status_post_home = env.evaluate_status()
        rocks_after = int(status_post_home["target_in_target_hopper"])
        contam_after = int(status_post_home["contamination_count"])
        if residual_hook is not None:
            residual_hook.end_cycle(env)

        cycles.append(
            CycleTrace(
                cycle_index=cycle_idx,
                s2_decision=asdict(decision),
                policy_reset_called=policy_reset_called,
                steps_executed=steps_exec,
                rocks_before=rocks_before,
                rocks_after=rocks_after,
                rocks_added=max(0, rocks_after - rocks_before),
                contamination_after=contam_after,
                bucket_travel_m=round(bucket_travel_m, 3),
                scatter_at_start=scatter_start,
                end_reason=end_reason,
                return_steps=int(ret_info["return_steps"]),
                bev_loc_err_cm=cycle_loc_err_cm,
                weather_at_cycle=active_s2_weather,
            )
        )

        # If Oracle S2 is active and 4/4 are cleared, next iteration's S2 check will cleanly stop.
        # Note: we intentionally let the loop reach the next S2 check (up to max_cycles)
        # OR perform one post-final-cycle S2 check so BEV-S2 false loops are faithfully measured!

    if residual_hook is not None:
        residual_hook.end_episode(env)

    # Final post-episode System-2 check if we stopped by hitting max_cycles? No, already bounded.
    final_status = env.evaluate_status()
    final_rocks = int(final_status["target_in_target_hopper"])
    final_contam = int(final_status["contamination_count"])
    cleared_all_4 = bool(final_rocks >= 4 and final_contam == 0)

    # ------------------------------------------------------------------
    # Guardrail #3: Exact Cycle-2 Failure Taxonomy Classification
    # ------------------------------------------------------------------
    cycle2_scatter_cm = 0.0
    cycle2_bucket_travel_m = 0.0
    if len(cycles) >= 2:
        cycle2_scatter_cm = float(cycles[1].scatter_at_start["max_rock_axis_offset_m"] * 100.0)
        cycle2_bucket_travel_m = float(cycles[1].bucket_travel_m)

    failure_category = "cleared_4of4"
    failure_detail = f"Cleared 4/4 in {len(cycles)} cycle(s)."

    if not cleared_all_4:
        if final_contam > 0:
            failure_category = "contamination"
            failure_detail = (
                f"Contamination={final_contam} (target_in_target={final_rocks}/4)."
            )
        elif s2_refused:
            if len(cycles) == 0:
                failure_category = "safe_refusal"
                failure_detail = f"System-2 declined before digging (Cycle 0: {refusal_reason})."
            else:
                failure_category = "stopped_rocks_unreachable"
                failure_detail = (
                    f"System-2 stopped after cycle {len(cycles)} ({refusal_reason}; "
                    f"cleared={final_rocks}/4)."
                )
        elif s2_early_stopped:
            failure_category = "s2_early_stop"
            failure_detail = (
                f"System-2 stopped after cycle {len(cycles)} while {4 - final_rocks} rock(s) remained."
            )
        elif len(cycles) == 0 or cycles[0].rocks_after == 0:
            failure_category = "cycle1_failed"
            failure_detail = "Cycle 1 cleared 0 target rocks."
        else:
            # Cycle 1 cleared 1-3 rocks and Cycle 2+ ran, yet did not clear all 4!
            # Inspect Cycle 2 (index 1) or final remaining scatter if only 1 cycle allowed
            ref_cycle = cycles[1] if len(cycles) >= 2 else cycles[-1]
            sc = ref_cycle.scatter_at_start if len(cycles) >= 2 else _compute_scatter_metrics(env, target_mat)
            cycle2_scatter_cm = float(sc["max_rock_axis_offset_m"] * 100.0)
            if sc["out_of_range_scatter"]:
                failure_category = "out_of_range_scatter"
                failure_detail = (
                    f"Remaining rock(s) rolled outside ±12cm spawn box "
                    f"(centroid_off={sc['centroid_max_axis_offset_m']*100:.1f}cm, "
                    f"max_rock_off={cycle2_scatter_cm:.1f}cm)."
                )
            else:
                failure_category = "sparse_pile_stall"
                sub = "low_motion_stall" if cycle2_bucket_travel_m < 0.45 else "scoop_miss_in_range"
                failure_detail = (
                    f"Remaining {sc['n_remaining']} rock(s) in-range "
                    f"(max_off={cycle2_scatter_cm:.1f}cm), but Cycle 2 failed ({sub}, "
                    f"bucket_travel={cycle2_bucket_travel_m:.2f}m)."
                )

    # Always capture exact true remaining rock positions on EVERY non-4/4 episode
    if (not cleared_all_4) and (not failure_state_audit):
        failure_state_audit = _build_rock_audit(
            at_cycle=len(cycles),
            trigger=failure_category,
            dec=last_decision,
        )

    mean_s2_rel: Dict[str, float] = {}
    if s2_reliabilities:
        mean_s2_rel = {
            k: round(float(np.mean([r[k] for r in s2_reliabilities if k in r])), 3)
            for k in ("camera", "lidar", "radar")
        }

    return MultiCycleEpisodeResult(
        episode_index=episode_index,
        seed=seed,
        task_id=task_id,
        task_prompt=env.current_prompt,
        supervisor_name=supervisor.name,
        policy_name=runner.name,
        weather_mode=weather_mode,
        cleared_all_4=cleared_all_4,
        final_target_rocks=final_rocks,
        final_contamination=final_contam,
        cycles_executed=len(cycles),
        total_env_steps=total_env_steps,
        s2_early_stopped=s2_early_stopped,
        s2_false_loop_count=s2_false_loop_count,
        s2_total_checks=s2_total_checks,
        s2_correct_checks=s2_correct_checks,
        failure_category=failure_category,
        failure_detail=failure_detail,
        cycle2_scatter_cm=round(cycle2_scatter_cm, 2),
        cycle2_bucket_travel_m=round(cycle2_bucket_travel_m, 3),
        mean_s2_latency_ms=round(float(np.mean(s2_latencies)) if s2_latencies else 0.0, 2),
        mean_s1_latency_ms=round(float(np.mean(s1_latencies)) if s1_latencies else 0.0, 2),
        mean_s2_reliability=mean_s2_rel,
        cycles=cycles,
        s2_refused=s2_refused,
        refusal_reason=refusal_reason,
        used_temporal_memory_cycles=used_temporal_memory_cycles,
        failure_state_audit=failure_state_audit,
        shadow_refusal_events=shadow_refusal_events,
    )


def summarize_multi_cycle_results(
    label: str,
    episodes: List[MultiCycleEpisodeResult],
) -> Dict[str, Any]:
    """Aggregate episode traces into headline Stage 1 diagnostic metrics & Cycle-2 taxonomy."""
    n = max(1, len(episodes))
    n_4of4 = sum(1 for e in episodes if e.cleared_all_4)
    n_any = sum(1 for e in episodes if e.final_target_rocks >= 1 and e.final_contamination == 0)
    mean_rocks = float(np.mean([e.final_target_rocks for e in episodes]))
    mean_cycles = float(np.mean([e.cycles_executed for e in episodes]))
    cycles_on_4of4 = [e.cycles_executed for e in episodes if e.cleared_all_4]
    mean_cycles_4of4 = float(np.mean(cycles_on_4of4)) if cycles_on_4of4 else 0.0

    s2_checks = sum(e.s2_total_checks for e in episodes)
    s2_correct = sum(e.s2_correct_checks for e in episodes)
    s2_fn = sum(1 for e in episodes if e.s2_early_stopped)
    s2_fp = sum(e.s2_false_loop_count for e in episodes)

    counts = Counter(e.failure_category for e in episodes)
    taxonomy_keys = (
        "cleared_4of4",
        "out_of_range_scatter",
        "sparse_pile_stall",
        "s2_early_stop",
        "cycle1_failed",
        "contamination",
    )
    taxonomy = {k: int(counts.get(k, 0)) for k in taxonomy_keys}

    # Specifically isolate Cycle-2 outcomes among episodes where Cycle 1 cleared 1-3 rocks
    reached_c2 = [e for e in episodes if len(e.cycles) >= 1 and 1 <= e.cycles[0].rocks_after <= 3]
    c2_counts = Counter(e.failure_category for e in reached_c2)

    rel_eps = [e.mean_s2_reliability for e in episodes if e.mean_s2_reliability]
    mean_s2_rel = (
        {
            k: round(float(np.mean([r[k] for r in rel_eps if k in r])), 3)
            for k in ("camera", "lidar", "radar")
        }
        if rel_eps
        else {}
    )

    return {
        "label": label,
        "weather_mode": episodes[0].weather_mode if episodes else "clean",
        "num_episodes": len(episodes),
        "clear_4of4_rate_pct": round(100.0 * n_4of4 / n, 1),
        "any_rock_success_pct": round(100.0 * n_any / n, 1),
        "mean_rocks_cleared": round(mean_rocks, 2),
        "mean_cycles_all": round(mean_cycles, 2),
        "mean_cycles_on_4of4": round(mean_cycles_4of4, 2),
        "s2_accuracy_pct": round(100.0 * s2_correct / max(1, s2_checks), 1),
        "s2_early_stops_fn": int(s2_fn),
        "s2_false_loops_fp": int(s2_fp),
        "mean_s2_latency_ms": round(float(np.mean([e.mean_s2_latency_ms for e in episodes])), 2),
        "mean_s1_latency_ms": round(float(np.mean([e.mean_s1_latency_ms for e in episodes])), 2),
        "mean_s2_reliability": mean_s2_rel,
        "failure_taxonomy": taxonomy,
        "reached_cycle2_count": len(reached_c2),
        "cycle2_breakdown": {
            "cleared_4of4": int(c2_counts.get("cleared_4of4", 0)),
            "out_of_range_scatter": int(c2_counts.get("out_of_range_scatter", 0)),
            "sparse_pile_stall": int(c2_counts.get("sparse_pile_stall", 0)),
            "s2_early_stop": int(c2_counts.get("s2_early_stop", 0)),
            "contamination": int(c2_counts.get("contamination", 0)),
        },
        "episodes": [asdict(e) for e in episodes],
    }


def format_stage1_markdown(summaries: List[Dict[str, Any]]) -> str:
    """Format the Stage 1 multi-cycle diagnostic report in crisp Markdown."""
    lines = [
        "# Stage 1 Diagnostic: Hierarchical System-2 / System-1 Multi-Cycle Clearing (Zero-Retrain)",
        "",
        "## 1. Overall Multi-Cycle Clearing Performance",
        "",
        "| System Configuration | 4/4 Full Clear (%) | >=1 Rock Success (%) | Mean Rocks (/4) | Mean Cycles | S2 Acc (%) | S2 FN / FP | Gate (Cam / Lid / Rad) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        rel = s.get("mean_s2_reliability") or {}
        rel_str = (
            f"{rel['camera']:.3f} / {rel['lidar']:.3f} / {rel['radar']:.3f}"
            if all(k in rel for k in ("camera", "lidar", "radar"))
            else "—"
        )
        lines.append(
            f"| **{s['label']}** | **{s['clear_4of4_rate_pct']:.1f}%** | "
            f"{s['any_rock_success_pct']:.1f}% | {s['mean_rocks_cleared']:.2f} / 4.00 | "
            f"{s['mean_cycles_all']:.2f} | {s['s2_accuracy_pct']:.1f}% | "
            f"{s['s2_early_stops_fn']} / {s['s2_false_loops_fp']} | {rel_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. Exact Episode & Cycle-2 Failure Taxonomy",
            "",
            "| System Configuration | `cleared_4of4` | `out_of_range_scatter` | `sparse_pile_stall` | `s2_early_stop` | `cycle1_failed` | `contamination` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for s in summaries:
        ft = s["failure_taxonomy"]
        lines.append(
            f"| **{s['label']}** | {ft['cleared_4of4']} | {ft['out_of_range_scatter']} | "
            f"{ft['sparse_pile_stall']} | {ft['s2_early_stop']} | "
            f"{ft['cycle1_failed']} | {ft['contamination']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Cycle-2 Conditional Breakdown (Episodes Where Cycle 1 Cleared 1-3 Rocks)",
            "",
            "| System Configuration | Reached Cycle 2 | Cleared 4/4 | Out-of-Range Scatter | Sparse-Pile Stall | S2 Early-Stop | Contamination |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for s in summaries:
        c2 = s["cycle2_breakdown"]
        lines.append(
            f"| **{s['label']}** | {s['reached_cycle2_count']} | {c2['cleared_4of4']} | "
            f"{c2['out_of_range_scatter']} | {c2['sparse_pile_stall']} | "
            f"{c2['s2_early_stop']} | {c2['contamination']} |"
        )

    return "\n".join(lines) + "\n"


def evaluate_configuration(
    label: str,
    runner: BasePolicyRunner,
    supervisor: BaseSystem2Supervisor,
    num_episodes: int = 20,
    seed: int = 5000,
    max_cycles: int = 4,
    max_steps_per_cycle: int = 220,
    weather_mode: str = "clean",
    render_cameras: bool = True,
    use_s2_residual: bool = False,
    residual_hook: Optional[CycleResidualHook] = None,
    swap_piles: bool = False,
) -> Dict[str, Any]:
    """Run ``num_episodes`` randomized episodes for one ``(System-2, System-1)`` pairing."""
    env = QuarryLoaderEnv(
        control_hz=10,
        max_steps=max_cycles * (max_steps_per_cycle + 40),
        render_cameras=render_cameras,
    )
    episodes: List[MultiCycleEpisodeResult] = []
    try:
        for i in range(num_episodes):
            ep_seed = seed + i * 31
            task_id = i % len(CANONICAL_TASKS)
            res = run_multi_cycle_episode(
                env=env,
                runner=runner,
                supervisor=supervisor,
                seed=ep_seed,
                task_id=task_id,
                episode_index=i,
                max_cycles=max_cycles,
                max_steps_per_cycle=max_steps_per_cycle,
                weather_mode=weather_mode,
                use_s2_residual=use_s2_residual,
                residual_hook=residual_hook,
                swap_piles=swap_piles,
            )
            episodes.append(res)
    finally:
        env.close()

    summary = summarize_multi_cycle_results(label=label, episodes=episodes)
    print(
        f"[multi_cycle] {label}: 4/4={summary['clear_4of4_rate_pct']:.1f}% | "
        f"rocks={summary['mean_rocks_cleared']:.2f}/4 | "
        f"cycles={summary['mean_cycles_all']:.2f} | "
        f"taxonomy={summary['failure_taxonomy']}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 1 Hierarchical System-2 / System-1 Multi-Cycle Diagnostic."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stage1_multicycle"))
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=5000)
    parser.add_argument("--max-cycles", type=int, default=4)
    parser.add_argument("--max-steps-per-cycle", type=int, default=220)
    parser.add_argument("--weather-mode", type=str, default="clean")
    parser.add_argument(
        "--weather-modes",
        type=str,
        nargs="+",
        default=None,
        help="Optional list of weather regimes to sweep sequentially (overrides --weather-mode).",
    )
    parser.add_argument("--run-expert", action="store_true", help="Evaluate Multi-Cycle Scripted Expert.")
    parser.add_argument("--vla-checkpoint", type=Path, default=None, help="SmolVLA 10k checkpoint dir.")
    parser.add_argument("--bev-checkpoint", type=Path, default=None, help="v2 BEV gated_fusion best.pt.")
    parser.add_argument("--bev-onnx", type=Path, default=None, help="Optional v2 BEV ONNX engine.")
    parser.add_argument("--min-pad-voxels", type=int, default=3, help="BEV-S2 min rock voxels on pad.")
    parser.add_argument(
        "--min-pad-prob-mass",
        type=float,
        default=1.25,
        help="BEV-S2 min soft rock probability mass on pad when soft centroids are enabled.",
    )
    parser.add_argument(
        "--no-soft-centroid",
        action="store_true",
        help="Disable soft-probability sub-voxel centroids (revert to hard argmax voxels).",
    )
    parser.add_argument("--n-action-steps", type=int, default=None, help="Optional SmolVLA n_action_steps.")
    parser.add_argument(
        "--use-s2-residual",
        action="store_true",
        help="Enable Strategy 2a: zero-retrain System-2 3D (x, y) dig-phase residual steering.",
    )
    parser.add_argument(
        "--skip-oracle",
        action="store_true",
        help="Skip Oracle-S2 rollout and evaluate BEV-S2 only (faster Gap-1 BEV iteration).",
    )
    parser.add_argument(
        "--residual-checkpoint",
        type=Path,
        default=None,
        help="Step 2 residual RL actor (.pt) applied on top of System-1 + System-2 (see src/rl).",
    )
    parser.add_argument(
        "--swap-piles",
        action="store_true",
        help="Randomly swap grey_rock and red_ore left/right sides on 50%% of episodes (anti-shortcut).",
    )
    parser.add_argument(
        "--use-bev-vla",
        action="store_true",
        help="Load BEV-in-SmolVLA Gate-2 bridge (bev_bridge.pt) for end-to-end BEV-conditioned System-1.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: List[Dict[str, Any]] = []

    weather_list = list(args.weather_modes) if args.weather_modes else [args.weather_mode]

    # 1. Multi-cycle Scripted Expert baseline (fast, verifies 4/4 physics feasibility)
    if args.run_expert or args.vla_checkpoint is None:
        expert_summary = evaluate_configuration(
            label="Multi-Cycle Scripted Expert (Oracle-S2)",
            runner=ExpertPolicyRunner(name="ScriptedExpert"),
            supervisor=OracleSystem2Supervisor(),
            num_episodes=args.num_episodes,
            seed=args.seed,
            max_cycles=args.max_cycles,
            max_steps_per_cycle=args.max_steps_per_cycle,
            weather_mode=weather_list[0],
            render_cameras=False,
        )
        summaries.append(expert_summary)

    # 2. Oracle-S2 + SmolVLA and BEV-S2 + SmolVLA across requested weather regimes
    if args.vla_checkpoint is not None:
        if args.use_bev_vla:
            from src.policies.bev_smolvla import BEVSmolVLARunner

            if args.bev_checkpoint is None:
                raise ValueError("--use-bev-vla requires --bev-checkpoint for live frozen BEV extraction.")
            vla_runner: BasePolicyRunner = BEVSmolVLARunner(
                args.vla_checkpoint,
                bev_checkpoint=args.bev_checkpoint,
                name="BEV-SmolVLA (Gate1+Gate2)",
                n_action_steps=args.n_action_steps,
                weather_mode=weather_list[0],
            )
            policy_tag = "BEV-SmolVLA"
        else:
            vla_runner = SmolVLARunner(
                args.vla_checkpoint,
                name="SmolVLA (10k)",
                n_action_steps=args.n_action_steps,
            )
            policy_tag = "SmolVLA"
        res_tag = " 3D Residual" if args.use_s2_residual else ""
        residual_hook: Optional[CycleResidualHook] = None
        if args.residual_checkpoint is not None:
            from src.rl.residual_policy import ResidualPolicyHook

            residual_hook = ResidualPolicyHook.from_checkpoint(args.residual_checkpoint)
            res_tag += " + RL Residual"
        swap_tag = ", swapped" if args.swap_piles else ""
        bev_sup: Optional[BEVSystem2Supervisor] = None
        if args.bev_checkpoint is not None or args.bev_onnx is not None:
            tmp_env = QuarryLoaderEnv(control_hz=10, max_steps=100, render_cameras=True)
            bev_sup = BEVSystem2Supervisor(
                env=tmp_env,
                bev_checkpoint=args.bev_checkpoint,
                bev_onnx=args.bev_onnx,
                min_pad_voxels=args.min_pad_voxels,
                use_soft_centroid=not args.no_soft_centroid,
                min_pad_prob_mass=args.min_pad_prob_mass,
            )
            tmp_env.close()

        for w_mode in weather_list:
            if not args.skip_oracle:
                oracle_vla_summary = evaluate_configuration(
                    label=f"Oracle-S2{res_tag} + {policy_tag} ({w_mode}{swap_tag})",
                    runner=vla_runner,
                    supervisor=OracleSystem2Supervisor(),
                    num_episodes=args.num_episodes,
                    seed=args.seed,
                    max_cycles=args.max_cycles,
                    max_steps_per_cycle=args.max_steps_per_cycle,
                    weather_mode=w_mode,
                    render_cameras=True,
                    use_s2_residual=args.use_s2_residual,
                    residual_hook=residual_hook,
                    swap_piles=args.swap_piles,
                )
                summaries.append(oracle_vla_summary)

            if bev_sup is not None:
                bev_vla_summary = evaluate_configuration(
                    label=f"BEV-S2{res_tag} + {policy_tag} ({w_mode}{swap_tag})",
                    runner=vla_runner,
                    supervisor=bev_sup,
                    num_episodes=args.num_episodes,
                    seed=args.seed,
                    max_cycles=args.max_cycles,
                    max_steps_per_cycle=args.max_steps_per_cycle,
                    weather_mode=w_mode,
                    render_cameras=True,
                    use_s2_residual=args.use_s2_residual,
                    residual_hook=residual_hook,
                    swap_piles=args.swap_piles,
                )
                summaries.append(bev_vla_summary)

    md_report = format_stage1_markdown(summaries)
    (out_dir / "stage1_diagnostic.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    (out_dir / "stage1_diagnostic.md").write_text(md_report, encoding="utf-8")
    print("\n" + md_report)
    print(f"[multi_cycle] Saved Stage 1 diagnostic -> {out_dir}")


if __name__ == "__main__":
    main()
