"""Analytical-IK scripted expert controller for scooping and dumping quarry materials.

Computes closed-form planar inverse kinematics for the 5-DoF articulated loader
(base_x, turret_yaw, boom_pitch, stick_pitch, bucket_curl) and generates smooth
minimum-jerk (cosine-eased) trajectories across 7 phases:
  0. Align & Pre-Approach
  1. Lower Behind Pile
  2. Scoop Drive Through Pile
  3. Curl Up & Lift
  4. Slew & Slide to Target Hopper
  5. Dump Into Hopper
  6. Gentle Shake-Out & Settle
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from src.env.quarry_env import QuarryLoaderEnv

# Exact kinematic constants matching assets/quarry_loader.xml
BOOM_PIVOT_R = 0.16
BOOM_PIVOT_Z = 0.37  # turret z (0.23) + boom offset z (0.14)
L_BOOM = 0.72
L_STICK = 0.62


def solve_loader_ik(
    base_x: float,
    turret_yaw: float,
    wrist_r: float,
    wrist_z: float,
    bucket_world_pitch: float,
    ctrl_low: Optional[np.ndarray] = None,
    ctrl_high: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Closed-form elbow-up planar IK for the 5-DoF quarry loader.

    Args:
        base_x: Desired mobile base position along X (m).
        turret_yaw: Desired turret rotation around +Z (rad).
        wrist_r: Desired radial distance of bucket wrist pin from turret Z-axis (m).
        wrist_z: Desired world height of bucket wrist pin (m).
        bucket_world_pitch: Desired bucket floor angle in world vertical plane (rad).
            0 = horizontal, positive = lip tilted up (cradling), negative = tilted down (dumping).
        ctrl_low: Optional actuator lower limits.
        ctrl_high: Optional actuator upper limits.

    Returns:
        Raw 5-D joint target array ``[base_x, turret_yaw, boom_pitch, stick_pitch, bucket_curl]``.
    """
    dr = float(wrist_r) - BOOM_PIVOT_R
    dz = float(wrist_z) - BOOM_PIVOT_Z
    dist = float(np.hypot(dr, dz))

    min_reach = abs(L_BOOM - L_STICK) + 0.08
    max_reach = (L_BOOM + L_STICK) - 0.015
    if dist < min_reach or dist > max_reach:
        scale = np.clip(dist, min_reach, max_reach) / max(dist, 1e-6)
        dr *= scale
        dz *= scale
        dist = float(np.hypot(dr, dz))

    cos_stick = (dist * dist - L_BOOM * L_BOOM - L_STICK * L_STICK) / (2.0 * L_BOOM * L_STICK)
    cos_stick = float(np.clip(cos_stick, -1.0, 1.0))
    stick_pitch = -float(np.arccos(cos_stick))  # Elbow-up branch

    alpha = float(np.arctan2(dz, dr))
    cos_beta = (L_BOOM * L_BOOM + dist * dist - L_STICK * L_STICK) / (2.0 * L_BOOM * dist)
    cos_beta = float(np.clip(cos_beta, -1.0, 1.0))
    beta = float(np.arccos(cos_beta))
    boom_pitch = alpha + beta

    bucket_curl = float(bucket_world_pitch) - (boom_pitch + stick_pitch)

    q = np.array([base_x, turret_yaw, boom_pitch, stick_pitch, bucket_curl], dtype=np.float64)
    if ctrl_low is not None and ctrl_high is not None:
        q = np.clip(q, ctrl_low, ctrl_high)
    return q


def _smoothstep(t: float) -> float:
    """Cosine-eased interpolation factor in [0, 1] with zero endpoint velocity."""
    t = float(np.clip(t, 0.0, 1.0))
    return 0.5 * (1.0 - float(np.cos(np.pi * t)))


@dataclass
class _WaypointSegment:
    name: str
    start_q: np.ndarray
    end_q: np.ndarray
    num_steps: int


class ScriptedQuarryExpert:
    """Deterministic analytical-IK waypoint controller for QuarryLoaderEnv.

    Plans an episode-specific smooth joint trajectory on ``reset(env)`` using the
    observed target pile centroid and target hopper location, then outputs
    normalized ``[-1, 1]`` actions at each control step.
    """

    def __init__(self, action_noise_std: float = 0.0) -> None:
        self.action_noise_std = float(action_noise_std)
        self._segments: List[_WaypointSegment] = []
        self._trajectory: List[Tuple[str, np.ndarray]] = []
        self._step_idx: int = 0
        self._rng = np.random.default_rng(0)

    def reset(self, env: QuarryLoaderEnv, seed: Optional[int] = None) -> None:
        """Build the full multi-phase scooping & dumping trajectory for the current episode."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        target_mat = env.current_task.target_material
        target_hop = env.current_task.target_hopper

        pile_center = env.get_pile_center(target_mat)
        hopper_center = env.HOPPER_CENTERS[target_hop]

        # Choose base_x near nominal so pile sits in the sweet spot of radial reach (~1.05-1.22 m)
        approach_base_x = float(np.clip(pile_center[0] - 1.10, -0.20, 0.35))
        dx_pile = float(pile_center[0] - approach_base_x)
        dy_pile = float(pile_center[1])
        pile_yaw = float(np.arctan2(dy_pile, dx_pile))
        pile_r = float(np.hypot(dx_pile, dy_pile))

        # Target hopper pose: align base_x directly with hopper X so turret slews cleanly ±90 deg
        dump_base_x = float(np.clip(hopper_center[0], env.ctrl_low[0], env.ctrl_high[0]))
        dx_hop = float(hopper_center[0] - dump_base_x)
        dy_hop = float(hopper_center[1])
        hop_yaw = float(np.arctan2(dy_hop, dx_hop))
        hop_r = float(np.hypot(dx_hop, dy_hop))

        q_home = env.get_joint_qpos()

        def ik(bx: float, yaw: float, wr: float, wz: float, phi: float) -> np.ndarray:
            return solve_loader_ik(
                base_x=bx,
                turret_yaw=yaw,
                wrist_r=wr,
                wrist_z=wz,
                bucket_world_pitch=phi,
                ctrl_low=env.ctrl_low,
                ctrl_high=env.ctrl_high,
            )

        # Key joint-space keyframes (bucket tip is ~0.31 m ahead of wrist along radial line)
        # 1. Hover behind pile aligned with its radial line
        r_behind = float(np.clip(pile_r - 0.43, 0.54, 0.94))
        r_mid = float(np.clip(pile_r - 0.10, 0.80, 1.20))
        r_scoop_end = float(np.clip(pile_r + 0.08, 0.95, 1.32))

        q_pre_align = ik(approach_base_x, pile_yaw, r_behind, 0.24, 0.0)
        q_lower = ik(approach_base_x, pile_yaw, r_behind, 0.070, -0.04)
        q_drive_mid = ik(approach_base_x, pile_yaw, r_mid, 0.068, -0.02)
        q_drive_end = ik(approach_base_x, pile_yaw, r_scoop_end, 0.078, 0.22)
        # Dedicated curl-in-place before lifting so captured rocks seat against rear wall
        q_curl_close = ik(approach_base_x, pile_yaw, min(r_scoop_end + 0.02, 1.32), 0.145, 0.88)
        q_curl_lift = ik(approach_base_x, pile_yaw, min(r_scoop_end - 0.06, 1.00), 0.68, 0.95)
        q_slew_hopper = ik(dump_base_x, hop_yaw, max(0.86, hop_r - 0.12), 0.70, 0.95)
        q_over_hopper = ik(dump_base_x, hop_yaw, max(0.88, hop_r - 0.07), 0.64, 0.78)
        q_dump = ik(dump_base_x, hop_yaw, max(0.88, hop_r - 0.07), 0.63, -1.34)
        q_shake_a = ik(dump_base_x, hop_yaw, max(0.88, hop_r - 0.07), 0.64, -1.05)
        q_shake_b = ik(dump_base_x, hop_yaw, max(0.88, hop_r - 0.07), 0.63, -1.38)

        self._segments = [
            _WaypointSegment("align_approach", q_home, q_pre_align, 20),
            _WaypointSegment("lower_bucket", q_pre_align, q_lower, 14),
            _WaypointSegment("scoop_enter", q_lower, q_drive_mid, 18),
            _WaypointSegment("scoop_capture", q_drive_mid, q_drive_end, 14),
            _WaypointSegment("curl_close", q_drive_end, q_curl_close, 12),
            _WaypointSegment("curl_and_lift", q_curl_close, q_curl_lift, 22),
            _WaypointSegment("slew_to_hopper", q_curl_lift, q_slew_hopper, 34),
            _WaypointSegment("position_hopper", q_slew_hopper, q_over_hopper, 10),
            _WaypointSegment("dump_material", q_over_hopper, q_dump, 18),
            _WaypointSegment("shake_release_a", q_dump, q_shake_a, 8),
            _WaypointSegment("shake_release_b", q_shake_a, q_shake_b, 8),
            _WaypointSegment("settle_hold", q_shake_b, q_shake_b, 16),
        ]

        # Precompute normalized actions along the trajectory
        self._trajectory = []
        for seg in self._segments:
            for k in range(1, seg.num_steps + 1):
                u = _smoothstep(k / seg.num_steps)
                q_target = (1.0 - u) * seg.start_q + u * seg.end_q
                act = env.normalize_action(q_target)
                self._trajectory.append((seg.name, act))

        self._step_idx = 0

    @property
    def planned_steps(self) -> int:
        return len(self._trajectory)

    @property
    def current_phase(self) -> str:
        if not self._trajectory:
            return "uninitialized"
        idx = min(self._step_idx, len(self._trajectory) - 1)
        return self._trajectory[idx][0]

    def is_done(self) -> bool:
        return self._step_idx >= len(self._trajectory)

    def predict(self, obs: Optional[dict] = None) -> np.ndarray:
        """Return next normalized action in ``[-1, 1]``."""
        if not self._trajectory:
            raise RuntimeError("Call expert.reset(env) before calling predict().")

        idx = min(self._step_idx, len(self._trajectory) - 1)
        _, action = self._trajectory[idx]
        self._step_idx += 1

        if self.action_noise_std > 0.0:
            noise = self._rng.normal(0.0, self.action_noise_std, size=action.shape).astype(
                np.float32
            )
            action = np.clip(action + noise, -1.0, 1.0)
        return action.astype(np.float32)
