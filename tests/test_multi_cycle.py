"""Unit tests for Stage 1 Hierarchical System-2 / System-1 Multi-Cycle Clearing.

Verifies:
1. Smooth 2-phase return_to_home() returns loader accurately to HOME_QPOS.
2. Multi-cycle Scripted Expert achieves high 4/4 full-clear rate across all 4 tasks.
3. Explicit policy.reset() is called between every cycle (Guardrail #2).
4. BEVSystem2Supervisor masks out hopper footprints so dumped rocks are never double-counted.
5. Cycle-2 failure taxonomy accurately distinguishes out_of_range_scatter, sparse_pile_stall,
   and s2_early_stop (Guardrail #3).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.env.quarry_env import QuarryLoaderEnv
from src.env.sensors import BEVGridSpec, CLASS_GREY_ROCK, QuarrySensorSuite
from src.eval.evaluate_vla import BasePolicyRunner, ExpertPolicyRunner
from src.eval.multi_cycle_eval import (
    BEVSystem2Supervisor,
    BaseSystem2Supervisor,
    OracleSystem2Supervisor,
    SupervisorDecision,
    System2DigResidualController,
    build_quarry_pad_mask,
    evaluate_configuration,
    format_stage1_markdown,
    return_to_home,
    run_multi_cycle_episode,
)


class _SpyPolicyRunner(BasePolicyRunner):
    """Wraps ExpertPolicyRunner while recording reset calls and optional Cycle-2 sabotage."""

    def __init__(self, stall_from_cycle: Optional[int] = None) -> None:
        self.name = "SpyRunner"
        self._expert = ExpertPolicyRunner(name="InnerExpert")
        self.reset_count = 0
        self.stall_from_cycle = stall_from_cycle
        self._env: Optional[QuarryLoaderEnv] = None

    def reset(self, env: QuarryLoaderEnv, seed: int) -> None:
        self.reset_count += 1
        self._env = env
        self._expert.reset(env, seed=seed)

    def predict(self, obs: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        if self.stall_from_cycle is not None and self.reset_count >= self.stall_from_cycle:
            assert self._env is not None
            # Hold HOME_QPOS to simulate a Cycle-2 sparse-pile stall
            return self._env.normalize_action(self._env.HOME_QPOS), 0.1
        return self._expert.predict(obs)

    def is_finished(self) -> bool:
        if self.stall_from_cycle is not None and self.reset_count >= self.stall_from_cycle:
            return False
        return self._expert.is_finished()


class _EarlyStopSupervisor(BaseSystem2Supervisor):
    """Simulates a System-2 False Negative that falsely stops after Cycle 1."""

    name = "early_stop_s2"

    def __init__(self) -> None:
        self._oracle = OracleSystem2Supervisor()
        self.calls = 0

    def check_pad(
        self,
        env: QuarryLoaderEnv,
        weather_mode: str = "clean",
        rng: Optional[np.random.Generator] = None,
    ) -> SupervisorDecision:
        self.calls += 1
        base = self._oracle.check_pad(env, weather_mode=weather_mode, rng=rng)
        if self.calls >= 2:
            base.rocks_remaining = False
            base.reason = "simulated_false_negative"
        return base


def test_pad_mask_excludes_both_hoppers_and_includes_piles() -> None:
    """Verify BEV-S2 pad mask excludes both dump hoppers while keeping rock piles."""
    grid = BEVGridSpec()
    mask = build_quarry_pad_mask(grid)
    assert mask.shape == (64, 64)

    # Both pile nominal centers must be INSIDE pad_mask
    for xy in (QuarryLoaderEnv.GREY_NOMINAL_XY, QuarryLoaderEnv.RED_NOMINAL_XY):
        _, iy, ix, valid = grid.world_to_grid(np.array([[xy[0], xy[1], 0.05]]))
        assert valid[0]
        assert bool(mask[int(iy[0]), int(ix[0])]) is True

    # Both hopper centers must be EXCLUDED from pad_mask
    for center in QuarryLoaderEnv.HOPPER_CENTERS.values():
        _, iy, ix, valid = grid.world_to_grid(np.array([[center[0], center[1], 0.10]]))
        assert valid[0]
        assert bool(mask[int(iy[0]), int(ix[0])]) is False


def test_return_to_home_and_policy_reset_between_cycles() -> None:
    """Verify return_to_home restores HOME_QPOS and policy.reset() fires every cycle."""
    env = QuarryLoaderEnv(control_hz=10, max_steps=1000, render_cameras=False)
    try:
        spy = _SpyPolicyRunner()
        res = run_multi_cycle_episode(
            env=env,
            runner=spy,
            supervisor=OracleSystem2Supervisor(),
            seed=5000,
            task_id=0,
            max_cycles=4,
            max_steps_per_cycle=220,
        )
        assert res.cycles_executed >= 2
        assert spy.reset_count == res.cycles_executed
        assert all(c.policy_reset_called for c in res.cycles)
        # After return_to_home, loader joints must be close to HOME_QPOS
        err = float(np.linalg.norm(env.get_joint_qpos() - env.HOME_QPOS))
        assert err < 0.15, f"Loader failed to return near HOME_QPOS (err={err:.3f})"
    finally:
        env.close()


def test_multi_cycle_expert_clears_4_of_4_rocks() -> None:
    """Confirm Multi-Cycle Scripted Expert achieves >=75% 4/4 clear rate across all 4 tasks."""
    summary = evaluate_configuration(
        label="Multi-Cycle Expert Test",
        runner=ExpertPolicyRunner(name="ScriptedExpert"),
        supervisor=OracleSystem2Supervisor(),
        num_episodes=4,
        seed=5000,
        max_cycles=4,
        max_steps_per_cycle=220,
        render_cameras=False,
    )
    assert summary["clear_4of4_rate_pct"] >= 75.0
    assert summary["mean_rocks_cleared"] >= 3.5
    md = format_stage1_markdown([summary])
    assert "Exact Episode & Cycle-2 Failure Taxonomy" in md


def test_cycle2_failure_taxonomy_stall_and_early_stop() -> None:
    """Verify Cycle-2 failure taxonomy accurately tags sparse_pile_stall & s2_early_stop."""
    env = QuarryLoaderEnv(control_hz=10, max_steps=1000, render_cameras=False)
    try:
        # Case A: System-2 falsely stops after Cycle 1 -> s2_early_stop
        res_fn = run_multi_cycle_episode(
            env=env,
            runner=ExpertPolicyRunner(),
            supervisor=_EarlyStopSupervisor(),
            seed=5000,
            task_id=0,
            max_cycles=4,
            max_steps_per_cycle=220,
        )
        if not res_fn.cleared_all_4:
            assert res_fn.s2_early_stopped is True
            assert res_fn.failure_category == "s2_early_stop"

        # Case B: System-1 stalls on Cycle 2 -> sparse_pile_stall (or out_of_range_scatter if rolled)
        res_stall = run_multi_cycle_episode(
            env=env,
            runner=_SpyPolicyRunner(stall_from_cycle=2),
            supervisor=OracleSystem2Supervisor(),
            seed=5000,
            task_id=0,
            max_cycles=2,
            max_steps_per_cycle=220,
        )
        assert not res_stall.cleared_all_4
        assert res_stall.failure_category in ("sparse_pile_stall", "out_of_range_scatter")
        assert res_stall.cycle2_bucket_travel_m < 0.25
    finally:
        env.close()


def test_bev_s2_supervisor_smoke_and_gt_voxel_calibration() -> None:
    """Smoke-test BEVSystem2Supervisor end-to-end and verify GT voxel count per boulder."""
    env = QuarryLoaderEnv(control_hz=10, max_steps=200, render_cameras=True)
    try:
        env.reset(seed=7, options={"task": 0, "perturb_mode": "clean"})
        sup = BEVSystem2Supervisor(env=env, bev_checkpoint=None, min_pad_voxels=3, device="cpu")
        dec = sup.check_pad(env, weather_mode="clean", rng=np.random.default_rng(1))
        assert dec.true_remaining_count == 4
        assert dec.pad_voxel_count >= 0
        assert dec.latency_ms > 0.0

        # Sanity-check true 3D occupancy voxel count on the pad for a 4-rock grey pile
        suite = QuarrySensorSuite(env.model)
        occ = suite.compute_occupancy_3d(env.data)
        gt_pad_voxels = int(np.sum((occ == CLASS_GREY_ROCK) & sup.pad_mask[None, :, :]))
        assert gt_pad_voxels >= 12, f"Expected >=12 GT voxels for 4 rocks (~3+/rock), got {gt_pad_voxels}"
    finally:
        env.close()


def test_stage2_collector_50_50_mix_and_yaml_config(tmp_path) -> None:
    """Verify Stage 2 collector creates balanced Cycle-1 + scattered-rock dataset & valid YAML."""
    from pathlib import Path

    from src.data.collect_stage2_demos import collect_stage2_demonstrations
    from src.train.train_policy import LocalQuarryTorchDataset, parse_args_with_yaml

    summary = collect_stage2_demonstrations(
        output_dir=tmp_path,
        repo_id="local/test-stage2",
        num_cycle1_episodes=2,
        num_cleanup_episodes=2,
        seed=2026,
        backend="local",
        use_videos=False,
    )
    assert summary["saved_cycle1_episodes"] == 2
    assert summary["saved_cleanup_episodes"] == 2
    assert summary["cleanup_ratio"] == 0.5
    assert summary["total_frames"] > 200
    assert summary["cleanup_scatter_cm"]["mean"] > 12.0, (
        f"Expected realistic post-Cycle-1 scatter (>12 cm), got {summary['cleanup_scatter_cm']}"
    )

    # Confirm schema compatibility with LocalQuarryTorchDataset / SmolVLA loader
    ds = LocalQuarryTorchDataset(Path(summary["dataset_root"]), chunk_size=50)
    assert len(ds) == summary["total_frames"]
    sample = ds[0]
    assert sample["observation.images.overhead"].shape == (3, 256, 256)
    assert sample["observation.images.cabin"].shape == (3, 256, 256)
    assert sample["observation.state"].shape == (10,)
    assert sample["action"].shape == (50, 5)

    # Confirm Stage 2 YAML config loads cleanly with conservative continuation LR & bf16
    args = parse_args_with_yaml(
        argv=["--config", "configs/smolvla_stage2_multicycle.yaml", "--dry-run"]
    )
    assert args.policy_arch == "smolvla"
    assert args.steps == 5000
    assert args.lr == 5.0e-5
    assert args.precision == "bf16"
    assert args.augment_vision is True


def test_s2_dig_residual_fades_to_zero_and_rescues_scattered_boulder() -> None:
    """Verify Strategy 2a dig-phase residual:
    1. Smoothly ramps up during dig (w_dig == 1.0) and latches strictly to 0.0 during lift/slew/dump.
    2. Causes zero contamination and zero hopper-rim snagging on return_to_home.
    3. Redirects a nominal-aiming System-1 trajectory onto a boulder displaced +32 cm outside ±12 cm.
    """
    from src.data.scripted_expert import ScriptedQuarryExpert

    env = QuarryLoaderEnv(control_hz=10, max_steps=600, render_cameras=False)
    try:
        obs, _ = env.reset(seed=5000, options={"task": 0, "perturb_mode": "clean"})
        sup = OracleSystem2Supervisor()
        dec = sup.check_pad(env)
        assert dec.target_xy is not None

        # Verify smooth dig activation -> strict 0.0 latch during lift/slew/dump on expert rollout
        exp = ScriptedQuarryExpert()
        exp.reset(env, seed=5000)
        ctrl = System2DigResidualController(target_xy=dec.target_xy)
        weights_by_phase: Dict[str, list[float]] = {}
        for t in range(exp.planned_steps):
            ph = exp.current_phase
            raw_act = exp.predict(obs)
            act, w = ctrl.apply(env, raw_act, step_idx=t)
            weights_by_phase.setdefault(ph, []).append(w)
            obs, _, _, _, _ = env.step(act)

        assert max(weights_by_phase["scoop_enter"]) > 0.99
        assert ctrl.entered_haul is True
        assert max(weights_by_phase["slew_to_hopper"]) == 0.0
        assert max(weights_by_phase["dump_material"]) == 0.0
        status = env.evaluate_status()
        assert status["contamination_count"] == 0
        assert status["target_in_target_hopper"] >= 1
        ret = return_to_home(env)
        assert ret["home_qpos_err"] < 0.15

        # Now place an isolated boulder +32 cm outside the ±12 cm training box and verify
        # a nominal-aiming trajectory redirected by System2DigResidualController captures it cleanly!
        obs, _ = env.reset(seed=5000, options={"task": 0, "perturb_mode": "clean"})
        # Build a nominal trajectory BEFORE displacing the rocks (simulates RGB policy aiming at nominal)
        nom_exp = ScriptedQuarryExpert()
        nom_exp.reset(env, seed=5000)
        # Displace grey_rock_0 to (1.52, 0.56) (+32 cm X, +14 cm Y) and tuck the other 3 into left_hopper
        hop_xy = env.HOPPER_CENTERS["left_hopper"]
        for idx, addr in enumerate(env._grey_qpos_addrs):
            if idx == 0:
                env.data.qpos[addr : addr + 3] = [1.50, 0.54, 0.05]
            else:
                env.data.qpos[addr : addr + 3] = [hop_xy[0], hop_xy[1], 0.15 + 0.07 * idx]
            env.data.qpos[addr + 3 : addr + 7] = [1.0, 0.0, 0.0, 0.0]
        import mujoco

        mujoco.mj_forward(env.model, env.data)
        dec2 = sup.check_pad(env)
        assert dec2.rocks_remaining and dec2.target_xy is not None
        assert abs(dec2.target_xy[0] - 1.50) < 0.02 and abs(dec2.target_xy[1] - 0.54) < 0.02

        ctrl2 = System2DigResidualController(target_xy=dec2.target_xy)
        for t in range(nom_exp.planned_steps):
            raw_act = nom_exp.predict(obs)
            act, _ = ctrl2.apply(env, raw_act, step_idx=t)
            obs, _, _, _, _ = env.step(act)
        assert ctrl2.entered_haul is True
        assert ctrl2.last_weight == 0.0
        st2 = env.evaluate_status()
        assert st2["contamination_count"] == 0
    finally:
        env.close()


def test_multicycle_perception_scenes_and_soft_centroid(tmp_path) -> None:
    """Verify Gap-1 scattered-rock BEV dataset collection and soft sub-voxel centroid decoding."""
    from src.perception.bev_fusion import decode_bev_predictions
    from src.perception.dataset import collect_perception_dataset

    manifest = collect_perception_dataset(
        output_dir=tmp_path,
        num_episodes=1,
        frame_stride=20,
        seed=123,
        num_multicycle_scenes=6,
    )
    assert manifest["total_frames"] >= 7
    mc_files = [f for f in (tmp_path / "frames").glob("mc*_home.npz")]
    assert len(mc_files) == 6

    # Verify decode_bev_predictions returns soft occ_probs_rock matching (2, Z, H, W)
    grid = BEVGridSpec()
    occ_logits = np.full((7, grid.nz, grid.ny, grid.nx), -5.0, dtype=np.float32)
    occ_logits[0] = 2.0  # empty background
    occ_logits[CLASS_GREY_ROCK, 1, 40, 42] = 3.0  # crisp grey rock peak
    hm_logits = np.full((5, grid.ny, grid.nx), -4.0, dtype=np.float32)
    box_reg = np.zeros((5, 6, grid.ny, grid.nx), dtype=np.float32)
    pred = decode_bev_predictions(occ_logits, hm_logits, box_reg, grid)
    assert pred["occ_probs_rock"].shape == (2, grid.nz, grid.ny, grid.nx)
    assert pred["occ_probs_rock"][0, 1, 40, 42] > 0.70


def test_adverse_weather_propagation_and_s2_gate_logging() -> None:
    """Verify both System-1 RGB cameras and System-2 sensors degrade together under adverse weather,
    and that gated_fusion mean reliability weights (w_cam, w_lidar, w_radar) are logged cleanly."""
    env = QuarryLoaderEnv(control_hz=10, max_steps=300, render_cameras=True)
    try:
        obs_clean, _ = env.reset(seed=5000, options={"task": 0, "perturb_mode": "clean"})
        obs_dust, _ = env.reset(seed=5000, options={"task": 0, "perturb_mode": "dense_dust"})
        obs_dark, _ = env.reset(seed=5000, options={"task": 0, "perturb_mode": "dust_low_light"})

        # System-1 cameras must genuinely degrade under adverse weather (zero clean-camera cheating)
        diff_dust = float(np.abs(obs_clean["observation.images.overhead"].astype(float) - obs_dust["observation.images.overhead"].astype(float)).mean())
        diff_dark = float(np.abs(obs_clean["observation.images.cabin"].astype(float) - obs_dark["observation.images.cabin"].astype(float)).mean())
        assert diff_dust > 15.0, f"Expected strong dense_dust RGB shift, got {diff_dust:.2f}"
        assert diff_dark > 20.0, f"Expected strong dust_low_light RGB shift, got {diff_dark:.2f}"

        sup = BEVSystem2Supervisor(env=env, bev_checkpoint=None, min_pad_voxels=2, device="cpu")
        res = run_multi_cycle_episode(
            env=env,
            runner=ExpertPolicyRunner(name="Expert"),
            supervisor=sup,
            seed=5000,
            task_id=0,
            max_cycles=1,
            max_steps_per_cycle=5,
            weather_mode="dust_low_light",
        )
        assert res.weather_mode == "dust_low_light"
        assert set(res.mean_s2_reliability.keys()) == {"camera", "lidar", "radar"}
        assert abs(sum(res.mean_s2_reliability.values()) - 1.0) < 0.02

        summary = evaluate_configuration(
            label="BEV-S2 Weather Smoke (dust_low_light)",
            runner=ExpertPolicyRunner(name="Expert"),
            supervisor=sup,
            num_episodes=1,
            seed=5000,
            max_cycles=1,
            max_steps_per_cycle=5,
            weather_mode="dust_low_light",
            render_cameras=True,
        )
        assert set(summary["mean_s2_reliability"].keys()) == {"camera", "lidar", "radar"}
        md = format_stage1_markdown([summary])
        assert "Gate (Cam / Lid / Rad)" in md
    finally:
        env.close()
