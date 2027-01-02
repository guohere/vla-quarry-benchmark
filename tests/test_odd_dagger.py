"""Unit & integration tests for v2.3 Temporal Memory/Refusal, 4-Tier ODD Benchmark, and DAgger Miner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest

from src.data.dagger_miner import (
    RESERVED_EVAL_SEED_MIN,
    merge_perception_datasets,
    mine_dagger_failures,
)
from src.env.quarry_env import QuarryLoaderEnv
from src.env.sensors import BEVGridSpec, CLASS_GREY_ROCK, CLASS_RED_ORE
from src.eval.evaluate_vla import BasePolicyRunner, ExpertPolicyRunner
from src.eval.multi_cycle_eval import (
    BaseSystem2Supervisor,
    SupervisorDecision,
    run_multi_cycle_episode,
)
from src.eval.odd_benchmark import (
    ODD_TIERS,
    ODD_TIER_BY_KEY,
    build_tier_episode_config,
    evaluate_system_on_odd_tiers,
    format_odd_markdown,
)
from src.perception.temporal_supervisor import (
    TemporalMemoryBEVSupervisor,
    estimate_optical_visibility,
    is_target_reachable,
)


def test_optical_visibility_separates_observable_from_blinding_dust() -> None:
    """Pixel-only visibility estimator separates clear/low_light/haze from blinding dense dust."""
    env = QuarryLoaderEnv(render_cameras=True)
    try:
        scores: Dict[str, float] = {}
        for mode in ("clean", "low_light", "dust_haze", "dense_dust", "dust_low_light"):
            env.reset(seed=8050, options={"perturb_mode": mode, "swap_piles": False})
            oh = env.render_camera("overhead_cam", apply_perturbation=True)
            cb = env.render_camera("cabin_cam", apply_perturbation=True)
            vis = estimate_optical_visibility(oh, cb)
            scores[mode] = vis["vis_score"]

        assert scores["clean"] > 1.5
        assert scores["dust_haze"] > 1.5
        assert scores["low_light"] >= 1.0
        assert scores["dense_dust"] < 1.0
        assert scores["dust_low_light"] < 1.0
    finally:
        env.close()


def test_reachability_gate_geometry() -> None:
    assert is_target_reachable((1.12, 0.42)) is True
    assert is_target_reachable((1.48, -0.45)) is True
    assert is_target_reachable((1.72, 0.42)) is False
    assert is_target_reachable((1.66, 0.42)) is False


def test_temporal_supervisor_memory_and_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify (1) Tier-3 transient dust uses Cycle-1 memory, (2) Tier-4 permanent dust refuses."""
    env = QuarryLoaderEnv(render_cameras=True)
    try:
        sup = TemporalMemoryBEVSupervisor(
            env=env,
            bev_checkpoint=None,
            min_pad_voxels=2,
            min_pad_prob_mass=0.8,
            enable_temporal_memory=True,
            enable_refusal=True,
        )
        grid = sup.grid

        # Build synthetic BEV predictions placed at exact world coordinates of the two piles
        def _fake_perceive(weather_mode="clean", severity=1.0, rng=None, include_gt=False):
            oh = env.render_camera("overhead_cam", apply_perturbation=True, perturb_mode=weather_mode)
            cb = env.render_camera("cabin_cam", apply_perturbation=True, perturb_mode=weather_mode)
            occ = np.zeros((grid.nz, grid.ny, grid.nx), dtype=np.int64)
            probs = np.zeros((2, grid.nz, grid.ny, grid.nx), dtype=np.float32)

            # In clean weather, model distinguishes grey vs red; in dense_dust, it confuses them!
            g_pos = env.get_remaining_material_positions("grey_rock")
            r_pos = env.get_remaining_material_positions("red_ore")
            for pos, cls_id, p_idx in ((g_pos, CLASS_GREY_ROCK, 0), (r_pos, CLASS_RED_ORE, 1)):
                if pos.shape[0] == 0:
                    continue
                iz, iy, ix, valid = grid.world_to_grid(pos)
                for z, y, x, v in zip(iz, iy, ix, valid):
                    if not v:
                        continue
                    # Simulate colorblindness in dense_dust by putting all rocks in red channel!
                    if weather_mode in ("dense_dust", "dust_low_light"):
                        occ[z, y, x] = CLASS_RED_ORE
                        probs[1, z, y, x] = 0.85
                    else:
                        occ[z, y, x] = cls_id
                        probs[p_idx, z, y, x] = 0.85

            bev_sem = np.max(occ, axis=0)
            pred = {
                "occupancy_3d": occ,
                "occ_probs_rock": probs,
                "bev_semantic": bev_sem,
                "scores": np.array([0.8, 0.8, 0.0, 0.0, 0.0], dtype=np.float32),
                "centers": np.zeros((5, 3), dtype=np.float32),
                "mean_reliability": {"camera": 0.5, "lidar": 0.3, "radar": 0.2},
            }
            packet = {"cameras": {"overhead": {"rgb": oh}, "cabin": {"rgb": cb}}}
            return {}, pred, packet, 1.0

        monkeypatch.setattr(sup.wrapper, "perceive_and_build_vla_obs", _fake_perceive)

        # Test A: Permanent dense dust from t=0 -> MUST safely refuse!
        env.reset(seed=8400, options={"task": 0, "perturb_mode": "dense_dust", "swap_piles": True})
        sup.begin_episode()
        dec_perm = sup.check_pad(env, weather_mode="dense_dust")
        assert dec_perm.refused is True
        assert dec_perm.rocks_remaining is False
        assert dec_perm.refusal_reason == "unobservable_material_in_dust"

        # Test B: Transient dust (clean Cycle 1 -> dense_dust Cycle 2) with swapped piles!
        env.reset(seed=8300, options={"task": 0, "perturb_mode": "clean", "swap_piles": True})
        sup.begin_episode()
        gt_grey = env.get_active_pile_center("grey_rock")[:2]

        dec_c1 = sup.check_pad(env, weather_mode="clean")
        assert dec_c1.refused is False
        assert dec_c1.rocks_remaining is True
        assert dec_c1.target_xy is not None
        assert np.linalg.norm(np.array(dec_c1.target_xy) - gt_grey) < 0.15

        # Now Cycle 2 hits dense_dust (where our fake model put ALL rocks into red channel!)
        # Temporal memory MUST still locate the grey_rock zone accurately without refusing!
        dec_c2 = sup.check_pad(env, weather_mode="dense_dust")
        assert dec_c2.refused is False
        assert dec_c2.used_temporal_memory is True
        assert dec_c2.rocks_remaining is True
        assert dec_c2.target_xy is not None
        assert np.linalg.norm(np.array(dec_c2.target_xy) - gt_grey) < 0.15

        # Test C: Out-of-reach boulders in clean weather -> MUST safely refuse!
        env.reset(
            seed=8401,
            options={
                "task": 0,
                "perturb_mode": "clean",
                "grey_pile_xy": [1.72, 0.42],
                "red_pile_xy": [1.12, -0.42],
            },
        )
        sup.begin_episode()
        dec_far = sup.check_pad(env, weather_mode="clean")
        assert dec_far.refused is True
        assert dec_far.refusal_reason == "out_of_reach"
    finally:
        env.close()


def test_odd_benchmark_tiers_disjoint_and_smoke() -> None:
    """Verify all 4 ODD tiers use strictly held-out seeds >= 8100 and run cleanly."""
    seen_seeds = set()
    for tier in ODD_TIERS:
        for i in range(20):
            cfg = build_tier_episode_config(tier, i)
            assert cfg["seed"] >= 8100
            assert cfg["seed"] not in seen_seeds
            seen_seeds.add(cfg["seed"])

    env = QuarryLoaderEnv(control_hz=10, max_steps=600, render_cameras=False)
    try:
        from src.eval.multi_cycle_eval import OracleSystem2Supervisor

        sums, traces = evaluate_system_on_odd_tiers(
            env=env,
            system_label="ExpertSmoke",
            runner=ExpertPolicyRunner(name="Expert"),
            supervisor=OracleSystem2Supervisor(),
            tiers=[ODD_TIER_BY_KEY["tier1_easy"], ODD_TIER_BY_KEY["tier4_extreme"]],
            episodes_per_tier=1,
            max_cycles=1,
            max_steps_per_cycle=210,
            use_s2_residual=False,
        )
        assert len(sums) == 2
        assert "tier1_easy" in traces and "tier4_extreme" in traces
        md = format_odd_markdown(sums)
        assert "Tier 1: Easy" in md and "Safe Refusal" in md
    finally:
        env.close()


class _NoOpFailingRunner(BasePolicyRunner):
    """Dummy policy that holds HOME_QPOS so every Cycle-1 attempt fails cleanly for DAgger tests."""

    def __init__(self) -> None:
        self.name = "NoOpFail"
        self._home_act = np.zeros(5, dtype=np.float32)

    def reset(self, env: QuarryLoaderEnv, seed: int = 0) -> None:
        self._home_act = env.normalize_action(env.HOME_QPOS)

    def predict(self, obs: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        return self._home_act.copy(), 0.1


def test_dagger_miner_zero_leakage_and_recovery(tmp_path: Path) -> None:
    """Verify DAgger rejects eval-seed overlap, mines failures, and saves verified recoveries + BEV frames."""
    from src.eval.multi_cycle_eval import OracleSystem2Supervisor

    with pytest.raises(ValueError, match="overlap reserved eval seeds"):
        mine_dagger_failures(
            output_dir=tmp_path / "bad",
            runner=_NoOpFailingRunner(),
            supervisor=OracleSystem2Supervisor(),
            num_mining_episodes=2,
            seed_start=RESERVED_EVAL_SEED_MIN,
        )

    out_dir = tmp_path / "dagger_out"
    report = mine_dagger_failures(
        output_dir=out_dir,
        runner=_NoOpFailingRunner(),
        supervisor=OracleSystem2Supervisor(),
        num_mining_episodes=2,
        seed_start=2000,
        max_cycles=1,
        max_steps_per_cycle=15,
        replay_c1_episodes=1,
        backend="local",
    )
    assert report["zero_test_leakage_verified"] is True
    assert report["episodes_with_failure"] == 2
    assert report["bev_hard_frames_saved"] >= 2
    assert report["recovery_episodes_saved"] >= 1
    assert report["replay_c1_episodes_saved"] == 1
    assert (out_dir / "bev_dagger" / "manifest.json").exists()
    assert (out_dir / "dagger_report.json").exists()

    # Verify perception dataset merge works cleanly with counts key
    base_dir = tmp_path / "base_bev"
    (base_dir / "frames").mkdir(parents=True)
    # Reuse one mined npz as a dummy base frame
    first_npz = next((out_dir / "bev_dagger" / "frames").glob("*.npz"))
    (base_dir / "frames" / "base_0.npz").write_bytes(first_npz.read_bytes())
    (base_dir / "manifest.json").write_text(
        json.dumps(
            {
                "counts": {"train": 1, "val": 0, "test": 0},
                "splits": {"train": ["base_0.npz"], "val": [], "test": []},
            }
        ),
        encoding="utf-8",
    )
    merged = merge_perception_datasets(
        base_dir=base_dir,
        dagger_dir=out_dir / "bev_dagger",
        output_dir=tmp_path / "merged_bev",
        dagger_repeat=2,
    )
    assert merged["counts"]["train"] == 1 + 2 * report["bev_hard_frames_saved"]


def test_shadow_refusal_and_failure_rock_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify shadow refusal logs without stopping, and true rock audit fires on every failure type."""
    env = QuarryLoaderEnv(control_hz=10, max_steps=600, render_cameras=True)
    try:
        sup = TemporalMemoryBEVSupervisor(
            env=env,
            bev_checkpoint=None,
            min_pad_voxels=2,
            min_pad_prob_mass=0.8,
            enable_temporal_memory=True,
            enable_refusal=True,
            shadow_refusal=True,
        )
        grid = sup.grid

        def _fake_far_perceive(weather_mode="clean", severity=1.0, rng=None, include_gt=False):
            oh = env.render_camera("overhead_cam", apply_perturbation=True, perturb_mode=weather_mode)
            cb = env.render_camera("cabin_cam", apply_perturbation=True, perturb_mode=weather_mode)
            occ = np.zeros((grid.nz, grid.ny, grid.nx), dtype=np.int64)
            probs = np.zeros((2, grid.nz, grid.ny, grid.nx), dtype=np.float32)
            # Place a fake rock detection at x=1.70 m (beyond 1.62 m reach) so reach gate triggers!
            iz, iy, ix, valid = grid.world_to_grid(np.array([[1.70, 0.42, 0.05]], dtype=np.float64))
            occ[iz[0], iy[0], ix[0]] = CLASS_GREY_ROCK
            probs[0, iz[0], iy[0], ix[0]] = 0.95
            pred = {
                "occupancy_3d": occ,
                "occ_probs_rock": probs,
                "bev_semantic": np.max(occ, axis=0),
                "scores": np.array([0.9, 0.1, 0.0, 0.0, 0.0], dtype=np.float32),
                "centers": np.zeros((5, 3), dtype=np.float32),
                "mean_reliability": {"camera": 0.5, "lidar": 0.3, "radar": 0.2},
            }
            return {}, pred, {"cameras": {"overhead": {"rgb": oh}, "cabin": {"rgb": cb}}}, 1.0

        monkeypatch.setattr(sup.wrapper, "perceive_and_build_vla_obs", _fake_far_perceive)

        # In shadow mode, episode MUST NOT stop at Cycle 0, MUST record shadow_refusal_events,
        # and MUST populate failure_state_audit with true remaining rock positions!
        res = run_multi_cycle_episode(
            env=env,
            runner=_NoOpFailingRunner(),
            supervisor=sup,
            seed=8100,
            task_id=0,
            max_cycles=1,
            max_steps_per_cycle=5,
            weather_mode="clean",
            use_s2_residual=False,
        )
        assert res.s2_refused is False
        assert res.cycles_executed == 1
        assert len(res.shadow_refusal_events) == 1
        assert res.shadow_refusal_events[0]["was_false_reach_refusal"] is True
        assert res.failure_state_audit["true_remaining_count"] == 4
        assert len(res.failure_state_audit["true_remaining_xy"]) == 4
        assert res.failure_state_audit["true_any_reachable"] is True

        # Verify 2x2 separation: s1_weather_fn keeps S2 dusty while S1 stays clean!
        seen_s2_w = []
        orig_check = sup.check_pad

        def _spy_check(e, weather_mode="clean", rng=None):
            seen_s2_w.append(weather_mode)
            return orig_check(e, weather_mode=weather_mode, rng=rng)

        monkeypatch.setattr(sup, "check_pad", _spy_check)
        res_2x2 = run_multi_cycle_episode(
            env=env,
            runner=_NoOpFailingRunner(),
            supervisor=sup,
            seed=8300,
            task_id=0,
            max_cycles=2,
            max_steps_per_cycle=3,
            weather_mode="transient_dust",
            cycle_weather_fn=lambda c: "clean" if c == 1 else "dense_dust",
            s1_weather_fn=lambda c: "clean",
            oracle_target_override=True,
            use_s2_residual=False,
        )
        assert seen_s2_w == ["clean", "dense_dust"]
        assert env.perturb_mode == "clean"
        assert res_2x2.failure_state_audit["true_remaining_count"] == 4
    finally:
        env.close()


def test_multiscan_dust_temporal_averaging_recovers_single_scan_dropout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify K=5 multi-scan averaging recovers a rock when 1 of 5 scans drops out to 0.0."""
    env = QuarryLoaderEnv(render_cameras=True)
    try:
        sup = TemporalMemoryBEVSupervisor(
            env=env,
            bev_checkpoint=None,
            min_pad_voxels=2,
            min_pad_prob_mass=1.25,
            dust_temporal_scans=5,
            enable_temporal_memory=True,
            enable_refusal=True,
        )
        grid = sup.grid
        call_counter = {"n": 0}

        def _flaky_dust_perceive(weather_mode="clean", severity=1.0, rng=None, include_gt=False):
            call_counter["n"] += 1
            oh = env.render_camera("overhead_cam", apply_perturbation=True, perturb_mode=weather_mode)
            cb = env.render_camera("cabin_cam", apply_perturbation=True, perturb_mode=weather_mode)
            occ = np.zeros((grid.nz, grid.ny, grid.nx), dtype=np.int64)
            probs = np.zeros((2, grid.nz, grid.ny, grid.nx), dtype=np.float32)

            g_pos = env.get_remaining_material_positions("grey_rock")
            r_pos = env.get_remaining_material_positions("red_ore")
            # Simulate severe single-scan dust dropout on the FIRST dust scan (call #2 -> empty!)
            is_first_dust = weather_mode == "dense_dust" and call_counter["n"] == 2
            if not is_first_dust:
                for pos, cls_id, p_idx in ((g_pos, CLASS_GREY_ROCK, 0), (r_pos, CLASS_RED_ORE, 1)):
                    iz, iy, ix, valid = grid.world_to_grid(pos)
                    for z, y, x, v in zip(iz, iy, ix, valid):
                        if not v:
                            continue
                        occ[z, y, x] = CLASS_RED_ORE if weather_mode == "dense_dust" else cls_id
                        probs[1 if weather_mode == "dense_dust" else p_idx, z, y, x] = 0.85
            pred = {
                "occupancy_3d": occ,
                "occ_probs_rock": probs,
                "bev_semantic": np.max(occ, axis=0),
                "scores": np.array([0.8, 0.8, 0.0, 0.0, 0.0], dtype=np.float32),
                "centers": np.zeros((5, 3), dtype=np.float32),
                "mean_reliability": {"camera": 0.4, "lidar": 0.3, "radar": 0.3},
            }
            return {}, pred, {"cameras": {"overhead": {"rgb": oh}, "cabin": {"rgb": cb}}}, 1.2

        monkeypatch.setattr(sup.wrapper, "perceive_and_build_vla_obs", _flaky_dust_perceive)

        env.reset(seed=8300, options={"task": 0, "perturb_mode": "clean", "swap_piles": True})
        sup.begin_episode()
        gt_grey = env.get_active_pile_center("grey_rock")[:2]

        # Cycle 1 clean locks semantic memory (1 call)
        d1 = sup.check_pad(env, weather_mode="clean")
        assert d1.rocks_remaining is True
        assert call_counter["n"] == 1

        # Cycle 2 dense_dust: 2 of 5 dust scans drop out completely -> 3/5 scans STILL recover the rock!
        d2 = sup.check_pad(env, weather_mode="dense_dust")
        assert call_counter["n"] == 6  # 1 clean + 5 dust scans
        assert d2.used_temporal_memory is True
        assert d2.rocks_remaining is True
        assert d2.target_xy is not None
        assert np.linalg.norm(np.array(d2.target_xy) - gt_grey) < 0.15

        # Cycle 3 dense_dust: transient ghost appears in ONLY 2 of 5 scans -> rejected by >= 3/5 vote rule!
        ghost_calls = {"n": 0}

        def _transient_ghost_perceive(weather_mode="clean", severity=1.0, rng=None, include_gt=False):
            ghost_calls["n"] += 1
            oh = env.render_camera("overhead_cam", apply_perturbation=True, perturb_mode=weather_mode)
            cb = env.render_camera("cabin_cam", apply_perturbation=True, perturb_mode=weather_mode)
            occ = np.zeros((grid.nz, grid.ny, grid.nx), dtype=np.int64)
            probs = np.zeros((2, grid.nz, grid.ny, grid.nx), dtype=np.float32)
            # Only scans 1 & 2 have a ghost return (2/5 < 3/5 threshold)
            if ghost_calls["n"] <= 2:
                iz, iy, ix, _ = grid.world_to_grid(np.array([[gt_grey[0], gt_grey[1], 0.05]]))
                occ[iz[0], iy[0], ix[0]] = CLASS_RED_ORE
                probs[1, iz[0], iy[0], ix[0]] = 0.85
            pred = {
                "occupancy_3d": occ,
                "occ_probs_rock": probs,
                "bev_semantic": np.max(occ, axis=0),
                "scores": np.array([0.1, 0.8, 0.0, 0.0, 0.0], dtype=np.float32),
                "centers": np.zeros((5, 3), dtype=np.float32),
                "mean_reliability": {"camera": 0.4, "lidar": 0.3, "radar": 0.3},
            }
            return {}, pred, {"cameras": {"overhead": {"rgb": oh}, "cabin": {"rgb": cb}}}, 1.2

        monkeypatch.setattr(sup.wrapper, "perceive_and_build_vla_obs", _transient_ghost_perceive)
        d3 = sup.check_pad(env, weather_mode="dense_dust")
        assert ghost_calls["n"] == 5
        assert d3.used_temporal_memory is True
        assert d3.rocks_remaining is False
    finally:
        env.close()
