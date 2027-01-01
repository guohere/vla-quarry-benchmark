"""Automated Simulation DAgger Failure Miner (v2.3).

Closes the production data flywheel in simulation without ANY test-set leakage:
  1. Rolls out the current policy stack on a strictly disjoint mining seed pool
     (default ``seed = 2000 + 31*i``, enforced ``< 5000`` so v2.2 test seeds
     ``5000+`` and 4-tier ODD test seeds ``8100+`` are never touched).
  2. Whenever the policy fails a cycle, leaves reachable target rocks behind,
     triggers ``s2_early_stop`` / ``contamination``, or BEV localization drifts
     by ``> 10 cm``:
       - Snapshots the exact on-policy MuJoCo failure state ``(qpos, qvel)``.
       - Saves a multi-sensor 3D BEV perception frame (``bev_dagger/frames/*.npz``)
         in the exact schema of ``QuarryPerceptionDataset``.
       - Queries the "simulated operator" (``ScriptedQuarryExpert``) from that
         exact failure state to record a verified recovery scoop-and-dump episode
         (kept ONLY if ``rocks_added >= 1`` and ``contamination == 0``).
  3. Optionally mixes fresh Cycle-1 replay episodes into ``dataset_dagger/`` so
     fine-tuning SmolVLA never suffers catastrophic forgetting of Cycle-1 skills.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from src.data.collect_demos import (
    QUARRY_DATASET_FEATURES,
    _create_dataset_writer,
    _save_episode_compat,
)
from src.data.scripted_expert import ScriptedQuarryExpert
from src.env.quarry_env import CANONICAL_TASKS, QuarryLoaderEnv
from src.env.sensors import QuarrySensorSuite
from src.eval.evaluate_vla import BasePolicyRunner, ExpertPolicyRunner, SmolVLARunner
from src.eval.multi_cycle_eval import (
    BaseSystem2Supervisor,
    BEVSystem2Supervisor,
    CycleResidualHook,
    OracleSystem2Supervisor,
    System2DigResidualController,
    return_to_home,
)
from src.perception.temporal_supervisor import TemporalMemoryBEVSupervisor, is_target_reachable

RESERVED_EVAL_SEED_MIN = 5000


def _capture_bev_frame_npz(
    env: QuarryLoaderEnv,
    suite: QuarrySensorSuite,
    out_path: Path,
    rng_seed: int,
    swapped: bool,
) -> None:
    """Capture one multi-sensor BEV training frame matching ``QuarryPerceptionDataset``."""
    pkt_clean = suite.capture(
        env,
        weather_mode="clean",
        rng=np.random.default_rng(rng_seed),
        include_depth=False,
        include_gt=True,
    )
    lidar_dust = suite.simulate_lidar(
        env.data,
        weather_mode="dense_dust",
        severity=1.0,
        rng=np.random.default_rng(rng_seed + 17),
    )
    radar_dust = suite.simulate_radar(
        env.data,
        weather_mode="dense_dust",
        severity=1.0,
        rng=np.random.default_rng(rng_seed + 31),
    )
    np.savez_compressed(
        out_path,
        overhead_rgb=pkt_clean["cameras"]["overhead"]["rgb"],
        cabin_rgb=pkt_clean["cameras"]["cabin"]["rgb"],
        overhead_K=pkt_clean["cameras"]["overhead"]["K"],
        overhead_T_w2c=pkt_clean["cameras"]["overhead"]["T_world_to_cam"],
        cabin_K=pkt_clean["cameras"]["cabin"]["K"],
        cabin_T_w2c=pkt_clean["cameras"]["cabin"]["T_world_to_cam"],
        lidar_clean=pkt_clean["lidar"]["points"],
        lidar_dust=lidar_dust["points"],
        radar_clean=pkt_clean["radar"]["points"],
        radar_dust=radar_dust["points"],
        occupancy_3d=pkt_clean["ground_truth"]["occupancy_3d"],
        boxes_3d=pkt_clean["ground_truth"]["boxes_3d"],
        state=pkt_clean["state"],
        swapped=np.uint8(1 if swapped else 0),
    )


def _restore_state(env: QuarryLoaderEnv, qpos: np.ndarray, qvel: np.ndarray) -> None:
    env.data.qpos[:] = qpos
    env.data.qvel[:] = qvel
    env.data.ctrl[:] = env.HOME_QPOS
    mujoco.mj_forward(env.model, env.data)
    env._step_count = 0


def _rollout_expert_recovery(
    env: QuarryLoaderEnv,
    expert: ScriptedQuarryExpert,
    qpos_snap: np.ndarray,
    qvel_snap: np.ndarray,
    weather_mode: str,
    seed: int,
    max_steps: int = 210,
    settled_steps: int = 10,
) -> Optional[List[Dict[str, Any]]]:
    """Run ``ScriptedQuarryExpert`` from a failure snapshot; return frames iff verified recovery."""
    _restore_state(env, qpos_snap, qvel_snap)
    env.perturb_mode = weather_mode

    status_before = env.evaluate_status()
    rocks_before = int(status_before["target_in_target_hopper"])
    contam_before = int(status_before["contamination_count"])

    expert.reset(env, seed=seed)
    obs = env._get_obs()
    frames: List[Dict[str, Any]] = []
    stable_new = 0

    for _ in range(max_steps):
        act = expert.predict(obs)
        frames.append(
            {
                "observation.images.overhead": obs["observation.images.overhead"],
                "observation.images.cabin": obs["observation.images.cabin"],
                "observation.state": obs["observation.state"].astype(np.float32),
                "action": act.astype(np.float32),
                "task": env.current_prompt,
            }
        )
        obs, _, _, _, info = env.step(act)
        cur_rocks = int(info["target_in_target_hopper"])
        if cur_rocks > rocks_before:
            stable_new += 1
            if stable_new >= settled_steps:
                break
        else:
            stable_new = 0
        if expert.is_done():
            break

    status_after = env.evaluate_status()
    rocks_added = int(status_after["target_in_target_hopper"]) - rocks_before
    contam_added = int(status_after["contamination_count"]) - contam_before
    if rocks_added >= 1 and contam_added == 0:
        return frames
    return None


def merge_perception_datasets(
    base_dir: Path,
    dagger_dir: Path,
    output_dir: Path,
    dagger_repeat: int = 2,
) -> Dict[str, Any]:
    """Merge base perception frames with oversampled DAgger hard frames into one dataset."""
    out_frames = output_dir / "frames"
    out_frames.mkdir(parents=True, exist_ok=True)

    base_manifest = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
    dagger_manifest = json.loads((dagger_dir / "manifest.json").read_text(encoding="utf-8"))

    splits: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for split_name in ("train", "val", "test"):
        for fname in base_manifest["splits"].get(split_name, []):
            src = base_dir / "frames" / fname
            dst = out_frames / fname
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
            splits[split_name].append(fname)

    n_dagger = 0
    for fname in dagger_manifest["splits"].get("train", []):
        src = dagger_dir / "frames" / fname
        if not src.exists():
            continue
        out_name = f"dagger_{fname}"
        dst = out_frames / out_name
        if not dst.exists():
            shutil.copy2(src, dst)
        for _ in range(max(1, int(dagger_repeat))):
            splits["train"].append(out_name)
        n_dagger += 1

    merged_manifest = {
        "base_dir": str(base_dir),
        "dagger_dir": str(dagger_dir),
        "dagger_unique_frames": n_dagger,
        "dagger_repeat": int(dagger_repeat),
        "num_frames": sum(len(v) for v in splits.values()),
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": splits,
    }
    (output_dir / "manifest.json").write_text(json.dumps(merged_manifest, indent=2), encoding="utf-8")
    return merged_manifest


def mine_dagger_failures(
    output_dir: Path | str,
    runner: BasePolicyRunner,
    supervisor: BaseSystem2Supervisor,
    num_mining_episodes: int = 80,
    seed_start: int = 2000,
    max_cycles: int = 4,
    max_steps_per_cycle: int = 220,
    settled_steps: int = 10,
    weather_pool: Sequence[str] = ("clean", "low_light", "dust_haze", "transient_dust"),
    swap_piles: bool = True,
    pile_jitter: float = 0.15,
    bev_err_threshold_m: float = 0.10,
    use_s2_residual: bool = True,
    residual_hook: Optional[CycleResidualHook] = None,
    replay_c1_episodes: int = 40,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Roll out policy on disjoint mining seeds and record expert recoveries + hard BEV frames."""
    max_seed = seed_start + 31 * max(0, num_mining_episodes - 1)
    if max_seed >= RESERVED_EVAL_SEED_MIN:
        raise ValueError(
            f"Mining seeds [{seed_start}..{max_seed}] overlap reserved eval seeds (>= {RESERVED_EVAL_SEED_MIN})!"
        )

    out_root = Path(output_dir)
    vla_dir = out_root / "dataset_dagger"
    bev_dir = out_root / "bev_dagger"
    bev_frames_dir = bev_dir / "frames"
    vla_dir.mkdir(parents=True, exist_ok=True)
    bev_frames_dir.mkdir(parents=True, exist_ok=True)

    dataset, active_backend = _create_dataset_writer(
        dataset_root=vla_dir,
        repo_id="local/vla-quarry-dagger",
        fps=10,
        backend=backend,
        use_videos=False,
        overwrite=True,
        features_override=QUARRY_DATASET_FEATURES,
    )

    env = QuarryLoaderEnv(control_hz=10, max_steps=600, render_cameras=True)
    suite = QuarrySensorSuite(env.model)
    expert = ScriptedQuarryExpert()

    bev_saved: List[str] = []
    mined_reasons: Counter[str] = Counter()
    recovery_attempts = 0
    recovery_saved = 0
    total_vla_frames = 0
    episodes_with_failure = 0

    try:
        for ep_idx in range(num_mining_episodes):
            ep_seed = seed_start + 31 * ep_idx
            task_id = ep_idx % len(CANONICAL_TASKS)
            w_mode = str(weather_pool[ep_idx % len(weather_pool)])
            is_transient = w_mode == "transient_dust"

            env.reset(
                seed=ep_seed,
                options={
                    "task": task_id,
                    "perturb_mode": "clean" if is_transient else w_mode,
                    "swap_piles": "random" if swap_piles else False,
                    "pile_jitter": pile_jitter,
                },
            )
            supervisor.begin_episode()
            target_mat = env.current_task.target_material
            s2_rng = np.random.default_rng(ep_seed + 4242)
            if residual_hook is not None:
                residual_hook.begin_episode(
                    env, "clean" if is_transient else w_mode, max_steps_per_cycle
                )

            ep_had_failure = False
            pending_snapshots: List[Tuple[str, np.ndarray, np.ndarray, str]] = []

            for cycle_idx in range(1, max_cycles + 1):
                active_w = ("clean" if cycle_idx == 1 else "dense_dust") if is_transient else w_mode
                env.perturb_mode = active_w

                qpos_pre = env.data.qpos.copy()
                qvel_pre = env.data.qvel.copy()

                decision = supervisor.check_pad(env, weather_mode=active_w, rng=s2_rng)
                rem_pos = env.get_remaining_material_positions(target_mat)
                true_n_rem = int(rem_pos.shape[0])

                # Check BEV perception failure (FN, FP, or >10 cm localization drift)
                bev_error_flag = False
                if (not decision.rocks_remaining) and true_n_rem > 0 and not decision.refused:
                    bev_error_flag = True
                    mined_reasons["s2_early_stop"] += 1
                elif decision.rocks_remaining and true_n_rem == 0:
                    bev_error_flag = True
                    mined_reasons["s2_false_positive"] += 1
                elif decision.target_xy is not None and true_n_rem > 0:
                    gt_xy = env.get_active_pile_center(target_mat)[:2]
                    loc_err = float(np.linalg.norm(np.array(decision.target_xy) - gt_xy))
                    if loc_err > bev_err_threshold_m:
                        bev_error_flag = True
                        mined_reasons["bev_loc_drift"] += 1

                if bev_error_flag:
                    ep_had_failure = True
                    fname = f"mine_ep{ep_idx:04d}_c{cycle_idx}.npz"
                    _capture_bev_frame_npz(
                        env, suite, bev_frames_dir / fname, ep_seed * 100 + cycle_idx, env.piles_swapped
                    )
                    bev_saved.append(fname)
                    if true_n_rem > 0:
                        pending_snapshots.append(("s2_failure", qpos_pre, qvel_pre, active_w))

                if decision.refused or not decision.rocks_remaining:
                    break

                if residual_hook is not None:
                    residual_hook.begin_cycle(env, decision, cycle_idx)
                runner.reset(env, seed=ep_seed + cycle_idx * 997)
                obs = env._get_obs()
                status_before = env.evaluate_status()
                rocks_before = int(status_before["target_in_target_hopper"])
                contam_before = int(status_before["contamination_count"])

                residual_ctrl = (
                    System2DigResidualController(target_xy=decision.target_xy)
                    if (use_s2_residual and decision.target_xy is not None)
                    else None
                )
                stable_new = 0
                for step_in_cycle in range(max_steps_per_cycle):
                    act, _ = runner.predict(obs)
                    if residual_ctrl is not None:
                        act, _ = residual_ctrl.apply(env, act, step_idx=step_in_cycle)
                    if residual_hook is not None:
                        act = residual_hook.apply(env, act, step_idx=step_in_cycle)
                    obs, _, _, _, info = env.step(act)
                    if int(info["target_in_target_hopper"]) > rocks_before:
                        stable_new += 1
                        if stable_new >= settled_steps:
                            break
                    else:
                        stable_new = 0
                    if runner.is_finished():
                        break

                return_to_home(env)
                if residual_hook is not None:
                    residual_hook.end_cycle(env)

                status_after = env.evaluate_status()
                rocks_added = int(status_after["target_in_target_hopper"]) - rocks_before
                contam_added = int(status_after["contamination_count"]) - contam_before
                rem_after = env.get_remaining_material_positions(target_mat)

                if contam_added > 0 or rocks_added == 0:
                    ep_had_failure = True
                    reason = "contamination" if contam_added > 0 else f"cycle{cycle_idx}_zero_rocks"
                    mined_reasons[reason] += 1
                    # Snapshot the pre-failure state so expert demonstrates what SHOULD have happened!
                    pending_snapshots.append((reason, qpos_pre, qvel_pre, active_w))
                    fname = f"mine_ep{ep_idx:04d}_c{cycle_idx}_fail.npz"
                    if fname not in bev_saved:
                        _restore_state(env, qpos_pre, qvel_pre)
                        _capture_bev_frame_npz(
                            env, suite, bev_frames_dir / fname, ep_seed * 100 + cycle_idx + 50, env.piles_swapped
                        )
                        bev_saved.append(fname)
                elif rem_after.shape[0] > 0:
                    # Partial clear: also record hard scattered post-scoop BEV frame if rocks scattered
                    gt_c = env.get_active_pile_center(target_mat)[:2]
                    if is_target_reachable((float(gt_c[0]), float(gt_c[1]))):
                        q_post = env.data.qpos.copy()
                        v_post = env.data.qvel.copy()
                        pending_snapshots.append(("post_partial_scatter", q_post, v_post, active_w))

            if residual_hook is not None:
                residual_hook.end_episode(env)

            if ep_had_failure:
                episodes_with_failure += 1

            # Execute verified expert recoveries on mined snapshots (max 2 per episode for diversity)
            saved_this_ep = 0
            for snap_idx, (reason, qpos_s, qvel_s, snap_w) in enumerate(pending_snapshots):
                if saved_this_ep >= 2:
                    break
                _restore_state(env, qpos_s, qvel_s)
                rem_s = env.get_remaining_material_positions(target_mat)
                if rem_s.shape[0] == 0:
                    continue
                gt_xy = env.get_active_pile_center(target_mat)[:2]
                if not is_target_reachable((float(gt_xy[0]), float(gt_xy[1]))):
                    continue

                recovery_attempts += 1
                # Record expert recovery under realistic non-blinding camera views (clean/low_light/dust_haze)
                rec_weather = "dust_haze" if snap_w in ("dense_dust", "dust_low_light") else snap_w
                frames = _rollout_expert_recovery(
                    env=env,
                    expert=expert,
                    qpos_snap=qpos_s,
                    qvel_snap=qvel_s,
                    weather_mode=rec_weather,
                    seed=ep_seed + 700 + snap_idx,
                )
                if frames is not None:
                    for fr in frames:
                        dataset.add_frame(fr)
                    _save_episode_compat(dataset, task=env.current_prompt)
                    recovery_saved += 1
                    saved_this_ep += 1
                    total_vla_frames += len(frames)

            if (ep_idx + 1) % 10 == 0 or (ep_idx + 1) == num_mining_episodes:
                print(
                    f"[dagger_miner] Mined {ep_idx + 1}/{num_mining_episodes} eps | "
                    f"failed_eps={episodes_with_failure} | bev_hard={len(bev_saved)} | "
                    f"recoveries={recovery_saved}/{recovery_attempts} ({total_vla_frames} frames)"
                )

        # Replay mix: add clean/hazy Cycle-1 demos from disjoint seeds (4000+) to prevent forgetting
        replay_saved = 0
        for r_idx in range(replay_c1_episodes):
            r_seed = 4000 + 19 * r_idx
            if r_seed >= RESERVED_EVAL_SEED_MIN:
                break
            task_id = r_idx % len(CANONICAL_TASKS)
            r_weather = ("clean", "low_light", "dust_haze")[r_idx % 3]
            env.reset(
                seed=r_seed,
                options={
                    "task": task_id,
                    "perturb_mode": r_weather,
                    "swap_piles": "random" if swap_piles else False,
                    "pile_jitter": pile_jitter,
                },
            )
            frames = _rollout_expert_recovery(
                env=env,
                expert=expert,
                qpos_snap=env.data.qpos.copy(),
                qvel_snap=env.data.qvel.copy(),
                weather_mode=r_weather,
                seed=r_seed + 13,
            )
            if frames is not None:
                for fr in frames:
                    dataset.add_frame(fr)
                _save_episode_compat(dataset, task=env.current_prompt)
                replay_saved += 1
                total_vla_frames += len(frames)

        if hasattr(dataset, "finalize"):
            dataset.finalize()
    finally:
        env.close()

    bev_manifest = {
        "source": "dagger_miner",
        "num_frames": len(bev_saved),
        "seed_range": [seed_start, max_seed],
        "counts": {"train": len(bev_saved), "val": 0, "test": 0},
        "splits": {"train": bev_saved, "val": [], "test": []},
    }
    (bev_dir / "manifest.json").write_text(json.dumps(bev_manifest, indent=2), encoding="utf-8")

    report = {
        "seed_range": [seed_start, max_seed],
        "reserved_eval_seed_min": RESERVED_EVAL_SEED_MIN,
        "zero_test_leakage_verified": bool(max_seed < RESERVED_EVAL_SEED_MIN),
        "num_mining_episodes": num_mining_episodes,
        "episodes_with_failure": episodes_with_failure,
        "mined_reasons": dict(mined_reasons),
        "bev_hard_frames_saved": len(bev_saved),
        "recovery_attempts": recovery_attempts,
        "recovery_episodes_saved": recovery_saved,
        "replay_c1_episodes_saved": replay_saved,
        "total_vla_episodes": recovery_saved + replay_saved,
        "total_vla_frames": total_vla_frames,
        "vla_dataset_backend": active_backend,
        "vla_dataset_dir": str(vla_dir),
        "bev_dataset_dir": str(bev_dir),
    }
    (out_root / "dagger_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[dagger_miner] Complete -> {out_root / 'dagger_report.json'}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Simulation DAgger Failure Miner.")
    parser.add_argument("--vla-checkpoint", type=Path, default=None)
    parser.add_argument("--bev-checkpoint", type=Path, default=None)
    parser.add_argument("--residual-checkpoint", type=Path, default=None)
    parser.add_argument("--use-temporal-supervisor", action="store_true")
    parser.add_argument("--n-action-steps", type=int, default=15)
    parser.add_argument("--num-mining-episodes", type=int, default=80)
    parser.add_argument("--replay-c1-episodes", type=int, default=40)
    parser.add_argument("--seed-start", type=int, default=2000)
    parser.add_argument("--no-swap-piles", action="store_true")
    parser.add_argument("--pile-jitter", type=float, default=0.15)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dagger_round1"))
    parser.add_argument("--backend", type=str, default="auto")
    args = parser.parse_args()

    env_tmp = QuarryLoaderEnv(control_hz=10, max_steps=600, render_cameras=True)
    try:
        if args.vla_checkpoint is not None and args.vla_checkpoint.exists():
            runner: BasePolicyRunner = SmolVLARunner(
                checkpoint_path=args.vla_checkpoint,
                name="SmolVLA",
                n_action_steps=args.n_action_steps,
            )
        else:
            runner = ExpertPolicyRunner(name="ScriptedExpert")

        if args.bev_checkpoint is not None and args.bev_checkpoint.exists():
            if args.use_temporal_supervisor:
                supervisor: BaseSystem2Supervisor = TemporalMemoryBEVSupervisor(
                    env=env_tmp,
                    bev_checkpoint=str(args.bev_checkpoint),
                    min_pad_voxels=2,
                    min_pad_prob_mass=1.25,
                )
            else:
                supervisor = BEVSystem2Supervisor(
                    env=env_tmp,
                    bev_checkpoint=args.bev_checkpoint,
                    min_pad_voxels=2,
                    min_pad_prob_mass=1.25,
                )
        else:
            supervisor = OracleSystem2Supervisor()

        residual_hook: Optional[CycleResidualHook] = None
        if args.residual_checkpoint is not None and args.residual_checkpoint.exists():
            from src.rl.residual_policy import ResidualPolicyHook

            residual_hook = ResidualPolicyHook.from_checkpoint(args.residual_checkpoint)
    finally:
        env_tmp.close()

    mine_dagger_failures(
        output_dir=args.output_dir,
        runner=runner,
        supervisor=supervisor,
        num_mining_episodes=args.num_mining_episodes,
        seed_start=args.seed_start,
        swap_piles=not args.no_swap_piles,
        pile_jitter=args.pile_jitter,
        residual_hook=residual_hook,
        replay_c1_episodes=args.replay_c1_episodes,
        backend=args.backend,
    )


if __name__ == "__main__":
    main()
