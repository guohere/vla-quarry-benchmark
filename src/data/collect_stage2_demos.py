"""Stage 2 Multi-Cycle Demo Collector: 50/50 Cycle-1 Replay + Post-Cycle-1/2 Scattered Cleanup.

Addresses the exact bottleneck isolated by Stage 1 (`10/10` Oracle-S2 Cycle-2 failures =
`out_of_range_scatter`):
- **50% Cycle-1 Replay Episodes:** Standard 4-rock clustered piles (`±0.12 m` jitter) so
  continuation fine-tuning preserves sharp Cycle-1 accuracy without catastrophic forgetting.
- **50% Realistic Post-Cycle-1/2 Scattered-Rock Cleanup Episodes:** Actually executes
  Cycle 1 (+ `return_to_home`) in MuJoCo so the starting scene naturally contains 1-3 rocks
  already sitting in the target hopper and 1-3 remaining boulders pushed `+15-45 cm` across
  the quarry pad, then records the brisk 5-step inertial-undercut cleanup trajectory.

Exports everything into ONE unified `LeRobotDataset` (or schema-identical `local` backend
for fast CPU dry-runs) balanced across all 4 canonical language tasks.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.data.collect_demos import (
    _create_dataset_writer,
    _save_episode_compat,
)
from src.data.scripted_expert import ScriptedQuarryExpert
from src.env.quarry_env import CANONICAL_TASKS, QuarryLoaderEnv
from src.eval.multi_cycle_eval import _compute_scatter_metrics, return_to_home


def _record_single_expert_cycle(
    env: QuarryLoaderEnv,
    expert: ScriptedQuarryExpert,
    seed: int,
    settled_steps: int = 10,
) -> Dict[str, Any]:
    """Roll out one expert cycle from current env state and buffer all frames."""
    expert.reset(env, seed=seed)
    obs = env._get_obs()
    rocks_before = int(env.evaluate_status()["target_in_target_hopper"])
    frames: List[Dict[str, Any]] = []
    stable_new = 0
    info: Dict[str, Any] = env.evaluate_status()

    while not expert.is_done():
        action = expert.predict(obs)
        frames.append(
            {
                "observation.images.overhead": obs["observation.images.overhead"],
                "observation.images.cabin": obs["observation.images.cabin"],
                "observation.state": obs["observation.state"].astype(np.float32),
                "action": action.astype(np.float32),
                "task": obs["task"],
            }
        )
        obs, _, _, truncated, info = env.step(action)
        cur_rocks = int(info["target_in_target_hopper"])
        if cur_rocks > rocks_before:
            stable_new += 1
            if stable_new >= settled_steps:
                break
        else:
            stable_new = 0
        if truncated:
            break

    rocks_after = int(info["target_in_target_hopper"])
    contam = int(info["contamination_count"])
    succeeded = bool((rocks_after > rocks_before) and (contam == 0))
    return {
        "frames": frames,
        "succeeded": succeeded,
        "rocks_before": rocks_before,
        "rocks_after": rocks_after,
        "rocks_added": max(0, rocks_after - rocks_before),
        "contamination": contam,
        "task_prompt": env.current_prompt,
    }


def collect_stage2_demonstrations(
    output_dir: Path | str,
    repo_id: str = "local/vla-quarry-stage2-multicycle",
    num_cycle1_episodes: int = 120,
    num_cleanup_episodes: int = 120,
    seed: int = 2026,
    use_paraphrases: bool = True,
    backend: str = "auto",
    overwrite: bool = True,
    use_videos: bool = False,
    settled_steps: int = 10,
) -> Dict[str, Any]:
    """Collect a balanced 50/50 Cycle-1 + Post-Cycle-1/2 Scattered-Rock dataset."""
    out_root = Path(output_dir)
    dataset_root = out_root / "dataset_stage2"
    out_root.mkdir(parents=True, exist_ok=True)

    env = QuarryLoaderEnv(
        control_hz=10,
        max_steps=900,
        perturb_mode="clean",
        use_paraphrases=use_paraphrases,
        render_cameras=True,
    )
    expert = ScriptedQuarryExpert(action_noise_std=0.0)

    dataset, active_backend = _create_dataset_writer(
        dataset_root=dataset_root,
        repo_id=repo_id,
        fps=env.control_hz,
        backend=backend,
        use_videos=use_videos,
        overwrite=overwrite,
    )

    saved_cycle1 = 0
    saved_cleanup = 0
    total_frames = 0
    task_counts: Counter[int] = Counter()
    remaining_counts: Counter[int] = Counter()
    cleanup_cycle_numbers: Counter[int] = Counter()
    scatter_offsets_cm: List[float] = []

    def _write_episode(rec: Dict[str, Any], task_id: int) -> None:
        nonlocal total_frames
        for frame in rec["frames"]:
            dataset.add_frame(frame)
            total_frames += 1
        _save_episode_compat(dataset, rec["task_prompt"])
        task_counts[task_id] += 1

    try:
        # ------------------------------------------------------------------
        # Part 1: Cycle-1 Replay Episodes (prevent catastrophic forgetting)
        # ------------------------------------------------------------------
        c1_attempt = 0
        max_c1_attempts = max(20, num_cycle1_episodes * 3)
        while saved_cycle1 < num_cycle1_episodes and c1_attempt < max_c1_attempts:
            task_id = saved_cycle1 % len(CANONICAL_TASKS)
            ep_seed = seed + c1_attempt * 23
            c1_attempt += 1

            env.reset(seed=ep_seed, options={"task": task_id, "perturb_mode": "clean"})
            rec = _record_single_expert_cycle(
                env, expert, seed=ep_seed, settled_steps=settled_steps
            )
            if rec["succeeded"]:
                _write_episode(rec, task_id)
                saved_cycle1 += 1

        # ------------------------------------------------------------------
        # Part 2: Realistic Post-Cycle-1 & Post-Cycle-2 Scattered Cleanup
        # ------------------------------------------------------------------
        cl_attempt = 0
        max_cl_attempts = max(40, num_cleanup_episodes * 5)
        while saved_cleanup < num_cleanup_episodes and cl_attempt < max_cl_attempts:
            task_id = saved_cleanup % len(CANONICAL_TASKS)
            ep_seed = seed + 50000 + cl_attempt * 29
            cl_attempt += 1

            # Slightly wider jitter on 25% of seeds for stronger out-of-box generalization
            jitter = 0.14 if (cl_attempt % 4 == 0) else env.PILE_JITTER_M
            # Execute Cycle 1 & retract silently (skip camera renders!) to create authentic
            # post-Cycle-1 rock scatter & hopper state cleanly and fast.
            env.render_cameras = False
            env.reset(
                seed=ep_seed,
                options={"task": task_id, "perturb_mode": "clean", "pile_jitter": jitter},
            )
            target_mat = env.current_task.target_material

            c1 = _record_single_expert_cycle(
                env, expert, seed=ep_seed, settled_steps=settled_steps
            )
            if not c1["succeeded"]:
                continue
            return_to_home(env)

            # Record Cycle 2 (and Cycle 3 if needed & still short of target) from real HOME_QPOS
            for cyc_num in (2, 3):
                if saved_cleanup >= num_cleanup_episodes:
                    break
                rem = env.get_remaining_material_positions(target_mat)
                n_rem = int(rem.shape[0])
                if n_rem == 0 or n_rem >= 4:
                    break

                scatter = _compute_scatter_metrics(env, target_mat)
                env.render_cameras = True
                rec = _record_single_expert_cycle(
                    env, expert, seed=ep_seed + cyc_num * 997, settled_steps=settled_steps
                )
                if rec["succeeded"]:
                    _write_episode(rec, task_id)
                    saved_cleanup += 1
                    remaining_counts[n_rem] += 1
                    cleanup_cycle_numbers[cyc_num] += 1
                    scatter_offsets_cm.append(round(scatter["max_rock_axis_offset_m"] * 100.0, 2))
                    # Retract cleanly before checking if a Cycle 3 demo can also be harvested
                    env.render_cameras = False
                    return_to_home(env)
                else:
                    break
    finally:
        if hasattr(dataset, "finalize"):
            dataset.finalize()
        env.close()

    total_saved = saved_cycle1 + saved_cleanup
    summary = {
        "backend": active_backend,
        "dataset_root": str(dataset_root),
        "repo_id": repo_id,
        "saved_cycle1_episodes": saved_cycle1,
        "saved_cleanup_episodes": saved_cleanup,
        "total_episodes": total_saved,
        "cleanup_ratio": round(saved_cleanup / max(1, total_saved), 3),
        "total_frames": total_frames,
        "task_counts": {str(k): int(v) for k, v in sorted(task_counts.items())},
        "cleanup_remaining_rock_counts": {
            str(k): int(v) for k, v in sorted(remaining_counts.items())
        },
        "cleanup_cycle_numbers": {
            str(k): int(v) for k, v in sorted(cleanup_cycle_numbers.items())
        },
        "cleanup_scatter_cm": {
            "mean": round(float(np.mean(scatter_offsets_cm)), 1) if scatter_offsets_cm else 0.0,
            "p50": round(float(np.median(scatter_offsets_cm)), 1) if scatter_offsets_cm else 0.0,
            "max": round(float(np.max(scatter_offsets_cm)), 1) if scatter_offsets_cm else 0.0,
        },
    }
    (dataset_root / "stage2_collection_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[collect_stage2] Saved {total_saved} episodes "
        f"(cycle1={saved_cycle1}, cleanup={saved_cleanup}, frames={total_frames}, "
        f"mean_scatter={summary['cleanup_scatter_cm']['mean']:.1f} cm) -> {dataset_root}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect Stage 2 50/50 Cycle-1 Replay + Scattered-Rock Cleanup dataset."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stage2_multicycle"))
    parser.add_argument("--repo-id", type=str, default="local/vla-quarry-stage2-multicycle")
    parser.add_argument("--num-cycle1-episodes", type=int, default=120)
    parser.add_argument("--num-cleanup-episodes", type=int, default=120)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--backend", type=str, default="auto", choices=("auto", "lerobot", "local"))
    parser.add_argument(
        "--use-paraphrases",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Fast 2+2 episode CPU smoke check.")
    args = parser.parse_args()

    n_c1 = 2 if args.dry_run else args.num_cycle1_episodes
    n_cl = 2 if args.dry_run else args.num_cleanup_episodes
    collect_stage2_demonstrations(
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        num_cycle1_episodes=n_c1,
        num_cleanup_episodes=n_cl,
        seed=args.seed,
        use_paraphrases=args.use_paraphrases,
        backend=args.backend,
        use_videos=not args.no_videos,
    )


if __name__ == "__main__":
    main()
