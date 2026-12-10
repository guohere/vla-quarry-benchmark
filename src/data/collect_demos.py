"""Collect randomized quarry earthmoving demonstrations into LeRobotDataset format.

Supports both:
- ``lerobot`` backend (default when ``lerobot`` is installed): writes standard
  Hugging Face ``LeRobotDataset`` directly to ``--output-dir`` ready for SmolVLA.
- ``local`` fallback backend (for lightweight CPU smoke tests without ``lerobot``):
  writes an identical feature schema (NPZ episodes + ``meta/info.json`` + ``meta/stats.json``)
  so local verification runs cleanly before Colab Pro execution.
"""

from __future__ import annotations

import argparse
import inspect
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.data.scripted_expert import ScriptedQuarryExpert
from src.env.quarry_env import CANONICAL_TASKS, PARAPHRASED_TASKS, QuarryLoaderEnv

# Canonical LeRobot feature specification shared across collection, training, and tests
QUARRY_DATASET_FEATURES: Dict[str, Dict[str, Any]] = {
    "observation.images.overhead": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.images.cabin": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (10,),
        "names": [
            "base_x_pos",
            "turret_yaw_pos",
            "boom_pitch_pos",
            "stick_pitch_pos",
            "bucket_curl_pos",
            "base_x_vel",
            "turret_yaw_vel",
            "boom_pitch_vel",
            "stick_pitch_vel",
            "bucket_curl_vel",
        ],
    },
    "action": {
        "dtype": "float32",
        "shape": (5,),
        "names": [
            "base_x",
            "turret_yaw",
            "boom_pitch",
            "stick_pitch",
            "bucket_curl",
        ],
    },
}


def _import_lerobot_dataset():
    """Import LeRobotDataset across LeRobot v0.2/v0.3/v0.4+ module layouts."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        return LeRobotDataset
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("lerobot"):
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # type: ignore

            return LeRobotDataset
        raise


def is_lerobot_available() -> bool:
    try:
        _import_lerobot_dataset()
        return True
    except ImportError:
        return False


class LocalQuarryDatasetWriter:
    """Schema-compatible lightweight dataset writer for CPU verification without lerobot."""

    def __init__(
        self,
        root: Path,
        repo_id: str,
        fps: int,
        use_videos: bool = False,
        features_override: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.root = Path(root)
        self.repo_id = repo_id
        self.fps = int(fps)
        self.use_videos = use_videos
        self.features_spec = features_override or QUARRY_DATASET_FEATURES
        self.episodes_dir = self.root / "episodes"
        self.meta_dir = self.root / "meta"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)

        self._buffer: List[Dict[str, Any]] = []
        self._episode_index = 0
        self._total_frames = 0
        self._tasks: List[str] = []
        self._episode_meta: List[Dict[str, Any]] = []
        self._all_states: List[np.ndarray] = []
        self._all_actions: List[np.ndarray] = []

    def add_frame(self, frame: Dict[str, Any]) -> None:
        self._buffer.append(frame)

    def save_episode(self, task: Optional[str] = None) -> None:
        if not self._buffer:
            return
        ep_task = task or str(self._buffer[0]["task"])
        if ep_task not in self._tasks:
            self._tasks.append(ep_task)

        overhead = np.stack([f["observation.images.overhead"] for f in self._buffer], axis=0)
        cabin = np.stack([f["observation.images.cabin"] for f in self._buffer], axis=0)
        state = np.stack([f["observation.state"] for f in self._buffer], axis=0).astype(np.float32)
        action = np.stack([f["action"] for f in self._buffer], axis=0).astype(np.float32)

        ep_path = self.episodes_dir / f"episode_{self._episode_index:06d}.npz"
        np.savez_compressed(
            ep_path,
            overhead=overhead,
            cabin=cabin,
            state=state,
            action=action,
            task=np.array(ep_task),
        )

        self._all_states.append(state)
        self._all_actions.append(action)
        self._episode_meta.append(
            {
                "episode_index": self._episode_index,
                "length": len(self._buffer),
                "task": ep_task,
                "file": ep_path.name,
            }
        )
        self._total_frames += len(self._buffer)
        self._episode_index += 1
        self._buffer = []

    def finalize(self) -> None:
        states = np.concatenate(self._all_states, axis=0) if self._all_states else np.zeros((1, 10))
        actions = (
            np.concatenate(self._all_actions, axis=0) if self._all_actions else np.zeros((1, 5))
        )

        features = {
            k: {**v, "dtype": "image" if v["dtype"] == "video" and not self.use_videos else v["dtype"]}
            for k, v in self.features_spec.items()
        }
        info = {
            "format": "local_quarry_v1",
            "repo_id": self.repo_id,
            "robot_type": "quarry_loader_5dof",
            "fps": self.fps,
            "total_episodes": self._episode_index,
            "total_frames": self._total_frames,
            "tasks": self._tasks,
            "features": features,
        }
        stats = {
            "observation.state": {
                "mean": states.mean(axis=0).tolist(),
                "std": (states.std(axis=0) + 1e-6).tolist(),
                "min": states.min(axis=0).tolist(),
                "max": states.max(axis=0).tolist(),
            },
            "action": {
                "mean": actions.mean(axis=0).tolist(),
                "std": (actions.std(axis=0) + 1e-6).tolist(),
                "min": actions.min(axis=0).tolist(),
                "max": actions.max(axis=0).tolist(),
            },
        }
        (self.meta_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        (self.meta_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        (self.meta_dir / "episodes.json").write_text(
            json.dumps(self._episode_meta, indent=2), encoding="utf-8"
        )


def _create_dataset_writer(
    dataset_root: Path,
    repo_id: str,
    fps: int,
    backend: str,
    use_videos: bool,
    overwrite: bool,
    features_override: Optional[Dict[str, Any]] = None,
):
    if overwrite and dataset_root.exists():
        shutil.rmtree(dataset_root)

    resolved_backend = backend
    if resolved_backend == "auto":
        resolved_backend = "lerobot" if is_lerobot_available() else "local"

    base_features = features_override or QUARRY_DATASET_FEATURES

    if resolved_backend == "lerobot":
        LeRobotDataset = _import_lerobot_dataset()
        features = {
            k: {
                **v,
                "dtype": ("video" if use_videos else "image") if k.startswith("observation.images.") else v["dtype"],
            }
            for k, v in base_features.items()
        }
        create_sig = inspect.signature(LeRobotDataset.create)
        create_kwargs: Dict[str, Any] = {
            "repo_id": repo_id,
            "fps": fps,
            "robot_type": "quarry_loader_5dof",
            "features": features,
            "root": dataset_root,
            "use_videos": use_videos,
        }
        # Only pass kwargs accepted by the installed LeRobot version
        filtered_kwargs = {k: v for k, v in create_kwargs.items() if k in create_sig.parameters}
        return LeRobotDataset.create(**filtered_kwargs), "lerobot"

    return LocalQuarryDatasetWriter(
        root=dataset_root,
        repo_id=repo_id,
        fps=fps,
        use_videos=use_videos,
        features_override=base_features,
    ), "local"


def _save_episode_compat(dataset: Any, task: str) -> None:
    """Handle LeRobot v0.2/v0.3 ``save_episode(task=...)`` and v0.4+ ``save_episode()``."""
    sig = inspect.signature(dataset.save_episode)
    if "task" in sig.parameters:
        dataset.save_episode(task=task)
    else:
        dataset.save_episode()


def collect_demonstrations(
    output_dir: Path,
    repo_id: str = "local/vla-quarry-benchmark",
    num_episodes: int = 160,
    seed: int = 42,
    use_paraphrases: bool = True,
    backend: str = "auto",
    use_videos: bool = True,
    overwrite: bool = True,
    max_attempts_per_episode: int = 4,
    only_successful: bool = True,
) -> Dict[str, Any]:
    """Collect balanced expert demonstrations across all 4 quarry sorting tasks."""
    dataset_root = Path(output_dir) / "dataset"
    env = QuarryLoaderEnv(control_hz=10, max_steps=250, perturb_mode="clean")
    expert = ScriptedQuarryExpert()

    dataset, active_backend = _create_dataset_writer(
        dataset_root=dataset_root,
        repo_id=repo_id,
        fps=env.control_hz,
        backend=backend,
        use_videos=use_videos,
        overwrite=overwrite,
    )

    rng = np.random.default_rng(seed)
    saved_episodes = 0
    total_attempts = 0
    total_frames = 0
    per_task_counts = {t.task_id: 0 for t in CANONICAL_TASKS}

    try:
        for ep_idx in range(num_episodes):
            task_id = ep_idx % len(CANONICAL_TASKS)
            # Use canonical prompt 65% of the time and paraphrases 35% when enabled
            if use_paraphrases and rng.random() < 0.35:
                variants = PARAPHRASED_TASKS[task_id]
                prompt = str(variants[int(rng.integers(0, len(variants)))])
            else:
                prompt = CANONICAL_TASKS[task_id].prompt

            ep_success = False
            frames: List[Dict[str, Any]] = []

            for attempt in range(max_attempts_per_episode):
                total_attempts += 1
                ep_seed = int(seed + ep_idx * 100 + attempt)
                obs, _ = env.reset(seed=ep_seed, options={"task": prompt})
                expert.reset(env, seed=ep_seed)

                frames = []
                info: Dict[str, Any] = {}
                while not expert.is_done():
                    action = expert.predict(obs)
                    frames.append(
                        {
                            "observation.images.overhead": obs["observation.images.overhead"],
                            "observation.images.cabin": obs["observation.images.cabin"],
                            "observation.state": obs["observation.state"],
                            "action": action,
                            "task": prompt,
                        }
                    )
                    obs, _, _, truncated, info = env.step(action)
                    if truncated:
                        break

                ep_success = bool(info.get("success", False))
                if ep_success or not only_successful:
                    break

            if only_successful and not ep_success:
                print(
                    f"[WARN] Episode {ep_idx} (task={task_id}) did not succeed after "
                    f"{max_attempts_per_episode} attempts; skipping."
                )
                continue

            for frame in frames:
                dataset.add_frame(frame)
            _save_episode_compat(dataset, task=prompt)

            saved_episodes += 1
            total_frames += len(frames)
            per_task_counts[task_id] += 1

            if (ep_idx + 1) % max(1, min(20, num_episodes)) == 0 or (ep_idx + 1) == num_episodes:
                print(
                    f"[collect_demos] Saved {saved_episodes}/{num_episodes} episodes "
                    f"({total_frames} frames, attempt success={saved_episodes / max(1, total_attempts):.1%})"
                )

        if hasattr(dataset, "finalize"):
            dataset.finalize()
        elif hasattr(dataset, "consolidate"):
            dataset.consolidate()
    finally:
        env.close()

    summary = {
        "dataset_root": str(dataset_root),
        "repo_id": repo_id,
        "backend": active_backend,
        "requested_episodes": num_episodes,
        "saved_episodes": saved_episodes,
        "total_attempts": total_attempts,
        "expert_success_rate": saved_episodes / max(1, total_attempts),
        "total_frames": total_frames,
        "per_task_counts": per_task_counts,
    }
    summary_path = Path(output_dir) / "dataset_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect randomized quarry loader demonstrations in LeRobotDataset format."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./outputs"),
        help="Root output directory (dataset saved under <output-dir>/dataset).",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="local/vla-quarry-benchmark",
        help="Dataset repo_id identifier.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=160,
        help="Total episodes to collect (balanced across the 4 tasks).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast local CPU verification mode (overrides --num-episodes to 4).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--no-paraphrases",
        action="store_true",
        help="Use only the 4 canonical prompts instead of mixing paraphrases.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "lerobot", "local"),
        default="auto",
        help="Dataset writer backend ('auto' uses LeRobotDataset if installed).",
    )
    parser.add_argument(
        "--no-videos",
        action="store_true",
        help="Store raw image frames instead of encoded MP4 videos.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    num_eps = 4 if args.dry_run else args.num_episodes
    summary = collect_demonstrations(
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        num_episodes=num_eps,
        seed=args.seed,
        use_paraphrases=not args.no_paraphrases,
        backend=args.backend,
        use_videos=not args.no_videos,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
