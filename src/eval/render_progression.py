"""Record the same quarry scene at each development stage for the project page and README.

Every panel runs the unmodified ``run_multi_cycle_episode`` benchmark loop on one seed, with the
same SmolVLA start noise as the published residual RL evaluation. Stages:

1. ``pretrained``: ``lerobot/smolvla_base`` weights in this project's input/output setup, i.e. the
   fine-tuning run at step 0.
2. ``finetuned``: v1 SmolVLA (10k steps), cameras only.
3. ``v22``: Stage-2 SmolVLA aimed by the v2.2 dual-camera System-2.
4. ``final``: v2.2 plus the residual RL policy.

``--stages final --weather low_light`` records one stage in degraded weather. It also writes a
``_camera`` video of the overhead images SmolVLA actually received, which change only when it replans.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import imageio.v2 as imageio
import imageio_ffmpeg
import mujoco
import numpy as np

from src.env.quarry_env import QuarryLoaderEnv
from src.eval.evaluate_vla import BasePolicyRunner
from src.eval.multi_cycle_eval import BEVSystem2Supervisor, run_multi_cycle_episode
from src.eval.render_multicycle_demo import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_ROSE,
    BG_BAR,
    BG_DARK,
    TEXT_MAIN,
)
from src.rl.residual_policy import ResidualPolicyHook
from src.rl.rollout import BatchedSmolVLA


class _RecordingEnv(QuarryLoaderEnv):
    """Keeps an overhead frame every ``stride`` control steps while the benchmark runs."""

    def __init__(self, size: int, stride: int, **kwargs: Any) -> None:
        super().__init__(render_cameras=False, max_steps=10**9, **kwargs)
        self._film = mujoco.Renderer(self.model, height=size, width=size)
        self.stride = stride
        self.frames: List[Dict[str, Any]] = []
        self.cycle = 1
        self.policy_view: Optional[np.ndarray] = None
        self._n = 0

    def snap(self) -> None:
        self._film.update_scene(self.data, camera="overhead_cam")
        status = self.evaluate_status()
        self.frames.append(
            {
                "img": self._film.render().copy(),
                "cam": self.policy_view,
                "cycle": self.cycle,
                "max_cycles": 4,
                "rocks": int(status["target_in_target_hopper"]),
                "contam": int(status["contamination_count"]),
                "phase": "",
                "done": False,
            }
        )

    def step(self, action: np.ndarray):  # type: ignore[override]
        out = super().step(action)
        self._n += 1
        if self._n % self.stride == 0:
            self.snap()
        return out


class _SeededRunner(BasePolicyRunner):
    """SmolVLA with the start noise used by ``src.rl.rollout`` (fixed by cycle seed and chunk)."""

    name = "SmolVLA"

    def __init__(self, vla: BatchedSmolVLA) -> None:
        self.vla = vla
        self._queue: Deque[np.ndarray] = deque()

    def reset(self, env: QuarryLoaderEnv, seed: int) -> None:
        self._env, self._key = env, [seed, 0]
        self._queue.clear()
        if isinstance(env, _RecordingEnv) and env.frames:
            env.cycle += 1

    def predict(self, obs: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        if not self._queue:
            env = self._env
            env.render_cameras = True
            fresh = env._get_obs()
            env.render_cameras = False
            if isinstance(env, _RecordingEnv):
                env.policy_view = fresh["observation.images.overhead"].copy()
            self._queue.extend(self.vla.chunks([fresh], [tuple(self._key)])[0])
            self._key[1] += 1
        return self._queue.popleft(), 0.0


def record(stage: str, args: argparse.Namespace, vla: BatchedSmolVLA) -> Dict[str, Any]:
    env = _RecordingEnv(args.size, args.stride)
    old_stack = stage in ("pretrained", "finetuned")
    supervisor = BEVSystem2Supervisor(
        env=env,
        bev_checkpoint=args.v1_bev if old_stack else args.v22_bev,
        use_soft_centroid=not old_stack,
        device="cpu",
    )
    hook: Optional[ResidualPolicyHook] = None
    if stage == "final":
        hook = ResidualPolicyHook.from_checkpoint(args.residual)
    env.reset(seed=args.seed, options={"task": args.task_id, "perturb_mode": args.weather})
    try:
        res = run_multi_cycle_episode(
            env, _SeededRunner(vla), supervisor, seed=args.seed, task_id=args.task_id,
            weather_mode=args.weather, use_s2_residual=not old_stack, residual_hook=hook,
        )
        env.snap()
    finally:
        env._film.close()
        env.close()
    rocks = res.final_target_rocks
    env.frames[-1].update(
        done=True,
        status=f"{rocks}/4 ROCKS" + (" CLEARED" if res.cleared_all_4 else ""),
        outcome="success" if res.cleared_all_4 else ("partial" if rocks else "fail"),
    )
    return {
        "frames": env.frames, "rocks": rocks, "cleared": res.cleared_all_4, "prompt": res.task_prompt,
        "contam": res.final_contamination, "cycles": res.cycles_executed, "category": res.failure_category,
    }


def _writer(path: Path, fps: int) -> Any:
    return imageio.get_writer(
        str(path), fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=2,
        ffmpeg_params=["-crf", "26", "-preset", "slow", "-movflags", "+faststart", "-an"],
    )


PANELS = {
    "pretrained": ("1. Pretrained SmolVLA", ACCENT_ROSE),
    "finetuned": ("2. Fine-tuned SmolVLA", ACCENT_AMBER),
    "v22": ("3. + 3D perception", ACCENT_BLUE),
    "final": ("4. + Residual RL (final)", ACCENT_GREEN),
}


def _write_gif(path: Path, stages: Sequence[Tuple[Any, Any, Any]], total: int, fps: int, step: int = 5, px: int = 220) -> None:
    """README version: ``(images, rock_counts, panel)`` per stage, side by side with labels."""
    bar, gap = 44, np.full((px + 44, 6, 3), BG_DARK, dtype=np.uint8)
    width = len(stages) * px + (len(stages) - 1) * 6
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{px + bar}", "-r", str(fps / step), "-i", "-",
        "-filter_complex", "split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        for t in range(0, total, step):
            row: List[np.ndarray] = []
            for imgs, rocks, (title, accent) in stages:
                k = min(t, len(imgs) - 1)
                cell = np.full((px + bar, px, 3), BG_BAR, dtype=np.uint8)
                cell[:3] = accent
                cv2.putText(cell, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_MAIN, 1, cv2.LINE_AA)
                cv2.putText(cell, f"{rocks[k]}/4 rocks", (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.42, accent, 1, cv2.LINE_AA)
                cell[bar:] = cv2.resize(imgs[k], (px, px), interpolation=cv2.INTER_AREA)
                row += [cell, gap]
            proc.stdin.write(np.concatenate(row[:-1], axis=1).tobytes())
    if proc.returncode:
        raise RuntimeError(f"ffmpeg failed to write {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--task-id", type=int, required=True)
    p.add_argument("--pretrained-vla", type=Path, required=True)
    p.add_argument("--v1-vla", type=Path, required=True)
    p.add_argument("--stage2-vla", type=Path, required=True)
    p.add_argument("--v1-bev", type=Path, required=True)
    p.add_argument("--v22-bev", type=Path, required=True)
    p.add_argument("--residual", type=Path, required=True)
    p.add_argument("--weather", choices=["clean", "low_light", "dense_dust", "dust_low_light"], default="clean")
    p.add_argument("--stages", nargs="+", choices=list(PANELS), default=list(PANELS))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--size", type=int, default=480)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--fps", type=int, default=20, help="stride 2 at 10 Hz and 20 fps = 4x speed.")
    p.add_argument("--hold", type=int, default=50, help="Frames to hold after the longest rollout.")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rolls: Dict[str, Dict[str, Any]] = {}
    vla: Optional[BatchedSmolVLA] = None
    loaded = None
    for stage, ckpt, n in (
        ("pretrained", args.pretrained_vla, 50),
        ("finetuned", args.v1_vla, 50),
        ("v22", args.stage2_vla, 15),
        ("final", args.stage2_vla, 15),
    ):
        if stage not in args.stages:
            continue
        if loaded != ckpt:
            vla, loaded = BatchedSmolVLA(ckpt, n_action_steps=n), ckpt
        assert vla is not None
        rolls[stage] = record(stage, args, vla)
        print(stage, {k: v for k, v in rolls[stage].items() if k != "frames"}, len(rolls[stage]["frames"]), flush=True)

    total = max(len(r["frames"]) for r in rolls.values()) + args.hold
    at = lambda r, t: r["frames"][min(t, len(r["frames"]) - 1)]  # noqa: E731
    stem = f"progress_seed{args.seed}" + ("" if args.weather == "clean" else f"_{args.weather}")
    for i, (stage, r) in enumerate(rolls.items(), 1):
        path = args.output_dir / f"{stem}_{i}_{stage}.mp4"
        with _writer(path, args.fps) as w:
            for t in range(total):
                w.append_data(at(r, t)["img"])
        imageio.imwrite(args.output_dir / f"{stem}_{i}_{stage}.jpg", r["frames"][0]["img"], quality=82)
        if args.weather != "clean":
            with _writer(args.output_dir / f"{stem}_{i}_{stage}_camera.mp4", args.fps) as w:
                for t in range(total):
                    w.append_data(at(r, t)["cam"])

    # Per-frame rock counts let the page draw live counters instead of burned-in text.
    meta = {
        "seed": args.seed, "weather": args.weather, "prompt": next(iter(rolls.values()))["prompt"], "fps": args.fps, "frames": total,
        "stages": [
            {k: r[k] for k in ("rocks", "cleared", "contam", "cycles", "category")}
            | {"stage": s, "end_frame": len(r["frames"]) - 1,
               "contam_frames": [f["contam"] for f in r["frames"]], "rock_frames": [next(t for t, f in enumerate(r["frames"]) if f["rocks"] >= n) for n in range(1, max(f["rocks"] for f in r["frames"]) + 1)]}
            for s, r in rolls.items()
        ],
    }
    (args.output_dir / f"{stem}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    _write_gif(
        args.output_dir / f"{stem}.gif",
        [([f["img"] for f in r["frames"]], [f["rocks"] for f in r["frames"]], PANELS[s]) for s, r in rolls.items()],
        total, args.fps,
    )


if __name__ == "__main__":
    main()
