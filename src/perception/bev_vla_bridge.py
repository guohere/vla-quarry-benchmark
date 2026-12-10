"""Closed-loop bridge connecting QuarryBEVFusionNet (3D Perception) to SmolVLA (Control).

Runs the trained, frozen reliability-gated 3D BEV fusion network online at every control
step with ZERO ground-truth leakage:

    Live (RGB + 3D LiDAR + 4D Radar)
        --> QuarryBEVFusionNet (PyTorch FP16 or ONNX/TRT)
        --> Predicted Metric BEV Semantic Map (256x256x3) + Predicted 3D Object Centers (15-D)
        --> BEV-Conditioned SmolVLA (25-D state + BEV map + Cabin RGB + Language Prompt)
        --> Continuous 5-DoF Hydraulic Joint Targets

Also provides:
- ``collect_bev_vla_dataset``: generates LeRobot-compatible demos using *predicted* BEV
  outputs under mixed harsh weather (clean, low_light, dense_dust, dust_low_light).
- ``evaluate_bev_vla_closed_loop``: head-to-head closed-loop comparison of RGB-only SmolVLA
  vs. 3D-Fused BEV-SmolVLA across weather regimes with end-to-end latency breakdown.
- ``render_4panel_quarry_demo``: renders a 4-panel MP4/GIF showing Cabin RGB, LiDAR+Radar
  point clouds, Predicted BEV Occupancy + Reliability Gate bars, and live quarry execution.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from src.data.collect_demos import (
    QUARRY_DATASET_FEATURES,
    _create_dataset_writer,
    _save_episode_compat,
)
from src.data.scripted_expert import ScriptedQuarryExpert
from src.env.quarry_env import CANONICAL_TASKS, QuarryLoaderEnv
from src.env.sensors import (
    BEVGridSpec,
    CLASS_COLORS_RGB,
    QuarrySensorSuite,
)
from src.perception.bev_fusion import (
    QuarryBEVFusionNet,
    decode_bev_predictions,
)
from src.perception.dataset import EVAL_WEATHER_CONDITIONS, prepare_model_inputs_from_packet
from src.perception.export_edge import ONNX_INPUT_NAMES, ONNX_OUTPUT_NAMES

BEV_STATE_DIM = 25  # 10-D proprioception [qpos(5), qvel(5)] + 15-D predicted 3D centers (5 x xyz)


def render_bev_semantic_image(
    bev_semantic: np.ndarray,
    boxes_3d: Optional[np.ndarray] = None,
    grid: Optional[BEVGridSpec] = None,
    out_size: int = 256,
) -> np.ndarray:
    """Render a ``(64, 64)`` BEV semantic map (+ optional 3D boxes) to ``(out_size, out_size, 3)``.

    Orientation matches ``overhead_cam`` and ``cabin_cam``:
        - Top of image = ``+X`` (forward toward rock piles)
        - Left of image = ``+Y`` (left hopper)
        - Right of image = ``-Y`` (right hopper)
    """
    g = grid or BEVGridSpec()
    rgb = CLASS_COLORS_RGB[np.clip(bev_semantic, 0, len(CLASS_COLORS_RGB) - 1)]
    # bev_semantic is (ny, nx): axis 0 = y (y_min..y_max), axis 1 = x (x_min..x_max)
    # Transpose -> (nx, ny), flip X so +X is UP (row 0), flip Y so +Y is LEFT (col 0)
    oriented = np.transpose(rgb, (1, 0, 2))[::-1, ::-1, :]
    img = cv2.resize(oriented, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
    img = np.ascontiguousarray(img, dtype=np.uint8)

    if boxes_3d is not None:
        sx = out_size / (g.x_max - g.x_min)
        sy = out_size / (g.y_max - g.y_min)
        for box in boxes_3d:
            cx, cy, _, dx, dy = box[:5]
            px = int(round((g.y_max - cy) * sy))
            py = int(round((g.x_max - cx) * sx))
            half_w = max(3, int(round(0.5 * dy * sy)))
            half_h = max(3, int(round(0.5 * dx * sx)))
            cv2.rectangle(
                img,
                (px - half_w, py - half_h),
                (px + half_w, py + half_h),
                (255, 255, 255),
                1,
            )
    return img


class BEVPerceptionWrapper:
    """Runs trained ``QuarryBEVFusionNet`` online (PyTorch or ONNX Runtime) to feed a VLA."""

    def __init__(
        self,
        env: QuarryLoaderEnv,
        checkpoint_path: Optional[Path | str] = None,
        onnx_path: Optional[Path | str] = None,
        mode: str = "gated_fusion",
        device: Optional[str] = None,
        use_fp16: bool = True,
    ) -> None:
        self.env = env
        self.suite = QuarrySensorSuite(env.model)
        self.grid = self.suite.grid
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.ort_session = None
        self.model: Optional[QuarryBEVFusionNet] = None

        self.ego_camera_only = True
        if onnx_path is not None and Path(onnx_path).exists():
            import onnxruntime as ort

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if self.device.type == "cuda"
                else ["CPUExecutionProvider"]
            )
            self.ort_session = ort.InferenceSession(str(onnx_path), providers=providers)
            self.mode = mode
        else:
            if checkpoint_path is not None and Path(checkpoint_path).exists():
                ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
                mode = str(ckpt.get("mode", mode))
                # Legacy checkpoints saved before ego_camera_only existed used dual cameras (False)
                self.ego_camera_only = bool(ckpt.get("ego_camera_only", False))
                self.model = (
                    QuarryBEVFusionNet(mode=mode, ego_camera_only=self.ego_camera_only)
                    .to(self.device)
                    .eval()
                )
                self.model.load_state_dict(ckpt["model_state_dict"])
            else:
                self.model = (
                    QuarryBEVFusionNet(mode=mode, ego_camera_only=self.ego_camera_only)
                    .to(self.device)
                    .eval()
                )
            self.mode = mode

    @torch.no_grad()
    def perceive_and_build_vla_obs(
        self,
        weather_mode: Optional[str] = None,
        severity: float = 1.0,
        rng: Optional[np.random.Generator] = None,
        include_gt: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], float]:
        """Capture sensors, run 3D BEV fusion, and return ``(vla_obs, pred, packet, latency_ms)``."""
        packet = self.suite.capture(
            self.env,
            weather_mode=weather_mode,
            severity=severity,
            rng=rng,
            include_depth=False,
            include_gt=include_gt,
        )
        t0 = time.perf_counter()
        inputs_t = prepare_model_inputs_from_packet(
            packet, self.grid, ego_camera_only=self.ego_camera_only
        )

        if self.ort_session is not None:
            ort_in = {inp.name: inputs_t[inp.name].numpy() for inp in self.ort_session.get_inputs()}
            occ_l, hm_l, reg, rel = self.ort_session.run(list(ONNX_OUTPUT_NAMES), ort_in)
            occ_np, hm_np, reg_np, rel_np = occ_l[0], hm_l[0], reg[0], rel[0]
        else:
            assert self.model is not None
            args = tuple(inputs_t[k].to(self.device, non_blocking=True) for k in ONNX_INPUT_NAMES)
            with torch.amp.autocast(
                device_type=self.device.type, dtype=torch.float16, enabled=self.use_fp16
            ):
                occ_l, hm_l, reg, rel = self.model(*args)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            occ_np = occ_l[0].float().cpu().numpy()
            hm_np = hm_l[0].float().cpu().numpy()
            reg_np = reg[0].float().cpu().numpy()
            rel_np = rel[0].float().cpu().numpy()

        pred = decode_bev_predictions(occ_np, hm_np, reg_np, self.grid, rel_np)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        bev_img = render_bev_semantic_image(
            pred["bev_semantic"], pred["boxes_3d"], self.grid, out_size=self.env.image_height
        )
        pred["bev_image"] = bev_img

        # 25-D 3D-fused state: [proprioception(10), predicted_3d_centers(15)]
        state_25 = np.concatenate(
            [packet["state"].astype(np.float32), pred["centers"].reshape(-1).astype(np.float32)]
        ).astype(np.float32)

        vla_obs = {
            "observation.images.overhead": bev_img,
            "observation.images.cabin": packet["cameras"]["cabin"]["rgb"],
            "observation.state": state_25,
            "task": self.env.current_prompt,
        }
        return vla_obs, pred, packet, latency_ms


def collect_bev_vla_dataset(
    perception_checkpoint: Optional[Path],
    output_dir: Path | str,
    num_episodes: int = 80,
    seed: int = 200,
    use_paraphrases: bool = True,
    backend: str = "auto",
    overwrite: bool = True,
    use_videos: bool = False,
) -> Dict[str, Any]:
    """Collect 3D-BEV-conditioned VLA demonstrations using *predicted* BEV outputs (no GT leak!)."""
    out_root = Path(output_dir)
    dataset_root = out_root / "dataset_bev_vla"
    dataset_root.mkdir(parents=True, exist_ok=True)

    env = QuarryLoaderEnv(
        control_hz=10,
        max_steps=250,
        use_paraphrases=use_paraphrases,
        render_cameras=True,
    )
    wrapper = BEVPerceptionWrapper(env, checkpoint_path=perception_checkpoint)
    expert = ScriptedQuarryExpert()

    bev_features = {
        **QUARRY_DATASET_FEATURES,
        "observation.state": {
            "dtype": "float32",
            "shape": (BEV_STATE_DIM,),
            "names": (
                list(QUARRY_DATASET_FEATURES["observation.state"]["names"])
                + [
                    f"{obj}_{ax}"
                    for obj in ("grey_pile", "red_pile", "left_hopper", "right_hopper", "bucket")
                    for ax in ("x", "y", "z")
                ]
            ),
        },
    }
    dataset, active_backend = _create_dataset_writer(
        dataset_root=dataset_root,
        repo_id="local/vla-quarry-bev-fused",
        fps=env.control_hz,
        backend=backend,
        use_videos=use_videos,
        overwrite=overwrite,
        features_override=bev_features,
    )

    total_frames = 0
    successes = 0
    weather_cycle = ("clean", "low_light", "dense_dust", "dust_low_light")

    try:
        for ep in range(num_episodes):
            ep_seed = seed + ep * 19
            task_id = ep % len(CANONICAL_TASKS)
            weather = weather_cycle[ep % len(weather_cycle)]
            env.reset(seed=ep_seed, options={"task": task_id, "perturb_mode": weather})
            expert.reset(env)

            settled = 0
            ep_rng = np.random.default_rng(ep_seed + 9001)
            for _ in range(env.max_steps):
                vla_obs, _, _, _ = wrapper.perceive_and_build_vla_obs(
                    weather_mode=weather, severity=1.0, rng=ep_rng, include_gt=False
                )
                act = expert.predict()
                frame = {
                    "observation.images.overhead": vla_obs["observation.images.overhead"],
                    "observation.images.cabin": vla_obs["observation.images.cabin"],
                    "observation.state": vla_obs["observation.state"],
                    "action": act.astype(np.float32),
                    "task": vla_obs["task"],
                }
                dataset.add_frame(frame)
                total_frames += 1

                _, _, _, truncated, info = env.step(act)
                if info["success"]:
                    settled += 1
                    if settled >= 10:
                        break
                else:
                    settled = 0
                if truncated:
                    break

            _save_episode_compat(dataset, env.current_prompt)
            if info["success"]:
                successes += 1
    finally:
        if hasattr(dataset, "finalize"):
            dataset.finalize()
        env.close()

    summary = {
        "backend": active_backend,
        "dataset_root": str(dataset_root),
        "num_episodes": num_episodes,
        "total_frames": total_frames,
        "expert_success_rate": float(successes / max(num_episodes, 1)),
        "state_dim": BEV_STATE_DIM,
    }
    (dataset_root / "collection_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


# ----------------------------------------------------------------------
# 4-Panel Closed-Loop Portfolio Demo Renderer (MP4 + GIF)
# ----------------------------------------------------------------------
def _render_lidar_radar_panel(
    lidar_pts: np.ndarray,
    lidar_clutter: np.ndarray,
    radar_pts: np.ndarray,
    radar_clutter: np.ndarray,
    grid: BEVGridSpec,
    size: int = 256,
) -> np.ndarray:
    """Fast OpenCV BEV scatter render of 3D LiDAR (with red dust clutter) + 4D Radar."""
    canvas = np.full((size, size, 3), (18, 22, 28), dtype=np.uint8)
    sx = size / (grid.x_max - grid.x_min)
    sy = size / (grid.y_max - grid.y_min)

    def _to_px(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        u = np.round((grid.y_max - pts[:, 1]) * sy).astype(np.int32)
        v = np.round((grid.x_max - pts[:, 0]) * sx).astype(np.int32)
        return u, v

    # Draw valid LiDAR points (teal/cyan)
    if lidar_pts.shape[0] > 0:
        valid = lidar_pts[~lidar_clutter]
        if valid.shape[0] > 0:
            us, vs = _to_px(valid)
            m = (us >= 0) & (us < size) & (vs >= 0) & (vs < size)
            canvas[vs[m], us[m]] = (70, 210, 220)
        clut = lidar_pts[lidar_clutter]
        if clut.shape[0] > 0:
            us, vs = _to_px(clut)
            m = (us >= 0) & (us < size) & (vs >= 0) & (vs < size)
            canvas[vs[m], us[m]] = (240, 75, 75)

    # Draw 4D Radar points (larger bright violet/gold circles so sparse radar is unmistakable)
    if radar_pts.shape[0] > 0:
        r_valid = radar_pts[~radar_clutter]
        us, vs = _to_px(r_valid)
        for u, v in zip(us, vs):
            if 2 <= u < size - 2 and 2 <= v < size - 2:
                cv2.circle(canvas, (int(u), int(v)), 2, (205, 130, 255), -1)
        r_ghost = radar_pts[radar_clutter]
        us, vs = _to_px(r_ghost)
        for u, v in zip(us, vs):
            if 2 <= u < size - 2 and 2 <= v < size - 2:
                cv2.circle(canvas, (int(u), int(v)), 2, (255, 190, 75), 1)

    return canvas


def compose_4panel_frame(
    cabin_rgb: np.ndarray,
    overhead_clean_rgb: np.ndarray,
    packet: Dict[str, Any],
    pred: Dict[str, Any],
    prompt: str,
    step_idx: int,
    max_steps: int,
    success: bool,
    weather_mode: str,
    perc_ms: float,
) -> np.ndarray:
    """Compose a 1088x360 4-panel HUD frame for portfolio MP4/GIF output."""
    panel_sz = 256
    pad = 8
    header_h = 46
    footer_h = 46
    width = 4 * panel_sz + 5 * pad
    height = header_h + panel_sz + footer_h + 2 * pad
    canvas = np.full((height, width, 3), (20, 24, 30), dtype=np.uint8)

    p1 = cv2.resize(cabin_rgb, (panel_sz, panel_sz))
    p2 = _render_lidar_radar_panel(
        packet["lidar"]["points"],
        packet["lidar"]["is_clutter"],
        packet["radar"]["points"],
        packet["radar"]["is_clutter"],
        packet["grid_spec"],
        size=panel_sz,
    )
    p3 = cv2.resize(pred["bev_image"], (panel_sz, panel_sz), interpolation=cv2.INTER_NEAREST)
    p4 = cv2.resize(overhead_clean_rgb, (panel_sz, panel_sz))

    panels = [
        (p1, f"1. CABIN RGB ({weather_mode})"),
        (p2, "2. LIDAR (RED=DUST) + 4D RADAR"),
        (p3, "3. PREDICTED 3D BEV + BOXES"),
        (p4, "4. CLOSED-LOOP EXECUTION"),
    ]

    # Top header banner
    cv2.putText(
        canvas,
        f'PROMPT: "{prompt}"',
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (240, 245, 250),
        1,
        cv2.LINE_AA,
    )
    badge_color = (42, 175, 82) if success else (196, 134, 24)
    badge_txt = "TASK SUCCESS" if success else "EXECUTING..."
    cv2.rectangle(canvas, (width - 185, 8), (width - 12, 38), badge_color, -1)
    cv2.putText(
        canvas,
        badge_txt,
        (width - 172, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    y0 = header_h + pad
    for i, (img, label) in enumerate(panels):
        x0 = pad + i * (panel_sz + pad)
        canvas[y0 : y0 + panel_sz, x0 : x0 + panel_sz] = img
        cv2.rectangle(canvas, (x0, y0), (x0 + panel_sz, y0 + 22), (14, 18, 24), -1)
        cv2.putText(
            canvas,
            label,
            (x0 + 6, y0 + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )

    # Bottom telemetry bar with live reliability gate weights
    rel = pred.get("mean_reliability", {"camera": 0.33, "lidar": 0.33, "radar": 0.33})
    fy = height - 16
    telem = (
        f"STEP {step_idx:03d}/{max_steps}  |  PERCEPTION: {perc_ms:.1f} ms  |  "
        f"RELIABILITY GATES -> CAM: {rel['camera']:.2f}  LIDAR: {rel['lidar']:.2f}  RADAR: {rel['radar']:.2f}"
    )
    cv2.putText(
        canvas,
        telem,
        (14, fy),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (190, 210, 225),
        1,
        cv2.LINE_AA,
    )
    return canvas


def render_4panel_quarry_demo(
    output_dir: Path | str,
    perception_checkpoint: Optional[Path] = None,
    vla_checkpoint: Optional[Path] = None,
    weather_mode: str = "dense_dust",
    task_id: int = 0,
    seed: int = 42,
    max_steps: int = 220,
    filename_stem: str = "bev_fusion_vla_demo",
) -> Dict[str, Any]:
    """Render a 4-panel closed-loop MP4 & GIF (uses BEV-SmolVLA if checkpoint given, else expert)."""
    out_dir = Path(output_dir) / "media"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = QuarryLoaderEnv(control_hz=10, max_steps=max_steps, render_cameras=True)
    wrapper = BEVPerceptionWrapper(env, checkpoint_path=perception_checkpoint)

    policy_runner = None
    if vla_checkpoint is not None and Path(vla_checkpoint).exists():
        from src.eval.evaluate_vla import SmolVLARunner

        policy_runner = SmolVLARunner(vla_checkpoint, name="3D-Fused BEV-SmolVLA")
        policy_runner.reset(env, seed)
        expert = None
    else:
        expert = ScriptedQuarryExpert()

    frames: List[np.ndarray] = []
    success = False
    try:
        env.reset(seed=seed, options={"task": task_id, "perturb_mode": weather_mode})
        if expert is not None:
            expert.reset(env)

        settled = 0
        ep_rng = np.random.default_rng(seed + 555)
        for step_idx in range(max_steps):
            vla_obs, pred, packet, perc_ms = wrapper.perceive_and_build_vla_obs(
                weather_mode=weather_mode, severity=1.0, rng=ep_rng, include_gt=False
            )
            overhead_clean = env.render_camera("overhead_cam", apply_perturbation=False)
            status = env.evaluate_status()
            frames.append(
                compose_4panel_frame(
                    cabin_rgb=packet["cameras"]["cabin"]["rgb"],
                    overhead_clean_rgb=overhead_clean,
                    packet=packet,
                    pred=pred,
                    prompt=env.current_prompt,
                    step_idx=step_idx,
                    max_steps=max_steps,
                    success=status["success"],
                    weather_mode=weather_mode,
                    perc_ms=perc_ms,
                )
            )
            if policy_runner is not None:
                act, _ = policy_runner.predict(vla_obs)
            else:
                act = expert.predict()
            _, _, _, truncated, info = env.step(act)
            if info["success"]:
                success = True
                settled += 1
                if settled >= 10:
                    break
            else:
                settled = 0
            if truncated:
                break
    finally:
        env.close()

    mp4_path = out_dir / f"{filename_stem}.mp4"
    gif_path = out_dir / f"{filename_stem}.gif"
    imageio.mimsave(mp4_path, frames, fps=10, macro_block_size=1)
    imageio.mimsave(gif_path, frames[::2], fps=5, loop=0)
    return {"mp4": str(mp4_path), "gif": str(gif_path), "frames": len(frames), "success": success}


def evaluate_bev_vla_closed_loop(
    perception_checkpoint: Path,
    bev_vla_checkpoint: Path,
    rgb_vla_checkpoint: Optional[Path] = None,
    output_dir: Path | str = Path("outputs/bev_vla_eval"),
    episodes_per_weather: int = 12,
    seed: int = 3000,
) -> Dict[str, Any]:
    """Head-to-head closed-loop evaluation of RGB-only SmolVLA vs. 3D-Fused BEV-SmolVLA."""
    from src.eval.evaluate_vla import SmolVLARunner

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bev_runner = SmolVLARunner(bev_vla_checkpoint, name="3D-Fused BEV-SmolVLA")
    rgb_runner = (
        SmolVLARunner(rgb_vla_checkpoint, name="RGB-Only SmolVLA")
        if rgb_vla_checkpoint is not None
        else None
    )

    env = QuarryLoaderEnv(control_hz=10, max_steps=250, render_cameras=True)
    wrapper = BEVPerceptionWrapper(env, checkpoint_path=perception_checkpoint)
    results: Dict[str, Dict[str, Any]] = {"bev_smolvla": {}}
    if rgb_runner is not None:
        results["rgb_smolvla"] = {}

    try:
        for weather in EVAL_WEATHER_CONDITIONS:
            # 1) Evaluate 3D-Fused BEV-SmolVLA (disable redundant env._get_obs renders; suite renders once)
            env.render_cameras = False
            bev_wins, bev_steps, perc_lats, vla_lats = 0, [], [], []
            print(
                f"[bev_vla_eval] Evaluating 3D-Fused BEV-SmolVLA on '{weather}' "
                f"({episodes_per_weather} eps)...",
                flush=True,
            )
            for i in range(episodes_per_weather):
                ep_seed = seed + i * 29
                task_id = i % len(CANONICAL_TASKS)
                env.reset(seed=ep_seed, options={"task": task_id, "perturb_mode": weather})
                bev_runner.reset(env, ep_seed)
                ep_rng = np.random.default_rng(ep_seed + 404)
                settled, won = 0, False
                for step_i in range(env.max_steps):
                    vla_obs, _, _, p_ms = wrapper.perceive_and_build_vla_obs(
                        weather_mode=weather, severity=1.0, rng=ep_rng, include_gt=False
                    )
                    act, v_ms = bev_runner.predict(vla_obs)
                    perc_lats.append(p_ms)
                    vla_lats.append(v_ms)
                    _, _, _, truncated, info = env.step(act)
                    if info["success"]:
                        settled += 1
                        if settled >= 10:
                            won = True
                            bev_steps.append(step_i + 1)
                            break
                    else:
                        settled = 0
                    if truncated:
                        break
                if won:
                    bev_wins += 1
                print(
                    f"  [BEV-SmolVLA | {weather}] ep {i + 1}/{episodes_per_weather} "
                    f"-> {'WIN' if won else 'FAIL'} (running={bev_wins}/{i + 1})",
                    flush=True,
                )

            mean_p = float(np.mean(perc_lats))
            mean_v = float(np.mean(vla_lats))
            results["bev_smolvla"][weather] = {
                "success_rate": 100.0 * bev_wins / max(1, episodes_per_weather),
                "mean_steps_to_success": float(np.mean(bev_steps)) if bev_steps else 0.0,
                "perception_ms": mean_p,
                "vla_ms": mean_v,
                "total_ms": mean_p + mean_v,
                "control_hz": 1000.0 / max(mean_p + mean_v, 1e-6),
            }

            # 2) Evaluate RGB-Only SmolVLA on the EXACT same seeds & tasks
            if rgb_runner is not None:
                env.render_cameras = True
                rgb_wins, rgb_lats = 0, []
                print(
                    f"[bev_vla_eval] Evaluating RGB-Only SmolVLA on '{weather}' "
                    f"({episodes_per_weather} eps)...",
                    flush=True,
                )
                for i in range(episodes_per_weather):
                    ep_seed = seed + i * 29
                    task_id = i % len(CANONICAL_TASKS)
                    obs, _ = env.reset(seed=ep_seed, options={"task": task_id, "perturb_mode": weather})
                    rgb_runner.reset(env, ep_seed)
                    settled, won = 0, False
                    for _ in range(env.max_steps):
                        act, v_ms = rgb_runner.predict(obs)
                        rgb_lats.append(v_ms)
                        obs, _, _, truncated, info = env.step(act)
                        if info["success"]:
                            settled += 1
                            if settled >= 10:
                                won = True
                                break
                        else:
                            settled = 0
                        if truncated:
                            break
                    if won:
                        rgb_wins += 1
                    print(
                        f"  [RGB-SmolVLA | {weather}] ep {i + 1}/{episodes_per_weather} "
                        f"-> {'WIN' if won else 'FAIL'} (running={rgb_wins}/{i + 1})",
                        flush=True,
                    )
                mean_r = float(np.mean(rgb_lats))
                results["rgb_smolvla"][weather] = {
                    "success_rate": 100.0 * rgb_wins / max(1, episodes_per_weather),
                    "total_ms": mean_r,
                    "control_hz": 1000.0 / max(mean_r, 1e-6),
                }
    finally:
        env.close()

    (out_dir / "bev_vla_closed_loop.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="3D BEV-to-VLA bridge CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="Collect 3D-BEV-conditioned VLA dataset.")
    p_col.add_argument("--perception-checkpoint", type=Path, required=True)
    p_col.add_argument("--output-dir", type=Path, default=Path("outputs/bev_vla"))
    p_col.add_argument("--num-episodes", type=int, default=80)
    p_col.add_argument("--backend", type=str, default="auto")
    p_col.add_argument("--no-videos", action="store_true")

    p_ev = sub.add_parser("eval", help="Closed-loop eval: RGB-only SmolVLA vs 3D-Fused BEV-SmolVLA.")
    p_ev.add_argument("--perception-checkpoint", type=Path, required=True)
    p_ev.add_argument("--bev-vla-checkpoint", type=Path, required=True)
    p_ev.add_argument("--rgb-vla-checkpoint", type=Path, default=None)
    p_ev.add_argument("--output-dir", type=Path, default=Path("outputs/bev_vla_eval"))
    p_ev.add_argument("--episodes-per-weather", type=int, default=12)

    p_ren = sub.add_parser("render", help="Render 4-panel closed-loop demo MP4 + GIF.")
    p_ren.add_argument("--perception-checkpoint", type=Path, default=None)
    p_ren.add_argument("--vla-checkpoint", type=Path, default=None)
    p_ren.add_argument("--output-dir", type=Path, default=Path("outputs/bev_vla_eval"))
    p_ren.add_argument("--weather-mode", type=str, default="dense_dust")
    p_ren.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.cmd == "collect":
        res = collect_bev_vla_dataset(
            perception_checkpoint=args.perception_checkpoint,
            output_dir=args.output_dir,
            num_episodes=args.num_episodes,
            backend=args.backend,
            use_videos=not args.no_videos,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "eval":
        res = evaluate_bev_vla_closed_loop(
            perception_checkpoint=args.perception_checkpoint,
            bev_vla_checkpoint=args.bev_vla_checkpoint,
            rgb_vla_checkpoint=args.rgb_vla_checkpoint,
            output_dir=args.output_dir,
            episodes_per_weather=args.episodes_per_weather,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "render":
        res = render_4panel_quarry_demo(
            output_dir=args.output_dir,
            perception_checkpoint=args.perception_checkpoint,
            vla_checkpoint=args.vla_checkpoint,
            weather_mode=args.weather_mode,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
