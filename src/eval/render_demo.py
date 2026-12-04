"""Split-screen MP4 & GIF demo renderer with live telemetry HUD.

Layout (1280 x 480):
- Left panel  : overhead_cam view + camera label & visual condition badge
- Center panel: cabin_cam view
- Right panel : dark engineering HUD showing:
    * Active Scenario Banner
    * Natural-Language Prompt
    * 5-DoF Predicted Action Bars ([-1, +1])
    * Live Inference Speed (Hz & ms)
    * Hopper Rock & Contamination Counters
    * Live Status Badge (IN PROGRESS / SUCCESS / CONTAMINATION)

By default stitches 3 back-to-back portfolio demonstrations:
1. Counterfactual Prompt A (fixed seed, clean)
2. Counterfactual Prompt B (IDENTICAL initial seed, switched material & hopper, clean)
3. Harsh-Environment Stress Test (dust_haze degradation)
"""

from __future__ import annotations

import argparse
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np

from src.env.quarry_env import CANONICAL_TASKS, QuarryLoaderEnv
from src.eval.evaluate_vla import BasePolicyRunner, ExpertPolicyRunner, SmolVLARunner

PANEL_W = 420
PANEL_H = 420
HEADER_H = 60
HUD_W = 440
FRAME_W = PANEL_W * 2 + HUD_W  # 1280
FRAME_H = HEADER_H + PANEL_H  # 480

JOINT_LABELS = ("base_x", "turret_yaw", "boom_pitch", "stick_pitch", "bucket_curl")


@dataclass
class DemoScenario:
    title: str
    subtitle: str
    seed: int
    prompt: str
    perturb_mode: str = "clean"


DEFAULT_SCENARIOS: Tuple[DemoScenario, ...] = (
    DemoScenario(
        title="COUNTERFACTUAL TEST 1/2",
        subtitle="Initial Scene #2026 | Clean RGB",
        seed=2026,
        prompt=CANONICAL_TASKS[0].prompt,  # grey rocks -> left hopper
        perturb_mode="clean",
    ),
    DemoScenario(
        title="COUNTERFACTUAL TEST 2/2 (SAME SCENE)",
        subtitle="Identical Scene #2026 | Prompt Switched Only",
        seed=2026,
        prompt=CANONICAL_TASKS[3].prompt,  # red ore -> right hopper
        perturb_mode="clean",
    ),
    DemoScenario(
        title="HARSH-ENVIRONMENT STRESS TEST",
        subtitle="Scene #2027 | Synthetic Quarry Dust Haze",
        seed=2027,
        prompt=CANONICAL_TASKS[2].prompt,  # red ore -> left hopper
        perturb_mode="dust_haze",
    ),
)


def _draw_title_card(scenario: DemoScenario, model_label: str) -> np.ndarray:
    canvas = np.full((FRAME_H, FRAME_W, 3), (18, 22, 29), dtype=np.uint8)
    # Accent bar
    cv2.rectangle(canvas, (0, 0), (FRAME_W, 8), (242, 178, 26), -1)
    cv2.rectangle(canvas, (0, FRAME_H - 8), (FRAME_W, FRAME_H), (242, 178, 26), -1)

    cv2.putText(
        canvas,
        scenario.title,
        (72, 155),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        (242, 178, 26),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        scenario.subtitle,
        (72, 205),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (175, 190, 210),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f'PROMPT: "{scenario.prompt}"',
        (72, 285),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (245, 248, 252),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"POLICY: {model_label}   |   CONDITION: {scenario.perturb_mode.upper()}",
        (72, 355),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (110, 215, 165),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _compose_hud_frame(
    overhead_rgb: np.ndarray,
    cabin_rgb: np.ndarray,
    scenario: DemoScenario,
    model_label: str,
    action: np.ndarray,
    latency_ms: float,
    step_idx: int,
    max_steps: int,
    status: dict,
) -> np.ndarray:
    """Compose a single 1280x480 RGB frame with dual cameras and right telemetry HUD."""
    canvas = np.full((FRAME_H, FRAME_W, 3), (18, 22, 29), dtype=np.uint8)

    # Top bar headers for left & center camera views
    cv2.rectangle(canvas, (0, 0), (PANEL_W * 2, HEADER_H), (28, 34, 45), -1)
    cv2.putText(
        canvas,
        "OVERHEAD WORKSITE CAM",
        (16, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (235, 240, 248),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "OPERATOR CABIN CAM",
        (PANEL_W + 16, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (235, 240, 248),
        2,
        cv2.LINE_AA,
    )

    # Condition pill on top bar
    pill_color = (42, 157, 105) if scenario.perturb_mode == "clean" else (218, 128, 36)
    pill_text = scenario.perturb_mode.upper()
    cv2.rectangle(canvas, (PANEL_W * 2 - 150, 14), (PANEL_W * 2 - 14, 46), pill_color, -1)
    cv2.putText(
        canvas,
        pill_text,
        (PANEL_W * 2 - 140, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Resize dual RGB streams onto left & center panels
    ov_res = cv2.resize(overhead_rgb, (PANEL_W, PANEL_H), interpolation=cv2.INTER_CUBIC)
    cb_res = cv2.resize(cabin_rgb, (PANEL_W, PANEL_H), interpolation=cv2.INTER_CUBIC)
    canvas[HEADER_H : HEADER_H + PANEL_H, 0:PANEL_W] = ov_res
    canvas[HEADER_H : HEADER_H + PANEL_H, PANEL_W : PANEL_W * 2] = cb_res

    # Divider lines
    cv2.line(canvas, (PANEL_W, 0), (PANEL_W, FRAME_H), (52, 60, 74), 2)
    cv2.line(canvas, (PANEL_W * 2, 0), (PANEL_W * 2, FRAME_H), (70, 82, 100), 2)

    # ---------------- RIGHT TELEMETRY HUD ----------------
    x0 = PANEL_W * 2 + 18
    cv2.putText(
        canvas,
        scenario.title,
        (x0, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (242, 178, 26),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Policy: {model_label}",
        (x0, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (165, 178, 198),
        1,
        cv2.LINE_AA,
    )

    # Language prompt card
    cv2.rectangle(canvas, (x0 - 4, 68), (FRAME_W - 14, 142), (30, 38, 52), -1)
    cv2.rectangle(canvas, (x0 - 4, 68), (FRAME_W - 14, 142), (62, 78, 104), 1)
    cv2.putText(
        canvas,
        "LANGUAGE INSTRUCTION",
        (x0 + 6, 87),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (125, 190, 255),
        1,
        cv2.LINE_AA,
    )
    wrapped = textwrap.wrap(f'"{scenario.prompt}"', width=34)[:2]
    for i, line in enumerate(wrapped):
        cv2.putText(
            canvas,
            line,
            (x0 + 6, 110 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )

    # 5-DoF Predicted Action Bars
    cv2.putText(
        canvas,
        "PREDICTED CONTINUOUS ACTIONS [-1, +1]",
        (x0, 168),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (160, 175, 196),
        1,
        cv2.LINE_AA,
    )
    bar_x_left = x0 + 110
    bar_w = 240
    bar_mid = bar_x_left + bar_w // 2
    for idx, label in enumerate(JOINT_LABELS):
        y = 186 + idx * 30
        val = float(np.clip(action[idx], -1.0, 1.0))
        cv2.putText(
            canvas,
            label,
            (x0, y + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (215, 222, 232),
            1,
            cv2.LINE_AA,
        )
        # Track background
        cv2.rectangle(canvas, (bar_x_left, y), (bar_x_left + bar_w, y + 16), (36, 44, 58), -1)
        # Center zero tick
        cv2.line(canvas, (bar_mid, y - 2), (bar_mid, y + 18), (95, 108, 130), 1)
        # Filled magnitude bar
        fill_px = int(round(val * (bar_w // 2)))
        color = (56, 189, 248) if val >= 0 else (245, 158, 11)
        if fill_px >= 0:
            cv2.rectangle(canvas, (bar_mid, y + 2), (bar_mid + fill_px, y + 14), color, -1)
        else:
            cv2.rectangle(canvas, (bar_mid + fill_px, y + 2), (bar_mid, y + 14), color, -1)
        cv2.putText(
            canvas,
            f"{val:+.2f}",
            (bar_x_left + bar_w + 8, y + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (210, 218, 228),
            1,
            cv2.LINE_AA,
        )

    # Inference throughput & step telemetry
    hz = min(999.9, 1000.0 / max(latency_ms, 0.1))
    cv2.line(canvas, (x0 - 4, 344), (FRAME_W - 14, 344), (52, 62, 78), 1)
    cv2.putText(
        canvas,
        f"INFERENCE: {hz:5.1f} Hz ({latency_ms:5.2f} ms)",
        (x0, 368),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (134, 239, 172),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"STEP: {step_idx:03d}/{max_steps:03d}  |  TARGET ROCKS: {status['target_in_target_hopper']}  |  ERR: {status['contamination_count']}",
        (x0, 394),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (205, 214, 226),
        1,
        cv2.LINE_AA,
    )

    # Live Success / Status Badge
    if status["success"]:
        badge_bg = (22, 163, 74)
        badge_txt = "STATUS: TASK SUCCESS"
    elif status["contamination_count"] > 0:
        badge_bg = (220, 38, 38)
        badge_txt = "STATUS: CONTAMINATION"
    else:
        badge_bg = (180, 120, 20)
        badge_txt = "STATUS: EXECUTING..."

    cv2.rectangle(canvas, (x0 - 4, 414), (FRAME_W - 14, 462), badge_bg, -1)
    cv2.putText(
        canvas,
        badge_txt,
        (x0 + 18, 445),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def render_demo_video(
    runner: BasePolicyRunner,
    output_dir: Path,
    scenarios: Optional[List[DemoScenario]] = None,
    fps: int = 10,
    include_gif: bool = True,
    filename_stem: str = "quarry_vla_demo",
    success_hold_steps: int = 10,
) -> dict:
    """Roll out scenarios and export split-screen MP4 + preview GIF."""
    scenarios = scenarios if scenarios is not None else list(DEFAULT_SCENARIOS)
    out_dir = Path(output_dir) / "media"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / f"{filename_stem}.mp4"
    gif_path = out_dir / f"{filename_stem}.gif"

    env = QuarryLoaderEnv(control_hz=fps, max_steps=220, render_cameras=True)
    all_frames: List[np.ndarray] = []
    outcomes: List[dict] = []

    try:
        for sc in scenarios:
            # 1.2s title card between scenarios
            title_card = _draw_title_card(sc, runner.name)
            for _ in range(max(6, int(fps * 1.2))):
                all_frames.append(title_card)

            obs, info = env.reset(
                seed=sc.seed,
                options={"task": sc.prompt, "perturb_mode": sc.perturb_mode},
            )
            runner.reset(env, seed=sc.seed)

            last_action = np.zeros(5, dtype=np.float32)
            consec_success = 0
            for step_i in range(env.max_steps):
                action, lat_ms = runner.predict(obs)
                last_action = action
                obs, _, _, truncated, info = env.step(action)
                consec_success = consec_success + 1 if info.get("success", False) else 0
                settled = success_hold_steps > 0 and consec_success >= success_hold_steps

                frame = _compose_hud_frame(
                    overhead_rgb=obs["observation.images.overhead"],
                    cabin_rgb=obs["observation.images.cabin"],
                    scenario=sc,
                    model_label=runner.name,
                    action=last_action,
                    latency_ms=lat_ms,
                    step_idx=step_i + 1,
                    max_steps=env.max_steps,
                    status=info,
                )
                all_frames.append(frame)

                if truncated or settled or runner.is_finished():
                    # Hold final outcome frame for 1.0s
                    for _ in range(fps):
                        all_frames.append(frame)
                    break

            outcomes.append(
                {
                    "title": sc.title,
                    "seed": sc.seed,
                    "prompt": sc.prompt,
                    "perturb_mode": sc.perturb_mode,
                    "success": bool(info.get("success", False)),
                    "target_in_target_hopper": int(info.get("target_in_target_hopper", 0)),
                    "contamination_count": int(info.get("contamination_count", 0)),
                }
            )
    finally:
        env.close()

    # Write MP4
    with imageio.get_writer(
        str(mp4_path), fps=fps, codec="libx264", macro_block_size=16, quality=8
    ) as writer:
        for frame in all_frames:
            writer.append_data(frame)

    # Write compact looping preview GIF (downscaled 50%, 2x frame stride)
    if include_gif:
        gif_frames = [
            cv2.resize(f, (FRAME_W // 2, FRAME_H // 2), interpolation=cv2.INTER_AREA)
            for f in all_frames[::2]
        ]
        imageio.mimsave(str(gif_path), gif_frames, fps=max(4, fps // 2), loop=0)

    result = {
        "mp4_path": str(mp4_path),
        "gif_path": str(gif_path) if include_gif else None,
        "num_frames": len(all_frames),
        "outcomes": outcomes,
    }
    print(f"[render_demo] Wrote MP4 -> {mp4_path} ({len(all_frames)} frames)")
    if include_gif:
        print(f"[render_demo] Wrote GIF -> {gif_path}")
    return result


# ==============================================================================
# Side-by-Side Before vs. After Comparison Renderer (Baseline vs. Vision-Aug)
# ==============================================================================
CMP_W = 1280
CMP_H = 528  # Divisible by 16 for H.264


def _draw_half_status_badge(
    canvas: np.ndarray,
    x_offset: int,
    y_top: int,
    half_w: int,
    status: dict,
    step_idx: int,
    max_steps: int,
    finished: bool,
) -> None:
    cv2.rectangle(canvas, (x_offset + 8, y_top), (x_offset + half_w - 8, CMP_H - 10), (26, 33, 46), -1)
    cv2.putText(
        canvas,
        f"STEP {step_idx:03d}/{max_steps:03d}  |  TARGET ROCKS: {status['target_in_target_hopper']}  |  ERR: {status['contamination_count']}",
        (x_offset + 20, y_top + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (210, 218, 230),
        1,
        cv2.LINE_AA,
    )

    if status["success"]:
        bg, txt = (22, 163, 74), "TASK SUCCESS"
    elif status["contamination_count"] > 0:
        bg, txt = (220, 38, 38), "CONTAMINATION"
    elif finished:
        bg, txt = (185, 28, 28), "MISSED / FAILED"
    else:
        bg, txt = (180, 120, 20), "EXECUTING..."

    bx1 = x_offset + half_w - 205
    bx2 = x_offset + half_w - 16
    cv2.rectangle(canvas, (bx1, y_top + 6), (bx2, CMP_H - 16), bg, -1)
    cv2.putText(
        canvas,
        txt,
        (bx1 + 14, y_top + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def _compose_comparison_frame(
    left_obs: dict,
    right_obs: dict,
    left_status: dict,
    right_status: dict,
    left_label: str,
    right_label: str,
    prompt: str,
    perturb_mode: str,
    seed: int,
    step_idx: int,
    max_steps: int,
    left_done: bool = False,
    right_done: bool = False,
) -> np.ndarray:
    """Compose a 1280x528 side-by-side Before vs. After comparison frame."""
    canvas = np.full((CMP_H, CMP_W, 3), (15, 20, 28), dtype=np.uint8)
    half_w = CMP_W // 2  # 640

    # Top global banner (0..72)
    cv2.rectangle(canvas, (0, 0), (CMP_W, 72), (24, 31, 44), -1)
    cv2.rectangle(canvas, (0, 0), (CMP_W, 4), (245, 158, 11), -1)
    cv2.putText(
        canvas,
        f'PROMPT: "{prompt}"',
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"IDENTICAL INITIAL SCENE #{seed}   |   SIDE-BY-SIDE ROBUSTNESS COMPARISON",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (165, 180, 200),
        1,
        cv2.LINE_AA,
    )

    # Condition pill (top right)
    pill_col = (42, 157, 105) if perturb_mode == "clean" else (218, 128, 36)
    cv2.rectangle(canvas, (CMP_W - 235, 16), (CMP_W - 18, 56), pill_col, -1)
    cv2.putText(
        canvas,
        f"MODE: {perturb_mode.upper()}",
        (CMP_W - 220, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Sub-headers for Left (Before) and Right (After) (76..114)
    cv2.rectangle(canvas, (8, 78), (half_w - 6, 114), (56, 36, 42), -1)
    cv2.putText(
        canvas,
        left_label,
        (20, 102),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (254, 202, 202),
        2,
        cv2.LINE_AA,
    )

    cv2.rectangle(canvas, (half_w + 6, 78), (CMP_W - 8, 114), (20, 56, 44), -1)
    cv2.putText(
        canvas,
        right_label,
        (half_w + 18, 102),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (167, 243, 208),
        2,
        cv2.LINE_AA,
    )

    # Dual camera views per half: two 304x304 squares side-by-side (y: 122..426)
    cam_sz = 304
    y_cam = 122
    panels = [
        (left_obs["observation.images.overhead"], 12, "OVERHEAD"),
        (left_obs["observation.images.cabin"], 12 + cam_sz + 8, "CABIN"),
        (right_obs["observation.images.overhead"], half_w + 12, "OVERHEAD"),
        (right_obs["observation.images.cabin"], half_w + 12 + cam_sz + 8, "CABIN"),
    ]
    for img, x_pos, cam_lbl in panels:
        resized = cv2.resize(img, (cam_sz, cam_sz), interpolation=cv2.INTER_CUBIC)
        canvas[y_cam : y_cam + cam_sz, x_pos : x_pos + cam_sz] = resized
        # Small corner camera tag
        cv2.rectangle(canvas, (x_pos + 6, y_cam + 6), (x_pos + 104, y_cam + 28), (15, 20, 28), -1)
        cv2.putText(
            canvas,
            cam_lbl,
            (x_pos + 12, y_cam + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (235, 240, 248),
            1,
            cv2.LINE_AA,
        )

    # Center divider line
    cv2.line(canvas, (half_w, 72), (half_w, CMP_H), (90, 105, 128), 3)

    # Footer status strips (436..518)
    _draw_half_status_badge(canvas, 0, 436, half_w, left_status, step_idx, max_steps, left_done)
    _draw_half_status_badge(
        canvas, half_w, 436, half_w, right_status, step_idx, max_steps, right_done
    )
    return canvas


def render_before_after_comparison(
    baseline_runner: BasePolicyRunner,
    augmented_runner: BasePolicyRunner,
    output_dir: Path,
    seed: int = 2027,
    prompt: str = CANONICAL_TASKS[2].prompt,
    perturb_mode: str = "dust_haze",
    fps: int = 10,
    include_gif: bool = True,
    filename_stem: str = "before_after_dust_haze",
    max_steps: int = 220,
    success_hold_steps: int = 10,
) -> dict:
    """Roll out Baseline vs. Augmented policies simultaneously on the exact same scene."""
    out_dir = Path(output_dir) / "media"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / f"{filename_stem}.mp4"
    gif_path = out_dir / f"{filename_stem}.gif"

    env_left = QuarryLoaderEnv(control_hz=fps, max_steps=max_steps, render_cameras=True)
    env_right = QuarryLoaderEnv(control_hz=fps, max_steps=max_steps, render_cameras=True)
    frames: List[np.ndarray] = []

    try:
        obs_l, info_l = env_left.reset(
            seed=seed, options={"task": prompt, "perturb_mode": perturb_mode}
        )
        obs_r, info_r = env_right.reset(
            seed=seed, options={"task": prompt, "perturb_mode": perturb_mode}
        )
        baseline_runner.reset(env_left, seed=seed)
        augmented_runner.reset(env_right, seed=seed)

        done_l, done_r = False, False
        consec_l, consec_r = 0, 0
        left_label = f"BEFORE: {baseline_runner.name}"
        right_label = f"AFTER: {augmented_runner.name}"

        for step_i in range(env_left.max_steps):
            if not done_l:
                act_l, _ = baseline_runner.predict(obs_l)
                obs_l, _, _, trunc_l, info_l = env_left.step(act_l)
                consec_l = consec_l + 1 if info_l.get("success", False) else 0
                settled_l = success_hold_steps > 0 and consec_l >= success_hold_steps
                done_l = bool(trunc_l or settled_l or baseline_runner.is_finished())

            if not done_r:
                act_r, _ = augmented_runner.predict(obs_r)
                obs_r, _, _, trunc_r, info_r = env_right.step(act_r)
                consec_r = consec_r + 1 if info_r.get("success", False) else 0
                settled_r = success_hold_steps > 0 and consec_r >= success_hold_steps
                done_r = bool(trunc_r or settled_r or augmented_runner.is_finished())

            frame = _compose_comparison_frame(
                left_obs=obs_l,
                right_obs=obs_r,
                left_status=info_l,
                right_status=info_r,
                left_label=left_label,
                right_label=right_label,
                prompt=prompt,
                perturb_mode=perturb_mode,
                seed=seed,
                step_idx=step_i + 1,
                max_steps=env_left.max_steps,
                left_done=done_l,
                right_done=done_r,
            )
            frames.append(frame)

            if done_l and done_r:
                for _ in range(int(fps * 1.5)):
                    frames.append(frame)
                break
    finally:
        env_left.close()
        env_right.close()

    with imageio.get_writer(
        str(mp4_path), fps=fps, codec="libx264", macro_block_size=16, quality=8
    ) as writer:
        for frame in frames:
            writer.append_data(frame)

    if include_gif:
        gif_frames = [
            cv2.resize(f, (CMP_W // 2, CMP_H // 2), interpolation=cv2.INTER_AREA)
            for f in frames[::2]
        ]
        imageio.mimsave(str(gif_path), gif_frames, fps=max(4, fps // 2), loop=0)

    print(
        f"[render_demo] Wrote Before/After MP4 -> {mp4_path} ({len(frames)} frames) | "
        f"baseline_success={bool(info_l.get('success', False))}, "
        f"augmented_success={bool(info_r.get('success', False))}"
    )
    if include_gif:
        print(f"[render_demo] Wrote Before/After GIF -> {gif_path}")

    return {
        "mp4_path": str(mp4_path),
        "gif_path": str(gif_path) if include_gif else None,
        "num_frames": len(frames),
        "baseline_success": bool(info_l.get("success", False)),
        "augmented_success": bool(info_r.get("success", False)),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render split-screen MP4/GIF demo and optional Before/After comparison."
    )
    parser.add_argument(
        "--policy-type",
        choices=("smolvla", "expert"),
        default="smolvla",
        help="Use a trained SmolVLA checkpoint or the scripted expert.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to fine-tuned SmolVLA checkpoint directory for single-policy HUD reel.",
    )
    parser.add_argument(
        "--compare-baseline",
        type=Path,
        default=None,
        help="Baseline checkpoint for side-by-side Before vs. After comparison GIF/MP4.",
    )
    parser.add_argument(
        "--compare-augmented",
        type=Path,
        default=None,
        help="Augmented checkpoint for side-by-side Before vs. After comparison GIF/MP4.",
    )
    parser.add_argument(
        "--compare-mode",
        type=str,
        default="dust_haze",
        help="Visual perturbation mode for the Before vs. After comparison (default: dust_haze).",
    )
    parser.add_argument("--compare-seed", type=int, default=2027)
    parser.add_argument(
        "--cf-seed",
        type=int,
        default=2026,
        help="Initial scene seed for the 2-part counterfactual prompt-switching demo.",
    )
    parser.add_argument(
        "--dust-seed",
        type=int,
        default=2027,
        help="Initial scene seed for the dust_haze stress-test clip in the HUD reel.",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Optional eval-time override for SmolVLA action chunk horizon (e.g. 10 or 15).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./outputs"),
        help="Output root directory (saves to <output-dir>/media/).",
    )
    parser.add_argument("--filename-stem", type=str, default="quarry_vla_demo")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--single-episode",
        action="store_true",
        help="Render only the first scenario for quick verification.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    # Side-by-side Before vs. After comparison mode
    if args.compare_baseline is not None and args.compare_augmented is not None:
        base_runner = SmolVLARunner(
            args.compare_baseline,
            name="Baseline SmolVLA",
            device=args.device,
            n_action_steps=args.n_action_steps,
        )
        aug_runner = SmolVLARunner(
            args.compare_augmented,
            name="SmolVLA + Vision Aug",
            device=args.device,
            n_action_steps=args.n_action_steps,
        )
        render_before_after_comparison(
            baseline_runner=base_runner,
            augmented_runner=aug_runner,
            output_dir=args.output_dir,
            seed=args.compare_seed,
            perturb_mode=args.compare_mode,
            include_gif=not args.no_gif,
            filename_stem=f"before_after_{args.compare_mode}",
        )
        return

    if args.policy_type == "expert":
        runner: BasePolicyRunner = ExpertPolicyRunner(name="Scripted Expert")
    else:
        if args.checkpoint is None:
            raise ValueError("Provide --checkpoint when --policy-type=smolvla.")
        runner = SmolVLARunner(
            args.checkpoint,
            name="SmolVLA",
            device=args.device,
            n_action_steps=args.n_action_steps,
        )

    custom_scenarios = [
        DemoScenario(
            title="COUNTERFACTUAL TEST 1/2",
            subtitle=f"Initial Scene #{args.cf_seed} | Clean RGB",
            seed=args.cf_seed,
            prompt=CANONICAL_TASKS[0].prompt,
            perturb_mode="clean",
        ),
        DemoScenario(
            title="COUNTERFACTUAL TEST 2/2 (SAME SCENE)",
            subtitle=f"Identical Scene #{args.cf_seed} | Prompt Switched Only",
            seed=args.cf_seed,
            prompt=CANONICAL_TASKS[3].prompt,
            perturb_mode="clean",
        ),
        DemoScenario(
            title="HARSH-ENVIRONMENT STRESS TEST",
            subtitle=f"Scene #{args.dust_seed} | Synthetic Quarry Dust Haze",
            seed=args.dust_seed,
            prompt=CANONICAL_TASKS[2].prompt,
            perturb_mode="dust_haze",
        ),
    ]
    scenarios = [custom_scenarios[0]] if args.single_episode else custom_scenarios
    render_demo_video(
        runner=runner,
        output_dir=args.output_dir,
        scenarios=scenarios,
        include_gif=not args.no_gif,
        filename_stem=args.filename_stem,
    )


if __name__ == "__main__":
    main()
