"""3-Panel Synchronized Multi-Cycle Clearing Video Renderer (v2.1 Showcase).

Records and composes side-by-side MP4 rollouts on the EXACT same randomized quarry seed
and task prompt across all three v2.1 multi-cycle configurations:
  1. Hand-Coded Reference Controller (told exact rock positions)
  2. Strategy 2a (Hybrid) — Oracle-S2 3D Residual + SmolVLA (n=15)
  3. Strategy 2a (Hybrid) — BEV-S2 3D Residual + SmolVLA (n=15, Zero GT)

Each panel displays the live overhead quarry view with cycle index, 4-rock progress dots,
System-2 residual / return-home phase indicator, and crisp end-of-episode status badge.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np

from src.env.quarry_env import QuarryLoaderEnv
from src.eval.evaluate_vla import BasePolicyRunner, ExpertPolicyRunner, SmolVLARunner
from src.eval.multi_cycle_eval import (
    BEVSystem2Supervisor,
    BaseSystem2Supervisor,
    OracleSystem2Supervisor,
    System2DigResidualController,
    _smoothstep,
)

# Color palette (RGB) matching the dark GitHub Pages showcase
BG_DARK = (11, 14, 20)
BG_BAR = (17, 22, 31)
BORDER = (46, 56, 74)
TEXT_MAIN = (242, 246, 252)
TEXT_MUTED = (156, 168, 188)
ACCENT_PURPLE = (167, 139, 250)
ACCENT_GREEN = (45, 212, 191)
ACCENT_BLUE = (56, 189, 248)
ACCENT_AMBER = (245, 158, 11)
ACCENT_ROSE = (251, 113, 133)


def _record_return_to_home(
    env: QuarryLoaderEnv,
    frames: List[Dict[str, Any]],
    cycle_idx: int,
    max_cycles: int,
    frame_stride: int,
    step_counter: List[int],
    lift_steps: int = 12,
    slew_steps: int = 20,
    lower_steps: int = 10,
    settle_steps: int = 6,
) -> None:
    """Execute 3-phase return_to_home while capturing overhead frames for smooth playback."""
    q_start = env.get_joint_qpos()
    q_home = env.HOME_QPOS.copy()

    q_lift = np.clip(
        np.array(
            [float(q_start[0]), float(q_start[1]), max(float(q_start[2]), 1.20), min(float(q_start[3]), -1.55), 0.65],
            dtype=np.float64,
        ),
        env.ctrl_low,
        env.ctrl_high,
    )
    q_high_home = np.clip(
        np.array([float(q_home[0]), float(q_home[1]), 1.15, -1.50, float(q_home[4])], dtype=np.float64),
        env.ctrl_low,
        env.ctrl_high,
    )

    def _step_and_capture(act: np.ndarray) -> None:
        obs, _, _, _, info = env.step(act)
        step_counter[0] += 1
        if step_counter[0] % frame_stride == 0:
            frames.append(
                {
                    "img": obs["observation.images.overhead"].copy(),
                    "cycle": cycle_idx,
                    "max_cycles": max_cycles,
                    "rocks": int(info["target_in_target_hopper"]),
                    "contam": int(info["contamination_count"]),
                    "phase": "RETURN HOME",
                    "done": False,
                    "status": "",
                }
            )

    for i in range(1, lift_steps + 1):
        a = _smoothstep(i / lift_steps)
        _step_and_capture(env.normalize_action((1.0 - a) * q_start + a * q_lift))

    q_slew_start = env.get_joint_qpos()
    for i in range(1, slew_steps + 1):
        a = _smoothstep(i / slew_steps)
        _step_and_capture(env.normalize_action((1.0 - a) * q_slew_start + a * q_high_home))

    q_lower_start = env.get_joint_qpos()
    for i in range(1, lower_steps + 1):
        a = _smoothstep(i / lower_steps)
        _step_and_capture(env.normalize_action((1.0 - a) * q_lower_start + a * q_home))

    home_act = env.normalize_action(q_home)
    for _ in range(settle_steps):
        _step_and_capture(home_act)


def record_single_multicycle_rollout(
    runner: BasePolicyRunner,
    supervisor: BaseSystem2Supervisor,
    seed: int,
    task_id: int,
    max_cycles: int = 4,
    max_steps_per_cycle: int = 220,
    settled_steps: int = 10,
    weather_mode: str = "clean",
    use_s2_residual: bool = False,
    render_size: int = 320,
    frame_stride: int = 2,
) -> Dict[str, Any]:
    """Run one multi-cycle episode and return captured frames + exact summary metadata."""
    env = QuarryLoaderEnv(
        image_size=(render_size, render_size),
        control_hz=10,
        max_steps=max_cycles * (max_steps_per_cycle + 60),
        render_cameras=True,
    )
    frames: List[Dict[str, Any]] = []
    step_counter = [0]
    cycles_executed = 0
    s2_early_stopped = False

    try:
        obs, _ = env.reset(seed=seed, options={"task": task_id, "perturb_mode": weather_mode})
        prompt = env.current_prompt
        s2_rng = np.random.default_rng(seed + 4242)

        # Capture opening frame
        frames.append(
            {
                "img": obs["observation.images.overhead"].copy(),
                "cycle": 1,
                "max_cycles": max_cycles,
                "rocks": 0,
                "contam": 0,
                "phase": "S2 INSPECT",
                "done": False,
                "status": "",
            }
        )

        for cycle_idx in range(1, max_cycles + 1):
            decision = supervisor.check_pad(env, weather_mode=weather_mode, rng=s2_rng)
            if not decision.rocks_remaining:
                if decision.true_remaining_count > 0:
                    s2_early_stopped = True
                break

            cycles_executed = cycle_idx
            runner.reset(env, seed=seed + cycle_idx * 997)
            obs = env._get_obs()
            rocks_before = int(env.evaluate_status()["target_in_target_hopper"])

            residual_ctrl: Optional[System2DigResidualController] = None
            if use_s2_residual and decision.target_xy is not None:
                residual_ctrl = System2DigResidualController(target_xy=decision.target_xy)

            stable_new = 0
            for step_in_cycle in range(max_steps_per_cycle):
                action, _ = runner.predict(obs)
                res_w = 0.0
                if residual_ctrl is not None:
                    action, res_w = residual_ctrl.apply(env, action, step_idx=step_in_cycle)
                obs, _, _, _, info = env.step(action)
                step_counter[0] += 1

                cur_rocks = int(info["target_in_target_hopper"])
                cur_contam = int(info["contamination_count"])
                if step_counter[0] % frame_stride == 0:
                    if residual_ctrl is not None and res_w > 0.05:
                        phase_txt = "DIG | 3D RESIDUAL"
                    elif residual_ctrl is not None and residual_ctrl.entered_haul:
                        phase_txt = "HAUL & DUMP"
                    else:
                        phase_txt = "SCOOP & DUMP"
                    frames.append(
                        {
                            "img": obs["observation.images.overhead"].copy(),
                            "cycle": cycle_idx,
                            "max_cycles": max_cycles,
                            "rocks": cur_rocks,
                            "contam": cur_contam,
                            "phase": phase_txt,
                            "done": False,
                            "status": "",
                        }
                    )

                if cur_rocks > rocks_before:
                    stable_new += 1
                    if stable_new >= settled_steps:
                        break
                else:
                    stable_new = 0

                if runner.is_finished():
                    break

            _record_return_to_home(
                env,
                frames=frames,
                cycle_idx=cycle_idx,
                max_cycles=max_cycles,
                frame_stride=frame_stride,
                step_counter=step_counter,
            )

        final_st = env.evaluate_status()
        final_rocks = int(final_st["target_in_target_hopper"])
        final_contam = int(final_st["contamination_count"])
        cleared_4 = bool(final_rocks >= 4 and final_contam == 0)

        if cleared_4:
            status_text = f"4/4 CLEARED ({cycles_executed} CYCLES)"
            outcome = "success"
        elif final_contam > 0:
            status_text = f"{final_rocks}/4 - CONTAMINATION"
            outcome = "fail"
        elif s2_early_stopped:
            status_text = f"{final_rocks}/4 - S2 EARLY STOP"
            outcome = "partial" if final_rocks > 0 else "fail"
        else:
            status_text = f"{final_rocks}/4 - SCATTER MISS"
            outcome = "partial" if final_rocks > 0 else "fail"

        # Append final held status frame
        end_obs = env._get_obs()
        frames.append(
            {
                "img": end_obs["observation.images.overhead"].copy(),
                "cycle": cycles_executed,
                "max_cycles": max_cycles,
                "rocks": final_rocks,
                "contam": final_contam,
                "phase": "FINISHED",
                "done": True,
                "status": status_text,
                "outcome": outcome,
            }
        )
        return {
            "prompt": prompt,
            "seed": seed,
            "task_id": task_id,
            "final_rocks": final_rocks,
            "final_contam": final_contam,
            "cycles_executed": cycles_executed,
            "cleared_4": cleared_4,
            "status_text": status_text,
            "outcome": outcome,
            "frames": frames,
        }
    finally:
        env.close()


def _draw_panel(
    frame_info: Dict[str, Any],
    title: str,
    subtitle: str,
    accent: Tuple[int, int, int],
    panel_w: int,
    panel_h: int,
) -> np.ndarray:
    """Render one crisp labeled panel with overhead view + bottom live telemetry bar."""
    top_h = 46
    bot_h = 62
    total_h = top_h + panel_h + bot_h
    canvas = np.full((total_h, panel_w, 3), BG_BAR, dtype=np.uint8)

    # Top accent stripe + title
    canvas[0:3, :, :] = accent
    cv2.putText(canvas, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, TEXT_MAIN, 1, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (12, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_MUTED, 1, cv2.LINE_AA)

    # Overhead camera frame
    img = frame_info["img"]
    if img.shape[0] != panel_h or img.shape[1] != panel_w:
        img = cv2.resize(img, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    canvas[top_h : top_h + panel_h, 0:panel_w, :] = img

    # Status overlay banner on top-right of video when done
    if frame_info.get("done"):
        outcome = frame_info.get("outcome", "partial")
        badge_col = ACCENT_GREEN if outcome == "success" else (ACCENT_AMBER if outcome == "partial" else ACCENT_ROSE)
        txt = frame_info.get("status", "DONE")
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
        bx1 = max(8, (panel_w - tw - 24) // 2)
        by1 = top_h + panel_h - 42
        bx2 = min(panel_w - 8, bx1 + tw + 24)
        by2 = by1 + 32
        overlay = canvas.copy()
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (10, 14, 20), -1)
        cv2.addWeighted(overlay, 0.84, canvas, 0.16, 0, canvas)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), badge_col, 2)
        cv2.putText(canvas, txt, (bx1 + 12, by1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, badge_col, 2, cv2.LINE_AA)

    # Bottom telemetry bar: Cycle | 4 rock dots | Phase
    y0 = top_h + panel_h
    cv2.line(canvas, (0, y0), (panel_w, y0), BORDER, 1)
    cyc_txt = f"CYCLE {frame_info['cycle']}/{frame_info['max_cycles']}"
    cv2.putText(canvas, cyc_txt, (12, y0 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_MAIN, 1, cv2.LINE_AA)

    # 4 rock progress indicator circles
    rocks = int(frame_info["rocks"])
    rx = 124
    cv2.putText(canvas, "ROCKS:", (rx, y0 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)
    for k in range(4):
        cx = rx + 62 + k * 20
        cy = y0 + 18
        if k < rocks:
            cv2.circle(canvas, (cx, cy), 6, ACCENT_GREEN, -1, cv2.LINE_AA)
        else:
            cv2.circle(canvas, (cx, cy), 6, BORDER, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{rocks}/4", (rx + 144, y0 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ACCENT_GREEN if rocks == 4 else TEXT_MAIN, 1, cv2.LINE_AA)

    # Phase label on second row
    phase_txt = str(frame_info.get("phase", ""))
    p_col = ACCENT_GREEN if "RESIDUAL" in phase_txt else (ACCENT_BLUE if "RETURN" in phase_txt else TEXT_MUTED)
    cv2.putText(canvas, f"STATE: {phase_txt}", (12, y0 + 47), cv2.FONT_HERSHEY_SIMPLEX, 0.39, p_col, 1, cv2.LINE_AA)

    # Outer border
    cv2.rectangle(canvas, (0, 0), (panel_w - 1, total_h - 1), BORDER, 1)
    return canvas


def compose_three_way_video(
    rollouts: List[Tuple[str, str, Tuple[int, int, int], Dict[str, Any]]],
    output_mp4: Path,
    fps: int = 16,
    hold_end_frames: int = 28,
) -> Path:
    """Compose 3 synchronized rollouts into a crisp H.264 MP4 (yuv420p for universal browser playback)."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    panel_w, panel_h = 320, 320
    gap = 12
    pad = 14
    header_h = 48

    max_len = max(len(r[3]["frames"]) for r in rollouts)
    total_frames = max_len + hold_end_frames

    first_meta = rollouts[0][3]
    header_text = f"SEED {first_meta['seed']}  |  PROMPT: \"{first_meta['prompt']}\""

    total_w = pad * 2 + panel_w * 3 + gap * 2
    # Ensure width & height are even for H.264 yuv420p
    if total_w % 2 != 0:
        total_w += 1

    writer = imageio.get_writer(
        str(output_mp4),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=2,
        ffmpeg_params=["-crf", "23", "-preset", "medium", "-movflags", "+faststart"],
    )
    try:
        for t in range(total_frames):
            panels = []
            for title, subtitle, accent, data in rollouts:
                fr_list = data["frames"]
                fr = fr_list[min(t, len(fr_list) - 1)]
                panels.append(_draw_panel(fr, title, subtitle, accent, panel_w, panel_h))

            ph = panels[0].shape[0]
            total_h = header_h + ph + pad
            if total_h % 2 != 0:
                total_h += 1

            frame = np.full((total_h, total_w, 3), BG_DARK, dtype=np.uint8)
            cv2.putText(
                frame,
                "VLA QUARRY v2.1 MULTI-CYCLE SHOWCASE  |  " + header_text,
                (pad, 31),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                TEXT_MAIN,
                1,
                cv2.LINE_AA,
            )

            x = pad
            for p in panels:
                frame[header_h : header_h + ph, x : x + panel_w, :] = p
                x += panel_w + gap

            writer.append_data(frame)
    finally:
        writer.close()

    return output_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3-way multi-cycle comparison MP4 video.")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--vla-checkpoint", type=Path, default=None)
    parser.add_argument("--bev-checkpoint", type=Path, default=None)
    parser.add_argument("--n-action-steps", type=int, default=15)
    parser.add_argument("--min-pad-voxels", type=int, default=3)
    parser.add_argument("--max-cycles", type=int, default=4)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--output-mp4", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Use Expert for all 3 panels (CPU smoke test).")
    args = parser.parse_args()

    print(f"[render_multicycle] Recording hand-coded reference (seed={args.seed}, task={args.task_id})...")
    r_expert = record_single_multicycle_rollout(
        runner=ExpertPolicyRunner(name="ScriptedExpert"),
        supervisor=OracleSystem2Supervisor(),
        seed=args.seed,
        task_id=args.task_id,
        max_cycles=args.max_cycles,
        use_s2_residual=False,
        frame_stride=args.frame_stride,
    )
    print(f"  -> Expert: {r_expert['status_text']} ({len(r_expert['frames'])} frames)")

    if args.dry_run:
        r_oracle = r_expert
        r_bev = r_expert
    else:
        assert args.vla_checkpoint is not None and args.bev_checkpoint is not None
        vla_runner = SmolVLARunner(
            args.vla_checkpoint,
            name="SmolVLA-Stage2",
            n_action_steps=args.n_action_steps,
        )
        print(f"[render_multicycle] Recording Oracle-S2 3D Residual + SmolVLA (n={args.n_action_steps})...")
        r_oracle = record_single_multicycle_rollout(
            runner=vla_runner,
            supervisor=OracleSystem2Supervisor(),
            seed=args.seed,
            task_id=args.task_id,
            max_cycles=args.max_cycles,
            use_s2_residual=True,
            frame_stride=args.frame_stride,
        )
        print(f"  -> Oracle-S2 3D Res: {r_oracle['status_text']} ({len(r_oracle['frames'])} frames)")

        tmp_env = QuarryLoaderEnv(control_hz=10, max_steps=100, render_cameras=True)
        bev_sup = BEVSystem2Supervisor(
            env=tmp_env,
            bev_checkpoint=args.bev_checkpoint,
            min_pad_voxels=args.min_pad_voxels,
        )
        tmp_env.close()

        print(f"[render_multicycle] Recording BEV-S2 3D Residual + SmolVLA (Zero GT, n={args.n_action_steps})...")
        r_bev = record_single_multicycle_rollout(
            runner=vla_runner,
            supervisor=bev_sup,
            seed=args.seed,
            task_id=args.task_id,
            max_cycles=args.max_cycles,
            use_s2_residual=True,
            frame_stride=args.frame_stride,
        )
        print(f"  -> BEV-S2 3D Res: {r_bev['status_text']} ({len(r_bev['frames'])} frames)")

    out_path = compose_three_way_video(
        rollouts=[
            ("1. Hand-Coded Reference", "Told exact rock positions | 85% 4/4", ACCENT_PURPLE, r_expert),
            ("2. Oracle-S2 3D Res + SmolVLA", f"Hybrid n={args.n_action_steps} | 45% 4/4 (3.25/4)", ACCENT_GREEN, r_oracle),
            ("3. BEV-S2 3D Res + SmolVLA", f"Zero-GT n={args.n_action_steps} | 10% 4/4 (2.15/4)", ACCENT_BLUE, r_bev),
        ],
        output_mp4=args.output_mp4,
        fps=args.fps,
    )
    print(f"[render_multicycle] Wrote 3-way MP4 -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
