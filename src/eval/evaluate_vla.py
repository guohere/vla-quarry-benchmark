"""Benchmark suite for language-conditioned Quarry SmolVLA policies.

Runs all 4 portfolio evaluations defined in PROJECT_SPEC.md:
1. Standard Generalization (40 unseen layouts, 10 per canonical instruction)
2. Counterfactual Prompt Grounding (20 fixed scenes x 2 contrasting prompts -> Prompt Switch Accuracy)
3. Real-Time Inference Latency & Control Frequency (mean/p95 ms, Hz)
4. Harsh-Environment Visual Robustness Sweep (clean, dust_haze, low_light, cam_jitter)
   comparing baseline vs visually augmented checkpoints -> Markdown table + JSON metrics.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.scripted_expert import ScriptedQuarryExpert
from src.env.perturbations import PERTURB_MODES
from src.env.quarry_env import CANONICAL_TASKS, QuarryLoaderEnv
from src.policies.registry import (
    CAMERA_RENAME_MAP,
    detect_arch_from_checkpoint,
    get_adapter,
)
from src.train.train_policy import _import_smolvla_components


class BasePolicyRunner:
    """Common interface for SmolVLA checkpoints and the scripted expert baseline."""

    name: str = "policy"

    def reset(self, env: QuarryLoaderEnv, seed: int) -> None:
        raise NotImplementedError

    def predict(self, obs: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        """Return ``(action_5d_float32, inference_latency_ms)``."""
        raise NotImplementedError

    def is_finished(self) -> bool:
        return False


class ExpertPolicyRunner(BasePolicyRunner):
    """Wraps ScriptedQuarryExpert so the full benchmark suite can be smoke-tested on CPU."""

    def __init__(self, name: str = "scripted_expert") -> None:
        self.name = name
        self._expert = ScriptedQuarryExpert()

    def reset(self, env: QuarryLoaderEnv, seed: int) -> None:
        self._expert.reset(env, seed=seed)

    def predict(self, obs: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        action = self._expert.predict(obs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return action, dt_ms

    def is_finished(self) -> bool:
        return self._expert.is_done()


class LeRobotPolicyRunner(BasePolicyRunner):
    """Model-agnostic runner for any registered LeRobot checkpoint (SmolVLA, ACT, Diffusion)."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        name: Optional[str] = None,
        device: Optional[str] = None,
        n_action_steps: Optional[int] = None,
        policy_arch: Optional[str] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.name = name or self.checkpoint_path.parent.name
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.policy_arch = policy_arch or detect_arch_from_checkpoint(self.checkpoint_path)
        self.adapter = get_adapter(self.policy_arch)
        self.policy = self.adapter.load_policy(
            self.checkpoint_path, n_action_steps=n_action_steps
        )
        if n_action_steps is not None and hasattr(self.policy.config, "n_action_steps"):
            print(
                f"[PolicyRunner:{self.policy_arch}] Overriding n_action_steps -> "
                f"{self.policy.config.n_action_steps}"
            )
        self.policy.to(self.device)
        self.policy.eval()

        # Load camera rename map saved alongside the checkpoint (fallback to adapter default)
        meta_path = self.checkpoint_path / "quarry_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.rename_map: Dict[str, str] = meta.get(
                "camera_rename_map", dict(self.adapter.rename_map)
            )
        else:
            self.rename_map = dict(self.adapter.rename_map)

        try:
            from lerobot.policies.factory import make_pre_post_processors
        except ImportError:
            make_pre_post_processors = None

        self.preprocessor, self.postprocessor = self._load_processors(
            make_pre_post_processors=make_pre_post_processors
        )

    def _load_processors(self, make_pre_post_processors: Any) -> Tuple[Any, Any]:
        """Load saved preprocessor & postprocessor from flat dir or legacy subdirs."""
        ckpt = self.checkpoint_path
        overrides = {"device_processor": {"device": str(self.device)}}

        # 1. Legacy subdirectory layout (ckpt/preprocessor & ckpt/postprocessor)
        pre_sub = ckpt / "preprocessor"
        post_sub = ckpt / "postprocessor"
        if pre_sub.exists() and post_sub.exists():
            try:
                from lerobot.processor import PolicyProcessorPipeline

                pre = PolicyProcessorPipeline.from_pretrained(
                    str(pre_sub),
                    config_filename="policy_preprocessor.json",
                    overrides=overrides,
                )
                post = PolicyProcessorPipeline.from_pretrained(
                    str(post_sub),
                    config_filename="policy_postprocessor.json",
                )
                print(f"[SmolVLARunner] Loaded processors from {pre_sub} & {post_sub}")
                return pre, post
            except Exception as sub_exc:
                # Fallback if config_filename differs across LeRobot versions
                try:
                    from lerobot.processor import PolicyProcessorPipeline

                    pre = PolicyProcessorPipeline.from_pretrained(str(pre_sub), overrides=overrides)
                    post = PolicyProcessorPipeline.from_pretrained(str(post_sub))
                    print(f"[SmolVLARunner] Loaded processors from {pre_sub} & {post_sub}")
                    return pre, post
                except Exception as exc2:
                    print(f"[WARN] Subdir processor load failed ({sub_exc} / {exc2}); trying flat dir.")

        # 2. Standard flat checkpoint layout (policy_preprocessor.json directly inside ckpt/)
        if make_pre_post_processors is not None:
            try:
                pre, post = make_pre_post_processors(
                    self.policy.config,
                    pretrained_path=str(ckpt),
                    preprocessor_overrides=overrides,
                )
                print(f"[SmolVLARunner] Loaded processors from {ckpt}")
                return pre, post
            except TypeError:
                pre, post = make_pre_post_processors(
                    self.policy.config,
                    pretrained_path=str(ckpt),
                )
                print(f"[SmolVLARunner] Loaded processors from {ckpt}")
                return pre, post
            except Exception as flat_exc:
                # 3. Last resort: rebuild from default base model (if pretrained) or policy config
                print(
                    f"[WARN] Could not load saved processors from {ckpt} ({flat_exc}); "
                    f"rebuilding default processors for arch={self.policy_arch}."
                )
                kwargs: Dict[str, Any] = {"preprocessor_overrides": overrides}
                if self.adapter.default_model_id:
                    kwargs["pretrained_path"] = self.adapter.default_model_id
                return make_pre_post_processors(self.policy.config, **kwargs)

        raise RuntimeError(
            f"Could not initialize LeRobot pre/post-processors for checkpoint {ckpt}."
        )

    def reset(self, env: QuarryLoaderEnv, seed: int) -> None:
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def _obs_to_batch(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        batch: Dict[str, Any] = {}
        for cam_key in ("observation.images.overhead", "observation.images.cabin"):
            dst_key = self.rename_map.get(cam_key, cam_key)
            img = obs[cam_key]  # (H, W, 3) uint8
            tensor = (
                torch.from_numpy(img)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .float()
                .div_(255.0)
                .to(self.device)
            )
            batch[dst_key] = tensor

        state = torch.from_numpy(obs["observation.state"]).unsqueeze(0).float().to(self.device)
        batch["observation.state"] = state
        if self.adapter.supports_language:
            batch["task"] = [str(obs["task"])]
        return batch

    @torch.inference_mode()
    def predict(self, obs: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        batch = self._obs_to_batch(obs)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        if self.preprocessor is not None:
            batch = self.preprocessor(batch)

        if hasattr(self.policy, "select_action"):
            action_tensor = self.policy.select_action(batch)
        else:
            action_tensor = self.policy(batch)

        if self.postprocessor is not None:
            try:
                post_out = self.postprocessor(action_tensor)
            except ValueError:
                post_out = self.postprocessor({"action": action_tensor})
            action_tensor = post_out["action"] if isinstance(post_out, dict) else post_out

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        action = action_tensor.detach().cpu().numpy().reshape(-1).astype(np.float32)
        return np.clip(action[:5], -1.0, 1.0), dt_ms


# Backwards-compatible alias for existing imports
SmolVLARunner = LeRobotPolicyRunner


def run_episode(
    env: QuarryLoaderEnv,
    runner: BasePolicyRunner,
    seed: int,
    task_prompt: str,
    perturb_mode: str = "clean",
    max_steps: Optional[int] = None,
    early_stop_on_expert: bool = True,
    success_hold_steps: int = 10,
) -> Dict[str, Any]:
    """Execute one closed-loop episode and return outcome + inference timing stats.

    Terminates early once ``info['success']`` holds continuously for
    ``success_hold_steps`` steps (default 10 = 1.0 s settled rest in hopper).
    """
    obs, _ = env.reset(
        seed=seed,
        options={"task": task_prompt, "perturb_mode": perturb_mode},
    )
    runner.reset(env, seed=seed)

    latencies_ms: List[float] = []
    limit = max_steps or env.max_steps
    info: Dict[str, Any] = {}
    consec_success = 0

    for _ in range(limit):
        action, lat_ms = runner.predict(obs)
        latencies_ms.append(lat_ms)
        obs, _, _, truncated, info = env.step(action)
        consec_success = consec_success + 1 if info.get("success", False) else 0
        settled_success = success_hold_steps > 0 and consec_success >= success_hold_steps
        if truncated or settled_success or (early_stop_on_expert and runner.is_finished()):
            break

    return {
        "seed": seed,
        "task_prompt": task_prompt,
        "perturb_mode": perturb_mode,
        "success": bool(info.get("success", False)),
        "target_in_target_hopper": int(info.get("target_in_target_hopper", 0)),
        "contamination_count": int(info.get("contamination_count", 0)),
        "steps": int(info.get("step", 0)),
        "latencies_ms": latencies_ms,
    }


def evaluate_standard_generalization(
    runner: BasePolicyRunner,
    num_episodes: int = 40,
    base_seed: int = 1000,
    perturb_mode: str = "clean",
    render_cameras: bool = True,
) -> Dict[str, Any]:
    """Benchmark 1: Unseen randomized layouts balanced across all 4 instructions."""
    env = QuarryLoaderEnv(perturb_mode=perturb_mode, render_cameras=render_cameras)
    episodes: List[Dict[str, Any]] = []
    per_task: Dict[str, List[bool]] = {t.prompt: [] for t in CANONICAL_TASKS}
    all_latencies: List[float] = []

    try:
        for i in range(num_episodes):
            task = CANONICAL_TASKS[i % len(CANONICAL_TASKS)]
            res = run_episode(
                env=env,
                runner=runner,
                seed=base_seed + i,
                task_prompt=task.prompt,
                perturb_mode=perturb_mode,
            )
            all_latencies.extend(res["latencies_ms"])
            per_task[task.prompt].append(res["success"])
            episodes.append({k: v for k, v in res.items() if k != "latencies_ms"})
    finally:
        env.close()

    overall_sr = float(np.mean([e["success"] for e in episodes])) if episodes else 0.0
    zero_contam = (
        float(np.mean([e["contamination_count"] == 0 for e in episodes])) if episodes else 0.0
    )
    mean_ms = float(np.mean(all_latencies)) if all_latencies else 0.0
    p95_ms = float(np.percentile(all_latencies, 95)) if all_latencies else 0.0
    hz = 1000.0 / max(mean_ms, 1e-6)
    success_steps = [e["steps"] for e in episodes if e["success"]]
    mean_steps_to_success = float(np.mean(success_steps)) if success_steps else 0.0

    return {
        "perturb_mode": perturb_mode,
        "num_episodes": num_episodes,
        "success_rate": overall_sr,
        "zero_contamination_rate": zero_contam,
        "mean_steps_to_success": mean_steps_to_success,
        "per_task_success_rate": {
            prompt: (float(np.mean(vals)) if vals else 0.0) for prompt, vals in per_task.items()
        },
        "latency_mean_ms": mean_ms,
        "latency_p95_ms": p95_ms,
        "throughput_hz": hz,
        "episodes": episodes,
    }


def evaluate_counterfactual_grounding(
    runner: BasePolicyRunner,
    num_pairs: int = 20,
    base_seed: int = 2000,
    render_cameras: bool = True,
) -> Dict[str, Any]:
    """Benchmark 2: Identical initial visual scene evaluated under two contrasting prompts."""
    # Contrasting prompt pairs flip both target material AND target hopper (or either)
    contrast_pairs = [
        (CANONICAL_TASKS[0].prompt, CANONICAL_TASKS[3].prompt),  # grey->left vs red->right
        (CANONICAL_TASKS[1].prompt, CANONICAL_TASKS[2].prompt),  # grey->right vs red->left
        (CANONICAL_TASKS[0].prompt, CANONICAL_TASKS[1].prompt),  # grey->left vs grey->right
        (CANONICAL_TASKS[2].prompt, CANONICAL_TASKS[3].prompt),  # red->left vs red->right
    ]

    env = QuarryLoaderEnv(perturb_mode="clean", render_cameras=render_cameras)
    pair_results: List[Dict[str, Any]] = []

    try:
        for i in range(num_pairs):
            scene_seed = base_seed + i
            prompt_a, prompt_b = contrast_pairs[i % len(contrast_pairs)]

            res_a = run_episode(env, runner, seed=scene_seed, task_prompt=prompt_a, perturb_mode="clean")
            res_b = run_episode(env, runner, seed=scene_seed, task_prompt=prompt_b, perturb_mode="clean")

            both_success = bool(res_a["success"] and res_b["success"])
            pair_results.append(
                {
                    "scene_seed": scene_seed,
                    "prompt_a": prompt_a,
                    "prompt_b": prompt_b,
                    "success_a": res_a["success"],
                    "success_b": res_b["success"],
                    "prompt_switch_success": both_success,
                }
            )
    finally:
        env.close()

    switch_acc = (
        float(np.mean([p["prompt_switch_success"] for p in pair_results])) if pair_results else 0.0
    )
    sr_a = float(np.mean([p["success_a"] for p in pair_results])) if pair_results else 0.0
    sr_b = float(np.mean([p["success_b"] for p in pair_results])) if pair_results else 0.0

    return {
        "num_pairs": num_pairs,
        "prompt_switch_accuracy": switch_acc,
        "prompt_a_success_rate": sr_a,
        "prompt_b_success_rate": sr_b,
        "pairs": pair_results,
    }


def evaluate_perturbation_sweep(
    runner: BasePolicyRunner,
    episodes_per_mode: int = 20,
    base_seed: int = 3000,
    render_cameras: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Benchmark 4: Evaluate policy across clean, dust_haze, low_light, and cam_jitter."""
    sweep: Dict[str, Dict[str, Any]] = {}
    for idx, mode in enumerate(PERTURB_MODES):
        res = evaluate_standard_generalization(
            runner=runner,
            num_episodes=episodes_per_mode,
            base_seed=base_seed + idx * 100,
            perturb_mode=mode,
            render_cameras=render_cameras,
        )
        sweep[mode] = {
            "success_rate": res["success_rate"],
            "zero_contamination_rate": res["zero_contamination_rate"],
            "num_episodes": res["num_episodes"],
        }
    return sweep


def format_markdown_report(metrics: Dict[str, Any]) -> str:
    """Format benchmark and visual-robustness ablation results as a Markdown table."""
    lines: List[str] = []
    lines.append("# VLA Quarry Benchmark Results\n")

    # Summary Table
    lines.append("## 1. Overall Performance & Counterfactual Prompt Grounding\n")
    lines.append(
        "| Model | Standard Success (%) | Counterfactual Switch Acc (%) | "
        "Mean Latency (ms) | p95 Latency (ms) | Control Loop (Hz) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

    for model_name, data in metrics["models"].items():
        std = data["standard_generalization"]
        cf = data["counterfactual_grounding"]
        lines.append(
            f"| **{model_name}** | {std['success_rate']*100:.1f}% | "
            f"{cf['prompt_switch_accuracy']*100:.1f}% | "
            f"{std['latency_mean_ms']:.2f} | {std['latency_p95_ms']:.2f} | "
            f"{std['throughput_hz']:.1f} Hz |"
        )

    lines.append("\n## 2. Harsh-Environment Visual Robustness Ablation\n")
    header = "| Visual Condition | " + " | ".join(
        f"**{m}**" for m in metrics["models"].keys()
    )
    model_names = list(metrics["models"].keys())
    if len(model_names) == 2:
        header += " | **Delta (Aug - Base)** |"
        sep = "| :--- | " + " | ".join(":---:" for _ in model_names) + " | :---: |"
    else:
        header += " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in model_names) + " |"
    lines.append(header)
    lines.append(sep)

    for mode in PERTURB_MODES:
        row = f"| `{mode}` |"
        vals = []
        for m in model_names:
            sr = metrics["models"][m]["perturbation_sweep"][mode]["success_rate"] * 100.0
            vals.append(sr)
            row += f" {sr:.1f}% |"
        if len(vals) == 2:
            delta = vals[1] - vals[0]
            sign = "+" if delta >= 0 else ""
            row += f" {sign}{delta:.1f} pp |"
        lines.append(row)

    lines.append("\n## 3. Per-Task Generalization Breakdown (Clean)\n")
    lines.append(
        "| Task Instruction | " + " | ".join(f"**{m}**" for m in model_names) + " |"
    )
    lines.append("| :--- | " + " | ".join(":---:" for _ in model_names) + " |")
    for task in CANONICAL_TASKS:
        row = f"| `{task.prompt}` |"
        for m in model_names:
            sr = (
                metrics["models"][m]["standard_generalization"]["per_task_success_rate"][
                    task.prompt
                ]
                * 100.0
            )
            row += f" {sr:.1f}% |"
        lines.append(row)

    return "\n".join(lines) + "\n"


def plot_robustness_ablation(metrics: Dict[str, Any], output_path: Path) -> Path:
    """Generate a publication-style PNG chart of visual robustness & prompt grounding."""
    model_names = list(metrics["models"].keys())
    if not model_names:
        return output_path

    mode_labels = {
        "clean": "Clean",
        "dust_haze": "Dust Haze",
        "low_light": "Low Light",
        "cam_jitter": "Cam Jitter",
    }
    palette = ["#64748B", "#F59E0B", "#10B981", "#38BDF8"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.0, 5.0), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )
    fig.patch.set_facecolor("#0F172A")

    for ax in (ax1, ax2):
        ax.set_facecolor("#1E293B")
        ax.tick_params(colors="#E2E8F0", labelsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#475569")
        ax.spines["bottom"].set_color("#475569")
        ax.yaxis.grid(True, linestyle="--", alpha=0.25, color="#94A3B8")
        ax.set_axisbelow(True)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Success Rate (%)", color="#E2E8F0", fontsize=11, fontweight="bold")

    # Panel 1: Harsh-Environment Visual Robustness Sweep
    x1 = np.arange(len(PERTURB_MODES))
    n_models = len(model_names)
    bar_w = min(0.36, 0.72 / max(1, n_models))

    for m_idx, m_name in enumerate(model_names):
        vals = [
            metrics["models"][m_name]["perturbation_sweep"][mode]["success_rate"] * 100.0
            for mode in PERTURB_MODES
        ]
        offset = (m_idx - (n_models - 1) / 2.0) * bar_w
        bars = ax1.bar(
            x1 + offset,
            vals,
            width=bar_w * 0.92,
            label=m_name,
            color=palette[m_idx % len(palette)],
            edgecolor="#0F172A",
            linewidth=0.8,
        )
        for bar, val in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 2.2,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                color="#F8FAFC",
                fontsize=9.5,
                fontweight="bold",
            )

    # Annotate +pp gains when comparing 2 models (Baseline vs Augmented)
    if n_models == 2:
        m0, m1 = model_names[0], model_names[1]
        for idx, mode in enumerate(PERTURB_MODES):
            v0 = metrics["models"][m0]["perturbation_sweep"][mode]["success_rate"] * 100.0
            v1 = metrics["models"][m1]["perturbation_sweep"][mode]["success_rate"] * 100.0
            delta = v1 - v0
            if abs(delta) >= 0.5:
                sign = "+" if delta > 0 else ""
                badge_color = "#22C55E" if delta > 0 else "#EF4444"
                ax1.text(
                    x1[idx],
                    max(v0, v1) + 9.5,
                    f"{sign}{delta:.0f} pp",
                    ha="center",
                    va="bottom",
                    color=badge_color,
                    fontsize=9,
                    fontweight="bold",
                )

    ax1.set_xticks(x1)
    ax1.set_xticklabels([mode_labels[m] for m in PERTURB_MODES], fontweight="bold")
    ax1.set_title(
        "Harsh-Environment Visual Robustness Ablation",
        color="#F8FAFC",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax1.legend(
        facecolor="#0F172A", edgecolor="#475569", labelcolor="#F8FAFC", loc="upper right", fontsize=9.5
    )

    # Panel 2: Standard Generalization vs Counterfactual Prompt Switch Accuracy
    x2 = np.arange(2)
    for m_idx, m_name in enumerate(model_names):
        std_sr = metrics["models"][m_name]["standard_generalization"]["success_rate"] * 100.0
        cf_sr = metrics["models"][m_name]["counterfactual_grounding"]["prompt_switch_accuracy"] * 100.0
        hz = metrics["models"][m_name]["standard_generalization"]["throughput_hz"]
        vals = [std_sr, cf_sr]
        offset = (m_idx - (n_models - 1) / 2.0) * bar_w
        bars = ax2.bar(
            x2 + offset,
            vals,
            width=bar_w * 0.92,
            label=f"{m_name} ({hz:.1f} Hz)",
            color=palette[m_idx % len(palette)],
            edgecolor="#0F172A",
            linewidth=0.8,
        )
        for bar, val in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 2.2,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                color="#F8FAFC",
                fontsize=9.5,
                fontweight="bold",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Standard\nGeneralization", "Counterfactual\nPrompt Switch"], fontweight="bold")
    ax2.set_title(
        "Language Grounding & Control Throughput",
        color="#F8FAFC",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax2.legend(
        facecolor="#0F172A", edgecolor="#475569", labelcolor="#F8FAFC", loc="upper right", fontsize=9
    )

    fig.tight_layout(pad=1.6)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def run_full_benchmark(
    runners: List[BasePolicyRunner],
    output_dir: Path,
    std_episodes: int = 40,
    counterfactual_pairs: int = 20,
    sweep_episodes: int = 20,
    render_cameras: bool = True,
) -> Dict[str, Any]:
    """Run all 4 benchmark suites for one or more policies and save JSON + Markdown outputs."""
    results_dir = Path(output_dir) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics: Dict[str, Any] = {
        "config": {
            "std_episodes": std_episodes,
            "counterfactual_pairs": counterfactual_pairs,
            "sweep_episodes": sweep_episodes,
        },
        "models": {},
    }

    for runner in runners:
        print(f"\n[evaluate_vla] Evaluating '{runner.name}' ...")
        std_res = evaluate_standard_generalization(
            runner=runner,
            num_episodes=std_episodes,
            render_cameras=render_cameras,
        )
        print(
            f"  Standard Generalization: {std_res['success_rate']:.1%} "
            f"(mean_steps={std_res['mean_steps_to_success']:.1f}, "
            f"mean={std_res['latency_mean_ms']:.2f} ms, p95={std_res['latency_p95_ms']:.2f} ms, "
            f"{std_res['throughput_hz']:.1f} Hz)"
        )

        cf_res = evaluate_counterfactual_grounding(
            runner=runner,
            num_pairs=counterfactual_pairs,
            render_cameras=render_cameras,
        )
        print(f"  Counterfactual Prompt Switch Accuracy: {cf_res['prompt_switch_accuracy']:.1%}")

        sweep_res = evaluate_perturbation_sweep(
            runner=runner,
            episodes_per_mode=sweep_episodes,
            render_cameras=render_cameras,
        )
        sweep_str = ", ".join(f"{m}={v['success_rate']:.1%}" for m, v in sweep_res.items())
        print(f"  Perturbation Sweep: {sweep_str}")

        metrics["models"][runner.name] = {
            "standard_generalization": std_res,
            "counterfactual_grounding": cf_res,
            "perturbation_sweep": sweep_res,
        }

    md_report = format_markdown_report(metrics)
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (results_dir / "benchmark_table.md").write_text(md_report, encoding="utf-8")
    chart_path = plot_robustness_ablation(metrics, results_dir / "robustness_ablation.png")
    print(f"\n[evaluate_vla] Saved metrics -> {results_dir / 'metrics.json'}")
    print(f"[evaluate_vla] Saved Markdown table -> {results_dir / 'benchmark_table.md'}")
    print(f"[evaluate_vla] Saved ablation chart -> {chart_path}\n")
    print(md_report)
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run SmolVLA Quarry generalization, counterfactual, timing & robustness benchmarks."
    )
    parser.add_argument(
        "--policy-type",
        choices=("smolvla", "expert"),
        default="smolvla",
        help="Evaluate fine-tuned SmolVLA checkpoints or run CPU smoke benchmark with expert.",
    )
    parser.add_argument(
        "--baseline-checkpoint",
        type=Path,
        default=None,
        help="Path to baseline SmolVLA checkpoint directory.",
    )
    parser.add_argument(
        "--augmented-checkpoint",
        type=Path,
        default=None,
        help="Optional path to visually augmented SmolVLA checkpoint for ablation comparison.",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=None,
        help=(
            "Model-agnostic list of 'Label=Path' entries to benchmark side-by-side "
            "(auto-detects SmolVLA, ACT, or Diffusion from each checkpoint)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./outputs"),
        help="Output root directory (writes <output-dir>/results/metrics.json and benchmark_table.md).",
    )
    parser.add_argument("--std-episodes", type=int, default=40)
    parser.add_argument("--counterfactual-pairs", type=int, default=20)
    parser.add_argument("--sweep-episodes", type=int, default=20)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast smoke evaluation (4 standard episodes, 2 counterfactual pairs, 4 sweep eps).",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Optional eval-time override for SmolVLA action chunk horizon (e.g. 10 or 15 instead of 50).",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    std_eps = 4 if args.dry_run else args.std_episodes
    cf_pairs = 2 if args.dry_run else args.counterfactual_pairs
    sweep_eps = 4 if args.dry_run else args.sweep_episodes

    runners: List[BasePolicyRunner] = []
    render_cameras = True

    if args.policy_type == "expert":
        runners.append(ExpertPolicyRunner(name="Scripted Expert (Oracle)"))
        render_cameras = not args.dry_run
    else:
        if (
            args.baseline_checkpoint is None
            and args.augmented_checkpoint is None
            and not args.checkpoints
        ):
            raise ValueError(
                "Provide --checkpoints, --baseline-checkpoint, and/or --augmented-checkpoint."
            )
        if args.baseline_checkpoint is not None:
            runners.append(
                LeRobotPolicyRunner(
                    args.baseline_checkpoint,
                    name="SmolVLA Baseline",
                    device=args.device,
                    n_action_steps=args.n_action_steps,
                )
            )
        if args.augmented_checkpoint is not None:
            runners.append(
                LeRobotPolicyRunner(
                    args.augmented_checkpoint,
                    name="SmolVLA + Vision Aug",
                    device=args.device,
                    n_action_steps=args.n_action_steps,
                )
            )
        if args.checkpoints:
            for item in args.checkpoints:
                if "=" in item:
                    label, path_str = item.split("=", 1)
                else:
                    path_str = item
                    label = Path(path_str).parent.name
                runners.append(
                    LeRobotPolicyRunner(
                        Path(path_str),
                        name=label.strip(),
                        device=args.device,
                        n_action_steps=args.n_action_steps,
                    )
                )

    run_full_benchmark(
        runners=runners,
        output_dir=args.output_dir,
        std_episodes=std_eps,
        counterfactual_pairs=cf_pairs,
        sweep_episodes=sweep_eps,
        render_cameras=render_cameras,
    )


if __name__ == "__main__":
    main()
