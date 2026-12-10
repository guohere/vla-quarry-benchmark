"""Local CPU smoke tests for the VLA Quarry Benchmark pipeline.

Covers AGENTS.md verification standards:
1. Environment reset, action stepping, dual-camera RGB shapes (256, 256, 3), and perturbations.
2. Scripted expert policy achieving >95% task success across randomized test episodes.
3. Dataset export and SmolVLA-compatible batch loading (with and without vision augmentation).
4. Evaluation report formatting & HUD composition smoke checks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.collect_demos import collect_demonstrations
from src.data.scripted_expert import ScriptedQuarryExpert
from src.env.perturbations import PERTURB_MODES
from src.env.quarry_env import CANONICAL_TASKS, QuarryLoaderEnv
from src.eval.evaluate_vla import (
    ExpertPolicyRunner,
    format_markdown_report,
    run_full_benchmark,
)
from src.eval.render_demo import (
    CMP_H,
    CMP_W,
    DEFAULT_SCENARIOS,
    FRAME_H,
    FRAME_W,
    _compose_comparison_frame,
    _compose_hud_frame,
)
from src.policies.registry import (
    detect_arch_from_checkpoint,
    get_adapter,
    list_architectures,
)
from src.train.train_policy import parse_args_with_yaml
from src.train.train_smolvla import (
    CAMERA_RENAME_MAP,
    AugmentedQuarryDataset,
    LocalQuarryTorchDataset,
)


def test_env_reset_step_and_camera_shapes() -> None:
    """Verify env reset, stepping, observation shapes/dtypes, and all visual perturbations."""
    env = QuarryLoaderEnv(control_hz=10, max_steps=250, render_cameras=True)
    try:
        obs, info = env.reset(seed=7, options={"task": CANONICAL_TASKS[0].prompt})
        assert obs["observation.images.overhead"].shape == (256, 256, 3)
        assert obs["observation.images.overhead"].dtype == np.uint8
        assert obs["observation.images.cabin"].shape == (256, 256, 3)
        assert obs["observation.images.cabin"].dtype == np.uint8
        assert obs["observation.state"].shape == (10,)
        assert obs["observation.state"].dtype == np.float32
        assert obs["task"] == CANONICAL_TASKS[0].prompt
        assert info["success"] is False

        # Verify action normalization round-trip and stepping
        raw_home = env.HOME_QPOS.copy()
        norm = env.normalize_action(raw_home)
        assert norm.shape == (5,)
        assert np.all((norm >= -1.0) & (norm <= 1.0))
        np.testing.assert_allclose(env.unnormalize_action(norm), raw_home, atol=1e-5)

        next_obs, reward, terminated, truncated, step_info = env.step(norm)
        assert next_obs["observation.images.overhead"].shape == (256, 256, 3)
        assert next_obs["observation.images.cabin"].shape == (256, 256, 3)
        assert isinstance(reward, float)
        assert terminated is False
        assert truncated is False
        assert step_info["step"] == 1

        # Verify all 4 harsh-environment visual perturbation hooks
        clean_img = env.render_camera("overhead_cam", apply_perturbation=False)
        for mode in PERTURB_MODES:
            obs_m, _ = env.reset(seed=7, options={"task": 0, "perturb_mode": mode})
            img_m = obs_m["observation.images.overhead"]
            assert img_m.shape == (256, 256, 3)
            assert img_m.dtype == np.uint8
            if mode != "clean":
                assert not np.array_equal(img_m, clean_img), f"{mode} had no visual effect"
    finally:
        env.close()


def test_scripted_expert_exceeds_95_percent_success() -> None:
    """Verify scripted expert achieves >95% success across randomized initial layouts."""
    env = QuarryLoaderEnv(control_hz=10, max_steps=250, render_cameras=False)
    expert = ScriptedQuarryExpert()
    num_episodes = 8  # 2 randomized layouts per canonical task
    successes = 0

    try:
        for i in range(num_episodes):
            seed = 500 + i
            task_prompt = CANONICAL_TASKS[i % len(CANONICAL_TASKS)].prompt
            obs, _ = env.reset(seed=seed, options={"task": task_prompt})
            expert.reset(env, seed=seed)

            info = {}
            while not expert.is_done():
                action = expert.predict(obs)
                obs, _, _, truncated, info = env.step(action)
                if truncated:
                    break

            assert info["contamination_count"] == 0, f"Contamination on episode {i}: {info}"
            successes += int(info["success"])
    finally:
        env.close()

    success_rate = successes / num_episodes
    assert success_rate > 0.95, f"Expected >95% expert success, got {success_rate:.1%} ({successes}/{num_episodes})"


def test_dataset_export_and_smolvla_batch_compatibility(tmp_path: Path) -> None:
    """Verify dry-run dataset collection and SmolVLA-compatible DataLoader batching."""
    summary = collect_demonstrations(
        output_dir=tmp_path,
        repo_id="local/test-quarry",
        num_episodes=4,
        seed=42,
        backend="local",
        use_videos=False,
    )
    assert summary["saved_episodes"] == 4
    assert summary["total_frames"] > 100
    assert summary["expert_success_rate"] >= 0.95

    dataset_root = Path(summary["dataset_root"])
    base_ds = LocalQuarryTorchDataset(dataset_root, chunk_size=50)
    assert len(base_ds) == summary["total_frames"]

    # Check both baseline and visually augmented modes with SmolVLA camera remapping
    for augment in (False, True):
        wrapped = AugmentedQuarryDataset(
            base_ds, augment_vision=augment, rename_map=CAMERA_RENAME_MAP, seed=123
        )
        loader = DataLoader(wrapped, batch_size=2, shuffle=False, num_workers=0)
        batch = next(iter(loader))

        assert "observation.images.camera1" in batch
        assert "observation.images.camera2" in batch
        assert batch["observation.images.camera1"].shape == (2, 3, 256, 256)
        assert batch["observation.images.camera2"].shape == (2, 3, 256, 256)
        assert batch["observation.images.camera1"].dtype == torch.float32
        assert float(batch["observation.images.camera1"].min()) >= 0.0
        assert float(batch["observation.images.camera1"].max()) <= 1.0
        assert batch["observation.state"].shape == (2, 10)
        assert batch["action"].shape == (2, 50, 5)
        assert batch["action_is_pad"].shape == (2, 50)
        assert isinstance(batch["task"], list) and len(batch["task"]) == 2
        assert all(isinstance(t, str) and len(t) > 5 for t in batch["task"])


def test_eval_benchmark_and_hud_composition(tmp_path: Path) -> None:
    """Smoke-test evaluation suite output artifacts and split-screen HUD composition."""
    runner = ExpertPolicyRunner(name="Scripted Expert")
    metrics = run_full_benchmark(
        runners=[runner],
        output_dir=tmp_path,
        std_episodes=4,
        counterfactual_pairs=2,
        sweep_episodes=2,
        render_cameras=False,
    )
    assert (tmp_path / "results" / "metrics.json").exists()
    assert (tmp_path / "results" / "benchmark_table.md").exists()
    assert (tmp_path / "results" / "robustness_ablation.png").exists()
    md = format_markdown_report(metrics)
    assert "Harsh-Environment Visual Robustness Ablation" in md
    assert "Scripted Expert" in md

    # Verify HUD compositor outputs exact 1280x480 RGB uint8 frame
    dummy_img = np.zeros((256, 256, 3), dtype=np.uint8)
    frame = _compose_hud_frame(
        overhead_rgb=dummy_img,
        cabin_rgb=dummy_img,
        scenario=DEFAULT_SCENARIOS[0],
        model_label="SmolVLA Test",
        action=np.array([0.2, -0.5, 0.4, -0.3, 0.8], dtype=np.float32),
        latency_ms=18.5,
        step_idx=42,
        max_steps=250,
        status={"success": True, "target_in_target_hopper": 2, "contamination_count": 0},
    )
    assert frame.shape == (FRAME_H, FRAME_W, 3)
    assert frame.dtype == np.uint8

    # Verify side-by-side Before vs. After comparison frame outputs exact 1280x528 RGB uint8
    dummy_obs = {"observation.images.overhead": dummy_img, "observation.images.cabin": dummy_img}
    cmp_frame = _compose_comparison_frame(
        left_obs=dummy_obs,
        right_obs=dummy_obs,
        left_status={"success": False, "target_in_target_hopper": 0, "contamination_count": 0},
        right_status={"success": True, "target_in_target_hopper": 2, "contamination_count": 0},
        left_label="BEFORE: Baseline SmolVLA",
        right_label="AFTER: SmolVLA + Vision Aug",
        prompt=CANONICAL_TASKS[2].prompt,
        perturb_mode="dust_haze",
        seed=2027,
        step_idx=180,
        max_steps=250,
        left_done=True,
        right_done=True,
    )
    assert cmp_frame.shape == (CMP_H, CMP_W, 3)
    assert cmp_frame.dtype == np.uint8


def test_policy_registry_and_yaml_config_loading(tmp_path: Path) -> None:
    """Verify model-agnostic PolicyRegistry adapters, arch auto-detection, and YAML configs."""
    archs = list_architectures()
    assert set(archs) == {"smolvla", "act", "diffusion"}

    smol = get_adapter("smolvla")
    act = get_adapter("act")
    diff = get_adapter("diffusion")
    assert smol.supports_language is True
    assert act.supports_language is False
    assert diff.supports_language is False
    assert smol.rename_map == CAMERA_RENAME_MAP
    assert act.rename_map == {}

    # Auto-detect arch from saved quarry_meta.json or LeRobot config.json
    for arch in ("smolvla", "act", "diffusion"):
        d = tmp_path / f"ckpt_{arch}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "quarry_meta.json").write_text(f'{{"policy_arch": "{arch}"}}', encoding="utf-8")
        assert detect_arch_from_checkpoint(d) == arch

    # Verify YAML experiment configs load cleanly and CLI flags override YAML defaults
    repo_root = Path(__file__).resolve().parents[1]
    lora_cfg = repo_root / "configs" / "smolvla_lora_augmented.yaml"
    act_cfg = repo_root / "configs" / "act_baseline.yaml"
    assert lora_cfg.exists() and act_cfg.exists()

    parsed_lora = parse_args_with_yaml(argv=["--config", str(lora_cfg), "--steps", "2000"])
    assert parsed_lora.policy_arch == "smolvla"
    assert parsed_lora.use_lora is True
    assert parsed_lora.augment_vision is True
    assert parsed_lora.lora_r == 16
    assert parsed_lora.steps == 2000  # CLI flag overrides YAML default (10000)

    parsed_act = parse_args_with_yaml(argv=["--config", str(act_cfg)])
    assert parsed_act.policy_arch == "act"
    assert parsed_act.chunk_size == 50
