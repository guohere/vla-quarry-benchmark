"""Local CPU unit & smoke tests for the v2 3D Perception, BEV Sensor Fusion & VLA Bridge."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.env.quarry_env import QuarryLoaderEnv
from src.env.sensors import BEVGridSpec
from src.perception.bev_fusion import (
    FUSION_MODES,
    MultitaskBEVLoss,
    QuarryBEVFusionNet,
    decode_bev_predictions,
)
from src.perception.bev_vla_bridge import (
    BEV_STATE_DIM,
    BEVPerceptionWrapper,
    collect_bev_vla_dataset,
    compose_4panel_frame,
)
from src.perception.dataset import (
    EVAL_WEATHER_CONDITIONS,
    QuarryPerceptionDataset,
    collect_perception_dataset,
)
from src.perception.export_edge import make_dummy_inputs, run_edge_benchmark
from src.perception.train_perception import (
    evaluate_mode_on_weather,
    format_perception_markdown,
    plot_perception_ablation,
    train_single_mode,
)


@pytest.mark.parametrize("mode", FUSION_MODES)
def test_all_five_bev_fusion_modes_forward_backward(mode: str) -> None:
    """Verify all 5 swappable BEV fusion modes share exact output contracts and train cleanly."""
    model = QuarryBEVFusionNet(mode=mode)
    criterion = MultitaskBEVLoss()
    inputs = make_dummy_inputs(torch.device("cpu"), torch.float32)

    occ_logits, hm_logits, box_reg, rel = model(*inputs)
    assert occ_logits.shape == (1, 7, 16, 64, 64)
    assert hm_logits.shape == (1, 5, 64, 64)
    assert box_reg.shape == (1, 5, 6, 64, 64)
    assert rel.shape == (1, 3, 64, 64)

    # Reliability weights must form a valid simplex across [cam, lidar, radar]
    rel_sum = rel.sum(dim=1)
    torch.testing.assert_close(rel_sum, torch.ones_like(rel_sum), atol=1e-5, rtol=1e-5)

    occ_gt = torch.randint(0, 7, (1, 16, 64, 64), dtype=torch.long)
    hm_gt = torch.zeros(1, 5, 64, 64)
    hm_gt[:, :, 32, 32] = 1.0
    reg_gt = torch.zeros(1, 5, 6, 64, 64)
    reg_mask = torch.zeros(1, 5, 64, 64)
    reg_mask[:, :, 32, 32] = 1.0

    loss_dict = criterion(occ_logits, hm_logits, box_reg, occ_gt, hm_gt, reg_gt, reg_mask)
    assert torch.isfinite(loss_dict["loss"])
    loss_dict["loss"].backward()

    pred = decode_bev_predictions(
        occ_logits[0].detach().numpy(),
        hm_logits[0].detach().numpy(),
        box_reg[0].detach().numpy(),
        BEVGridSpec(),
        rel[0].detach().numpy(),
    )
    assert pred["occupancy_3d"].shape == (16, 64, 64)
    assert pred["bev_semantic"].shape == (64, 64)
    assert pred["boxes_3d"].shape == (5, 8)


def test_perception_dataset_train_eval_and_report(tmp_path: Path) -> None:
    """Smoke-test perception dataset collection, 1-step training, 4-weather eval & plotting."""
    ds_dir = tmp_path / "perc_ds"
    manifest = collect_perception_dataset(
        output_dir=ds_dir,
        num_episodes=2,
        frame_stride=35,
        seed=12,
        swap_piles=True,
    )
    assert manifest["total_frames"] >= 4
    assert manifest["counts"]["train"] >= 2
    assert manifest["counts"]["test"] >= 2

    # Check DataLoader batch shapes
    ds = QuarryPerceptionDataset(ds_dir, split="train", weather_mode="mixed", modality_dropout_prob=0.2)
    batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False)))
    assert batch["overhead_rgb"].shape == (2, 3, 256, 256)
    assert batch["lidar_bev"].shape == (2, 14, 64, 64)
    assert batch["radar_bev"].shape == (2, 10, 64, 64)
    assert batch["occupancy_3d"].shape == (2, 16, 64, 64)
    assert batch["boxes_3d"].shape == (2, 5, 8)

    # Dry-run train & evaluate gated_fusion across all 4 weather regimes
    out_dir = tmp_path / "perc_out"
    ckpt_path, _ = train_single_mode(
        mode="gated_fusion",
        dataset_dir=ds_dir,
        output_dir=out_dir,
        epochs=1,
        batch_size=2,
        max_steps_per_epoch=1,
    )
    assert ckpt_path.exists()

    model = QuarryBEVFusionNet(mode="gated_fusion")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    eval_res = {}
    for w in EVAL_WEATHER_CONDITIONS:
        eval_res[w] = evaluate_mode_on_weather(
            model, ds_dir, split="test", weather_mode=w, batch_size=2, max_batches=1
        )
        assert 0.0 <= eval_res[w]["occ_miou_fg"] <= 100.0
        assert eval_res[w]["mean_loc_err_cm"] >= 0.0

    md = format_perception_markdown({"gated_fusion": eval_res})
    assert "Learned Cross-Modal Reliability Gate Shift" in md
    chart = plot_perception_ablation({"gated_fusion": eval_res}, out_dir / "ablation.png")
    assert chart.exists() and chart.stat().st_size > 5_000


def test_bev_vla_bridge_and_4panel_hud(tmp_path: Path) -> None:
    """Verify BEVPerceptionWrapper, 25-D BEV-VLA dataset collection, and 4-panel HUD frame."""
    env = QuarryLoaderEnv(control_hz=10, max_steps=100, render_cameras=True)
    try:
        env.reset(seed=9, options={"task": 0, "perturb_mode": "dense_dust"})
        wrapper = BEVPerceptionWrapper(env, mode="gated_fusion", device="cpu", use_fp16=False)
        vla_obs, pred, packet, perc_ms = wrapper.perceive_and_build_vla_obs(
            weather_mode="dense_dust", severity=1.0, rng=np.random.default_rng(7)
        )
        assert vla_obs["observation.images.overhead"].shape == (256, 256, 3)
        assert vla_obs["observation.images.cabin"].shape == (256, 256, 3)
        assert vla_obs["observation.state"].shape == (BEV_STATE_DIM,)
        assert perc_ms > 0.0

        overhead_clean = env.render_camera("overhead_cam", apply_perturbation=False)
        hud = compose_4panel_frame(
            cabin_rgb=packet["cameras"]["cabin"]["rgb"],
            overhead_clean_rgb=overhead_clean,
            packet=packet,
            pred=pred,
            prompt=env.current_prompt,
            step_idx=1,
            max_steps=100,
            success=False,
            weather_mode="dense_dust",
            perc_ms=perc_ms,
        )
        assert hud.ndim == 3 and hud.shape[2] == 3
        assert hud.shape[1] == 1064  # 4*256 + 5*8
    finally:
        env.close()

    # Smoke-test 1-episode 3D-BEV VLA dataset export
    summary = collect_bev_vla_dataset(
        perception_checkpoint=None,
        output_dir=tmp_path / "bev_vla",
        num_episodes=1,
        backend="local",
        use_videos=False,
    )
    assert summary["state_dim"] == BEV_STATE_DIM
    assert summary["total_frames"] > 10


def test_onnx_edge_export_smoke(tmp_path: Path) -> None:
    """Verify static-shape ONNX export (if onnx is installed) & PyTorch benchmark."""
    pytest.importorskip("onnx")
    report = run_edge_benchmark(
        checkpoint_path=None,
        mode="gated_fusion",
        output_dir=tmp_path / "edge",
        warmup=1,
        iters=2,
    )
    assert (tmp_path / "edge" / "bev_gated_fusion.onnx").exists()
    assert report["backends"]["pytorch_fp32"]["mean_ms"] > 0.0
    if "onnxruntime_cpu" in report["backends"]:
        assert report["backends"]["onnxruntime_cpu"]["occ_voxel_agreement_pct"] > 99.5


def test_centernet_focal_loss_amp_stability() -> None:
    """Regression test: confident FP16/BF16 heatmap logits must never produce NaN."""
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        hm_logits = torch.tensor([[[[20.0, -20.0, 0.0]]]], dtype=dtype, requires_grad=True)
        hm_target = torch.tensor([[[[1.0, 0.0, 0.5]]]], dtype=dtype)
        loss = MultitaskBEVLoss._centernet_focal_loss(hm_logits, hm_target)
        loss.backward()
        assert torch.isfinite(loss).all(), f"Non-finite focal loss for {dtype}"
        assert hm_logits.grad is not None and torch.isfinite(hm_logits.grad).all()


def test_feature_level_modality_dropout_and_dark_night_dust() -> None:
    """Verify feature-level dropout runs only in train mode and dust_low_light is actually dark."""
    from src.env.perturbations import apply_visual_perturbation

    bright = np.full((64, 64, 3), 180, dtype=np.uint8)
    night_dust = apply_visual_perturbation(bright, mode="dust_low_light", rng=np.random.default_rng(1))
    assert float(night_dust.mean()) < 65.0, f"dust_low_light should be dark, got mean={night_dust.mean():.1f}"

    model = QuarryBEVFusionNet(mode="gated_fusion", ego_camera_only=True, modality_dropout=1.0)
    inputs = make_dummy_inputs(torch.device("cpu"), torch.float32)

    # Eval mode must be deterministic (dropout disabled)
    model.eval()
    with torch.no_grad():
        out1 = model(*inputs)[0]
        out2 = model(*inputs)[0]
    torch.testing.assert_close(out1, out2)

    # Train mode runs cleanly with per-sample feature dropout
    model.train()
    occ_l, _, _, rel = model(*inputs)
    assert torch.isfinite(occ_l).all() and torch.isfinite(rel).all()


