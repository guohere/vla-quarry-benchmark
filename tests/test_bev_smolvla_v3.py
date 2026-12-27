"""Unit tests for v3.0 BEV-into-SmolVLA (Gate 1 + Gate 2) and 50% anti-shortcut side-swapping."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from src.data.collect_bev_vla_v3 import collect_bev_vla_v3_dataset
from src.env.quarry_env import QuarryLoaderEnv
from src.perception.bev_fusion import QuarryBEVFusionNet
from src.policies.bev_smolvla import (
    BEV_FEATURE_CHANNELS,
    BEV_POOLED_HW,
    BEVGatedActionOutProj,
    attach_bev_bridge,
    load_bev_bridge,
    pool_bev_features,
    save_bev_bridge,
)
from src.train.train_bev_smolvla import MmapBEVVLADataset


class _MockSmolVLA(nn.Module):
    """Minimal SmolVLA Action Expert mock exposing ``model.action_out_proj``."""

    def __init__(self, d_model: int = 128, action_dim: int = 5) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.action_out_proj = nn.Linear(d_model, action_dim)

    def forward(self, suffix_out: torch.Tensor) -> torch.Tensor:
        return self.model.action_out_proj(suffix_out)


def test_swap_piles_randomizes_sides_and_tracks_nominal_xy() -> None:
    """Verify swap_piles='random' genuinely shuffles grey_rock & red_ore across left (+Y) / right (-Y)."""
    env = QuarryLoaderEnv(control_hz=10, max_steps=50, render_cameras=False)
    try:
        swapped_flags = []
        for s in range(20):
            _, info = env.reset(seed=7000 + s * 13, options={"task": s % 4, "swap_piles": "random"})
            swapped_flags.append(bool(info["piles_swapped"]))
            grey_y = float(env.get_pile_center("grey_rock")[1])
            red_y = float(env.get_pile_center("red_ore")[1])
            if env.piles_swapped:
                assert grey_y < 0.0 and red_y > 0.0
                assert float(env.get_nominal_pile_xy("grey_rock")[1]) < 0.0
            else:
                assert grey_y > 0.0 and red_y < 0.0
                assert float(env.get_nominal_pile_xy("grey_rock")[1]) > 0.0
        # Expect a genuine mix of swapped & unswapped scenes
        assert 4 <= sum(swapped_flags) <= 16, f"Unexpected swap balance: {sum(swapped_flags)}/20"
    finally:
        env.close()


def test_gate2_zero_init_identity_gradient_flow_and_roundtrip(tmp_path: Path) -> None:
    """Verify Gate 2 starts at exact identity, learns gradients cleanly, and saves/loads bit-for-bit."""
    torch.manual_seed(0)
    policy = _MockSmolVLA(d_model=128, action_dim=5)
    suffix = torch.randn(2, 50, 128)
    bev_map = torch.randn(2, BEV_FEATURE_CHANNELS, BEV_POOLED_HW, BEV_POOLED_HW)

    with torch.no_grad():
        base_out = policy(suffix).clone()

    bridge = attach_bev_bridge(policy, in_channels=BEV_FEATURE_CHANNELS, num_heads=8)
    assert isinstance(policy.model.action_out_proj, BEVGatedActionOutProj)
    assert bridge.gate_values() == {"attn_gate": 0.0, "ffn_gate": 0.0}

    # Step 0 must be bit-for-bit identical to unwrapped SmolVLA!
    bridge.set_context(bev_map)
    with torch.no_grad():
        step0_out = policy(suffix)
    assert torch.allclose(base_out, step0_out, atol=1e-6)

    # Verify gradient flows through Gate 2 & BEVTokenizer and opens the gate
    opt = torch.optim.AdamW(bridge.parameters(), lr=1e-2)
    target = torch.randn_like(base_out)
    for _ in range(3):
        opt.zero_grad()
        bridge.set_context(bev_map)
        loss = nn.functional.mse_loss(policy(suffix), target)
        loss.backward()
        opt.step()
    gates = bridge.gate_values()
    assert abs(gates["attn_gate"]) > 1e-4 or abs(gates["ffn_gate"]) > 1e-4

    # Save & reload into a fresh mock policy
    save_bev_bridge(bridge, tmp_path)
    policy2 = _MockSmolVLA(d_model=128, action_dim=5)
    policy2.model.action_out_proj.load_state_dict(policy.model.action_out_proj.orig_proj.state_dict())
    bridge2 = load_bev_bridge(policy2, tmp_path)
    bridge.eval()
    bridge2.eval()
    bridge.set_context(bev_map)
    bridge2.set_context(bev_map)
    with torch.no_grad():
        assert torch.allclose(policy(suffix), policy2(suffix), atol=1e-5)


def test_bev_extract_features_and_v3_mmap_collector(tmp_path: Path) -> None:
    """Verify QuarryBEVFusionNet.extract_bev_features + v3 collector + MmapBEVVLADataset end-to-end."""
    net = QuarryBEVFusionNet(mode="gated_fusion", ego_camera_only=False).eval()
    b = 1
    bev_feat, occ, hm, reg, rel = net.extract_bev_features(
        torch.zeros(b, 3, 256, 256),
        torch.zeros(b, 3, 256, 256),
        torch.zeros(b, 8, 64, 64, 2),
        torch.ones(b, 8, 64, 64),
        torch.zeros(b, 8, 64, 64, 2),
        torch.ones(b, 8, 64, 64),
        torch.zeros(b, 14, 64, 64),
        torch.zeros(b, 10, 64, 64),
    )
    assert bev_feat.shape == (1, 96, 64, 64)
    assert rel.shape == (1, 3, 64, 64)
    pooled = pool_bev_features(bev_feat, rel)
    assert pooled.shape == (1, BEV_FEATURE_CHANNELS, BEV_POOLED_HW, BEV_POOLED_HW)

    # Dry-run collect 1 Cycle-1 + 1 cleanup episode locally on CPU
    manifest = collect_bev_vla_v3_dataset(
        output_dir=tmp_path,
        bev_checkpoint=None,
        num_cycle1_episodes=1,
        num_cleanup_episodes=1,
        swap_piles=True,
        seed=404,
        bev_stride=15,
        device="cpu",
    )
    assert manifest["num_episodes"] == 2
    assert manifest["total_frames"] > 40

    ds = MmapBEVVLADataset(tmp_path, chunk_size=50)
    assert len(ds) == manifest["total_frames"]
    sample = ds[0]
    assert sample["observation.images.overhead"].shape == (3, 256, 256)
    assert sample["observation.images.cabin"].shape == (3, 256, 256)
    assert sample["observation.state"].shape == (10,)
    assert sample["action"].shape == (50, 5)
    assert sample["action_is_pad"].shape == (50,)
    assert sample["bev_map"].shape == (BEV_FEATURE_CHANNELS, BEV_POOLED_HW, BEV_POOLED_HW)
    assert isinstance(sample["task"], str) and len(sample["task"]) > 5


def test_init_gate_active_bev_ablation_and_swapped_split_report() -> None:
    """Verify init_gate=0.1 produces active BEV ON vs OFF delta and swapped_split markdown."""
    from src.eval.evaluate_vla import ExpertPolicyRunner
    from src.eval.multi_cycle_eval import (
        OracleSystem2Supervisor,
        evaluate_configuration,
        format_stage1_markdown,
    )

    torch.manual_seed(7)
    policy = _MockSmolVLA(d_model=128, action_dim=5)
    suffix = torch.randn(2, 10, 128)
    bev_map = torch.randn(2, BEV_FEATURE_CHANNELS, BEV_POOLED_HW, BEV_POOLED_HW)

    bridge = attach_bev_bridge(policy, in_channels=BEV_FEATURE_CHANNELS, num_heads=8, init_gate=0.1)
    assert abs(bridge.gate_values()["attn_gate"] - float(np.tanh(0.1))) < 1e-4

    bridge.clear_context()
    with torch.no_grad():
        out_off = policy(suffix).clone()
    bridge.set_context(bev_map)
    with torch.no_grad():
        out_on = policy(suffix).clone()
    assert float((out_on - out_off).abs().max()) > 1e-4

    # Verify automatic Normal vs. Side-Swapped split table in multi_cycle_eval
    summary = evaluate_configuration(
        label="Expert Swapped Split Check",
        runner=ExpertPolicyRunner(),
        supervisor=OracleSystem2Supervisor(),
        num_episodes=4,
        seed=5000,
        max_cycles=1,
        max_steps_per_cycle=10,
        render_cameras=False,
        swap_piles=True,
    )
    sp = summary["swapped_split"]
    assert sp is not None
    assert sp["normal"]["count"] + sp["swapped"]["count"] == 4
    md = format_stage1_markdown([summary])
    assert "Normal vs. Side-Swapped Episode Split" in md
