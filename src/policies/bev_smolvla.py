"""v3.0 End-to-End BEV-into-SmolVLA Architecture (Gate 1 + Gate 2).

Fuses learned metric 3D BEV features from our pretrained ``QuarryBEVFusionNet``
(cameras + 16-beam LiDAR + 77 GHz 4D Radar with Gate-1 per-cell sensor reliability)
directly into SmolVLA's Flow-Matching Action Expert via a **zero-initialized Gate 2**
cross-attention bridge (``BEVActionBridge``):

    2 cameras + prompt + 10-D state ──► SmolVLM2 (VLM: "WHAT") ─────────────────────┐
                                                                                    ▼
    2 cameras + LiDAR + 4D Radar ──► QuarryBEVFusionNet (Gate 1) ──► BEVTokenizer ──► [Gate 2: tanh(alpha)=0] ──► Action Expert ──► 5-DoF joints

Key design properties:
1. **Zero-Disturbance Initialization:** Gate 2 scalars (``attn_gate``, ``ffn_gate``) start
   at exact ``0.0`` so ``tanh(0) = 0`` -> step 0 is bit-for-bit identical to pretrained SmolVLA.
2. **Non-Invasive Action-Expert Hook:** Wraps ``policy.model.action_out_proj`` so BEV tokens
   condition every flow-matching denoising step without modifying SmolVLM2's pretrained weights
   or KV-cache layout.
3. **Zero GT Leakage Online:** ``BEVSmolVLARunner`` runs frozen ``QuarryBEVFusionNet`` live
   on synchronized sensors and injects the pooled ``(99, 8, 8)`` BEV feature + Gate-1 map
   directly into the Action Expert on every replan tick.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.env.quarry_env import QuarryLoaderEnv
from src.env.sensors import QuarrySensorSuite
from src.eval.evaluate_vla import LeRobotPolicyRunner
from src.perception.bev_fusion import QuarryBEVFusionNet
from src.perception.dataset import prepare_model_inputs_from_packet
from src.perception.export_edge import ONNX_INPUT_NAMES

BEV_FEATURE_CHANNELS = 99  # 96 BEV FPN backbone channels + 3 Gate-1 sensor reliability channels
BEV_POOLED_HW = 8  # Compact 8x8 pooled spatial grid (12.6 KB/frame in fp16)


def pool_bev_features(
    bev_feat: torch.Tensor,
    rel: torch.Tensor,
    out_hw: int = BEV_POOLED_HW,
) -> torch.Tensor:
    """Concatenate ``bev_feat (B, 96, H, W)`` + Gate-1 ``rel (B, 3, H, W)`` and pool to ``(B, 99, 8, 8)``."""
    fused = torch.cat([bev_feat.float(), rel.float()], dim=1)
    if fused.shape[-2] != out_hw or fused.shape[-1] != out_hw:
        fused = F.adaptive_avg_pool2d(fused, (out_hw, out_hw))
    return fused


class BEVTokenizer(nn.Module):
    """Converts a ``(B, 99, 8, 8)`` metric BEV + Gate-1 map into ``(B, 16, d_model)`` tokens."""

    def __init__(
        self,
        in_channels: int = BEV_FEATURE_CHANNELS,
        d_model: int = 720,
        hidden_channels: int = 192,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, hidden_channels),
            nn.SiLU(inplace=True),  # 8x8 -> 4x4 (16 spatial BEV tokens)
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(16, hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.proj = nn.Linear(hidden_channels, d_model)
        # Learnable 2D spatial positional embeddings for the 4x4 metric quarry grid
        self.pos_embed = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)

    def forward(self, bev_map: torch.Tensor) -> torch.Tensor:
        """Return ``(B, 16, d_model)`` BEV tokens."""
        x = self.conv(bev_map)  # (B, hidden, 4, 4)
        tokens = x.flatten(2).transpose(1, 2)  # (B, 16, hidden)
        return self.proj(tokens) + self.pos_embed


class BEVActionBridge(nn.Module):
    """Zero-initialized Gate-2 cross-attention bridge feeding 3D BEV tokens into the Action Expert."""

    def __init__(
        self,
        d_model: int,
        in_channels: int = BEV_FEATURE_CHANNELS,
        num_heads: int = 8,
        dropout: float = 0.0,
        init_gate: float = 0.0,
    ) -> None:
        super().__init__()
        # Pick largest divisor of d_model <= num_heads so any SmolVLA hidden dim works cleanly
        heads = num_heads
        while heads > 1 and (d_model % heads != 0):
            heads -= 1

        self.d_model = int(d_model)
        self.in_channels = int(in_channels)
        self.num_heads = int(heads)

        self.tokenizer = BEVTokenizer(in_channels=in_channels, d_model=d_model)
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(inplace=True),
            nn.Linear(d_model * 2, d_model),
        )

        # Gate 2: configurable initial opening (0.0 = exact identity, 0.1 = active gradient warmup)
        self.attn_gate = nn.Parameter(torch.full((1,), float(init_gate)))
        self.ffn_gate = nn.Parameter(torch.full((1,), float(init_gate)))

        # Ephemeral per-forward BEV context (not saved in state_dict)
        self._active_bev_map: Optional[torch.Tensor] = None
        self._cached_tokens: Optional[torch.Tensor] = None

    def set_context(self, bev_map: Optional[torch.Tensor]) -> None:
        """Set the ``(B, 99, 8, 8)`` BEV feature map for the upcoming forward/denoise call."""
        self._active_bev_map = bev_map
        self._cached_tokens = None

    def clear_context(self) -> None:
        self._active_bev_map = None
        self._cached_tokens = None

    def has_context(self) -> bool:
        return self._active_bev_map is not None

    def gate_values(self) -> Dict[str, float]:
        return {
            "attn_gate": float(torch.tanh(self.attn_gate).detach().cpu().item()),
            "ffn_gate": float(torch.tanh(self.ffn_gate).detach().cpu().item()),
        }

    def forward(self, suffix_out: torch.Tensor) -> torch.Tensor:
        """Condition Action Expert hidden states ``(B, T, d_model)`` on active BEV tokens."""
        if self._active_bev_map is None:
            return suffix_out

        orig_dtype = suffix_out.dtype
        # Compute in float32 for numerical stability under bf16/fp16 AMP
        x = suffix_out.float()
        if self._cached_tokens is None or self.training:
            bev = self._active_bev_map.to(device=x.device, dtype=torch.float32)
            tokens = self.tokenizer(bev)
            if not self.training:
                self._cached_tokens = tokens
        else:
            tokens = self._cached_tokens

        # Broadcast batch dim if needed (e.g. batch=1 inference)
        if tokens.shape[0] != x.shape[0]:
            tokens = tokens.expand(x.shape[0], -1, -1)

        kv = self.kv_norm(tokens)
        attn_out, _ = self.cross_attn(self.q_norm(x), kv, kv, need_weights=False)
        h = x + torch.tanh(self.attn_gate.float()) * attn_out
        h = h + torch.tanh(self.ffn_gate.float()) * self.ffn(self.ffn_norm(h))
        return h.to(dtype=orig_dtype)


class BEVGatedActionOutProj(nn.Module):
    """Drop-in wrapper around ``SmolVLA.model.action_out_proj`` injecting ``BEVActionBridge``."""

    def __init__(self, orig_proj: nn.Module, bridge: BEVActionBridge) -> None:
        super().__init__()
        self.orig_proj = orig_proj
        self.bridge = bridge

    @property
    def in_features(self) -> int:
        return int(getattr(self.orig_proj, "in_features", self.bridge.d_model))

    @property
    def out_features(self) -> int:
        return int(getattr(self.orig_proj, "out_features", 5))

    @property
    def weight(self) -> torch.Tensor:
        return self.orig_proj.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return getattr(self.orig_proj, "bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bridge(x)
        return self.orig_proj(h)


def attach_bev_bridge(
    policy: nn.Module,
    in_channels: int = BEV_FEATURE_CHANNELS,
    num_heads: int = 8,
    dropout: float = 0.0,
    init_gate: float = 0.0,
) -> BEVActionBridge:
    """Attach a ``BEVActionBridge`` onto ``policy.model.action_out_proj``.

    Returns the attached ``BEVActionBridge`` module. Idempotent if already attached.
    """
    model_core = getattr(policy, "model", policy)
    if not hasattr(model_core, "action_out_proj"):
        raise AttributeError(
            "Expected policy.model.action_out_proj (SmolVLA Flow-Matching Action Expert)."
        )
    existing = model_core.action_out_proj
    if isinstance(existing, BEVGatedActionOutProj):
        return existing.bridge

    d_model = int(existing.in_features)
    bridge = BEVActionBridge(
        d_model=d_model,
        in_channels=in_channels,
        num_heads=num_heads,
        dropout=dropout,
        init_gate=init_gate,
    )
    ref_param = next(existing.parameters(), None)
    if ref_param is not None:
        bridge = bridge.to(device=ref_param.device, dtype=torch.float32)

    model_core.action_out_proj = BEVGatedActionOutProj(existing, bridge)
    return bridge


def save_bev_bridge(
    bridge: BEVActionBridge,
    checkpoint_dir: Path | str,
    bev_checkpoint_ref: Optional[str] = None,
) -> Path:
    """Save ``BEVActionBridge`` weights and config inside ``checkpoint_dir/bev_bridge.pt``."""
    out_path = Path(checkpoint_dir) / "bev_bridge.pt"
    payload = {
        "d_model": bridge.d_model,
        "in_channels": bridge.in_channels,
        "num_heads": bridge.num_heads,
        "gate_values": bridge.gate_values(),
        "bev_checkpoint_ref": bev_checkpoint_ref,
        "state_dict": {k: v.detach().cpu() for k, v in bridge.state_dict().items()},
    }
    torch.save(payload, out_path)
    return out_path


def load_bev_bridge(
    policy: nn.Module,
    checkpoint_dir: Path | str,
    device: Optional[torch.device | str] = None,
) -> BEVActionBridge:
    """Load ``checkpoint_dir/bev_bridge.pt`` and attach it to ``policy``."""
    bridge_path = Path(checkpoint_dir) / "bev_bridge.pt"
    if not bridge_path.exists():
        raise FileNotFoundError(f"Missing BEV bridge weights: {bridge_path}")
    ckpt = torch.load(bridge_path, map_location=device or "cpu", weights_only=True)
    bridge = attach_bev_bridge(
        policy,
        in_channels=int(ckpt.get("in_channels", BEV_FEATURE_CHANNELS)),
        num_heads=int(ckpt.get("num_heads", 8)),
    )
    bridge.load_state_dict(ckpt["state_dict"])
    if device is not None:
        bridge.to(device)
    bridge.eval()
    return bridge


def save_smolvla_with_bridge_compatible(
    policy: nn.Module,
    checkpoint_dir: Path | str,
    bridge: BEVActionBridge,
    bev_checkpoint_ref: Optional[str] = None,
) -> None:
    """Save SmolVLA weights cleanly (unwrapping ``action_out_proj`` temporarily) + ``bev_bridge.pt``.

    Unwrapping during ``save_pretrained`` ensures ``model.safetensors`` keeps standard LeRobot
    key names (``model.action_out_proj.weight``) so ``from_pretrained`` always loads cleanly!
    """
    model_core = getattr(policy, "model", policy)
    wrapped = model_core.action_out_proj
    is_wrapped = isinstance(wrapped, BEVGatedActionOutProj)
    if is_wrapped:
        model_core.action_out_proj = wrapped.orig_proj
    try:
        policy.save_pretrained(str(checkpoint_dir))
    finally:
        if is_wrapped:
            model_core.action_out_proj = wrapped
    save_bev_bridge(bridge, checkpoint_dir, bev_checkpoint_ref=bev_checkpoint_ref)


class BEVSmolVLARunner(LeRobotPolicyRunner):
    """Live closed-loop runner for v3.0 BEV-into-SmolVLA (Gate 1 + Gate 2, zero GT leakage).

    Runs frozen ``QuarryBEVFusionNet`` online on synchronized sensors (RGB + 16-beam LiDAR +
    77 GHz 4D Radar) to inject ``(1, 99, 8, 8)`` BEV features directly into SmolVLA's Action
    Expert on every replan step.
    """

    def __init__(
        self,
        checkpoint_path: Path | str,
        bev_checkpoint: Path | str,
        name: Optional[str] = None,
        device: Optional[str] = None,
        n_action_steps: Optional[int] = None,
        weather_mode: str = "clean",
        disable_bev_context: bool = False,
    ) -> None:
        super().__init__(
            checkpoint_path=checkpoint_path,
            name=name or "BEV-SmolVLA (Gate1+Gate2)",
            device=device,
            n_action_steps=n_action_steps,
            policy_arch="smolvla",
        )
        self.bridge = load_bev_bridge(self.policy, self.checkpoint_path, device=self.device)
        self.weather_mode = str(weather_mode)
        self.disable_bev_context = bool(disable_bev_context)

        # Load frozen v2.2 QuarryBEVFusionNet (Gate 1)
        bev_ckpt = torch.load(bev_checkpoint, map_location=self.device, weights_only=True)
        mode = str(bev_ckpt.get("mode", "gated_fusion"))
        self.ego_camera_only = bool(bev_ckpt.get("ego_camera_only", False))
        self.bev_model = (
            QuarryBEVFusionNet(mode=mode, ego_camera_only=self.ego_camera_only)
            .to(self.device)
            .eval()
        )
        self.bev_model.load_state_dict(bev_ckpt["model_state_dict"])
        for p in self.bev_model.parameters():
            p.requires_grad_(False)

        self._env: Optional[QuarryLoaderEnv] = None
        self._suite: Optional[QuarrySensorSuite] = None
        self._rng = np.random.default_rng(0)
        self._step_count = 0
        self.last_bev_latency_ms = 0.0
        gates = self.bridge.gate_values()
        print(
            f"[BEVSmolVLARunner] Loaded Gate-2 bridge (attn_gate={gates['attn_gate']:+.3f}, "
            f"ffn_gate={gates['ffn_gate']:+.3f}, bev_context={'OFF' if self.disable_bev_context else 'ON'}) "
            f"+ frozen BEV ({mode}, ego_only={self.ego_camera_only})"
        )

    def reset(self, env: QuarryLoaderEnv, seed: int) -> None:
        super().reset(env, seed)
        self._env = env
        self.weather_mode = str(getattr(env, "perturb_mode", self.weather_mode))
        if self._suite is None or self._suite.model is not env.model:
            self._suite = QuarrySensorSuite(env.model)
        self._rng = np.random.default_rng(seed + 7717)
        self._step_count = 0
        self.bridge.clear_context()

    def _needs_bev_refresh(self) -> bool:
        """Refresh BEV context whenever SmolVLA's action chunk queue is empty (1/n_action_steps)."""
        q = getattr(self.policy, "_queues", None)
        if isinstance(q, dict) and "action" in q:
            return len(q["action"]) == 0
        return True

    @torch.inference_mode()
    def predict(self, obs: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        if self.disable_bev_context:
            self.bridge.clear_context()
            self.last_bev_latency_ms = 0.0
        elif self._env is not None and self._suite is not None and self._needs_bev_refresh():
            t_b0 = time.perf_counter()
            packet = self._suite.capture(
                self._env,
                weather_mode=self.weather_mode,
                severity=1.0,
                rng=self._rng,
                include_depth=False,
                include_gt=False,
            )
            inputs_t = prepare_model_inputs_from_packet(
                packet, self._suite.grid, ego_camera_only=self.ego_camera_only
            )
            args = tuple(inputs_t[k].to(self.device, non_blocking=True) for k in ONNX_INPUT_NAMES)
            bev_feat, _, _, _, rel = self.bev_model.extract_bev_features(*args)
            bev_map = pool_bev_features(bev_feat, rel, out_hw=BEV_POOLED_HW)
            self.bridge.set_context(bev_map)
            self.last_bev_latency_ms = (time.perf_counter() - t_b0) * 1000.0

        self._step_count += 1
        action, vla_ms = super().predict(obs)
        return action, vla_ms + (self.last_bev_latency_ms if self._step_count == 1 else 0.0)
