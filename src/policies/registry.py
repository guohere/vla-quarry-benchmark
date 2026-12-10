"""Model-agnostic Policy Registry bridging canonical quarry data with multiple robot policies.

Supported policy families (swappable via ``--policy-arch`` without touching the trainer or evaluator):
- ``smolvla``   : Pretrained Hugging Face SmolVLA (450M VLM + flow-matching action expert)
- ``act``       : Action Chunking with Transformers (CVAE imitation baseline, non-language)
- ``diffusion`` : Diffusion Policy (conditional UNet denoising over multi-step obs history)

Each adapter encapsulates the 4 architecture-specific boundaries:
1. Input key remapping (e.g. ``overhead -> camera1`` for SmolVLA)
2. Temporal chunk windows (``delta_timestamps``)
3. Pre/post-processing pipeline initialization
4. Selective PEFT / LoRA injection (attaching low-rank adapters to the VLM/backbone while
   keeping continuous action-head / state projections full-rank) + zero-overhead merge export.
"""

from __future__ import annotations

import copy
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

# Pretrained SmolVLA expects camera1/camera2/camera3 keys
CAMERA_RENAME_MAP: Dict[str, str] = {
    "observation.images.overhead": "observation.images.camera1",
    "observation.images.cabin": "observation.images.camera2",
}


def _get_make_pre_post():
    try:
        from lerobot.policies.factory import make_pre_post_processors

        return make_pre_post_processors
    except ImportError:
        return None


def _extract_policy_features(dataset_meta: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Derive ``(input_features, output_features)`` from LeRobotDatasetMetadata."""
    from lerobot.configs.types import FeatureType
    from lerobot.datasets.utils import dataset_to_policy_features

    raw_features = dataset_meta.features if hasattr(dataset_meta, "features") else dataset_meta
    features = dataset_to_policy_features(raw_features)
    output_features = {k: ft for k, ft in features.items() if ft.type is FeatureType.ACTION}
    input_features = {k: ft for k, ft in features.items() if k not in output_features}
    return input_features, output_features


def _discover_matching_linear_suffixes(
    module: nn.Module, preferred_suffixes: Tuple[str, ...]
) -> List[str]:
    """Find leaf ``nn.Linear`` layer name suffixes present inside ``module``."""
    present_suffixes = set()
    for name, mod in module.named_modules():
        if isinstance(mod, nn.Linear):
            present_suffixes.add(name.split(".")[-1])
    matched = [s for s in preferred_suffixes if s in present_suffixes]
    return matched


def count_parameters(module: nn.Module) -> Dict[str, Any]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    pct = 100.0 * trainable / max(1, total)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_pct": round(pct, 3),
    }


class PolicyAdapter(ABC):
    """Base contract for pluggable robot policies in the quarry benchmark."""

    arch: str = "base"
    default_model_id: Optional[str] = None
    supports_language: bool = False
    rename_map: Dict[str, str] = {}
    lora_target_modules: Tuple[str, ...] = ()
    lora_keep_full_rank_keywords: Tuple[str, ...] = ()

    @abstractmethod
    def build_policy(
        self,
        model_id: Optional[str] = None,
        dataset_meta: Any = None,
        resume_from: Optional[Path] = None,
        chunk_size: Optional[int] = None,
        n_action_steps: Optional[int] = None,
    ) -> nn.Module:
        """Instantiate or load a policy for training."""

    @abstractmethod
    def load_policy(
        self,
        checkpoint_path: Path,
        n_action_steps: Optional[int] = None,
    ) -> nn.Module:
        """Load a trained policy checkpoint for closed-loop evaluation."""

    def get_delta_timestamps(self, policy_config: Any, fps: int) -> Dict[str, List[float]]:
        """Return ``LeRobotDataset`` delta_timestamps matching this policy's horizon."""
        delta_ts: Dict[str, List[float]] = {}
        act_indices = getattr(policy_config, "action_delta_indices", None)
        if act_indices is not None:
            delta_ts["action"] = [float(i) / fps for i in act_indices]

        obs_indices = getattr(policy_config, "observation_delta_indices", None)
        if obs_indices is not None:
            obs_ts = [float(i) / fps for i in obs_indices]
            for key in (
                "observation.state",
                "observation.images.overhead",
                "observation.images.cabin",
            ):
                delta_ts[key] = obs_ts
        return delta_ts

    def remap_stats(self, dataset_stats: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not isinstance(dataset_stats, dict):
            return dataset_stats
        return {self.rename_map.get(k, k): v for k, v in dataset_stats.items()}

    def build_processors(
        self,
        policy: nn.Module,
        dataset_stats: Optional[Dict[str, Any]] = None,
        load_source: Optional[str] = None,
        device: Optional[str] = None,
    ) -> Tuple[Any, Any]:
        make_pre_post = _get_make_pre_post()
        if make_pre_post is None:
            return None, None
        mapped_stats = self.remap_stats(dataset_stats)
        overrides = {"device_processor": {"device": device}} if device else None

        kwargs: Dict[str, Any] = {"dataset_stats": mapped_stats}
        if load_source is not None and self.default_model_id is not None:
            kwargs["pretrained_path"] = load_source
        if overrides is not None:
            kwargs["preprocessor_overrides"] = overrides

        try:
            return make_pre_post(policy.config, **kwargs)
        except TypeError:
            kwargs.pop("preprocessor_overrides", None)
            try:
                return make_pre_post(policy.config, **kwargs)
            except TypeError:
                kwargs.pop("pretrained_path", None)
                return make_pre_post(policy.config, **kwargs)

    def _get_lora_submodule(self, policy: nn.Module) -> Tuple[Optional[nn.Module], Optional[str]]:
        """Optional hook to attach LoRA only to a specific backbone submodule (e.g. VLM)."""
        return None, None

    def apply_lora(
        self,
        policy: nn.Module,
        r: int = 16,
        alpha: int = 32,
        dropout: float = 0.05,
    ) -> Tuple[nn.Module, Dict[str, Any]]:
        """Attach PEFT LoRA adapters while preserving full-rank training on action/state heads."""
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError(
                "peft is required for --use-lora. Install with: pip install 'peft>=0.13.0'"
            ) from exc

        submod, attr_path = self._get_lora_submodule(policy)
        target_root = submod if submod is not None else policy

        matched_targets = _discover_matching_linear_suffixes(target_root, self.lora_target_modules)
        if not matched_targets:
            raise RuntimeError(
                f"None of LoRA target_modules={self.lora_target_modules} were found in "
                f"{self.arch} policy."
            )

        lora_cfg = LoraConfig(
            r=int(r),
            lora_alpha=int(alpha),
            lora_dropout=float(dropout),
            bias="none",
            target_modules=matched_targets,
        )

        if submod is not None and attr_path is not None:
            # Wrap ONLY the backbone (e.g. VLM), keeping the continuous action expert full-rank!
            wrapped_submod = get_peft_model(submod, lora_cfg)
            parent = policy
            parts = attr_path.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], wrapped_submod)
            # Ensure action head / projections outside the VLM stay trainable
            for name, param in policy.named_parameters():
                if any(kw in name for kw in self.lora_keep_full_rank_keywords):
                    param.requires_grad = True
            policy._peft_submodule_path = attr_path  # type: ignore[attr-defined]
        else:
            # Whole-policy LoRA with full-rank action/state heads
            policy = get_peft_model(policy, lora_cfg)
            for name, param in policy.named_parameters():
                if any(kw in name for kw in self.lora_keep_full_rank_keywords):
                    param.requires_grad = True
            policy._peft_submodule_path = None  # type: ignore[attr-defined]

        stats = {
            **count_parameters(policy),
            "lora_r": int(r),
            "lora_alpha": int(alpha),
            "lora_dropout": float(dropout),
            "lora_target_modules": matched_targets,
            "lora_scope": attr_path or "full_policy",
        }
        return policy, stats

    def export_merged_policy(self, policy: nn.Module) -> nn.Module:
        """Return a merged, inference-ready policy copy with zero runtime LoRA overhead."""
        sub_path = getattr(policy, "_peft_submodule_path", None)
        if sub_path is not None:
            merged_copy = copy.deepcopy(policy)
            parent = merged_copy
            parts = sub_path.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            peft_sub = getattr(parent, parts[-1])
            if hasattr(peft_sub, "merge_and_unload"):
                setattr(parent, parts[-1], peft_sub.merge_and_unload())
            return merged_copy
        if hasattr(policy, "merge_and_unload"):
            return copy.deepcopy(policy).merge_and_unload()
        return policy


class SmolVLAAdapter(PolicyAdapter):
    """Adapter for Hugging Face LeRobot SmolVLA (450M VLM + Flow-Matching Action Expert)."""

    arch = "smolvla"
    default_model_id = "lerobot/smolvla_base"
    supports_language = True
    rename_map = dict(CAMERA_RENAME_MAP)
    lora_target_modules = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    lora_keep_full_rank_keywords = (
        "lm_expert",
        "action_in_proj",
        "action_out_proj",
        "action_time_mlp",
        "state_proj",
    )

    @staticmethod
    def _import_policy_cls():
        try:
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

            return SmolVLAPolicy
        except ImportError:
            from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # type: ignore

            return SmolVLAPolicy

    def _get_lora_submodule(self, policy: nn.Module) -> Tuple[Optional[nn.Module], Optional[str]]:
        # Selectively attach LoRA to the VLM backbone so the Flow-Matching Action Expert stays full-rank
        for path in ("model.vlm_with_expert.vlm", "vlm_with_expert.vlm"):
            cur: Any = policy
            ok = True
            for attr in path.split("."):
                if hasattr(cur, attr):
                    cur = getattr(cur, attr)
                else:
                    ok = False
                    break
            if ok and isinstance(cur, nn.Module):
                return cur, path
        return None, None

    def build_policy(
        self,
        model_id: Optional[str] = None,
        dataset_meta: Any = None,
        resume_from: Optional[Path] = None,
        chunk_size: Optional[int] = None,
        n_action_steps: Optional[int] = None,
    ) -> nn.Module:
        SmolVLAPolicy = self._import_policy_cls()
        source = str(resume_from) if resume_from is not None else (model_id or self.default_model_id)
        policy = SmolVLAPolicy.from_pretrained(source)
        if hasattr(policy.config, "empty_cameras"):
            policy.config.empty_cameras = max(1, int(getattr(policy.config, "empty_cameras", 0)))
        if dataset_meta is not None and hasattr(policy.config, "input_features"):
            raw_feats = getattr(dataset_meta, "features", None)
            if isinstance(raw_feats, dict) and "observation.state" in raw_feats:
                ds_state_shape = tuple(raw_feats["observation.state"]["shape"])
                if "observation.state" in policy.config.input_features:
                    policy.config.input_features["observation.state"].shape = ds_state_shape
        if n_action_steps is not None and hasattr(policy.config, "n_action_steps"):
            policy.config.n_action_steps = int(n_action_steps)
        return policy

    def load_policy(
        self,
        checkpoint_path: Path,
        n_action_steps: Optional[int] = None,
    ) -> nn.Module:
        SmolVLAPolicy = self._import_policy_cls()
        policy = SmolVLAPolicy.from_pretrained(str(checkpoint_path))
        if n_action_steps is not None and hasattr(policy.config, "n_action_steps"):
            policy.config.n_action_steps = int(n_action_steps)
        return policy


class ACTAdapter(PolicyAdapter):
    """Adapter for LeRobot ACT (Action Chunking with Transformers, non-language baseline)."""

    arch = "act"
    default_model_id = None
    supports_language = False
    rename_map = {}
    lora_target_modules = ("linear1", "linear2", "out_proj")
    lora_keep_full_rank_keywords = ("action_head", "encoder_robot_state_input_proj")

    @staticmethod
    def _import_classes():
        try:
            from lerobot.policies.act.configuration_act import ACTConfig
            from lerobot.policies.act.modeling_act import ACTPolicy

            return ACTConfig, ACTPolicy
        except ImportError:
            from lerobot.common.policies.act.configuration_act import ACTConfig  # type: ignore
            from lerobot.common.policies.act.modeling_act import ACTPolicy  # type: ignore

            return ACTConfig, ACTPolicy

    def build_policy(
        self,
        model_id: Optional[str] = None,
        dataset_meta: Any = None,
        resume_from: Optional[Path] = None,
        chunk_size: Optional[int] = None,
        n_action_steps: Optional[int] = None,
    ) -> nn.Module:
        ACTConfig, ACTPolicy = self._import_classes()
        if resume_from is not None:
            return ACTPolicy.from_pretrained(str(resume_from))
        if model_id is not None and model_id != "lerobot/smolvla_base":
            return ACTPolicy.from_pretrained(model_id)

        input_features, output_features = _extract_policy_features(dataset_meta)
        eff_chunk = int(chunk_size) if chunk_size is not None else 50
        eff_n_act = int(n_action_steps) if n_action_steps is not None else eff_chunk
        cfg = ACTConfig(
            input_features=input_features,
            output_features=output_features,
            chunk_size=eff_chunk,
            n_action_steps=eff_n_act,
        )
        return ACTPolicy(cfg)

    def load_policy(
        self,
        checkpoint_path: Path,
        n_action_steps: Optional[int] = None,
    ) -> nn.Module:
        _, ACTPolicy = self._import_classes()
        policy = ACTPolicy.from_pretrained(str(checkpoint_path))
        if n_action_steps is not None and hasattr(policy.config, "n_action_steps"):
            policy.config.n_action_steps = int(n_action_steps)
        return policy


class DiffusionAdapter(PolicyAdapter):
    """Adapter for LeRobot Diffusion Policy (conditional UNet denoising over obs history)."""

    arch = "diffusion"
    default_model_id = None
    supports_language = False
    rename_map = {}
    lora_target_modules = ("to_q", "to_k", "to_v", "to_out")
    lora_keep_full_rank_keywords = ("final_conv", "obs_encoder")

    @staticmethod
    def _import_classes():
        try:
            from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
            from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

            return DiffusionConfig, DiffusionPolicy
        except ImportError:
            from lerobot.common.policies.diffusion.configuration_diffusion import (  # type: ignore
                DiffusionConfig,
            )
            from lerobot.common.policies.diffusion.modeling_diffusion import (  # type: ignore
                DiffusionPolicy,
            )

            return DiffusionConfig, DiffusionPolicy

    def build_policy(
        self,
        model_id: Optional[str] = None,
        dataset_meta: Any = None,
        resume_from: Optional[Path] = None,
        chunk_size: Optional[int] = None,
        n_action_steps: Optional[int] = None,
    ) -> nn.Module:
        DiffusionConfig, DiffusionPolicy = self._import_classes()
        if resume_from is not None:
            return DiffusionPolicy.from_pretrained(str(resume_from))
        if model_id is not None and model_id != "lerobot/smolvla_base":
            return DiffusionPolicy.from_pretrained(model_id)

        input_features, output_features = _extract_policy_features(dataset_meta)
        horizon = int(chunk_size) if chunk_size is not None else 16
        eff_n_act = int(n_action_steps) if n_action_steps is not None else 8
        cfg = DiffusionConfig(
            input_features=input_features,
            output_features=output_features,
            n_obs_steps=2,
            horizon=horizon,
            n_action_steps=eff_n_act,
        )
        return DiffusionPolicy(cfg)

    def load_policy(
        self,
        checkpoint_path: Path,
        n_action_steps: Optional[int] = None,
    ) -> nn.Module:
        _, DiffusionPolicy = self._import_classes()
        policy = DiffusionPolicy.from_pretrained(str(checkpoint_path))
        if n_action_steps is not None and hasattr(policy.config, "n_action_steps"):
            policy.config.n_action_steps = int(n_action_steps)
        return policy


_POLICY_REGISTRY: Dict[str, type[PolicyAdapter]] = {
    "smolvla": SmolVLAAdapter,
    "act": ACTAdapter,
    "diffusion": DiffusionAdapter,
}


def list_architectures() -> Tuple[str, ...]:
    return tuple(_POLICY_REGISTRY.keys())


def get_adapter(arch: str) -> PolicyAdapter:
    key = arch.strip().lower()
    if key not in _POLICY_REGISTRY:
        raise ValueError(
            f"Unknown policy_arch={arch!r}. Supported architectures: {list_architectures()}"
        )
    return _POLICY_REGISTRY[key]()


def detect_arch_from_checkpoint(checkpoint_path: Path | str) -> str:
    """Auto-detect policy architecture from ``quarry_meta.json`` or LeRobot ``config.json``."""
    ckpt = Path(checkpoint_path)
    meta_file = ckpt / "quarry_meta.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if "policy_arch" in meta and meta["policy_arch"] in _POLICY_REGISTRY:
            return str(meta["policy_arch"])

    cfg_file = ckpt / "config.json"
    if cfg_file.exists():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        cfg_type = str(cfg.get("type", "")).lower()
        if cfg_type in _POLICY_REGISTRY:
            return cfg_type

    return "smolvla"
