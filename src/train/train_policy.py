"""Model-agnostic training framework for robot policies (SmolVLA, ACT, Diffusion).

Features:
- Swaps policy families via ``--policy-arch {smolvla,act,diffusion}`` or YAML ``--config``
  without modifying the training loop, augmentation wrapper, or checkpoint manager.
- Selective PEFT/LoRA support (``--use-lora``) attaching low-rank adapters to the VLM/backbone
  while keeping continuous action heads full-rank, plus zero-overhead ``merge_and_unload()``
  checkpoint export for evaluation.
- Optional Weights & Biases (``--wandb``) experiment tracking + JSONL metrics logging.
- Crash-resilient checkpointing every ``--save-every`` steps + Hugging Face Hub auto-sync
  (``--hf-repo-id``, ``--resume-from-hf``).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from src.env.perturbations import apply_training_augmentation
from src.policies.registry import (
    CAMERA_RENAME_MAP,
    PolicyAdapter,
    count_parameters,
    get_adapter,
    list_architectures,
)


def _import_lerobot_dataset():
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        return LeRobotDataset
    except ImportError:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # type: ignore

        return LeRobotDataset


def _import_smolvla_components():
    """Backwards-compatible import helper used by SmolVLA tooling and tests."""
    LeRobotDataset = _import_lerobot_dataset()
    try:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    except ImportError:
        from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # type: ignore

    make_pre_post = None
    try:
        from lerobot.policies.factory import make_pre_post_processors

        make_pre_post = make_pre_post_processors
    except ImportError:
        make_pre_post = None

    return LeRobotDataset, SmolVLAPolicy, make_pre_post


class LocalQuarryTorchDataset(Dataset):
    """Lightweight PyTorch Dataset reader for ``LocalQuarryDatasetWriter`` exports.

    Used for local CPU dry-runs and unit tests when ``lerobot`` is not installed.
    Produces identical tensor keys, shapes, and dtypes as ``LeRobotDataset``.
    """

    def __init__(self, root: Path, chunk_size: int = 50) -> None:
        self.root = Path(root)
        self.chunk_size = int(chunk_size)
        self.info = json.loads((self.root / "meta" / "info.json").read_text(encoding="utf-8"))
        self.stats = json.loads((self.root / "meta" / "stats.json").read_text(encoding="utf-8"))
        self.episodes_meta = json.loads(
            (self.root / "meta" / "episodes.json").read_text(encoding="utf-8")
        )
        self.fps = int(self.info.get("fps", 10))
        self._episodes: List[Dict[str, Any]] = []
        self._index: List[Tuple[int, int]] = []

        for ep_idx, meta in enumerate(self.episodes_meta):
            npz = np.load(self.root / "episodes" / meta["file"], allow_pickle=False)
            ep_data = {
                "overhead": npz["overhead"],
                "cabin": npz["cabin"],
                "state": npz["state"],
                "action": npz["action"],
                "task": str(npz["task"].item()),
            }
            self._episodes.append(ep_data)
            for t in range(len(ep_data["state"])):
                self._index.append((ep_idx, t))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ep_idx, t = self._index[idx]
        ep = self._episodes[ep_idx]
        ep_len = len(ep["state"])

        actions = np.zeros((self.chunk_size, ep["action"].shape[-1]), dtype=np.float32)
        is_pad = np.ones((self.chunk_size,), dtype=bool)
        end = min(ep_len, t + self.chunk_size)
        valid = end - t
        actions[:valid] = ep["action"][t:end]
        if valid < self.chunk_size:
            actions[valid:] = ep["action"][ep_len - 1]
        is_pad[:valid] = False

        overhead = torch.from_numpy(ep["overhead"][t]).permute(2, 0, 1).float() / 255.0
        cabin = torch.from_numpy(ep["cabin"][t]).permute(2, 0, 1).float() / 255.0

        return {
            "observation.images.overhead": overhead,
            "observation.images.cabin": cabin,
            "observation.state": torch.from_numpy(ep["state"][t]).float(),
            "action": torch.from_numpy(actions).float(),
            "action_is_pad": torch.from_numpy(is_pad),
            "task": ep["task"],
        }


def _augment_chw_tensor(img_tensor: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Apply harsh-environment quarry augmentations to a CHW or TCHW float [0, 1] tensor."""
    if img_tensor.ndim == 4:
        frames = [_augment_chw_tensor(img_tensor[i], rng) for i in range(img_tensor.shape[0])]
        return torch.stack(frames, dim=0)

    hwc = (img_tensor.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(
        np.uint8
    )
    aug_hwc = apply_training_augmentation(hwc, rng=rng)
    return torch.from_numpy(aug_hwc).permute(2, 0, 1).float().div_(255.0)


class AugmentedQuarryDataset(Dataset):
    """Wraps a LeRobotDataset (or local fallback) with vision augmentation and key renaming."""

    def __init__(
        self,
        base_dataset: Dataset,
        augment_vision: bool = False,
        rename_map: Optional[Dict[str, str]] = None,
        seed: int = 42,
    ) -> None:
        self.base_dataset = base_dataset
        self.augment_vision = bool(augment_vision)
        self.rename_map = dict(rename_map) if rename_map is not None else dict(CAMERA_RENAME_MAP)
        self._base_seed = int(seed)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = dict(self.base_dataset[idx])
        if self.augment_vision:
            worker_seed = (
                self._base_seed + idx * 7919 + int(torch.randint(0, 1_000_000, (1,)).item())
            )
            rng = np.random.default_rng(worker_seed)
            for key in ("observation.images.overhead", "observation.images.cabin"):
                if key in sample and isinstance(sample[key], torch.Tensor):
                    sample[key] = _augment_chw_tensor(sample[key], rng)

        for src_key, dst_key in self.rename_map.items():
            if src_key in sample and dst_key not in sample:
                sample[dst_key] = sample.pop(src_key)

        return sample


def _move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


def _save_checkpoint(
    ckpt_dir: Path,
    policy: Any,
    adapter: PolicyAdapter,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    step: int,
    loss_val: float,
    meta: Dict[str, Any],
    preprocessor: Any = None,
    postprocessor: Any = None,
    use_lora: bool = False,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Export a merged, zero-overhead inference checkpoint when LoRA is active
    export_policy = adapter.export_merged_policy(policy) if use_lora else policy
    export_policy.save_pretrained(ckpt_dir)

    if preprocessor is not None and hasattr(preprocessor, "save_pretrained"):
        preprocessor.save_pretrained(ckpt_dir)
    if postprocessor is not None and hasattr(postprocessor, "save_pretrained"):
        postprocessor.save_pretrained(ckpt_dir)

    torch.save(
        {
            "step": step,
            "loss": loss_val,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        },
        ckpt_dir / "training_state.pt",
    )
    (ckpt_dir / "quarry_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _sync_checkpoint_to_hf(
    local_dir: Path,
    hf_repo_id: str,
    path_in_repo: str,
    step: int,
    private: bool = False,
) -> None:
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=hf_repo_id, repo_type="model", exist_ok=True, private=private)
        api.upload_folder(
            folder_path=str(local_dir),
            repo_id=hf_repo_id,
            repo_type="model",
            path_in_repo=path_in_repo,
            commit_message=f"Checkpoint {path_in_repo} at step {step}",
        )
        print(f"[train_policy] Synced checkpoint -> hf://{hf_repo_id}/{path_in_repo}")
    except Exception as exc:
        print(f"[WARN] Hugging Face Hub upload failed at step {step} (continuing locally): {exc}")


def _download_resume_from_hf(hf_repo_id: str, run_label: str, dest_dir: Path) -> Optional[Path]:
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=hf_repo_id,
            repo_type="model",
            allow_patterns=[f"{run_label}/latest/**"],
            local_dir=str(dest_dir),
        )
        candidate = dest_dir / run_label / "latest"
        if (candidate / "training_state.pt").exists():
            print(
                f"[train_policy] Downloaded resume checkpoint from hf://{hf_repo_id}/{run_label}/latest"
            )
            return candidate
    except Exception as exc:
        print(f"[WARN] Could not download resume checkpoint from hf://{hf_repo_id}: {exc}")
    return None


def _init_wandb(
    enabled: bool,
    project: str,
    run_name: str,
    config: Dict[str, Any],
    entity: Optional[str] = None,
) -> Any:
    if not enabled:
        return None
    try:
        import wandb

        return wandb.init(project=project, entity=entity, name=run_name, config=config)
    except ImportError:
        print("[WARN] --wandb enabled but `wandb` is not installed; falling back to JSONL logs.")
        return None
    except Exception as exc:
        print(f"[WARN] Could not initialize W&B ({exc}); continuing with JSONL logs.")
        return None


def _cosine_lr_lambda(
    step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.01
) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def _run_local_dry_run_check(
    dataset_root: Path,
    output_dir: Path,
    adapter: PolicyAdapter,
    augment_vision: bool,
    batch_size: int,
    seed: int,
) -> Dict[str, Any]:
    """Verify dataset schema, adapter key remapping, and augmentation without lerobot installed."""
    ds_base = LocalQuarryTorchDataset(dataset_root, chunk_size=50)
    ds = AugmentedQuarryDataset(
        ds_base, augment_vision=augment_vision, rename_map=adapter.rename_map, seed=seed
    )
    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True, num_workers=0)
    batch = next(iter(loader))

    img_keys = [k for k in batch.keys() if k.startswith("observation.images.")]
    summary = {
        "mode": "local_dry_run_schema_check",
        "policy_arch": adapter.arch,
        "dataset_size": len(ds),
        "augment_vision": augment_vision,
        "batch_keys": sorted(list(batch.keys())),
        "image_shapes": {k: list(batch[k].shape) for k in img_keys},
        "state_shape": list(batch["observation.state"].shape),
        "action_shape": list(batch["action"].shape),
        "sample_task": batch["task"][0] if isinstance(batch["task"], list) else str(batch["task"]),
    }
    out_path = output_dir / "dry_run_train_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_policy:{adapter.arch}] Local schema dry-run passed:", json.dumps(summary, indent=2))
    return summary


def load_yaml_config(config_path: Path | str) -> Dict[str, Any]:
    """Load an experiment YAML config and normalize hyphenated keys to underscores."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    return {str(k).replace("-", "_"): v for k, v in raw.items()}


def train_policy(
    dataset_dir: Path,
    output_dir: Path,
    policy_arch: str = "smolvla",
    repo_id: str = "local/vla-quarry-benchmark",
    model_id: Optional[str] = None,
    run_name: Optional[str] = None,
    augment_vision: bool = False,
    use_lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    chunk_size: Optional[int] = None,
    n_action_steps: Optional[int] = None,
    batch_size: int = 32,
    steps: int = 15000,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    warmup_steps: int = 500,
    grad_clip_norm: float = 10.0,
    save_every: int = 2500,
    log_every: int = 50,
    num_workers: int = 4,
    precision: str = "bf16",
    seed: int = 42,
    resume_from_checkpoint: Optional[Path] = None,
    hf_repo_id: Optional[str] = None,
    hf_private: bool = False,
    resume_from_hf: bool = False,
    use_wandb: bool = False,
    wandb_project: str = "vla-quarry-benchmark",
    wandb_entity: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Model-agnostic fine-tuning/training loop for SmolVLA, ACT, or Diffusion Policy."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    adapter = get_adapter(policy_arch)
    resolved_model_id = model_id if model_id is not None else adapter.default_model_id

    dataset_root = Path(dataset_dir)
    if (dataset_root / "dataset").exists() and not (dataset_root / "meta").exists():
        dataset_root = dataset_root / "dataset"

    suffix_parts = [adapter.arch]
    if use_lora:
        suffix_parts.append(f"lora_r{lora_r}")
    suffix_parts.append("augmented" if augment_vision else "baseline")
    run_label = run_name or "_".join(suffix_parts)
    run_dir = Path(output_dir) / "checkpoints" / run_label
    run_dir.mkdir(parents=True, exist_ok=True)

    if resume_from_checkpoint is None and resume_from_hf and hf_repo_id:
        resume_from_checkpoint = _download_resume_from_hf(
            hf_repo_id=hf_repo_id,
            run_label=run_label,
            dest_dir=Path(output_dir) / "hf_cache",
        )

    try:
        LeRobotDataset = _import_lerobot_dataset()
    except ImportError as exc:
        if dry_run and (dataset_root / "episodes").exists():
            return _run_local_dry_run_check(
                dataset_root=dataset_root,
                output_dir=run_dir,
                adapter=adapter,
                augment_vision=augment_vision,
                batch_size=min(batch_size, 4),
                seed=seed,
            )
        raise ImportError(
            "lerobot[smolvla,dataset] is required for training. "
            "Install with: pip install 'lerobot[smolvla,dataset]'"
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and precision in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and precision == "fp16"))

    # Probe dataset metadata first (needed by ACT/Diffusion for feature shapes & by all for fps/stats)
    meta_probe = LeRobotDataset(repo_id=repo_id, root=dataset_root)
    fps = int(getattr(meta_probe, "fps", 10))
    dataset_meta = getattr(meta_probe, "meta", None)
    dataset_stats = getattr(dataset_meta, "stats", None)

    print(
        f"[train_policy] Building arch='{adapter.arch}' "
        f"(model_id={resolved_model_id}, resume={resume_from_checkpoint}, device={device})"
    )
    policy = adapter.build_policy(
        model_id=resolved_model_id,
        dataset_meta=dataset_meta,
        resume_from=resume_from_checkpoint,
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
    )

    peft_stats: Dict[str, Any] = count_parameters(policy)
    if use_lora:
        policy, peft_stats = adapter.apply_lora(
            policy, r=lora_r, alpha=lora_alpha, dropout=lora_dropout
        )
        print(
            f"[train_policy:{run_label}] Applied selective LoRA ({peft_stats['lora_scope']}): "
            f"{peft_stats['trainable_params']:,} / {peft_stats['total_params']:,} trainable "
            f"({peft_stats['trainable_pct']:.2f}%)"
        )
    else:
        print(
            f"[train_policy:{run_label}] Full fine-tuning: "
            f"{peft_stats['trainable_params']:,} / {peft_stats['total_params']:,} trainable "
            f"({peft_stats['trainable_pct']:.2f}%)"
        )

    # Always keep float32 master weights (with bf16/fp16 AMP autocast) for stable continuation fine-tuning
    policy.float().to(device)
    policy.train()

    delta_ts = adapter.get_delta_timestamps(policy.config, fps=fps)
    base_dataset = (
        LeRobotDataset(repo_id=repo_id, root=dataset_root, delta_timestamps=delta_ts)
        if delta_ts
        else meta_probe
    )

    load_source = str(resume_from_checkpoint) if resume_from_checkpoint is not None else resolved_model_id
    preprocessor, postprocessor = adapter.build_processors(
        policy=policy,
        dataset_stats=dataset_stats,
        load_source=load_source,
        device=str(device),
    )

    train_dataset = AugmentedQuarryDataset(
        base_dataset=base_dataset,
        augment_vision=augment_vision,
        rename_map=adapter.rename_map,
        seed=seed,
    )

    eff_steps = 2 if dry_run else int(steps)
    eff_batch = min(4, batch_size) if dry_run else int(batch_size)
    eff_workers = 0 if (dry_run or device.type == "cpu") else int(num_workers)

    loader = DataLoader(
        train_dataset,
        batch_size=eff_batch,
        shuffle=True,
        num_workers=eff_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=len(train_dataset) >= eff_batch,
    )

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_lr_lambda(s, warmup_steps=warmup_steps, total_steps=eff_steps),
    )

    start_step = 0
    if resume_from_checkpoint is not None and not use_lora:
        state_file = Path(resume_from_checkpoint) / "training_state.pt"
        if state_file.exists():
            ckpt_state = torch.load(state_file, map_location=device)
            optimizer.load_state_dict(ckpt_state["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt_state["scheduler_state_dict"])
            start_step = int(ckpt_state["step"])
            print(f"[train_policy:{run_label}] Resumed optimizer & scheduler at step {start_step}")

    meta = {
        "run_name": run_label,
        "policy_arch": adapter.arch,
        "supports_language": adapter.supports_language,
        "model_id": resolved_model_id,
        "repo_id": repo_id,
        "dataset_root": str(dataset_root),
        "augment_vision": augment_vision,
        "use_lora": use_lora,
        "peft_stats": peft_stats,
        "camera_rename_map": adapter.rename_map,
        "batch_size": eff_batch,
        "total_steps": eff_steps,
        "lr": lr,
        "precision": precision,
        "fps": fps,
    }

    wb_run = _init_wandb(
        enabled=(use_wandb and not dry_run),
        project=wandb_project,
        entity=wandb_entity,
        run_name=run_label,
        config=meta,
    )

    log_file = run_dir / "train_log.jsonl"
    data_iter = iter(loader)
    t0 = time.perf_counter()
    running_loss = 0.0
    logged_steps = 0
    last_loss = 0.0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    try:
        for step in range(start_step + 1, eff_steps + 1):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            batch = _move_batch_to_device(batch, device)
            if preprocessor is not None:
                batch = preprocessor(batch)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = policy.forward(batch)
                loss = out[0] if isinstance(out, tuple) else out

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip_norm)
                optimizer.step()

            scheduler.step()

            last_loss = float(loss.detach().item())
            running_loss += last_loss
            logged_steps += 1

            if step % log_every == 0 or step == eff_steps or dry_run:
                avg_loss = running_loss / max(1, logged_steps)
                elapsed = time.perf_counter() - t0
                current_lr = float(scheduler.get_last_lr()[0])
                peak_vram_gb = (
                    round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
                    if device.type == "cuda"
                    else 0.0
                )
                record = {
                    "step": step,
                    "loss": avg_loss,
                    "lr": current_lr,
                    "peak_vram_gb": peak_vram_gb,
                    "elapsed_sec": round(elapsed, 2),
                }
                with log_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record) + "\n")
                if wb_run is not None:
                    wb_run.log(record, step=step)
                print(
                    f"[train_policy:{run_label}] step {step}/{eff_steps} | "
                    f"loss={avg_loss:.4f} | lr={current_lr:.2e} | "
                    f"vram={peak_vram_gb:.2f}GB | elapsed={elapsed:.1f}s"
                )
                running_loss = 0.0
                logged_steps = 0

            if not dry_run and (step % save_every == 0 or step == eff_steps):
                step_dir = run_dir / f"step_{step:06d}"
                latest_dir = run_dir / "latest"
                for target_dir in (step_dir, latest_dir):
                    _save_checkpoint(
                        ckpt_dir=target_dir,
                        policy=policy,
                        adapter=adapter,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        step=step,
                        loss_val=last_loss,
                        meta={**meta, "step": step},
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                        use_lora=use_lora,
                    )
                print(f"[train_policy:{run_label}] Saved checkpoint -> {step_dir}")
                if hf_repo_id:
                    _sync_checkpoint_to_hf(
                        local_dir=latest_dir,
                        hf_repo_id=hf_repo_id,
                        path_in_repo=f"{run_label}/latest",
                        step=step,
                        private=hf_private,
                    )
    finally:
        if wb_run is not None:
            wb_run.finish()

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
        if device.type == "cuda"
        else 0.0
    )
    summary = {
        **meta,
        "final_step": eff_steps,
        "final_loss": last_loss,
        "peak_vram_gb": peak_vram_gb,
        "checkpoint_dir": str(run_dir / "latest"),
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_arg_parser(default_arch: str = "smolvla") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Model-agnostic trainer for SmolVLA, ACT, and Diffusion policies on the Quarry dataset."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML experiment config (CLI flags override YAML defaults).",
    )
    parser.add_argument(
        "--policy-arch",
        choices=list_architectures(),
        default=default_arch,
        help="Policy architecture from PolicyRegistry (smolvla, act, diffusion).",
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("./outputs/dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"))
    parser.add_argument("--repo-id", type=str, default="local/vla-quarry-benchmark")
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--augment-vision",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable harsh-environment visual domain augmentation during training.",
    )
    parser.add_argument(
        "--use-lora",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply selective PEFT/LoRA adapters while keeping action/state heads full-rank.",
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--n-action-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=2500)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None)
    parser.add_argument("--hf-repo-id", type=str, default=None)
    parser.add_argument("--hf-private", action="store_true")
    parser.add_argument("--resume-from-hf", action="store_true")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging.")
    parser.add_argument("--wandb-project", type=str, default="vla-quarry-benchmark")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def parse_args_with_yaml(default_arch: str = "smolvla", argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI args with optional YAML config defaults (explicit CLI flags win)."""
    parser = build_arg_parser(default_arch=default_arch)
    pre_args, _ = parser.parse_known_args(argv)
    if pre_args.config is not None:
        yaml_defaults = load_yaml_config(pre_args.config)
        # Convert string paths to Path for path-typed arguments
        for path_key in ("dataset_dir", "output_dir", "resume_from_checkpoint"):
            if path_key in yaml_defaults and yaml_defaults[path_key] is not None:
                yaml_defaults[path_key] = Path(yaml_defaults[path_key])
        parser.set_defaults(**yaml_defaults)
    return parser.parse_args(argv)


def main(default_arch: str = "smolvla") -> None:
    args = parse_args_with_yaml(default_arch=default_arch)
    train_policy(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        policy_arch=args.policy_arch,
        repo_id=args.repo_id,
        model_id=args.model_id,
        run_name=args.run_name,
        augment_vision=args.augment_vision,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        chunk_size=args.chunk_size,
        n_action_steps=args.n_action_steps,
        batch_size=args.batch_size,
        steps=args.steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        save_every=args.save_every,
        log_every=args.log_every,
        num_workers=args.num_workers,
        precision=args.precision,
        seed=args.seed,
        resume_from_checkpoint=args.resume_from_checkpoint,
        hf_repo_id=args.hf_repo_id,
        hf_private=args.hf_private,
        resume_from_hf=args.resume_from_hf,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
