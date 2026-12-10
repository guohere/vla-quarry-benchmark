"""Backwards-compatible CLI wrapper around the model-agnostic ``train_policy`` trainer.

Preserves ``python -m src.train.train_smolvla ...`` and all existing imports while
gaining ``--policy-arch``, ``--config``, ``--use-lora``, and ``--wandb`` support.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from src.policies.registry import CAMERA_RENAME_MAP
from src.train.train_policy import (
    AugmentedQuarryDataset,
    LocalQuarryTorchDataset,
    _import_smolvla_components,
    build_arg_parser,
    main as _train_main,
    train_policy,
)


def train_smolvla(
    dataset_dir: Path,
    output_dir: Path,
    repo_id: str = "local/vla-quarry-benchmark",
    model_id: str = "lerobot/smolvla_base",
    run_name: Optional[str] = None,
    augment_vision: bool = False,
    use_lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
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
    """Fine-tune SmolVLA via the model-agnostic ``train_policy`` framework."""
    return train_policy(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        policy_arch="smolvla",
        repo_id=repo_id,
        model_id=model_id,
        run_name=run_name,
        augment_vision=augment_vision,
        use_lora=use_lora,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        batch_size=batch_size,
        steps=steps,
        lr=lr,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        grad_clip_norm=grad_clip_norm,
        save_every=save_every,
        log_every=log_every,
        num_workers=num_workers,
        precision=precision,
        seed=seed,
        resume_from_checkpoint=resume_from_checkpoint,
        hf_repo_id=hf_repo_id,
        hf_private=hf_private,
        resume_from_hf=resume_from_hf,
        use_wandb=use_wandb,
        wandb_project=wandb_project,
        wandb_entity=wandb_entity,
        dry_run=dry_run,
    )


def main() -> None:
    _train_main(default_arch="smolvla")


__all__ = [
    "AugmentedQuarryDataset",
    "CAMERA_RENAME_MAP",
    "LocalQuarryTorchDataset",
    "_import_smolvla_components",
    "build_arg_parser",
    "main",
    "train_policy",
    "train_smolvla",
]


if __name__ == "__main__":
    main()
