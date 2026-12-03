"""Fine-tune Hugging Face LeRobot SmolVLA (lerobot/smolvla_base) on the Quarry dataset.

Features:
- Maps dual quarry cameras (overhead, cabin) to SmolVLA's multi-camera inputs.
- Supports ``--augment-vision`` vs ``--no-augment-vision`` for harsh-environment ablation.
- Crash-resilient checkpointing every ``--save-every`` steps (default 2,500) directly to
  ``--output-dir`` with full ``--resume-from-checkpoint`` support for Google Colab Pro.
- Supports ``bf16`` mixed precision, cosine LR schedule with warmup, and ``--dry-run``.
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
from torch.utils.data import DataLoader, Dataset

from src.env.perturbations import apply_training_augmentation

# SmolVLA base weights expect camera1/camera2/camera3 keys
CAMERA_RENAME_MAP: Dict[str, str] = {
    "observation.images.overhead": "observation.images.camera1",
    "observation.images.cabin": "observation.images.camera2",
}


def _import_smolvla_components():
    """Import SmolVLA policy & dataset utilities across LeRobot versions."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    except ImportError:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # type: ignore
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

        # Build action chunk [chunk_size, 5] with padding mask
        actions = np.zeros((self.chunk_size, ep["action"].shape[-1]), dtype=np.float32)
        is_pad = np.ones((self.chunk_size,), dtype=bool)
        end = min(ep_len, t + self.chunk_size)
        valid = end - t
        actions[:valid] = ep["action"][t:end]
        if valid < self.chunk_size:
            actions[valid:] = ep["action"][ep_len - 1]
        is_pad[:valid] = False

        # Convert HWC uint8 -> CHW float32 [0, 1] matching LeRobotDataset convention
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

    # CHW float [0,1] -> HWC uint8 -> augment -> CHW float [0,1]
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
            # Per-call non-deterministic seed mixed with index so epochs see diverse degradations
            worker_seed = (
                self._base_seed + idx * 7919 + int(torch.randint(0, 1_000_000, (1,)).item())
            )
            rng = np.random.default_rng(worker_seed)
            for key in ("observation.images.overhead", "observation.images.cabin"):
                if key in sample and isinstance(sample[key], torch.Tensor):
                    sample[key] = _augment_chw_tensor(sample[key], rng)

        # Rename camera keys to match SmolVLA pretrained input_features
        for src_key, dst_key in self.rename_map.items():
            if src_key in sample and dst_key not in sample:
                sample[dst_key] = sample.pop(src_key)

        return sample


def _move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


def _build_delta_timestamps(policy_config: Any, fps: int) -> Dict[str, List[float]]:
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


def _save_checkpoint(
    ckpt_dir: Path,
    policy: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    step: int,
    loss_val: float,
    meta: Dict[str, Any],
    preprocessor: Any = None,
    postprocessor: Any = None,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(ckpt_dir)
    if preprocessor is not None and hasattr(preprocessor, "save_pretrained"):
        preprocessor.save_pretrained(ckpt_dir / "preprocessor")
    if postprocessor is not None and hasattr(postprocessor, "save_pretrained"):
        postprocessor.save_pretrained(ckpt_dir / "postprocessor")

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
    """Upload a checkpoint folder to Hugging Face Hub for crash-resilient persistence."""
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
        print(f"[train_smolvla] Synced checkpoint -> hf://{hf_repo_id}/{path_in_repo}")
    except Exception as exc:
        print(f"[WARN] Hugging Face Hub upload failed at step {step} (continuing locally): {exc}")


def _download_resume_from_hf(hf_repo_id: str, run_label: str, dest_dir: Path) -> Optional[Path]:
    """Download a previously synced ``<run_label>/latest`` checkpoint from Hugging Face Hub."""
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=hf_repo_id,
            repo_type="model",
            allow_patterns=[f"{run_label}/latest/*"],
            local_dir=str(dest_dir),
        )
        candidate = dest_dir / run_label / "latest"
        if (candidate / "training_state.pt").exists():
            print(f"[train_smolvla] Downloaded resume checkpoint from hf://{hf_repo_id}/{run_label}/latest")
            return candidate
    except Exception as exc:
        print(f"[WARN] Could not download resume checkpoint from hf://{hf_repo_id}: {exc}")
    return None


def _cosine_lr_lambda(step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.01) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def _run_local_dry_run_check(
    dataset_root: Path,
    output_dir: Path,
    augment_vision: bool,
    batch_size: int,
    seed: int,
) -> Dict[str, Any]:
    """Verify dataset schema, vision augmentation, and batch shapes without lerobot installed."""
    ds_base = LocalQuarryTorchDataset(dataset_root, chunk_size=50)
    ds = AugmentedQuarryDataset(ds_base, augment_vision=augment_vision, seed=seed)
    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True, num_workers=0)
    batch = next(iter(loader))

    summary = {
        "mode": "local_dry_run_schema_check",
        "dataset_size": len(ds),
        "augment_vision": augment_vision,
        "batch_keys": sorted(list(batch.keys())),
        "camera1_shape": list(batch["observation.images.camera1"].shape),
        "camera2_shape": list(batch["observation.images.camera2"].shape),
        "state_shape": list(batch["observation.state"].shape),
        "action_shape": list(batch["action"].shape),
        "sample_task": batch["task"][0] if isinstance(batch["task"], list) else str(batch["task"]),
    }
    out_path = output_dir / "dry_run_train_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[train_smolvla] Local schema dry-run passed:", json.dumps(summary, indent=2))
    return summary


def train_smolvla(
    dataset_dir: Path,
    output_dir: Path,
    repo_id: str = "local/vla-quarry-benchmark",
    model_id: str = "lerobot/smolvla_base",
    run_name: Optional[str] = None,
    augment_vision: bool = False,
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
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Fine-tune ``lerobot/smolvla_base`` on the quarry dataset with crash-resilient checkpoints."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    dataset_root = Path(dataset_dir)
    if (dataset_root / "dataset").exists() and not (dataset_root / "meta").exists():
        dataset_root = dataset_root / "dataset"

    run_label = run_name or ("smolvla_augmented" if augment_vision else "smolvla_baseline")
    run_dir = Path(output_dir) / "checkpoints" / run_label
    run_dir.mkdir(parents=True, exist_ok=True)

    if resume_from_checkpoint is None and resume_from_hf and hf_repo_id:
        resume_from_checkpoint = _download_resume_from_hf(
            hf_repo_id=hf_repo_id,
            run_label=run_label,
            dest_dir=Path(output_dir) / "hf_cache",
        )

    # Handle dry-run cleanly on CPU machines without lerobot installed
    try:
        LeRobotDataset, SmolVLAPolicy, make_pre_post_processors = _import_smolvla_components()
    except ImportError as exc:
        if dry_run and (dataset_root / "episodes").exists():
            return _run_local_dry_run_check(
                dataset_root=dataset_root,
                output_dir=run_dir,
                augment_vision=augment_vision,
                batch_size=min(batch_size, 4),
                seed=seed,
            )
        raise ImportError(
            "lerobot[smolvla] is required for SmolVLA fine-tuning. "
            "Install with: pip install 'lerobot[smolvla]'"
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and precision in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and precision == "fp16"))

    # Load pretrained SmolVLA (or resumed checkpoint)
    load_source = str(resume_from_checkpoint) if resume_from_checkpoint is not None else model_id
    print(f"[train_smolvla] Loading SmolVLA policy from: {load_source} (device={device})")
    policy = SmolVLAPolicy.from_pretrained(load_source)

    # Configure for 2 physical cameras (+1 empty placeholder camera for 3-cam smolvla_base)
    if hasattr(policy.config, "empty_cameras"):
        policy.config.empty_cameras = max(1, int(getattr(policy.config, "empty_cameras", 0)))
    policy.to(device)
    policy.train()

    # Load LeRobotDataset with SmolVLA action chunk delta_timestamps
    meta_probe = LeRobotDataset(repo_id=repo_id, root=dataset_root)
    fps = int(getattr(meta_probe, "fps", 10))
    delta_ts = _build_delta_timestamps(policy.config, fps=fps)
    base_dataset = (
        LeRobotDataset(repo_id=repo_id, root=dataset_root, delta_timestamps=delta_ts)
        if delta_ts
        else meta_probe
    )

    dataset_stats = getattr(getattr(base_dataset, "meta", None), "stats", None)
    # Remap camera keys inside stats dict as well so preprocessor finds camera1/camera2 stats
    mapped_stats = None
    if isinstance(dataset_stats, dict):
        mapped_stats = {}
        for k, v in dataset_stats.items():
            mapped_stats[CAMERA_RENAME_MAP.get(k, k)] = v

    preprocessor, postprocessor = (None, None)
    if make_pre_post_processors is not None:
        try:
            preprocessor, postprocessor = make_pre_post_processors(
                policy.config,
                pretrained_path=load_source,
                dataset_stats=mapped_stats,
            )
        except TypeError:
            preprocessor, postprocessor = make_pre_post_processors(
                policy.config,
                dataset_stats=mapped_stats,
            )

    train_dataset = AugmentedQuarryDataset(
        base_dataset=base_dataset,
        augment_vision=augment_vision,
        rename_map=CAMERA_RENAME_MAP,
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
    if resume_from_checkpoint is not None:
        state_file = Path(resume_from_checkpoint) / "training_state.pt"
        if state_file.exists():
            ckpt_state = torch.load(state_file, map_location=device)
            optimizer.load_state_dict(ckpt_state["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt_state["scheduler_state_dict"])
            start_step = int(ckpt_state["step"])
            print(f"[train_smolvla] Resumed optimizer & scheduler at step {start_step}")

    meta = {
        "run_name": run_label,
        "model_id": model_id,
        "repo_id": repo_id,
        "dataset_root": str(dataset_root),
        "augment_vision": augment_vision,
        "camera_rename_map": CAMERA_RENAME_MAP,
        "batch_size": eff_batch,
        "total_steps": eff_steps,
        "lr": lr,
        "precision": precision,
        "fps": fps,
    }

    log_file = run_dir / "train_log.jsonl"
    data_iter = iter(loader)
    t0 = time.perf_counter()
    running_loss = 0.0
    logged_steps = 0
    last_loss = 0.0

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
            record = {
                "step": step,
                "loss": avg_loss,
                "lr": current_lr,
                "elapsed_sec": round(elapsed, 2),
            }
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
            print(
                f"[train_smolvla:{run_label}] step {step}/{eff_steps} | "
                f"loss={avg_loss:.4f} | lr={current_lr:.2e} | elapsed={elapsed:.1f}s"
            )
            running_loss = 0.0
            logged_steps = 0

        if not dry_run and (step % save_every == 0 or step == eff_steps):
            step_dir = run_dir / f"step_{step:06d}"
            latest_dir = run_dir / "latest"
            _save_checkpoint(
                ckpt_dir=step_dir,
                policy=policy,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step,
                loss_val=last_loss,
                meta={**meta, "step": step},
                preprocessor=preprocessor,
                postprocessor=postprocessor,
            )
            _save_checkpoint(
                ckpt_dir=latest_dir,
                policy=policy,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step,
                loss_val=last_loss,
                meta={**meta, "step": step},
                preprocessor=preprocessor,
                postprocessor=postprocessor,
            )
            print(f"[train_smolvla:{run_label}] Saved checkpoint -> {step_dir}")
            if hf_repo_id:
                _sync_checkpoint_to_hf(
                    local_dir=latest_dir,
                    hf_repo_id=hf_repo_id,
                    path_in_repo=f"{run_label}/latest",
                    step=step,
                    private=hf_private,
                )

    summary = {
        **meta,
        "final_step": eff_steps,
        "final_loss": last_loss,
        "checkpoint_dir": str(run_dir / "latest"),
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune lerobot/smolvla_base on the MuJoCo Quarry Loader dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("./outputs/dataset"),
        help="Path to the collected LeRobotDataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./outputs"),
        help="Root output directory for checkpoints and training logs.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="local/vla-quarry-benchmark",
        help="Dataset repo_id used during collection.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="lerobot/smolvla_base",
        help="Pretrained SmolVLA Hugging Face checkpoint.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Checkpoint subdirectory name (defaults to smolvla_baseline or smolvla_augmented).",
    )
    parser.add_argument(
        "--augment-vision",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable harsh-environment visual domain augmentation during training.",
    )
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
    parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        default=None,
        help="Path to a previously saved checkpoint directory to resume training.",
    )
    parser.add_argument(
        "--hf-repo-id",
        type=str,
        default=None,
        help="Optional Hugging Face Hub model repo (e.g. 'username/vla-quarry-smolvla') to auto-sync checkpoints every --save-every steps.",
    )
    parser.add_argument(
        "--hf-private",
        action="store_true",
        help="Create the Hugging Face Hub repo as private when using --hf-repo-id.",
    )
    parser.add_argument(
        "--resume-from-hf",
        action="store_true",
        help="Automatically download and resume from <hf-repo-id>/<run-name>/latest if it exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a fast 2-step smoke verification (or local schema check without lerobot).",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    train_smolvla(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        model_id=args.model_id,
        run_name=args.run_name,
        augment_vision=args.augment_vision,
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
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
