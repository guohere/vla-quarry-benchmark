"""v3.0 End-to-End BEV-into-SmolVLA Trainer (Gate 1 + Zero-Initialized Gate 2).

Loads pretrained/Stage-2 SmolVLA in float32 master weights, attaches ``BEVActionBridge``
onto ``policy.model.action_out_proj`` (zero-initialized Gate 2 so step 0 == exact baseline),
and trains end-to-end on the 50% side-swapped, mixed-weather ``dataset_bev_vla_v3`` dataset
with differential learning rates:
  - ``BEVActionBridge`` (BEVTokenizer + CrossAttn + Gate 2): ``--bridge-lr`` (default ``3e-4``)
  - ``SmolVLA`` (VLM + Flow-Matching Action Expert):         ``--lr`` (default ``5e-5``)

Saves standard LeRobot-compatible checkpoints (``model.safetensors``, ``preprocessor/``,
``postprocessor/``) + ``bev_bridge.pt`` + optional automatic Hugging Face Hub sync.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.policies.bev_smolvla import (
    BEV_FEATURE_CHANNELS,
    attach_bev_bridge,
    save_smolvla_with_bridge_compatible,
)
from src.policies.registry import CAMERA_RENAME_MAP, count_parameters, get_adapter


class MmapBEVVLADataset(Dataset):
    """Memory-mapped PyTorch Dataset returning dual RGB + state + 50-step action chunk + BEV map."""

    def __init__(self, dataset_dir: Path | str, chunk_size: int = 50) -> None:
        self.root = Path(dataset_dir)
        self.chunk_size = int(chunk_size)
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.episodes = manifest["episodes"]
        self._index: List[Tuple[int, int]] = []
        for ep_i, ep in enumerate(self.episodes):
            for t in range(int(ep["num_frames"])):
                self._index.append((ep_i, t))
        self._cache: Dict[int, Dict[str, np.ndarray]] = {}

    def _get_ep_arrays(self, ep_i: int) -> Dict[str, np.ndarray]:
        if ep_i not in self._cache:
            ep_dir = self.root / self.episodes[ep_i]["dir"]
            self._cache[ep_i] = {
                "overhead": np.load(ep_dir / "overhead.npy", mmap_mode="r"),
                "cabin": np.load(ep_dir / "cabin.npy", mmap_mode="r"),
                "state": np.load(ep_dir / "state.npy", mmap_mode="r"),
                "action": np.load(ep_dir / "action.npy", mmap_mode="r"),
                "bev_map": np.load(ep_dir / "bev_map.npy", mmap_mode="r"),
            }
        return self._cache[ep_i]

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ep_i, t = self._index[idx]
        arrs = self._get_ep_arrays(ep_i)
        ep_len = int(arrs["state"].shape[0])

        ov = np.array(arrs["overhead"][t], dtype=np.float32).transpose(2, 0, 1) / 255.0
        cb = np.array(arrs["cabin"][t], dtype=np.float32).transpose(2, 0, 1) / 255.0
        st = np.array(arrs["state"][t], dtype=np.float32)
        bev = np.array(arrs["bev_map"][t], dtype=np.float32)

        # Build chunk_size action window padded by repeating final frame + action_is_pad mask
        end = min(t + self.chunk_size, ep_len)
        act_slice = np.array(arrs["action"][t:end], dtype=np.float32)
        valid_len = act_slice.shape[0]
        if valid_len < self.chunk_size:
            pad_n = self.chunk_size - valid_len
            pad_block = np.repeat(act_slice[-1:], pad_n, axis=0)
            act_chunk = np.concatenate([act_slice, pad_block], axis=0)
            is_pad = np.concatenate(
                [np.zeros(valid_len, dtype=bool), np.ones(pad_n, dtype=bool)]
            )
        else:
            act_chunk = act_slice
            is_pad = np.zeros(self.chunk_size, dtype=bool)

        return {
            "observation.images.overhead": torch.from_numpy(ov),
            "observation.images.cabin": torch.from_numpy(cb),
            "observation.state": torch.from_numpy(st),
            "action": torch.from_numpy(act_chunk),
            "action_is_pad": torch.from_numpy(is_pad),
            "bev_map": torch.from_numpy(bev),
            "task": str(self.episodes[ep_i]["task"]),
        }


def _compute_dataset_stats(ds: MmapBEVVLADataset) -> Dict[str, Dict[str, torch.Tensor]]:
    """Compute mean/std/min/max over states & actions for LeRobot pre/post-processors."""
    states = []
    actions = []
    for ep_i in range(len(ds.episodes)):
        ep_dir = ds.root / ds.episodes[ep_i]["dir"]
        states.append(np.load(ep_dir / "state.npy").astype(np.float32))
        actions.append(np.load(ep_dir / "action.npy").astype(np.float32))
    st_all = np.concatenate(states, axis=0)
    ac_all = np.concatenate(actions, axis=0)

    def _pack(arr: np.ndarray) -> Dict[str, torch.Tensor]:
        return {
            "mean": torch.from_numpy(arr.mean(axis=0)),
            "std": torch.from_numpy(np.maximum(arr.std(axis=0), 1e-4)),
            "min": torch.from_numpy(arr.min(axis=0)),
            "max": torch.from_numpy(arr.max(axis=0)),
        }

    # Standard ImageNet stats for RGB cameras
    img_stats = {
        "mean": torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1),
        "std": torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1),
        "min": torch.zeros(3, 1, 1),
        "max": torch.ones(3, 1, 1),
    }
    return {
        "observation.state": _pack(st_all),
        "action": _pack(ac_all),
        "observation.images.overhead": img_stats,
        "observation.images.cabin": img_stats,
    }


def _save_processors(preprocessor: Any, postprocessor: Any, ckpt_dir: Path) -> None:
    if preprocessor is not None and hasattr(preprocessor, "save_pretrained"):
        pre_dir = ckpt_dir / "preprocessor"
        pre_dir.mkdir(parents=True, exist_ok=True)
        preprocessor.save_pretrained(str(pre_dir))
    if postprocessor is not None and hasattr(postprocessor, "save_pretrained"):
        post_dir = ckpt_dir / "postprocessor"
        post_dir.mkdir(parents=True, exist_ok=True)
        postprocessor.save_pretrained(str(post_dir))


def train_bev_smolvla(args: argparse.Namespace) -> Path:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = MmapBEVVLADataset(args.dataset_dir, chunk_size=args.chunk_size)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=len(ds) >= args.batch_size,
    )

    adapter = get_adapter("smolvla")
    policy = adapter.build_policy(
        model_id=args.model_id,
        resume_from=args.resume_from_checkpoint,
        chunk_size=args.chunk_size,
        n_action_steps=args.n_action_steps,
    )
    # Always maintain float32 master weights for stable bf16 AMP continuation fine-tuning
    policy.float().to(device)
    policy.train()

    # Load saved pre/post-processors from resume checkpoint if available, else build from dataset stats
    preprocessor, postprocessor = None, None
    if args.resume_from_checkpoint is not None and (args.resume_from_checkpoint / "preprocessor").exists():
        from lerobot.processor import PolicyProcessorPipeline

        overrides = {"device_processor": {"device": str(device)}}
        preprocessor = PolicyProcessorPipeline.from_pretrained(
            str(args.resume_from_checkpoint / "preprocessor"),
            config_filename="policy_preprocessor.json",
            overrides=overrides,
        )
        postprocessor = PolicyProcessorPipeline.from_pretrained(
            str(args.resume_from_checkpoint / "postprocessor"),
            config_filename="policy_postprocessor.json",
        )
        print(f"[train_bev_smolvla] Reused processors from {args.resume_from_checkpoint}")
    else:
        stats = _compute_dataset_stats(ds)
        preprocessor, postprocessor = adapter.build_processors(
            policy=policy,
            dataset_stats=stats,
            load_source=args.model_id,
            device=str(device),
        )

    # Attach Gate-2 BEVActionBridge onto policy.model.action_out_proj (init_gate=0.1 ensures gradient flow!)
    bridge = attach_bev_bridge(
        policy,
        in_channels=BEV_FEATURE_CHANNELS,
        num_heads=8,
        init_gate=args.init_gate,
    )
    bridge.to(device)
    bridge.train()

    bridge_param_ids = {id(p) for p in bridge.parameters()}
    vla_params = [p for p in policy.parameters() if p.requires_grad and id(p) not in bridge_param_ids]
    bridge_params = [p for p in bridge.parameters() if p.requires_grad]

    freeze_vla_steps = 0 if args.dry_run else max(0, int(args.freeze_vla_steps))
    if freeze_vla_steps > 0:
        for p in vla_params:
            p.requires_grad_(False)

    print(
        f"[train_bev_smolvla] Device={device} | Dataset={len(ds)} frames | "
        f"SmolVLA params={sum(p.numel() for p in vla_params):,} (frozen for first {freeze_vla_steps} steps) | "
        f"BEVActionBridge={sum(p.numel() for p in bridge_params):,} | "
        f"Gate2 init={bridge.gate_values()}"
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": vla_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": bridge_params, "lr": args.bridge_lr, "weight_decay": args.weight_decay},
        ]
    )

    total_steps = 2 if args.dry_run else args.steps
    warmup = min(args.warmup_steps, max(1, total_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    use_amp = (device.type == "cuda") and (args.precision in ("bf16", "fp16"))
    amp_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and args.precision == "fp16"))

    run_dir = Path(args.output_dir) / "checkpoints" / args.run_name
    latest_dir = run_dir / "latest"
    latest_dir.mkdir(parents=True, exist_ok=True)

    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    data_iter = iter(loader)

    for step in range(1, total_steps + 1):
        if freeze_vla_steps > 0 and step == freeze_vla_steps + 1:
            for p in vla_params:
                p.requires_grad_(True)
            print(
                f"[train_bev_smolvla] Step {step}: Unfroze SmolVLA ({sum(p.numel() for p in vla_params):,} params) "
                f"for joint fine-tuning! Gate2={bridge.gate_values()}",
                flush=True,
            )

        try:
            raw_batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            raw_batch = next(data_iter)

        bev_map = raw_batch.pop("bev_map").to(device, non_blocking=True)
        # Map canonical camera names -> SmolVLA camera1/camera2
        batch: Dict[str, Any] = {}
        for k, v in raw_batch.items():
            dst = CAMERA_RENAME_MAP.get(k, k)
            batch[dst] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v

        if preprocessor is not None:
            batch = preprocessor(batch)

        bridge.set_context(bev_map)
        optimizer.zero_grad(set_to_none=True)
        try:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = policy.forward(batch)
                loss = out[0] if isinstance(out, tuple) else out["loss"]

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
        finally:
            bridge.clear_context()

        if step % args.log_every == 0 or step == 1 or step == total_steps:
            gates = bridge.gate_values()
            elapsed = time.perf_counter() - t0
            rec = {
                "step": step,
                "loss": round(float(loss.detach().cpu().item()), 5),
                "lr_vla": round(float(optimizer.param_groups[0]["lr"]), 8),
                "lr_bridge": round(float(optimizer.param_groups[1]["lr"]), 8),
                "attn_gate": round(gates["attn_gate"], 4),
                "ffn_gate": round(gates["ffn_gate"], 4),
                "elapsed_s": round(elapsed, 1),
            }
            history.append(rec)
            print(
                f"[train_bev_smolvla] step {step}/{total_steps} | loss={rec['loss']:.4f} | "
                f"attn_g={rec['attn_gate']:+.4f} ffn_g={rec['ffn_gate']:+.4f} | "
                f"lr={rec['lr_vla']:.2e}/{rec['lr_bridge']:.2e} | {elapsed:.1f}s",
                flush=True,
            )

        if (step % args.save_every == 0) or (step == total_steps):
            save_smolvla_with_bridge_compatible(
                policy, latest_dir, bridge, bev_checkpoint_ref=args.bev_checkpoint_ref
            )
            _save_processors(preprocessor, postprocessor, latest_dir)
            meta = {
                "policy_arch": "smolvla",
                "bev_bridge": True,
                "camera_rename_map": CAMERA_RENAME_MAP,
                "step": step,
                "gate_values": bridge.gate_values(),
                "params": count_parameters(policy),
            }
            (latest_dir / "quarry_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            (run_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            if args.hf_repo_id:
                try:
                    from huggingface_hub import HfApi

                    api = HfApi(token=os.environ.get("HF_TOKEN"))
                    api.upload_folder(
                        folder_path=str(latest_dir),
                        repo_id=args.hf_repo_id,
                        repo_type="model",
                        path_in_repo=f"{args.run_name}/latest",
                    )
                    print(f"[train_bev_smolvla] Synced step {step} -> hf://{args.hf_repo_id}/{args.run_name}/latest", flush=True)
                except Exception as exc:
                    print(f"[WARN] HF upload skipped at step {step}: {exc}", flush=True)

    return latest_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v3.0 BEV-into-SmolVLA (Gate 1 + Gate 2).")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--run-name", type=str, default="smolvla_v3_bev_gate2")
    parser.add_argument("--model-id", type=str, default="lerobot/smolvla_base")
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None)
    parser.add_argument("--bev-checkpoint-ref", type=str, default="v22_perception_dualcam/checkpoints/gated_fusion/best.pt")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--n-action-steps", type=int, default=15)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--bridge-lr", type=float, default=1e-3)
    parser.add_argument("--init-gate", type=float, default=0.1, help="Initial Gate-2 scalar (0.1 enables strong BEV gradients).")
    parser.add_argument("--freeze-vla-steps", type=int, default=1000, help="Freeze SmolVLA for first N steps so BEVActionBridge learns first.")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hf-repo-id", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    train_bev_smolvla(args)


if __name__ == "__main__":
    main()
