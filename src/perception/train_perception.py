"""Train & evaluate the unified QuarryBEVFusionNet across all 5 fair modality ablations.

Runs apples-to-apples training (identical backbone, loss, optimizer, epochs, and mixed-weather
data) for:
    - ``camera_only``
    - ``lidar_only``
    - ``radar_only``
    - ``naive_fusion`` (Camera + LiDAR + Radar concat)
    - ``gated_fusion`` (Camera + LiDAR + Radar with Radar-Guided Denoising + Reliability Gating)

Evaluates every trained model across 4 held-out weather regimes (``clean``, ``low_light``,
``dense_dust``, ``dust_low_light``) and saves checkpoints, JSON metrics, Markdown table,
and a publication-ready ablation + reliability-shift chart.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.env.sensors import BEVGridSpec
from src.perception.bev_fusion import (
    FUSION_MODES,
    MultitaskBEVLoss,
    PerceptionMetricsAccumulator,
    QuarryBEVFusionNet,
    decode_bev_predictions,
)
from src.perception.dataset import EVAL_WEATHER_CONDITIONS, QuarryPerceptionDataset


def _unpack_inputs(batch: Dict[str, Any], device: torch.device) -> Tuple[torch.Tensor, ...]:
    return (
        batch["overhead_rgb"].to(device, non_blocking=True),
        batch["cabin_rgb"].to(device, non_blocking=True),
        batch["overhead_grid"].to(device, non_blocking=True),
        batch["overhead_valid"].to(device, non_blocking=True),
        batch["cabin_grid"].to(device, non_blocking=True),
        batch["cabin_valid"].to(device, non_blocking=True),
        batch["lidar_bev"].to(device, non_blocking=True),
        batch["radar_bev"].to(device, non_blocking=True),
    )


@torch.no_grad()
def evaluate_mode_on_weather(
    model: QuarryBEVFusionNet,
    dataset_dir: Path,
    split: str,
    weather_mode: str,
    batch_size: int = 8,
    num_workers: int = 0,
    device: Optional[torch.device] = None,
    max_batches: Optional[int] = None,
    ego_camera_only: bool = True,
) -> Dict[str, Any]:
    """Evaluate a trained BEV model on a single weather regime."""
    dev = device or next(model.parameters()).device
    model.eval()
    ds = QuarryPerceptionDataset(
        dataset_dir=dataset_dir,
        split=split,
        weather_mode=weather_mode,
        modality_dropout_prob=0.0,
        seed=777,
        ego_camera_only=ego_camera_only,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    acc = PerceptionMetricsAccumulator()
    grid = ds.grid

    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        inputs = _unpack_inputs(batch, dev)
        occ_logits, hm_logits, box_reg, rel = model(*inputs)

        occ_np = occ_logits.cpu().numpy()
        hm_np = hm_logits.cpu().numpy()
        reg_np = box_reg.cpu().numpy()
        rel_np = rel.cpu().numpy()
        gt_occ = batch["occupancy_3d"].numpy()
        gt_boxes = batch["boxes_3d"].numpy()

        for i in range(occ_np.shape[0]):
            pred = decode_bev_predictions(occ_np[i], hm_np[i], reg_np[i], grid, rel_np[i])
            acc.update(
                occ_pred=pred["occupancy_3d"],
                occ_gt=gt_occ[i],
                boxes_pred=pred["boxes_3d"],
                boxes_gt=gt_boxes[i],
                reliability_map=rel_np[i],
            )

    return acc.compute()


def train_single_mode(
    mode: str,
    dataset_dir: Path,
    output_dir: Path,
    epochs: int = 25,
    batch_size: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    modality_dropout: float = 0.15,
    num_workers: int = 2,
    seed: int = 42,
    max_steps_per_epoch: Optional[int] = None,
    ego_camera_only: bool = True,
    init_from: Optional[Path] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Train one modality configuration and save the best checkpoint + history."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    # Feature-level modality dropout inside QuarryBEVFusionNet (keeps encoder BatchNorms clean!)
    drop_p = modality_dropout if mode in ("naive_fusion", "gated_fusion") else 0.0
    train_ds = QuarryPerceptionDataset(
        dataset_dir=dataset_dir,
        split="train",
        weather_mode="mixed",
        modality_dropout_prob=0.0,
        seed=seed,
        ego_camera_only=ego_camera_only,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    val_split = "val" if manifest["counts"].get("val", 0) > 0 else "test"
    if manifest["counts"].get(val_split, 0) == 0:
        val_split = "train"

    model = QuarryBEVFusionNet(
        mode=mode, ego_camera_only=ego_camera_only, modality_dropout=drop_p
    ).to(device)
    if init_from is not None and Path(init_from).exists():
        init_ckpt = torch.load(init_from, map_location=device, weights_only=True)
        model.load_state_dict(init_ckpt["model_state_dict"])
        print(f"[train_perception:{mode}] Warm-started weights from {init_from}")
    criterion = MultitaskBEVLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    ckpt_dir = output_dir / "checkpoints" / mode
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pt"

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[train_perception:{mode}] params={n_params/1e6:.2f}M | device={device} | epochs={epochs}")

    best_score = -1.0
    history: List[Dict[str, float]] = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for step_idx, batch in enumerate(train_loader):
            if max_steps_per_epoch is not None and step_idx >= max_steps_per_epoch:
                break
            inputs = _unpack_inputs(batch, device)
            occ_gt = batch["occupancy_3d"].to(device, non_blocking=True)
            hm_gt = batch["hm_target"].to(device, non_blocking=True)
            reg_gt = batch["reg_target"].to(device, non_blocking=True)
            reg_mask = batch["reg_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                occ_logits, hm_logits, box_reg, _ = model(*inputs)
            loss_dict = criterion(
                occ_logits, hm_logits, box_reg, occ_gt, hm_gt, reg_gt, reg_mask
            )
            loss = loss_dict["loss"]
            drop_gate_loss = getattr(model, "_last_drop_gate_loss", None)
            if drop_gate_loss is not None:
                loss = loss + 0.25 * drop_gate_loss

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = running_loss / max(steps, 1)

        # Quick validation on clean + dense_dust every epoch (or final epoch)
        do_val = (epoch == epochs) or (epoch % max(1, epochs // 5) == 0)
        val_fg = 0.0
        if do_val:
            val_clean = evaluate_mode_on_weather(
                model,
                dataset_dir,
                split=val_split,
                weather_mode="clean",
                batch_size=batch_size,
                device=device,
                max_batches=max_steps_per_epoch,
                ego_camera_only=ego_camera_only,
            )
            val_dust = evaluate_mode_on_weather(
                model,
                dataset_dir,
                split=val_split,
                weather_mode="dense_dust",
                batch_size=batch_size,
                device=device,
                max_batches=max_steps_per_epoch,
                ego_camera_only=ego_camera_only,
            )
            val_fg = 0.5 * (val_clean["occ_miou_fg"] + val_dust["occ_miou_fg"])
            if val_fg >= best_score:
                best_score = val_fg
                torch.save(
                    {
                        "mode": mode,
                        "ego_camera_only": ego_camera_only,
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_fg_miou": val_fg,
                        "n_params": n_params,
                    },
                    best_path,
                )
            print(
                f"  epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | "
                f"val_fg_mIoU(clean={val_clean['occ_miou_fg']:.1f}%, "
                f"dust={val_dust['occ_miou_fg']:.1f}%) | elapsed={time.perf_counter()-t_start:.1f}s"
            )
        history.append({"epoch": float(epoch), "loss": avg_loss, "val_fg_miou": val_fg})

    if not best_path.exists():
        torch.save(
            {
                "mode": mode,
                "ego_camera_only": ego_camera_only,
                "model_state_dict": model.state_dict(),
                "epoch": epochs,
                "val_fg_miou": best_score,
                "n_params": n_params,
            },
            best_path,
        )

    return best_path, {"n_params": n_params, "best_val_fg_miou": best_score, "history": history}


def format_perception_markdown(results: Dict[str, Dict[str, Any]]) -> str:
    """Format multi-mode × multi-weather benchmark tables in GitHub-flavored Markdown."""
    modes = list(results.keys())
    lines = [
        "# 3D Perception & Multimodal BEV Sensor-Fusion Benchmark",
        "",
        "## 1. Foreground 3D Semantic Occupancy mIoU (%) Across Weather Conditions",
        "",
        "| Model | `clean` | `low_light` | `dense_dust` | `dust_low_light` | **Mean (All)** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in modes:
        vals = [results[m][w]["occ_miou_fg"] for w in EVAL_WEATHER_CONDITIONS]
        mean_v = float(np.mean(vals))
        lines.append(
            f"| **{m}** | {vals[0]:.1f}% | {vals[1]:.1f}% | {vals[2]:.1f}% | {vals[3]:.1f}% | **{mean_v:.1f}%** |"
        )

    lines.extend(
        [
            "",
            "## 2. Rock-Class 3D mIoU (`grey_rock` + `red_ore`, 50% Side-Swapped) & 3D Localization Error (cm)",
            "",
            "| Model | Rock mIoU (`clean`) | Rock mIoU (`dense_dust`) | 3D Loc Err (`clean`) | 3D Loc Err (`dense_dust`) | 3D Recall@15cm (`dense_dust`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in modes:
        rc = results[m]["clean"]
        rd = results[m]["dense_dust"]
        lines.append(
            f"| **{m}** | {rc['occ_miou_rocks']:.1f}% | {rd['occ_miou_rocks']:.1f}% | "
            f"{rc['mean_loc_err_cm']:.1f} cm | {rd['mean_loc_err_cm']:.1f} cm | "
            f"{rd['det_recall_15cm']:.1f}% |"
        )

    if "gated_fusion" in results:
        lines.extend(
            [
                "",
                "## 3. Learned Cross-Modal Reliability Gate Shift (`gated_fusion`)",
                "",
                "| Weather Condition | Camera Weight | LiDAR Weight | 4D Radar Weight |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        for w in EVAL_WEATHER_CONDITIONS:
            rel = results["gated_fusion"][w]["mean_reliability"]
            lines.append(
                f"| `{w}` | {rel['camera']:.3f} | {rel['lidar']:.3f} | {rel['radar']:.3f} |"
            )

    return "\n".join(lines) + "\n"


def plot_perception_ablation(
    results: Dict[str, Dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot Foreground 3D Occupancy mIoU across weather + Reliability Gate weight shift."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes = list(results.keys())
    has_gated = "gated_fusion" in results
    fig, axes = plt.subplots(1, 2 if has_gated else 1, figsize=(13 if has_gated else 7.5, 4.6), dpi=150)
    if not has_gated:
        axes = [axes]

    ax0 = axes[0]
    x = np.arange(len(EVAL_WEATHER_CONDITIONS))
    width = 0.78 / max(1, len(modes))
    palette = {
        "camera_only": "#e67e22",
        "lidar_only": "#3498db",
        "radar_only": "#9b59b6",
        "naive_fusion": "#7f8c8d",
        "gated_fusion": "#27ae60",
    }
    for i, m in enumerate(modes):
        vals = [results[m][w]["occ_miou_fg"] for w in EVAL_WEATHER_CONDITIONS]
        offset = (i - 0.5 * (len(modes) - 1)) * width
        ax0.bar(x + offset, vals, width=width, label=m, color=palette.get(m, None))

    ax0.set_xticks(x)
    ax0.set_xticklabels(EVAL_WEATHER_CONDITIONS, fontsize=9)
    ax0.set_ylabel("Foreground 3D Occupancy mIoU (%)")
    ax0.set_ylim(0, 100)
    ax0.set_title("3D Occupancy mIoU Across Quarry Weather Regimes", fontweight="bold")
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    ax0.legend(loc="upper right", fontsize=8)

    if has_gated:
        ax1 = axes[1]
        cam_w = [results["gated_fusion"][w]["mean_reliability"]["camera"] for w in EVAL_WEATHER_CONDITIONS]
        lid_w = [results["gated_fusion"][w]["mean_reliability"]["lidar"] for w in EVAL_WEATHER_CONDITIONS]
        rad_w = [results["gated_fusion"][w]["mean_reliability"]["radar"] for w in EVAL_WEATHER_CONDITIONS]
        ax1.bar(x, cam_w, label="Camera", color="#e67e22")
        ax1.bar(x, lid_w, bottom=cam_w, label="3D LiDAR", color="#3498db")
        bottom_r = [c + l for c, l in zip(cam_w, lid_w)]
        ax1.bar(x, rad_w, bottom=bottom_r, label="4D Radar", color="#9b59b6")
        ax1.set_xticks(x)
        ax1.set_xticklabels(EVAL_WEATHER_CONDITIONS, fontsize=9)
        ax1.set_ylabel("Mean Spatial Reliability Weight")
        ax1.set_ylim(0, 1.05)
        ax1.set_title("Learned Cross-Modal Gate Weights (gated_fusion)", fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark QuarryBEVFusionNet ablations.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("outputs/perception_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/perception"))
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(FUSION_MODES),
        choices=list(FUSION_MODES),
        help="Modality ablation modes to train and evaluate.",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--modality-dropout", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dual-camera",
        action="store_true",
        help="Include external overhead camera alongside ego cabin_cam (default: ego cabin_cam only).",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Optional BEV checkpoint (.pt) to warm-start fine-tuning (e.g. DAgger flywheel).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Fast 1-epoch, 2-step smoke check.")
    args = parser.parse_args()

    ego_only = not args.dual_camera
    epochs = 1 if args.dry_run else args.epochs
    max_steps = 2 if args.dry_run else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = json.loads((args.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    eval_split = "test" if manifest["counts"].get("test", 0) > 0 else "train"

    all_results: Dict[str, Dict[str, Any]] = {}
    for mode in args.modes:
        best_ckpt, _ = train_single_mode(
            mode=mode,
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            epochs=epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            modality_dropout=args.modality_dropout,
            num_workers=args.num_workers,
            seed=args.seed,
            max_steps_per_epoch=max_steps,
            ego_camera_only=ego_only,
            init_from=args.init_from,
        )
        # Reload best checkpoint and run full 4-weather test evaluation
        model = QuarryBEVFusionNet(mode=mode, ego_camera_only=ego_only).to(device)
        ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])

        mode_eval: Dict[str, Any] = {}
        for weather in EVAL_WEATHER_CONDITIONS:
            mode_eval[weather] = evaluate_mode_on_weather(
                model=model,
                dataset_dir=args.dataset_dir,
                split=eval_split,
                weather_mode=weather,
                batch_size=args.batch_size,
                device=device,
                max_batches=max_steps,
                ego_camera_only=ego_only,
            )
        all_results[mode] = mode_eval

    res_dir = args.output_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "perception_metrics.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    md_text = format_perception_markdown(all_results)
    (res_dir / "perception_table.md").write_text(md_text, encoding="utf-8")
    plot_perception_ablation(all_results, res_dir / "perception_ablation.png")

    print("\n" + md_text)
    print(f"[train_perception] Saved metrics, table & chart -> {res_dir}")


if __name__ == "__main__":
    main()
