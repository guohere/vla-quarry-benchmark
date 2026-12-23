"""Download the frozen Stage-2 SmolVLA and the v2.2 dual-camera BEV checkpoint from the Hub.

Writes ``paths.env`` for the shell script. The BEV file must report ``ego_camera_only=False``:
the older ego-camera models load without error but would silently change the 70% baseline.

It also prepares the run folder: progress backed up by an earlier session is restored from the
Hub, and the token's write access is tested now rather than after hours of training.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import time
from pathlib import Path

import torch

VLA_PATH = "smolvla_stage2_multicycle/latest"
BEV_PATH = "v22_perception_dualcam/checkpoints/gated_fusion/best.pt"


def is_dual_camera_gated(path: Path | str) -> bool:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return ckpt.get("mode") == "gated_fusion" and ckpt.get("ego_camera_only") is False


def restore_run(repo_id: str, hub_path: str, run_dir: Path, scratch: Path) -> bool:
    """Copy a backed-up run into ``run_dir`` unless this machine already has progress there."""
    from huggingface_hub import snapshot_download

    if (run_dir / "latest.pt").exists():
        return False
    names = ("latest.pt", "best.pt", "history.json")
    snapshot_download(
        repo_id=repo_id, allow_patterns=[f"{hub_path}/{n}" for n in names], local_dir=str(scratch)
    )
    src = scratch / hub_path
    if not ((src / "latest.pt").exists() and (src / "best.pt").exists()):
        return False
    run_dir.mkdir(parents=True, exist_ok=True)
    for n in names:
        if (src / n).exists():
            shutil.copy2(src / n, run_dir / n)
    return True


def check_write_access(repo_id: str, hub_path: str) -> None:
    from huggingface_hub import HfApi

    info = json.dumps({"last_started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    try:
        HfApi().upload_file(
            path_or_fileobj=info.encode(), path_in_repo=f"{hub_path}/run_info.json", repo_id=repo_id
        )
    except Exception as exc:
        raise SystemExit(f"HF_TOKEN cannot write to {repo_id}; use a token with write access. ({exc})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="deepfakehiddenlayer/vla-quarry-smolvla")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/step2_ckpts"))
    parser.add_argument("--run-dir", type=Path, default=None, help="Training output folder to prepare.")
    parser.add_argument("--hf-path", default="stage2_multicycle/residual_rl")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    out = args.output_dir
    if args.run_dir is not None:
        if os.getenv("HF_TOKEN"):
            check_write_access(args.repo_id, args.hf_path)
        else:
            print("[WARN] HF_TOKEN is not set: results stay only on this machine.")
        if restore_run(args.repo_id, args.hf_path, args.run_dir, out / "previous_run"):
            print(f"[fetch] Restored earlier progress from {args.repo_id}/{args.hf_path}")
    snapshot_download(
        repo_id=args.repo_id,
        allow_patterns=[f"{VLA_PATH}/*", BEV_PATH],
        ignore_patterns=["*/training_state.pt"],
        local_dir=str(out),
    )
    vla, bev = (out / VLA_PATH).resolve(), (out / BEV_PATH).resolve()
    if not (vla / "model.safetensors").exists():
        raise SystemExit(f"{args.repo_id} has no {VLA_PATH}/model.safetensors")
    if not bev.exists() or not is_dual_camera_gated(bev):
        raise SystemExit(f"{args.repo_id}/{BEV_PATH} is missing or is not a dual-camera gated_fusion model.")
    (out / "paths.env").write_text(
        f"VLA_CKPT={shlex.quote(str(vla))}\nBEV_CKPT={shlex.quote(str(bev))}\n", encoding="utf-8"
    )
    print(f"[fetch] System-1: {vla}\n[fetch] System-2: {bev}")


if __name__ == "__main__":
    main()
