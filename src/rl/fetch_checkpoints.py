"""Download the frozen Stage-2 SmolVLA and the v2.2 dual-camera BEV checkpoint from the Hub.

Writes ``paths.env`` for the shell script. The BEV file must report ``ego_camera_only=False``:
the older ego-camera models load without error but would silently change the 70% baseline.
"""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path

import torch

VLA_PATH = "smolvla_stage2_multicycle/latest"
BEV_PATH = "v22_perception_dualcam/checkpoints/gated_fusion/best.pt"


def is_dual_camera_gated(path: Path | str) -> bool:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return ckpt.get("mode") == "gated_fusion" and ckpt.get("ego_camera_only") is False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="deepfakehiddenlayer/vla-quarry-smolvla")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/step2_ckpts"))
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    out = args.output_dir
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
