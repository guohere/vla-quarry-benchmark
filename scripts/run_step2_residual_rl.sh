#!/usr/bin/env bash
# Step 2 end to end on a Colab L4: fetch checkpoints, train the residual policy, run the 20-seed eval.
# Safe to run again after a disconnect: training resumes from OUT/latest.pt.
#
# Overrides: OUT, TRAIN_MIN (minutes), HF_REPO_ID
set -euo pipefail
cd "$(dirname "$0")/.."

export MUJOCO_GL="${MUJOCO_GL:-egl}" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
HF_REPO_ID="${HF_REPO_ID:-deepfakehiddenlayer/vla-quarry-smolvla}"
TRAIN_MIN="${TRAIN_MIN:-150}"
if [ -z "${OUT:-}" ]; then
  if [ -d /content/drive/MyDrive ]; then OUT=/content/drive/MyDrive/vla_quarry_benchmark/residual_rl
  else OUT=outputs/residual_rl; fi
fi
mkdir -p "$OUT"

python -m src.rl.fetch_checkpoints --repo-id "$HF_REPO_ID" --output-dir outputs/step2_ckpts
source outputs/step2_ckpts/paths.env

STACK=(--vla-checkpoint "$VLA_CKPT" --bev-checkpoint "$BEV_CKPT" --output-dir "$OUT" --hf-repo-id "$HF_REPO_ID")
python -m src.rl.train_residual_ppo train "${STACK[@]}" --time-budget-min "$TRAIN_MIN" --total-decisions 2000000 --resume
python -m src.rl.train_residual_ppo eval "${STACK[@]}" --residual-checkpoint "$OUT/best.pt"
