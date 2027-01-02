#!/usr/bin/env bash
# End-to-End Phase A (4-Tier ODD Benchmark + Temporal Memory & Safe Refusal)
# and Phase B (Automated Simulation DAgger Failure Miner + Replay Fine-Tuning)
# on a single Colab L4 GPU.
#
# Strictly disjoint seeds:
#   - DAgger mining: 2000..4999 (zero test leakage)
#   - 4-Tier ODD test benchmark: 8100+ (never touched by training or mining)
#
# Overrides: OUT, HF_REPO_ID, EPISODES_PER_TIER, MINING_EPS, DAGGER_VLA_STEPS, DAGGER_BEV_EPOCHS
set -euo pipefail
cd "$(dirname "$0")/.."

export MUJOCO_GL="${MUJOCO_GL:-egl}" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
HF_REPO_ID="${HF_REPO_ID:-xusheng-guo/vla-quarry-smolvla}"
EPISODES_PER_TIER="${EPISODES_PER_TIER:-20}"
MINING_EPS="${MINING_EPS:-80}"
REPLAY_C1_EPS="${REPLAY_C1_EPS:-40}"
DAGGER_VLA_STEPS="${DAGGER_VLA_STEPS:-2000}"
DAGGER_BEV_EPOCHS="${DAGGER_BEV_EPOCHS:-10}"

if [ -d /content ]; then OUT="${OUT:-/content/v23_odd_dagger}"; else OUT="${OUT:-outputs/v23_odd_dagger}"; fi
mkdir -p "$OUT"

echo "=== [0/5] Fetching frozen SmolVLA, dual-cam BEV, and Step-2 Residual RL checkpoints ==="
python -m src.rl.fetch_checkpoints \
  --repo-id "$HF_REPO_ID" \
  --output-dir "$OUT/ckpts" \
  --run-dir "$OUT/residual_rl_ckpt"
source "$OUT/ckpts/paths.env"

RESIDUAL_ARGS=()
if [ -f "$OUT/residual_rl_ckpt/best.pt" ]; then
  echo "[run_odd_dagger] Found Step-2 Residual RL checkpoint: $OUT/residual_rl_ckpt/best.pt"
  RESIDUAL_ARGS=(--residual-checkpoint "$OUT/residual_rl_ckpt/best.pt")
else
  echo "[run_odd_dagger] Step-2 Residual RL checkpoint not found; benchmarking v2.2 stack."
fi

if [ -f "$OUT/odd_eval_before/odd_benchmark.json" ]; then
  echo "=== [1/5] Skipping Phase A (already complete: $OUT/odd_eval_before/odd_benchmark.json) ==="
else
  echo "=== [1/5] Phase A: 4-Tier ODD Benchmark BEFORE DAgger (Baseline vs Temporal-Safe) ==="
  python -m src.eval.odd_benchmark \
    --vla-checkpoint "$VLA_CKPT" \
    --bev-checkpoint "$BEV_CKPT" \
    "${RESIDUAL_ARGS[@]}" \
    --episodes-per-tier "$EPISODES_PER_TIER" \
    --systems expert baseline temporal_safe \
    --label-prefix "Before-DAgger" \
    --output-dir "$OUT/odd_eval_before"
fi

if [ -f "$OUT/dagger_round1/dagger_report.json" ]; then
  echo "=== [2/5] Skipping Phase B.1 DAgger Mining (already complete: $OUT/dagger_round1/dagger_report.json) ==="
else
  echo "=== [2/5] Phase B.1: Automated DAgger Failure Mining (disjoint seeds 2000+) ==="
  python -m src.data.dagger_miner \
    --vla-checkpoint "$VLA_CKPT" \
    --bev-checkpoint "$BEV_CKPT" \
    "${RESIDUAL_ARGS[@]}" \
    --use-temporal-supervisor \
    --num-mining-episodes "$MINING_EPS" \
    --replay-c1-episodes "$REPLAY_C1_EPS" \
    --seed-start 2000 \
    --output-dir "$OUT/dagger_round1" \
    --backend auto
fi

BEV_DAGGER_CKPT="$OUT/bev_dagger_finetuned/checkpoints/gated_fusion/best.pt"
if [ -f "$BEV_DAGGER_CKPT" ]; then
  echo "=== [3/5] Skipping Phase B.2 BEV Fine-Tune (already complete: $BEV_DAGGER_CKPT) ==="
else
  echo "=== [3/5] Phase B.2: Warm-Start Fine-Tune BEV Perception on Base + DAgger Hard Frames ==="
  # Collect a small fresh base set on disjoint seeds (100+) if not already present, then merge with DAgger frames
  if [ ! -f "$OUT/bev_base/manifest.json" ]; then
    python -m src.perception.dataset \
      --output-dir "$OUT/bev_base" \
      --num-episodes 40 \
      --num-multicycle-scenes 300 \
      --seed 100
  fi
  python -c "
from pathlib import Path
from src.data.dagger_miner import merge_perception_datasets
m = merge_perception_datasets(
    base_dir=Path('$OUT/bev_base'),
    dagger_dir=Path('$OUT/dagger_round1/bev_dagger'),
    output_dir=Path('$OUT/bev_merged'),
    dagger_repeat=3,
)
print('[merge_bev] Merged dataset counts:', m['counts'])
"
  python -m src.perception.train_perception \
    --dataset-dir "$OUT/bev_merged" \
    --output-dir "$OUT/bev_dagger_finetuned" \
    --modes gated_fusion \
    --dual-camera \
    --init-from "$BEV_CKPT" \
    --epochs "$DAGGER_BEV_EPOCHS" \
    --batch-size 8 \
    --lr 2e-4 \
    --modality-dropout 0.25
fi

echo "=== [4/5] Phase B.3: Replay-Mixed DAgger Fine-Tuning of SmolVLA ==="
python -m src.train.train_smolvla \
  --dataset-dir "$OUT/dagger_round1/dataset_dagger" \
  --output-dir "$OUT/vla_dagger_finetuned" \
  --run-name smolvla_v23_dagger \
  --resume-from-checkpoint "$VLA_CKPT" \
  --augment-vision \
  --steps "$DAGGER_VLA_STEPS" \
  --batch-size 32 \
  --lr 5e-5 \
  --warmup-steps 100 \
  --save-every 1000 \
  --precision bf16

VLA_DAGGER_CKPT="$OUT/vla_dagger_finetuned/checkpoints/smolvla_v23_dagger/latest"

echo "=== [5/5] Phase B.4: 4-Tier ODD Benchmark AFTER DAgger (Exact Same Held-Out Seeds 8100+) ==="
python -m src.eval.odd_benchmark \
  --vla-checkpoint "$VLA_DAGGER_CKPT" \
  --bev-checkpoint "$BEV_DAGGER_CKPT" \
  "${RESIDUAL_ARGS[@]}" \
  --episodes-per-tier "$EPISODES_PER_TIER" \
  --systems temporal_safe \
  --label-prefix "After-DAgger" \
  --output-dir "$OUT/odd_eval_after"

if [ -n "${HF_TOKEN:-}" ]; then
  echo "=== Syncing v2.3 ODD & DAgger results + checkpoints to HF Hub ($HF_REPO_ID) ==="
  python -c "
from huggingface_hub import HfApi
api = HfApi()
for local_sub, hub_sub in [
    ('$OUT/odd_eval_before', 'v23_odd_dagger/odd_eval_before'),
    ('$OUT/odd_eval_after', 'v23_odd_dagger/odd_eval_after'),
    ('$OUT/dagger_round1/dagger_report.json', 'v23_odd_dagger/dagger_report.json'),
    ('$OUT/bev_dagger_finetuned/checkpoints/gated_fusion', 'v23_odd_dagger/bev_dagger_ckpt'),
    ('$VLA_DAGGER_CKPT', 'v23_odd_dagger/smolvla_v23_dagger'),
]:
    from pathlib import Path
    p = Path(local_sub)
    if p.is_dir():
        api.upload_folder(folder_path=str(p), repo_id='$HF_REPO_ID', repo_type='model', path_in_repo=hub_sub, ignore_patterns=['training_state.pt'])
    elif p.is_file():
        api.upload_file(path_or_fileobj=str(p), repo_id='$HF_REPO_ID', repo_type='model', path_in_repo=hub_sub)
print('[sync] Uploaded v2.3 artifacts to $HF_REPO_ID/v23_odd_dagger')
"
fi
echo "=== DONE! Compare $OUT/odd_eval_before/odd_benchmark.md vs $OUT/odd_eval_after/odd_benchmark.md ==="
