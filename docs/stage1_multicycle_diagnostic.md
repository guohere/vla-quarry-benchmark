# Hierarchical System-2 / System-1 Multi-Cycle Clearing Report (Stage 1 → Stage 2)

> Evaluated on **Google Colab Pro (NVIDIA L4 24 GB)** via [`notebooks/run_v2_3d_fusion_colab.ipynb`](../notebooks/run_v2_3d_fusion_colab.ipynb) (Cells 8 & 9) using [`src/eval/multi_cycle_eval.py`](../src/eval/multi_cycle_eval.py) (`num_episodes=20`, `max_cycles=4`, `weather_mode=clean`, `min_pad_voxels=3`, identical seeds across all configurations).
>
> Checkpoints & evaluation artifacts hosted on Hugging Face Hub ([`deepfakehiddenlayer/vla-quarry-smolvla`](https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla)):
> - Stage 1 System-1 Policy: `smolvla_augmented/latest` (10k-step v1 SmolVLA, zero multi-cycle retraining)
> - Stage 2 System-1 Policy: `smolvla_stage2_multicycle/latest` (+5k continuation fine-tune on 240 episodes: 120 Cycle-1 replay + 120 realistic post-Cycle-1/2 scattered cleanup episodes, `35,313` frames, `mean_scatter = 38.3 cm`, `float32` master weights + `bf16` AMP, `lr = 5e-5`, `loss: 0.0540 -> 0.0035`, `11.38 GB` peak VRAM)
> - System-2 BEV Supervisor: `v2_perception/checkpoints/gated_fusion/best.pt` (20-epoch ego-camera + LiDAR + 4D Radar `gated_fusion`)

## 1. Overall Stage 1 → Stage 2 Multi-Cycle Progression (Apples-to-Apples, `min_pad_voxels=3`)

| System Configuration | 4/4 Full Clear (%) | >=1 Rock Success (%) | Mean Rocks (/4) | Mean Cycles | S2 Acc (%) | S2 Early-Stop (FN) | S2 False-Loop (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Cycle Scripted Expert (Oracle-S2)** | **85.0%** *(17/20)* | **100.0%** | **3.85 / 4.00** | 2.30 | 100.0% | 0 | 0 |
| **Stage 1: Oracle-S2 + SmolVLA (10k, zero-retrain)** | 0.0% *(0/20)* | 75.0% *(15/20)* | 1.10 / 4.00 | 4.00 | 100.0% | 0 | 0 |
| **Stage 1: BEV-S2 + SmolVLA (10k, zero-retrain)** | 0.0% *(0/20)* | 60.0% *(12/20)* | 0.90 / 4.00 | 3.20 | **91.4%** | 6 | 0 |
| **Stage 2: Oracle-S2 + SmolVLA (+5k scattered-rock FT)** | **10.0%** *(2/20)* | **80.0%** *(16/20)* | **1.75 / 4.00** *(+59%)* | 3.80 | 100.0% | 0 | 0 |
| **Stage 2: BEV-S2 + SmolVLA (+5k scattered-rock FT)** | **10.0%** *(2/20)* | **75.0%** *(15/20)* | **1.65 / 4.00** *(+83%)* | 2.95 | 85.1% | 8 | 2 |

## 2. Exact Episode Failure Taxonomy

| System Configuration | `cleared_4of4` | `out_of_range_scatter` | `sparse_pile_stall` | `s2_early_stop` | `cycle1_failed` | `contamination` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Cycle Scripted Expert (Oracle-S2)** | 17 | 3 | 0 | 0 | 0 | 0 |
| **Stage 1: Oracle-S2 + SmolVLA (10k)** | 0 | 10 | 0 | 0 | 10 | 0 |
| **Stage 1: BEV-S2 + SmolVLA (10k)** | 0 | 5 | 0 | 6 | 9 | 0 |
| **Stage 2: Oracle-S2 + SmolVLA (+5k FT)** | **2** | 10 | 0 | 0 | **8** | 0 |
| **Stage 2: BEV-S2 + SmolVLA (+5k FT)** | **2** | 4 | 0 | 8 | **6** | 0 |

## 3. Cycle-2 Conditional Breakdown (Episodes Where Cycle 1 Cleared 1–3 Rocks)

| System Configuration | Reached Cycle 2 | Cleared 4/4 | Out-of-Range Scatter | Sparse-Pile Stall | S2 Early-Stop | Contamination |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Cycle Scripted Expert (Oracle-S2)** | 20 | 17 | 3 | 0 | 0 | 0 |
| **Stage 1: Oracle-S2 + SmolVLA (10k)** | 10 | 0 | 10 | 0 | 0 | 0 |
| **Stage 1: BEV-S2 + SmolVLA (10k)** | 8 | 0 | 5 | 0 | 3 | 0 |
| **Stage 2: Oracle-S2 + SmolVLA (+5k FT)** | 12 | **2** | 10 | 0 | 0 | 0 |
| **Stage 2: BEV-S2 + SmolVLA (+5k FT)** | 11 | **1** | 4 | 0 | 6 | 0 |

## Key Engineering Takeaways

1. **50/50 Replay + Conservative Continuation Fine-Tuning Delivered Real Gains Without Forgetting:** Continuing from `smolvla_augmented/latest` with `float32` master weights + `bf16` AMP at `lr = 5e-5` lifted autonomous `BEV-S2 + SmolVLA` mean rocks cleared **`+83%`** (`0.90 -> 1.65 / 4.00`), `>=1`-rock success **`+15 pp`** (`60% -> 75%`), unlocked the first autonomous **4/4 full clears (`0% -> 10%`)**, and kept **zero contamination** across all 40 evaluated episodes.
2. **Precision Ceiling of Open-Loop RGB Action Chunking on Isolated Boulders:** Even at `train_loss = 0.0035`, `10/10` remaining Cycle-2 failures under `Oracle-S2` are `out_of_range_scatter`. Capturing an isolated 7 cm ellipsoid boulder displaced `+35–45 cm` requires sub-3 cm lateral alignment during a brisk 5-step (`0.5 s`) undercut—exposing the precision bottleneck of pure RGB 50-step open-loop chunking and motivating explicit **System-2 BEV `(x, y)` goal conditioning** for System-1.
