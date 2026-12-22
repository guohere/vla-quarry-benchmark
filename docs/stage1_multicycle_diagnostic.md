# Stage 1 Diagnostic: Hierarchical System-2 / System-1 Multi-Cycle Clearing (Zero-Retrain)

> Evaluated on **Google Colab Pro (NVIDIA L4 24 GB)** via [`notebooks/run_v2_3d_fusion_colab.ipynb`](../notebooks/run_v2_3d_fusion_colab.ipynb) (Cell 8) using [`src/eval/multi_cycle_eval.py`](../src/eval/multi_cycle_eval.py) (`num_episodes=20`, `max_cycles=4`, `weather_mode=clean`, identical seeds across all 3 configurations).
>
> Checkpoints used (hosted on [`deepfakehiddenlayer/vla-quarry-smolvla`](https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla)):
> - System-1 Policy: `smolvla_augmented/latest` (10k-step fine-tuned SmolVLA, zero multi-cycle retraining)
> - System-2 BEV Supervisor: `v2_perception/checkpoints/gated_fusion/best.pt` (20-epoch ego-camera + LiDAR + 4D Radar `gated_fusion`, backed up to HF Hub)

## 1. Overall Multi-Cycle Clearing Performance

| System Configuration | 4/4 Full Clear (%) | >=1 Rock Success (%) | Mean Rocks (/4) | Mean Cycles | S2 Acc (%) | S2 Early-Stop (FN) | S2 False-Loop (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Cycle Scripted Expert (Oracle-S2)** | **85.0%** | 100.0% | 3.85 / 4.00 | 2.30 | 100.0% | 0 | 0 |
| **Oracle-S2 + SmolVLA (clean)** | **0.0%** | 75.0% | 1.10 / 4.00 | 4.00 | 100.0% | 0 | 0 |
| **BEV-S2 + SmolVLA (clean)** | **0.0%** | 60.0% | 0.90 / 4.00 | 3.20 | 91.4% | 6 | 0 |

## 2. Exact Episode & Cycle-2 Failure Taxonomy

| System Configuration | `cleared_4of4` | `out_of_range_scatter` | `sparse_pile_stall` | `s2_early_stop` | `cycle1_failed` | `contamination` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Cycle Scripted Expert (Oracle-S2)** | 17 | 3 | 0 | 0 | 0 | 0 |
| **Oracle-S2 + SmolVLA (clean)** | 0 | 10 | 0 | 0 | 10 | 0 |
| **BEV-S2 + SmolVLA (clean)** | 0 | 5 | 0 | 6 | 9 | 0 |

## 3. Cycle-2 Conditional Breakdown (Episodes Where Cycle 1 Cleared 1-3 Rocks)

| System Configuration | Reached Cycle 2 | Cleared 4/4 | Out-of-Range Scatter | Sparse-Pile Stall | S2 Early-Stop | Contamination |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Cycle Scripted Expert (Oracle-S2)** | 20 | 17 | 3 | 0 | 0 | 0 |
| **Oracle-S2 + SmolVLA (clean)** | 10 | 0 | 10 | 0 | 0 | 0 |
| **BEV-S2 + SmolVLA (clean)** | 8 | 0 | 5 | 0 | 3 | 0 |

## Key Engineering Takeaways (Before Stage 2)

1. **System-1 Out-of-Range Scatter Is the Dominant Bottleneck (10/10 Cycle-2 Failures under Oracle-S2):** Every single `Oracle-S2 + SmolVLA` episode that reached Cycle 2 failed because Cycle 1's scoop pushed the remaining 1–3 uncaptured boulders outside the `±12 cm` v1 training spawn box (`out_of_range_scatter = 10`, `sparse_pile_stall = 0`, `contamination = 0`).
2. **Multi-Cycle Retries Already Lift `>=1` Rock Success (`70% -> 75%`):** With `return_to_home()` + explicit `policy.reset()` clearing SmolVLA's action chunk buffer, `Oracle-S2 + SmolVLA` recovered episodes that missed on Cycle 1 without any cross-contamination.
3. **v2 BEV Supervisor (`BEV-S2`) Achieves `91.4%` Decision Accuracy with `0` False Loops:** Masking out the left/right hopper footprints prevented already-dumped boulders from triggering spurious cycles (`0` FP). The `6` early-stop false negatives reflect the 20-epoch quick-trained BEV model's `10.6%` rock-class 3D mIoU when only 1–2 small rocks remain scattered.
4. **Actionable Stage 2 Prescription:** Collect targeted multi-cycle scattered-rock & brisk inertial-undercut demonstrations (using our `85.0%` 4/4 Multi-Cycle Scripted Expert) covering rocks displaced up to `+45 cm` beyond the nominal pad, rather than collecting more Cycle-1 demos.
