# Hierarchical System-2 / System-1 Multi-Cycle Clearing Report (Stage 1 → Stage 2 → Strategy 1 & 2a → v2.2)

> Evaluated on **Google Colab Pro (NVIDIA L4 24 GB)** via [`notebooks/run_v2_3d_fusion_colab.ipynb`](../notebooks/run_v2_3d_fusion_colab.ipynb) using [`src/eval/multi_cycle_eval.py`](../src/eval/multi_cycle_eval.py) (`num_episodes=20`, `max_cycles=4`, `weather_mode=clean`, `min_pad_voxels=3`, **identical 20 unseen seeds `seed=5000`** across every configuration).
>
> All checkpoints & evaluation JSON/MD artifacts are independently verified and hosted on Hugging Face Hub ([`deepfakehiddenlayer/vla-quarry-smolvla`](https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla)):
> - **Stage 1 System-1 Policy:** `smolvla_augmented/latest` (10k-step v1 SmolVLA, zero multi-cycle retraining)
> - **Stage 2 System-1 Policy:** `smolvla_stage2_multicycle/latest` (+5k continuation fine-tune on 240 episodes: 120 Cycle-1 replay + 120 realistic post-Cycle-1/2 scattered cleanup episodes, `35,313` frames, `mean_scatter = 38.3 cm`, `float32` master weights + `bf16` AMP, `lr = 5e-5`, `loss: 0.0540 -> 0.0035`, `11.38 GB` peak VRAM)
> - **System-2 BEV Supervisor (Sections 1-4):** `v2_perception/checkpoints/gated_fusion/best.pt` (20-epoch ego-camera + LiDAR + 4D Radar `gated_fusion`)
> - **HF Artifact Paths:** `stage2_multicycle/eval_20ep`, `stage2_multicycle/sweep_n15`, `stage2_multicycle/sweep_n10`, `stage2_multicycle/strategy2a_residual_n15`, `stage2_multicycle/gap1_bev_s2_v22_dualcam_n15`, `stage2_multicycle/weather_sweep_v22_dualcam_n15`

---

## 1. Stage 1 (Zero-Retrain) → Stage 2 (+5k Scattered-Rock FT, `n_action_steps=50`)

| System Configuration | 4/4 Full Clear (%) | >=1 Rock Success (%) | Mean Rocks (/4) | Mean Cycles | S2 Acc (%) | S2 Early-Stop (FN) | S2 False-Loop (FP) | Contamination |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Cycle Scripted Expert (Oracle-S2)** | **85.0%** *(17/20)* | **100.0%** | **3.85 / 4.00** | 2.30 | 100.0% | 0 | 0 | 0 |
| **Stage 1: Oracle-S2 + SmolVLA (10k, zero-retrain)** | 0.0% *(0/20)* | 75.0% *(15/20)* | 1.10 / 4.00 | 4.00 | 100.0% | 0 | 0 | 0 |
| **Stage 1: BEV-S2 + SmolVLA (10k, zero-retrain)** | 0.0% *(0/20)* | 60.0% *(12/20)* | 0.90 / 4.00 | 3.20 | **91.4%** | 6 | 0 | 0 |
| **Stage 2: Oracle-S2 + SmolVLA (+5k FT, `n=50`)** | **10.0%** *(2/20)* | **80.0%** *(16/20)* | **1.75 / 4.00** *(+59%)* | 3.80 | 100.0% | 0 | 0 | 0 |
| **Stage 2: BEV-S2 + SmolVLA (+5k FT, `n=50`)** | **10.0%** *(2/20)* | **75.0%** *(15/20)* | **1.65 / 4.00** *(+83%)* | 2.95 | 85.1% | 8 | 2 | 0 |

---

## 2. Strategy 1 — Zero-Retrain Closed-Loop Replanning Sweep (`n_action_steps = 50 / 15 / 10`)

To test whether open-loop 50-step (`5.0 s`) chunk blindness caused the `10%` 4/4 ceiling, we kept the exact Stage 2 `smolvla_stage2_multicycle/latest` weights frozen and swept `n_action_steps` under `Oracle-S2`:

| `n_action_steps` (Replan Period) | 4/4 Full Clear (%) | >=1 Rock Success (%) | Mean Rocks (/4) | Mean Cycles | Mean S1 Latency | Control Loop | `out_of_range_scatter` | `cycle1_failed` | Contam. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`50`** *(5.0 s — baseline)* | **10.0%** *(2/20)* | 80.0% *(16/20)* | 1.75 / 4.00 | 3.80 | **12.86 ms** | **77.8 Hz** | 10 | 8 | 0 |
| **`15`** *(1.5 s — mid closed-loop)* | 5.0% *(1/20)* | **95.0%** *(19/20)* | **1.90 / 4.00** | 3.90 | 29.56 ms | 33.8 Hz | **8** | 11 | 0 |
| **`10`** *(1.0 s — dense closed-loop)* | **10.0%** *(2/20)* | 75.0% *(15/20)* | 1.65 / 4.00 | 3.90 | 41.15 ms | 24.3 Hz | **8** | 10 | 0 |

**Verdict:** Replanning every `1.5 s` (`n=15`) lifted `>=1`-rock recovery to **`95.0%` (19/20)** and mean rocks to **`1.90 / 4.00`** at `33.8 Hz`, but **4/4 clear stayed flat (`10% / 5% / 10%`)** with `8/9`–`8/10` Cycle-2 failures remaining `out_of_range_scatter` — proving the primary bottleneck is **2D→3D metric spatial grounding**, not control frequency.

---

## 3. Strategy 2a — Zero-Retrain System-2 3D `(x, y)` Dig-Phase Residual + System-1 SmolVLA (`n=15`)

*Hybrid Residual Controller:* System-2 extracts the densest remaining boulder cluster's metric 3D `(x, y)` centroid on the hopper-masked pad (`Oracle-S2` exact centroid vs. `BEV-S2` zero-GT predicted 3D voxel centroid), maps it via radial-preserving loader kinematics (`r_nom = 1.177 m`) to `(base_x, turret_yaw)`, and blends only `(base_x, turret_yaw)` during the ground-level dig phase while latching strictly to `0.0` before lift/slew/dump (leaving SmolVLA in full control of boom/stick/bucket scooping and language-conditioned hopper dumping).

| Hybrid Residual Configuration (`n_action_steps=15`) | 4/4 Full Clear (%) | >=1 Rock Success (%) | Mean Rocks (/4) | Mean Cycles | S2 Acc (%) | S2 FN / FP | Mean S1 Lat. | Contam. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oracle-S2 3D Residual + SmolVLA** | **45.0%** *(9/20, 9× vs n=15 RGB)* | **100.0%** *(20/20)* | **3.25 / 4.00** *(+71%)* | **3.30** | 100.0% | 0 / 0 | 29.47 ms *(33.9 Hz)* | **0** |
| **BEV-S2 3D Residual + SmolVLA** *(zero GT)* | **10.0%** *(2/20)* | **85.0%** *(17/20)* | **2.15 / 4.00** *(+30% vs Stage 2)* | **3.05** | **88.4%** | 6 / 2 | 28.17 ms *(35.5 Hz)* | 1 |

---

## 4. Exact Episode & Cycle-2 Failure Taxonomy (All Configurations, `seed=5000`)

| System Configuration | `cleared_4of4` | `out_of_range_scatter` | `sparse_pile_stall` | `s2_early_stop` | `cycle1_failed` | `contamination` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Cycle Scripted Expert (Oracle-S2)** | 17 | 3 | 0 | 0 | 0 | 0 |
| **Stage 1: Oracle-S2 + SmolVLA (10k, `n=50`)** | 0 | 10 | 0 | 0 | 10 | 0 |
| **Stage 1: BEV-S2 + SmolVLA (10k, `n=50`)** | 0 | 5 | 0 | 6 | 9 | 0 |
| **Stage 2: Oracle-S2 + SmolVLA (+5k FT, `n=50`)** | 2 | 10 | 0 | 0 | 8 | 0 |
| **Stage 2: BEV-S2 + SmolVLA (+5k FT, `n=50`)** | 2 | 4 | 0 | 8 | 6 | 0 |
| **Strategy 1: Oracle-S2 + SmolVLA (`n=15`)** | 1 | 8 | 0 | 0 | 11 | 0 |
| **Strategy 1: Oracle-S2 + SmolVLA (`n=10`)** | 2 | 8 | 0 | 0 | 10 | 0 |
| **Strategy 2a: Oracle-S2 3D Residual + SmolVLA (`n=15`)** | **9** | **5** | 0 | 0 | **6** | **0** |
| **Strategy 2a: BEV-S2 3D Residual + SmolVLA (`n=15`)** | 2 | 6 | 0 | 6 | **5** | 1 |

---

## 5. v2.2 — Dual-Camera BEV-S2 & 4-Weather Closed-Loop Sweep (`n=15`)

System-1 stays frozen at `smolvla_stage2_multicycle/latest`. System-2 is retrained on scattered-rock multi-cycle scenes with both `cabin_cam` and `overhead_cam`, and decodes sub-voxel soft-probability centroids. The Strategy 2a dig-phase residual and the 20 seeds are unchanged.

| Weather | 4/4 Full Clear (%) | >=1 Rock (%) | Mean Rocks (/4) | Mean Cycles | S2 Acc (%) | S2 FN / FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean` | **70.0%** *(14/20)* | **100.0%** | **3.40 / 4.00** | 2.65 | 95.6% | 2 / 1 |
| `low_light` | 55.0% *(11/20)* | 90.0% | 3.10 / 4.00 | 3.05 | 87.5% | 3 / 6 |
| `dense_dust` | 10.0% *(2/20)* | 45.0% | 1.70 / 4.00 | 3.55 | 94.7% | 4 / 0 |
| `dust_low_light` | 0.0% *(0/20)* | 20.0% | 0.45 / 4.00 | 3.60 | 94.7% | 4 / 0 |

| Weather (episodes) | `cleared_4of4` | `out_of_range_scatter` | `sparse_pile_stall` | `s2_early_stop` | `cycle1_failed` | `contamination` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean` | 14 | 3 | 0 | 2 | 1 | 0 |
| `low_light` | 11 | 1 | 0 | 3 | 5 | 0 |
| `dense_dust` | 2 | 3 | 0 | 4 | 5 | 6 |
| `dust_low_light` | 0 | 1 | 0 | 2 | 9 | 8 |

- **Second camera matters:** the same v2.2 training with only the ego camera (`gap1_bev_s2_v22_n15`) reached just `5.0%` 4/4 with 11 contaminated episodes in clean weather.
- **Clean:** zero-GT BEV-S2 went from `10.0%` to `70.0%` 4/4, passing the earlier Oracle-S2 residual run (`45.0%`) and approaching the scripted expert (`85.0%`).
- **Dust:** System-2's rocks-remaining accuracy holds at `94.7%`, but System-1 misses Cycle 1 or contaminates a hopper. Its RGB input carries almost no signal there.
- These numbers use a **dual-camera** System-2, so they must not be mixed with the v2.0 `ego_camera_only` perception table in the README.

---

## Key Causal Factorization Takeaways

1. **Metric 3D `(x, y)` Grounding Shatters the Pure-RGB Ceiling Without Retraining:** Keeping the exact same 450M SmolVLA weights frozen and injecting System-2's metric 3D `(x, y)` dig-phase residual (`Oracle-S2 3D Residual + SmolVLA`) jumped 4/4 full clears **`9×`** (`5.0% → 45.0%`), lifted `>=1`-rock success to **`100.0%` (20/20)**, and boosted mean rocks to **`3.25 / 4.00`** (`84%` of the `3.85/4` physics oracle expert, `0` contamination). SmolVLA's motor skill was already strong; pure-RGB 2D→3D coordinate estimation on displaced 7 cm boulders was the true bottleneck.
2. **Clean Separation of System-1 vs. System-2 Bottlenecks:** Under zero-GT `BEV-S2 3D Residual + SmolVLA`, mean rocks climbed from `0.90` (Stage 1) → `1.65` (Stage 2) → **`2.15 / 4.00`** (`+139%` overall, `85.0%` `>=1` rock), while the gap to `Oracle-S2 3D Residual` (`45%` / `3.25`) cleanly isolates **System-2's 3D centroid resolution on isolated 7 cm stones** (`10 cm` voxel grid + `6` early-stop FNs).
3. **v2.2 Closed the Clean-Weather Perception Gap; Dust Is Now a Control Problem:** Better System-2 training data, dual cameras and soft centroids took zero-GT 4/4 clears from `10.0%` to `70.0%`. In `dense_dust` the supervisor remains accurate while RGB-only System-1 fails, so the next step is a state-only residual policy that acts on System-2's target rather than on pixels.
