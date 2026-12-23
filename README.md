# VLA Quarry Benchmark — Language-Conditioned Earthmoving & Material Sorting with SmolVLA

> **Interactive Project Showcase:** [`https://guohere.github.io/vla-quarry-benchmark/`](https://guohere.github.io/vla-quarry-benchmark/) · **Hugging Face Hub:** [`deepfakehiddenlayer/vla-quarry-smolvla`](https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla) · **Technical Blog:** [`docs/TECHNICAL_BLOG.md`](docs/TECHNICAL_BLOG.md)

An end-to-end **Vision-Language-Action (VLA)** robotics benchmark built with **MuJoCo** and **Hugging Face LeRobot (`lerobot/smolvla_base`)**. A simulated 5-DoF articulated quarry loader perceives a worksite through dual RGB cameras (`overhead_cam` and `cabin_cam`) plus 10-D proprioception and executes continuous hydraulic-style joint control conditioned on natural-language instructions.

---

## Demo: From Pretrained Model to Final System

![The same simulated scene at four stages of development](assets/progression.gif)

The same MuJoCo scene (seed `5372`, 4x speed) at four stages of development. The goal is to move all 4 target rocks. This is simulation, not real hardware, and the scene was picked because it shows the steps clearly. The table covers 20 unseen seeds (`seed=5000`, clean weather), the same 20 for every stage:

| Stage | What was added | 4/4 Full Clear | Mean Rocks (/4) |
| :--- | :--- | :---: | :---: |
| 1. Pretrained SmolVLA | `lerobot/smolvla_base` weights, no fine-tuning | 0% *(0/20)* | 0.00 |
| 2. Fine-tuned SmolVLA (v1) | 10k steps on demonstrations, two cameras only | 0% *(0/20)* | 0.90 |
| 3. + 3D perception (v2.2) | +5k steps on scattered rocks, replanning every 15 steps, camera + LiDAR + radar System-2 that aims each scoop | 60% *(12/20)* | 3.20 |
| **4. + Residual RL (final)** | Small PPO policy that corrects the joint commands | **75%** *(15/20)* | **3.50** |

Stage 3 is the baseline rerun that shares its sampling noise with stage 4; the first published v2.2 run scored 70%. Reproduce the recording with [`src/eval/render_progression.py`](src/eval/render_progression.py).

## Earlier Component Demos

### Side-by-Side Before vs. After Visual Augmentation (`dust_haze` Stress Test)
Identical initial quarry scene & dust degradation — **Left:** Baseline SmolVLA (clean training only) vs. **Right:** SmolVLA + Vision Augmentation:

![Before vs After Dust Haze Comparison](assets/before_after_dust_haze.gif)

### Harsh-Environment Visual Robustness Ablation & Throughput (NVIDIA L4)

![Harsh-Environment Visual Robustness Ablation](assets/robustness_ablation.png)

> Full HD MP4 rollouts, 160-episode LeRobot dataset, and fine-tuned SmolVLA checkpoints are hosted on Hugging Face Hub: [`deepfakehiddenlayer/vla-quarry-smolvla`](https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla).
>
> **Deep-Dive Technical Report / Blog:** Read the full engineering write-up (motivation, architecture, ablations, debugging forensics & references) in [`docs/TECHNICAL_BLOG.md`](docs/TECHNICAL_BLOG.md).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sim["MuJoCo Quarry Worksite (10 Hz)"]
        OV["overhead_cam (256x256 RGB)"]
        CB["cabin_cam (256x256 RGB)"]
        ST["Proprioception (qpos5 + qvel5)"]
        PT["Perturbation Hook: clean / dust_haze / low_light / cam_jitter"]
        OV --> PT
        CB --> PT
    end

    TXT["Natural Language Prompt\n(4 Canonical + Paraphrases)"]

    subgraph Policy["SmolVLA (lerobot/smolvla_base, 450M)"]
        VLM["SmolVLM Multi-View Vision-Language Encoder\n(overhead->camera1, cabin->camera2, empty_cameras=1)"]
        FLOW["Flow-Matching Action Expert\n(50-step Action Chunking)"]
        VLM --> FLOW
    end

    PT --> VLM
    TXT --> VLM
    ST --> FLOW
    FLOW -->|"Normalized 5-DoF Joint Targets [-1, 1]"| Sim
```

---

## Key Capabilities

1. **5-DoF Physics-Accurate Quarry Simulation (`assets/quarry_loader.xml`, `src/env/quarry_env.py`):**
   - Articulated tracked loader (`base_x`, `turret_yaw`, `boom_pitch`, `stick_pitch`, `bucket_curl`) with a composite concave scoop bucket and beveled low-friction cutting lip.
   - Two randomized material clusters (`grey_rock` and `red_ore`, `±0.12 m` jitter) and two color/shape-coded dump hoppers (`left_hopper` amber square beacon, `right_hopper` cobalt round beacon).
   - **Spatial Alignment Design:** Both `overhead_cam` and `cabin_cam` share the same left/right orientation (`+Y = LEFT`, `-Y = RIGHT`) to preserve zero-shot spatial alignment with `SmolVLM`.
2. **Hand-Coded Reference Controller (Closed-Form IK) & `LeRobotDataset` Pipeline (`src/data/`):**
   - **What it is:** a hand-written program with no learning. It reads the exact rock positions from the simulator, uses inverse kinematics to turn bucket positions into joint angles, and plays a fixed sequence: line up, lower, scoop, curl, lift, swing to the hopper, dump, shake.
   - **Multi-cycle use:** it returns home, checks what is left and plans again, for up to 4 cycles, with a faster, flatter scoop for the last 1-2 rocks. It records SmolVLA's training demonstrations and serves as a yardstick (85% 4/4), not an upper limit.
   - 7-phase minimum-jerk trajectory planner achieving **>95% success** with zero cross-contamination across randomized layouts.
   - Direct export to Hugging Face `LeRobotDataset` format (plus a lightweight schema-identical local backend for fast CPU dry-runs).
3. **Model-Agnostic Policy Training, Selective PEFT/LoRA & Experiment Tracking (`src/policies/registry.py`, `src/train/train_policy.py`):**
   - **Pluggable Policy Registry (`--policy-arch smolvla | act | diffusion`):** Decouples canonical dataset/env contracts from model-specific camera remapping, temporal windows (`delta_timestamps`), and pre/post-processors—allowing Flow-Matching VLAs (`SmolVLA`), Action Chunking Transformers (`ACT`), and `DiffusionPolicy` to swap into the exact same training loop and evaluation harness via YAML configs (`configs/*.yaml`).
   - **Selective LoRA + Zero-Overhead Export (`--use-lora`):** Attaches PEFT LoRA adapters (`r=16, alpha=32`) selectively to the VLM backbone while keeping the continuous Flow-Matching Action Expert & state/action projections full-rank, then exports merged weights (`merge_and_unload()`) so inference retains full native Hz.
   - **Reproducible Ops:** Crash-resilient checkpoints every `2,500` steps with automatic Hugging Face Hub sync (`--hf-repo-id`, `--resume-from-hf`), optional Weights & Biases logging (`--wandb`), and controlled `--augment-vision` vs. `--no-augment-vision` ablation.
4. **4-Part Benchmark Suite & Split-Screen Telemetry HUD (`src/eval/`):**
   - **Standard Generalization** (40 unseen randomized scenes)
   - **Counterfactual Prompt Grounding** (20 identical initial scenes × 2 contrasting prompts → Prompt Switch Accuracy %)
   - **Real-Time Control Loop Timing** (mean/p95 latency in ms & throughput in Hz)
   - **Harsh-Environment Visual Robustness Sweep** across `clean`, `dust_haze`, `low_light`, and `cam_jitter`

---

## Quickstart

### 1. Local CPU Verification (Windows / Linux / macOS)

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install mujoco gymnasium numpy scipy opencv-python-headless imageio imageio-ffmpeg pillow pytest torch

# Run unit & physics smoke tests (>95% hand-coded reference success, dual-cam shapes, SmolVLA batch schema)
pytest -v tests/test_pipeline.py

# Collect a 4-episode dry-run dataset locally
python -m src.data.collect_demos --dry-run --output-dir ./outputs

# Render a split-screen demo of the hand-coded reference controller (MP4 + GIF) locally
python -m src.eval.render_demo --policy-type expert --output-dir ./outputs --filename-stem expert_demo
```

### 2. Full End-to-End Training & Evaluation on Google Colab Pro (L4 / A100)

Open [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb) in Google Colab Pro with an **L4 or A100 GPU runtime** and run Cells 1–5 top-to-bottom. All datasets, checkpoints, metrics, and rendered videos persist automatically to Google Drive (`/content/drive/MyDrive/vla_quarry_benchmark`).

Or invoke the CLI modules directly on any CUDA Linux box:

```bash
export MUJOCO_GL=egl

# 1. Generate 160 balanced episodes in LeRobotDataset format
python -m src.data.collect_demos --output-dir ./outputs --num-episodes 160 --backend lerobot

# 2. Train ANY registered policy via YAML configs (SmolVLA full, SmolVLA selective LoRA, ACT, Diffusion)
python -m src.train.train_policy --config configs/smolvla_baseline.yaml --dataset-dir ./outputs/dataset --output-dir ./outputs
python -m src.train.train_policy --config configs/smolvla_augmented.yaml --dataset-dir ./outputs/dataset --output-dir ./outputs --wandb
python -m src.train.train_policy --config configs/smolvla_lora_augmented.yaml --dataset-dir ./outputs/dataset --output-dir ./outputs --wandb
python -m src.train.train_policy --config configs/act_baseline.yaml --dataset-dir ./outputs/dataset --output-dir ./outputs

# 3. Model-agnostic multi-checkpoint benchmark (auto-detects SmolVLA / ACT / Diffusion per checkpoint)
python -m src.eval.evaluate_vla --policy-type smolvla \
    --checkpoints "SmolVLA Baseline=./outputs/checkpoints/smolvla_baseline/latest" \
                  "SmolVLA + Vision Aug=./outputs/checkpoints/smolvla_augmented/latest" \
                  "SmolVLA + LoRA=./outputs/checkpoints/smolvla_lora_augmented/latest" \
                  "ACT Baseline=./outputs/checkpoints/act_baseline/latest" \
    --output-dir ./outputs

# 4. Render split-screen counterfactual HUD demo + Before/After dust-haze comparison GIF/MP4
python -m src.eval.render_demo --policy-type smolvla \
    --checkpoint ./outputs/checkpoints/smolvla_augmented/latest \
    --output-dir ./outputs

python -m src.eval.render_demo \
    --compare-baseline ./outputs/checkpoints/smolvla_baseline/latest \
    --compare-augmented ./outputs/checkpoints/smolvla_augmented/latest \
    --compare-mode dust_haze --output-dir ./outputs
```

---

## Quantitative Benchmark & Visual-Robustness Ablation

Evaluated on **NVIDIA L4 (24 GB)** in headless MuJoCo (`MUJOCO_GL=egl`) with 10-step settled early termination (`n_action_steps=50`, `batch_size=32`, `bf16`) on 160 balanced demonstrations from the hand-coded controller (`31,040` dual-camera frames). Checkpoints, datasets, and full HD rollouts hosted on Hugging Face: [`deepfakehiddenlayer/vla-quarry-smolvla`](https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla).

### 1. Overall Performance, Counterfactual Grounding & Scaling Curve

| Model | Standard Success (%) | Counterfactual Switch Acc (%) | Mean Steps to Success | Mean Latency (ms) | p95 Latency (ms) | Control Loop (Hz) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hand-Coded Reference Controller (told rock positions)** | 100.0% *(40/40)* | 100.0% | ~185 | — | — | — |
| **SmolVLA Baseline (5k steps)** | 20.0% | 5.0% | 176.4 | 12.30 | 5.61 | **81.3 Hz** |
| **SmolVLA + Vision Aug (5k steps)** | 50.0% | 15.0% | — | 12.61 | 5.86 | **79.3 Hz** |
| **SmolVLA + Vision Aug (10k steps)** | **70.0%** | **55.0%** *(11/20)* | **172.7** | 12.86 | 5.62 | **77.8 Hz** |

### 2. Harsh-Environment Visual Robustness Ablation (Baseline 5k vs. Vision Aug 10k)

| Visual Condition | **SmolVLA Baseline (5k)** | **SmolVLA + Vision Aug (5k)** | **SmolVLA + Vision Aug (10k)** | **Delta (10k Aug − Base)** |
| :--- | :---: | :---: | :---: | :---: |
| `clean` | 10.0% | 55.0% | **70.0%** | **+60.0 pp** |
| `dust_haze` | 0.0% | 50.0% | **60.0%** | **+60.0 pp** |
| `low_light` | 0.0% | 45.0% | **65.0%** | **+65.0 pp** |
| `cam_jitter` | 0.0% | 35.0% | **55.0%** | **+55.0 pp** |

### 3. Per-Task Generalization Breakdown (Clean, 40 Unseen Layouts)

| Task Instruction | **SmolVLA Baseline (5k)** | **SmolVLA + Vision Aug (5k)** | **SmolVLA + Vision Aug (10k)** |
| :--- | :---: | :---: | :---: |
| `scoop the grey rocks into the left hopper` | 10.0% | 50.0% | **70.0%** |
| `scoop the grey rocks into the right hopper` | 20.0% | 40.0% | **60.0%** |
| `move the red ore into the left hopper` | 30.0% | 60.0% | **70.0%** |
| `move the red ore into the right hopper` | 20.0% | 50.0% | **80.0%** |

---

## v2.0 Benchmark: Ego-Mounted 3D BEV Sensor Fusion & TensorRT FP16 Edge Deployment

Passive RGB vision hits a physical ceiling in blinding quarry dust storms and unlit night shifts. **v2.0** (`src/env/sensors.py`, `src/perception/`) extends the quarry with synchronized **ego-mounted `cabin_cam` RGB + 16-beam 3D LiDAR** (Beer-Lambert dust attenuation & airborne backscatter) **+ 77 GHz 4D Doppler Radar** (dust-penetrating, with realistic sparsity, `2.5°/5.5°` angular jitter, and metallic multipath ghosts), evaluated on a 50% side-swapped 3D occupancy & detection dataset (`batch_size=16`, `epochs=30`, `lr=1e-3`, `15%` feature-level modality dropout, identical BEV FPN + FlashOcc + CenterPoint heads across all 5 modes).

### 1. Foreground 3D Semantic Occupancy mIoU (%) Across Weather Conditions (30 Epochs, Ego-Camera)

| Model | Params | `clean` | `low_light` | `dense_dust` | `dust_low_light` | **Mean (All)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **radar_only** | 1.54M | 59.3% | 59.3% | 59.1% | 59.1% | **59.2%** |
| **camera_only** *(ego `cabin_cam`)* | 1.53M | 64.9% | 63.9% | 61.2% | 58.8% | **62.2%** |
| **lidar_only** | 1.54M | 64.9% | 64.9% | 61.2% | 61.2% | **63.1%** |
| **gated_fusion** *(L4DR + Sigmoid Gate)* | 2.11M | 66.0% | 64.7% | 61.6% | **61.4%** | **63.4%** |
| **naive_fusion** *(BEVFusion Concat)* | 1.91M | **68.9%** | **67.2%** | **62.5%** | **61.4%** | **65.0%** |

### 2. Rock-Class 3D mIoU (`grey_rock` + `red_ore`, 50% Side-Swapped) & 3D Localization

| Model | Rock mIoU (`clean`) | Rock mIoU (`dense_dust`) | 3D Loc Err (`clean`) | 3D Loc Err (`dense_dust`) | 3D Recall@15cm (`dense_dust`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **radar_only** | 8.3% | 7.9% | 24.0 cm | 24.4 cm | 68.0% |
| **lidar_only** | 18.1% | 10.2% | 22.9 cm | 22.3 cm | 74.2% |
| **camera_only** | 19.3% | 11.0% | **13.4 cm** | 21.4 cm | 73.4% |
| **gated_fusion** | 21.4% | 11.2% | 19.8 cm | 21.7 cm | 74.8% |
| **naive_fusion** | **28.7%** | **13.6%** | 18.3 cm | **20.7 cm** | **77.1%** |

### 3. Learned Cross-Modal Reliability Gate Shift (`gated_fusion`, Zero Weather Labels)

| Weather Condition | Camera Weight | LiDAR Weight | 4D Radar Weight |
| :--- | :---: | :---: | :---: |
| `clean` | 0.391 | 0.471 | 0.138 |
| `low_light` | 0.357 *(↓)* | **0.494** *(↑)* | 0.149 *(↑)* |
| `dense_dust` | 0.341 *(↓↓)* | 0.491 | 0.168 *(↑↑)* |
| `dust_low_light` | **0.329** *(↓↓↓)* | **0.496** *(↑)* | **0.175** *(↑↑↑, +27%)* |

### 4. Edge Deployment Latency & Numerical Parity (`QuarryBEVFusionNet`, `batch=1`, CUDA GPU, `8.09 MB` ONNX)

| Backend | Mean Latency (ms) | p95 Latency (ms) | Throughput (FPS) | Speedup vs FP32 | Max Occ Logit Diff | 3D Voxel Agreement |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32 (Eager)** | 6.47 ms | 6.56 ms | 154.5 FPS | 1.00× | 0.0000 | 100.0% |
| **PyTorch FP16 (AMP)** | 9.11 ms | 9.24 ms | 109.8 FPS | 0.71× *(launch-bound)* | — | 100.0% |
| **ONNX Runtime (CUDA EP)** | 3.14 ms | 3.23 ms | 318.2 FPS | 2.06× | 0.0048 | 100.0% |
| **TensorRT FP16 (Native)** | **1.25 ms** | **1.26 ms** | **798.2 FPS** | **5.17×** | 0.0055 | **100.0%** |

---

## v2.1 Benchmark: Hierarchical System-2 / System-1 Multi-Cycle Clearing (Stage 1 → Stage 2 → Strategy 1 & 2a)

To test clearing **all 4/4 target boulders** without gaming bucket geometry or training fragile 600-step monolithic trajectories, [`src/eval/multi_cycle_eval.py`](src/eval/multi_cycle_eval.py) pairs our **v2 3D BEV Fusion model (`gated_fusion`, System-2 supervisor)** with our **SmolVLA policy (System-1 continuous 10 Hz controller)** in a repeated `dig → haul → dump → return_to_home → policy.reset() → inspect_pad` loop (`max_cycles=4`, **identical 20 unseen seeds `seed=5000`** on NVIDIA L4, clean weather, `min_pad_voxels=3`).

- **Stage 1 (Zero-Retrain Diagnostic):** Evaluated v1 `smolvla_augmented/latest` (10k) out of the box, isolating **`10/10` Cycle-2 failures = `out_of_range_scatter`** (`0` stalls, `0` contamination).
- **Stage 2 (Targeted Scattered-Rock FT):** Collected `240` balanced episodes (`35,313` frames: 50/50 Cycle-1 replay + post-Cycle-1/2 scattered cleanup via [`src/data/collect_stage2_demos.py`](src/data/collect_stage2_demos.py)) and continued fine-tuning for `5,000` steps (`float32` master weights + `bf16` AMP, `lr = 5e-5`, `loss: 0.0540 → 0.0035`, `11.38 GB` VRAM, hosted at `smolvla_stage2_multicycle/latest`).
- **Strategy 1 (Zero-Retrain Replanning Horizon Sweep `n_action_steps = 50 / 15 / 10`):** Tested whether open-loop 50-step chunk blindness caused the `10%` 4/4 ceiling. Replanning at `n=15` (`1.5 s`, `33.8 Hz`) lifted `>=1`-rock recovery to **`95.0%` (19/20)** and mean rocks to **`1.90/4`**, while `4/4` stayed flat (`10% / 5% / 10%`) — proving the ceiling is **2D→3D metric spatial grounding**, not control frequency.
- **Strategy 2a (Zero-Retrain Hybrid Residual — System-2 3D `(x, y)` Dig-Phase Residual + System-1 SmolVLA at `n=15`):** System-2 extracts the densest remaining boulder cluster's metric 3D `(x, y)` centroid, maps it via radial-preserving kinematics (`r_nom = 1.177 m`) to `(base_x, turret_yaw)`, blends only during the ground-level dig phase, and latches strictly to `0.0` before lift/slew/dump.

### 1. Full Multi-Cycle Progression & Causal Factorization (Exact Same 20 Unseen Seeds)

| System Configuration | 4/4 Full Clear (%) | >=1 Rock Success (%) | Mean Rocks (/4) | Mean Cycles | S2 Acc (%) | S2 FN / FP | Contamination |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hand-Coded Reference Controller (told rock positions)** | **85.0%** *(17/20)* | **100.0%** | **3.85 / 4.00** | 2.30 | 100.0% | 0 / 0 | 0 |
| **Stage 1: Oracle-S2 + SmolVLA (10k, `n=50`)** | 0.0% *(0/20)* | 75.0% *(15/20)* | 1.10 / 4.00 | 4.00 | 100.0% | 0 / 0 | 0 |
| **Stage 1: BEV-S2 + SmolVLA (10k, `n=50`)** | 0.0% *(0/20)* | 60.0% *(12/20)* | 0.90 / 4.00 | 3.20 | **91.4%** | 6 / 0 | 0 |
| **Stage 2: Oracle-S2 + SmolVLA (+5k FT, `n=50`)** | 10.0% *(2/20)* | 80.0% *(16/20)* | 1.75 / 4.00 *(+59%)* | 3.80 | 100.0% | 0 / 0 | 0 |
| **Stage 2: BEV-S2 + SmolVLA (+5k FT, `n=50`)** | 10.0% *(2/20)* | 75.0% *(15/20)* | 1.65 / 4.00 *(+83%)* | 2.95 | 85.1% | 8 / 2 | 0 |
| **Strategy 1: Oracle-S2 + SmolVLA (`n=15`, `33.8 Hz`)** | 5.0% *(1/20)* | **95.0%** *(19/20)* | 1.90 / 4.00 | 3.90 | 100.0% | 0 / 0 | 0 |
| **Strategy 1: Oracle-S2 + SmolVLA (`n=10`, `24.3 Hz`)** | 10.0% *(2/20)* | 75.0% *(15/20)* | 1.65 / 4.00 | 3.90 | 100.0% | 0 / 0 | 0 |
| **Strategy 2a (Hybrid): Oracle-S2 3D Residual + SmolVLA (`n=15`)** | **45.0%** *(9/20, 9×)* | **100.0%** *(20/20)* | **3.25 / 4.00** *(+71%)* | **3.30** | 100.0% | 0 / 0 | **0** |
| **Strategy 2a (Hybrid): BEV-S2 3D Residual + SmolVLA (`n=15`, zero GT)** | **10.0%** *(2/20)* | **85.0%** *(17/20)* | **2.15 / 4.00** *(+139% vs S1)* | **3.05** | **88.4%** | 6 / 2 | 1 |

### 2. Exact Episode & Cycle-2 Failure Taxonomy (`min_pad_voxels=3`)

| System Configuration | `cleared_4of4` | `out_of_range_scatter` | `sparse_pile_stall` | `s2_early_stop` | `cycle1_failed` | `contamination` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hand-Coded Reference Controller (told rock positions)** | 17 | 3 | 0 | 0 | 0 | 0 |
| **Stage 1: Oracle-S2 + SmolVLA (10k, `n=50`)** | 0 | 10 | 0 | 0 | 10 | 0 |
| **Stage 1: BEV-S2 + SmolVLA (10k, `n=50`)** | 0 | 5 | 0 | 6 | 9 | 0 |
| **Stage 2: Oracle-S2 + SmolVLA (+5k FT, `n=50`)** | 2 | 10 | 0 | 0 | 8 | 0 |
| **Stage 2: BEV-S2 + SmolVLA (+5k FT, `n=50`)** | 2 | 4 | 0 | 8 | 6 | 0 |
| **Strategy 1: Oracle-S2 + SmolVLA (`n=15`)** | 1 | 8 | 0 | 0 | 11 | 0 |
| **Strategy 2a (Hybrid): Oracle-S2 3D Residual + SmolVLA (`n=15`)** | **9** | **5** | 0 | 0 | **6** | **0** |
| **Strategy 2a (Hybrid): BEV-S2 3D Residual + SmolVLA (`n=15`)** | 2 | 6 | 0 | 6 | **5** | 1 |

*Key Causal Takeaways (Full Report: [`docs/stage1_multicycle_diagnostic.md`](docs/stage1_multicycle_diagnostic.md)):*
- **Metric 3D `(x, y)` Grounding Shattered the 10% Pure-RGB Ceiling Without Retraining:** Injecting System-2's 3D dig-phase residual (`Oracle-S2 3D Residual + SmolVLA`) jumped 4/4 full clears **`9×` (`5.0% → 45.0%`)**, hit **`100.0%` `>=1`-rock success (20/20)**, and reached **`3.25 / 4.00` mean rocks** (`84%` of the hand-coded reference's `3.85/4`, `0` contamination) at `33.9 Hz` — proving SmolVLA's motor skill was already strong and 2D→3D spatial grounding on displaced 7 cm stones was the true bottleneck.
- **Zero-GT `BEV-S2 3D Residual` Climbed to `2.15 / 4.00` Rocks (`+139%` vs. Stage 1) & Cleanly Isolated System-2 Precision:** Under zero-GT 3D BEV supervision, mean rocks rose `0.90 → 1.65 → 2.15/4` (`85.0%` `>=1` rock, `88.4%` S2 acc), while the gap to `Oracle-S2 3D Residual` (`45%` / `3.25`) cleanly isolates **System-2's `10 cm`-voxel centroid resolution on isolated 7 cm boulders** — pointing directly to combining fine-grained 2D→3D unprojection (as in [`open_vocab_grounding`](https://github.com/guohere/open_vocab_grounding)) with all-weather 3D LiDAR+Radar BEV fusion.

---

## v2.2 Benchmark: Dual-Camera BEV-S2 & Closed-Loop 4-Weather Sweep

v2.2 keeps the Stage 2 SmolVLA weights frozen (`smolvla_stage2_multicycle/latest`, `n_action_steps=15`) and upgrades only System-2: scattered-rock multi-cycle BEV training scenes, sub-voxel soft-probability centroids, and a **dual-camera** (`cabin_cam` + `overhead_cam`) `gated_fusion` checkpoint. The protocol is unchanged: the same 20 unseen seeds (`seed=5000`), `max_cycles=4`, zero ground truth in the control loop.

### 1. System-2 Upgrade (Clean, Zero GT)

| System Configuration (`n=15`) | 4/4 Full Clear (%) | >=1 Rock Success (%) | Mean Rocks (/4) | S2 Acc (%) | Contamination |
| :--- | :---: | :---: | :---: | :---: | :---: |
| v2.1: BEV-S2 3D Residual + SmolVLA | 10.0% *(2/20)* | 85.0% *(17/20)* | 2.15 / 4.00 | 88.4% | 1 |
| v2.1: Oracle-S2 3D Residual + SmolVLA | 45.0% *(9/20)* | 100.0% *(20/20)* | 3.25 / 4.00 | 100.0% | 0 |
| **v2.2: Dual-Cam BEV-S2 3D Residual + SmolVLA** | **70.0%** *(14/20)* | **100.0%** *(20/20)* | **3.40 / 4.00** | **95.6%** | **0** |
| Hand-Coded Reference Controller (told rock positions) | 85.0% *(17/20)* | 100.0% | 3.85 / 4.00 | 100.0% | 0 |

### 2. Closed-Loop 4-Weather Sweep (System-1 RGB and System-2 Sensors Degrade Together)

| Weather | 4/4 Full Clear (%) | >=1 Rock Success (%) | Mean Rocks (/4) | S2 Acc (%) | S2 FN / FP | Missed Cycle 1 *(eps)* | Contaminated *(eps)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean` | **70.0%** *(14/20)* | 100.0% | 3.40 / 4.00 | 95.6% | 2 / 1 | 1 | 0 |
| `low_light` | 55.0% *(11/20)* | 90.0% | 3.10 / 4.00 | 87.5% | 3 / 6 | 5 | 0 |
| `dense_dust` | 10.0% *(2/20)* | 45.0% | 1.70 / 4.00 | 94.7% | 4 / 0 | 5 | 6 |
| `dust_low_light` | 0.0% *(0/20)* | 20.0% | 0.45 / 4.00 | 94.7% | 4 / 0 | 9 | 8 |

`S2 Acc` only measures whether System-2 knows that rocks *remain*. It does not measure *where* it aims: in dust, System-2 often targets the wrong pile, which causes all of the contamination (see Step 2 below).

> **Not comparable with the v2.0 perception table above.** v2.0 reports `ego_camera_only` occupancy mIoU; v2.2 System-2 also sees `overhead_cam`. HF artifacts: `stage2_multicycle/gap1_bev_s2_v22_dualcam_n15`, `stage2_multicycle/weather_sweep_v22_dualcam_n15`. With 20 episodes per row, one episode is 5 pp.

---

## Step 2: Mixed-Weather 5-DoF Residual RL (Colab L4)

**4/4 full clear, 20 benchmark seeds.** The rerun and the RL residual share seeds and SmolVLA sampling noise, so compare those two columns:

| Weather | Published v2.2 | Baseline rerun | **+ RL residual** | Mean rocks: rerun → RL | Contaminated eps: rerun → RL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clean` | 70.0% *(14/20)* | 60.0% *(12/20)* | **75.0%** *(15/20)* | 3.20 → **3.50** | 0 → 0 |
| `low_light` | 55.0% *(11/20)* | 60.0% *(12/20)* | **80.0%** *(16/20)* | 3.15 → **3.65** | 0 → 0 |
| `dense_dust` | 10.0% *(2/20)* | 0.0% *(0/20)* | **20.0%** *(4/20)* | 1.55 → **2.10** | 8 → 8 |
| `dust_low_light` *(never trained on)* | 0.0% *(0/20)* | 0.0% *(0/20)* | 0.0% *(0/20)* | 0.65 → 0.90 | 5 → **13** |

- **Gain:** over the three trained weathers, 4/4 clears rose from 24/60 to 35/60 (13 episodes gained, 2 lost). No single weather is conclusive at 20 seeds.
- **Limit:** dust hides the color that separates grey rock from red ore, so System-2 often aims at the *other* pile (39 of 60 test scenes in `dust_low_light`, 0 of 60 when only LiDAR and radar are degraded). All 37 contaminating cycles in this evaluation started from such a target. The residual scoops better wherever System-2 points, so it also raises contamination in `dust_low_light`.
- Details: [`docs/stage1_multicycle_diagnostic.md`](docs/stage1_multicycle_diagnostic.md), Section 6. Artifacts: `stage2_multicycle/residual_rl` on Hugging Face.

[`src/rl/`](src/rl) trains a small PPO policy on top of the **frozen** v2.2 stack. No SmolVLA or BEV weights change.

- **Actor (17-D, state only):** `[qpos(5), qvel(5), target_dx, target_dy, a_base(5)]`, a 2 × 128 MLP. `a_base` is the command v2.2 would execute (SmolVLA + System-2 dig residual) and `target_dx/dy` is the System-2 target relative to the bucket. The output layer starts at zero, so the untrained policy *is* the v2.2 baseline.
- **Bounded output:** at most `±0.25` (base, boom, bucket) or `±0.10` (yaw, stick) of normalized joint range, held for 5 control steps.
- **Reward:** change in `+1 x rocks dumped + 4 x (4/4 clear) - 2 x contamination - 0.5 x target rocks beyond x = 1.45 m`, plus `0.25` per rock held in the raised bucket, which is repaid when it leaves.
- **Critic:** also sees simulator state (rock positions, weather). It is used only in training and is not part of the deployed policy.
- **Speed:** parallel simulators run the unchanged `run_multi_cycle_episode` loop and share one batched SmolVLA, which needs images only every 15 steps.
- **Seeds:** training, validation (checkpoint selection) and the 20 benchmark seeds are disjoint. `dust_low_light` is never trained on and is reported as a held-out weather.

```bash
bash scripts/run_step2_residual_rl.sh   # download checkpoints, train (150 min budget, resumable), 20-seed eval vs. baseline
```

---

## Engineering Notes: Failure Modes & Fixes

1. **Domain Randomization + Training Horizon Scaling (+55 to +65 pp across all conditions):** Clean-trained `SmolVLA Baseline` severely overfit to synthetic MuJoCo textures and lighting, collapsing to `0.0%` under `dust_haze`, `low_light`, and `cam_jitter`. Injecting quarry dust haze, low-light/glare shifts, Gaussian blur, and cab vibration (`--augment-vision`) plus scaling from `5k → 10k` steps drove clean unseen-layout success from `20.0% → 50.0% → 70.0%`, jumped **Counterfactual Prompt Switch Accuracy 11× (`5.0% → 15.0% → 55.0%`)**, and held `55%–65%` accuracy even under harsh visual degradations.
2. **Action-Chunking Latency & Replanning Horizon (`81.3 Hz` vs `13.6 Hz`):** Because SmolVLA predicts 50-step flow-matching action chunks, 49/50 control ticks pop from the cached queue (~`5.6 ms`) while 1/50 runs the full VLM + flow-matching pass (~`350–680 ms`), explaining why `p95 = 5.62 ms < mean = 12.86 ms` (`77.8 Hz`). Empirically sweeping `--n-action-steps` on the 5k Baseline confirmed the throughput/covariate-shift tradeoff: shrinking the chunk horizon from `50 → 10` dropped control throughput **5.8×** (`79.8 Hz → 13.6 Hz`, `p95: 6.16 ms → 683.62 ms`) while slightly *reducing* accuracy (`22.5% → 20.0%` standard, `10.0% → 0.0%` counterfactual) as frequent replanning exposed the clean-trained policy to intermediate state covariate shift.
3. **Bucket Heel Contact, Rock Retention & Settled Early Termination:** Aligning all bucket cheek plates flush with the floor, switching rock collision primitives to rounded `ellipsoid` boulders (`condim=6`) with a beveled low-friction (`μ=0.10`) cutting blade, and adding a 12-step ground-level `curl_close` phase raised the hand-coded reference's accuracy from `0% → 90% → 100.0%` (`40/40`, `2.00` rocks/scoop, `0` contamination). Adding 10-step (`1.0 s`) settled early termination cut ~60 idle post-dump frames per rollout (`mean_steps_to_success = 172.7`).
4. **SmolVLA 3-Camera Alignment & Preprocessor Pipeline:** Pretrained `lerobot/smolvla_base` expects `camera1..3`. Mapping `overhead -> camera1`, `cabin -> camera2`, and setting `empty_cameras=1` preserves pretrained projections, while placing `overhead_cam` behind the loader keeps `+Y` as visual LEFT in both cameras. Checkpoints save `PolicyProcessorPipeline` JSONs alongside weights and auto-sync to Hugging Face Hub (`--hf-repo-id`, `--resume-from-hf`) every `2,500` steps for crash-resilient Colab runs.
5. **AMP FP16/BF16 CenterNet Focal-Loss `NaN` Root Cause:** Calling `torch.clamp(sigmoid(hm_logits), max=1 - 1e-4)` inside `torch.amp.autocast` caused `0.9999` to round to exact `1.0` in both FP16 (max `< 1` is `0.9995`) and BF16 (`0.9961`), yielding `log(1 - 1) * 0 = (-inf) * 0 = NaN` once positive peaks grew confident. Moving `MultitaskBEVLoss` outside `autocast` in FP32 and rewriting focal loss in log-space with `F.logsigmoid(logits)` and `F.logsigmoid(-logits)` eliminated `NaN`s completely (verified via unit test at `±20.0` logits).
6. **BatchNorm Zero-Poisoning & Honest `naive_fusion` vs `gated_fusion` Analysis:** Passing all-zero `overhead_rgb` through the shared `CameraBEVEncoder.stem` initially poisoned `BatchNorm2d` running stats toward dark images (causing `low_light` to beat `clean`!). Skipping `overhead_rgb` in `ego_camera_only` mode and moving modality dropout to **feature level** (post-BN) fixed the hierarchy completely. At 30 epochs, `naive_fusion` (`65.0%`, `28.7%` rock mIoU) slightly outperformed `gated_fusion` (`63.4%`, `21.4%`) on test despite `gated_fusion` hitting lower train loss (`0.2748` vs `0.2953`) — a classic capacity-vs-data trade-off (`+202k` gate params on 60 episodes), while `gated_fusion` delivered clean monotonic sensor-reliability monitoring (`Camera: 0.391 → 0.329`, `Radar: 0.138 → 0.175`).
7. **Why Eager PyTorch FP16 (`9.11 ms`) Was Slower Than FP32 (`6.47 ms`) at `batch=1`:** For a compact `2.11M`-param BEV CNN at `batch=1`, eager PyTorch is CPU kernel-launch and autocast-dispatch bound rather than GPU compute bound. Static-shape **TensorRT 10 FP16** fuses Conv+BN+SiLU layers and removes Python dispatch overhead, delivering **`1.25 ms` (`798.2 FPS`, 5.17× faster)** with **100.0% 3D voxel agreement**.
8. **Multi-Cycle Retract Clearance & Isolated-Boulder Inertial Undercut (`0% → 85.0%` 4/4 Clear for the Hand-Coded Reference):** Running multi-cycle rollouts surfaced two physical failure modes invisible in single-cycle demos: (a) a naive 2-phase retract snagged the bucket on the `0.42 m` flared hopper rim (`qpos err = 1.22`); switching to a **3-phase vertical clearance lift → high slew → lower** (`return_to_home`) dropped home error to `0.069` with zero hopper contact; (b) on Cycle 1 rear boulders brace front boulders during a slow scoop, whereas 1–2 isolated unbraced `ellipsoid` boulders on flat ground rolled ahead of a slow 32-step push (`0%` 4/4 clear). Switching sparse-cleanup cycles (`<= 2` rocks) to a flat-on-floor **5-step brisk inertial undercut** + immediate curl-catch (zero XML changes) lifted the Multi-Cycle Expert to **`85.0%` 4/4 full clear (`3.85/4.00` rocks in `2.30` mean cycles, `0` contamination)**.

---

## Future Work

1. **System-2 Aim in Dust:** in `dust_low_light` System-2 targets the wrong pile in 11 of 20 first cycles, and every contaminating cycle follows such a target. Fixing material identification in dust comes before more control training. Conditioning System-1 itself on `[target_dx, target_dy]` (`10-D → 12-D` state) remains open.
2. **Model-Agnostic Baselines & Selective PEFT:** Benchmark `configs/smolvla_lora_augmented.yaml` (selective VLM LoRA `r=16` + full-rank Flow-Matching Action Expert) and non-language `configs/act_baseline.yaml` / `configs/diffusion_baseline.yaml` on the exact same splits.
3. **Edge Quantization & Jetson Orin Deployment:** Measure layer-wise quantization sensitivity (INT8/INT4 on the VLM backbone vs. FP16/BF16 on the continuous Flow-Matching Action Expert), asynchronous chunking under injected inference latency, and a decoupled ROS2 Policy Server/Client.
