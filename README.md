# VLA Quarry Benchmark — Language-Conditioned Earthmoving & Material Sorting with SmolVLA

An end-to-end **Vision-Language-Action (VLA)** robotics benchmark built with **MuJoCo** and **Hugging Face LeRobot (`lerobot/smolvla_base`)**. A simulated 5-DoF articulated quarry loader perceives a worksite through dual RGB cameras (`overhead_cam` and `cabin_cam`) plus 10-D proprioception and executes continuous hydraulic-style joint control conditioned on natural-language instructions.

---

## Demo Preview & Before/After Robustness Showcase

### Side-by-Side Before vs. After Visual Augmentation (`dust_haze` Stress Test)
Identical initial quarry scene & dust degradation — **Left:** Baseline SmolVLA (clean training only) vs. **Right:** SmolVLA + Vision Augmentation:

![Before vs After Dust Haze Comparison](assets/before_after_dust_haze.gif)

### Harsh-Environment Visual Robustness Ablation & Throughput (NVIDIA L4)

![Harsh-Environment Visual Robustness Ablation](assets/robustness_ablation.png)

> Full HD MP4 rollouts, 160-episode LeRobot dataset, and fine-tuned SmolVLA checkpoints are hosted on Hugging Face Hub: [`deepfakehiddenlayer/vla-quarry-smolvla`](https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla).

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
2. **Closed-Form Analytical-IK Expert & `LeRobotDataset` Pipeline (`src/data/`):**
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

# Run unit & physics smoke tests (>95% expert success, dual-cam shapes, SmolVLA batch schema)
pytest -v tests/test_pipeline.py

# Collect a 4-episode dry-run dataset locally
python -m src.data.collect_demos --dry-run --output-dir ./outputs

# Render a split-screen expert demo (MP4 + GIF) locally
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

Evaluated on **NVIDIA L4 (24 GB)** in headless MuJoCo (`MUJOCO_GL=egl`) with 10-step settled early termination (`n_action_steps=50`, `batch_size=32`, `bf16`) on 160 balanced expert episodes (`31,040` dual-camera frames). Checkpoints, datasets, and full HD rollouts hosted on Hugging Face: [`deepfakehiddenlayer/vla-quarry-smolvla`](https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla).

### 1. Overall Performance, Counterfactual Grounding & Scaling Curve

| Model | Standard Success (%) | Counterfactual Switch Acc (%) | Mean Steps to Success | Mean Latency (ms) | p95 Latency (ms) | Control Loop (Hz) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scripted Expert (Oracle)** | 100.0% *(40/40)* | 100.0% | ~185 | — | — | — |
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

## Engineering Notes: Failure Modes & Fixes

1. **Domain Randomization + Training Horizon Scaling (+55 to +65 pp across all conditions):** Clean-trained `SmolVLA Baseline` severely overfit to synthetic MuJoCo textures and lighting, collapsing to `0.0%` under `dust_haze`, `low_light`, and `cam_jitter`. Injecting quarry dust haze, low-light/glare shifts, Gaussian blur, and cab vibration (`--augment-vision`) plus scaling from `5k → 10k` steps drove clean unseen-layout success from `20.0% → 50.0% → 70.0%`, jumped **Counterfactual Prompt Switch Accuracy 11× (`5.0% → 15.0% → 55.0%`)**, and held `55%–65%` accuracy even under harsh visual degradations.
2. **Action-Chunking Latency & Replanning Horizon (`81.3 Hz` vs `13.6 Hz`):** Because SmolVLA predicts 50-step flow-matching action chunks, 49/50 control ticks pop from the cached queue (~`5.6 ms`) while 1/50 runs the full VLM + flow-matching pass (~`350–680 ms`), explaining why `p95 = 5.62 ms < mean = 12.86 ms` (`77.8 Hz`). Empirically sweeping `--n-action-steps` on the 5k Baseline confirmed the throughput/covariate-shift tradeoff: shrinking the chunk horizon from `50 → 10` dropped control throughput **5.8×** (`79.8 Hz → 13.6 Hz`, `p95: 6.16 ms → 683.62 ms`) while slightly *reducing* accuracy (`22.5% → 20.0%` standard, `10.0% → 0.0%` counterfactual) as frequent replanning exposed the clean-trained policy to intermediate state covariate shift.
3. **Bucket Heel Contact, Rock Retention & Settled Early Termination:** Aligning all bucket cheek plates flush with the floor, switching rock collision primitives to rounded `ellipsoid` boulders (`condim=6`) with a beveled low-friction (`μ=0.10`) cutting blade, and adding a 12-step ground-level `curl_close` phase raised scripted expert accuracy from `0% → 90% → 100.0%` (`40/40`, `2.00` rocks/scoop, `0` contamination). Adding 10-step (`1.0 s`) settled early termination cut ~60 idle post-dump frames per rollout (`mean_steps_to_success = 172.7`).
4. **SmolVLA 3-Camera Alignment & Preprocessor Pipeline:** Pretrained `lerobot/smolvla_base` expects `camera1..3`. Mapping `overhead -> camera1`, `cabin -> camera2`, and setting `empty_cameras=1` preserves pretrained projections, while placing `overhead_cam` behind the loader keeps `+Y` as visual LEFT in both cameras. Checkpoints save `PolicyProcessorPipeline` JSONs alongside weights and auto-sync to Hugging Face Hub (`--hf-repo-id`, `--resume-from-hf`) every `2,500` steps for crash-resilient Colab runs.

---

## Future Work

1. **Multi-Cycle Full-Pile Clearing (4/4 Rocks):** Current single-cycle demonstrations deliver ~2/4 boulders per scoop. Clearing all 4/4 rocks requires closed-loop, multi-cycle state tracking—either via (a) a **multi-cycle re-targeting expert + DAgger** (recomputing the centroid of *remaining* rocks after cycle #1 and collecting corrective recovery trajectories), or (b) a **hierarchical System-2/System-1 loop** where a VLM supervisor inspects `overhead_cam` after each dump and re-invokes the `78 Hz` SmolVLA scoop skill until the pad is visually empty.
2. **Model-Agnostic Baselines & Selective PEFT:** Benchmark `configs/smolvla_lora_augmented.yaml` (selective VLM LoRA `r=16` + full-rank Flow-Matching Action Expert) and non-language `configs/act_baseline.yaml` / `configs/diffusion_baseline.yaml` on the exact same splits.
3. **Edge Quantization & Jetson Orin Deployment:** Measure layer-wise quantization sensitivity (INT8/INT4 on the VLM backbone vs. FP16/BF16 on the continuous Flow-Matching Action Expert), asynchronous chunking under injected inference latency, and a decoupled ROS2 Policy Server/Client.
