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
3. **Crash-Resilient SmolVLA Fine-Tuning & Vision Augmentation (`src/train/train_smolvla.py`):**
   - Fine-tunes `lerobot/smolvla_base` with `bf16` mixed precision, cosine LR schedule, checkpoints every `2,500` steps, and `--resume-from-checkpoint`.
   - Controlled ablation flag (`--augment-vision` vs `--no-augment-vision`) injecting synthetic quarry dust haze, low-light/glare shifts, Gaussian blur, and cab camera vibration during training.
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

# 2. Train Baseline SmolVLA
python -m src.train.train_smolvla --dataset-dir ./outputs/dataset --output-dir ./outputs \
    --run-name smolvla_baseline --no-augment-vision --batch-size 32 --steps 15000 --precision bf16

# 3. Train Visually Augmented SmolVLA
python -m src.train.train_smolvla --dataset-dir ./outputs/dataset --output-dir ./outputs \
    --run-name smolvla_augmented --augment-vision --batch-size 32 --steps 15000 --precision bf16

# 4. Run full 4-part benchmark suite & visual robustness ablation
python -m src.eval.evaluate_vla --policy-type smolvla \
    --baseline-checkpoint ./outputs/checkpoints/smolvla_baseline/latest \
    --augmented-checkpoint ./outputs/checkpoints/smolvla_augmented/latest \
    --output-dir ./outputs

# 5. Render split-screen counterfactual HUD demo + Before/After dust-haze comparison GIF/MP4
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

Evaluated on **NVIDIA L4 (24 GB)** in headless MuJoCo (`MUJOCO_GL=egl`) after fine-tuning `lerobot/smolvla_base` (450M) for `5,000` steps (`batch_size=32`, `bf16`, `n_action_steps=50`) on 160 balanced expert episodes (`31,040` dual-camera frames). Checkpoints & datasets hosted on Hugging Face: [`deepfakehiddenlayer/vla-quarry-smolvla`](https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla).

### 1. Overall Performance, Counterfactual Grounding & Real-Time Throughput

| Model | Standard Success (%) | Counterfactual Switch Acc (%) | Mean Latency (ms) | p95 Latency (ms) | Control Loop (Hz) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Scripted Expert (Oracle)** | 100.0% *(40/40)* | 100.0% | — | — | — |
| **SmolVLA Baseline (5k steps)** | 22.5% | 10.0% | 12.54 | 6.16 | **79.8 Hz** |
| **SmolVLA + Vision Aug (5k steps)** | **50.0%** | **15.0%** | 12.61 | 5.86 | **79.3 Hz** |

### 2. Harsh-Environment Visual Robustness Ablation

| Visual Condition | **SmolVLA Baseline** | **SmolVLA + Vision Aug** | **Delta (Aug − Base)** |
| :--- | :---: | :---: | :---: |
| `clean` | 25.0% | **55.0%** | **+30.0 pp** |
| `dust_haze` | 5.0% | **50.0%** | **+45.0 pp** |
| `low_light` | 0.0% | **45.0%** | **+45.0 pp** |
| `cam_jitter` | 0.0% | **35.0%** | **+35.0 pp** |

### 3. Per-Task Generalization Breakdown (Clean, 40 Unseen Layouts)

| Task Instruction | **SmolVLA Baseline** | **SmolVLA + Vision Aug** |
| :--- | :---: | :---: |
| `scoop the grey rocks into the left hopper` | 20.0% | **50.0%** |
| `scoop the grey rocks into the right hopper` | 20.0% | **40.0%** |
| `move the red ore into the left hopper` | 20.0% | **60.0%** |
| `move the red ore into the right hopper` | 30.0% | **50.0%** |

---

## Engineering Notes: Failure Modes & Fixes

1. **Domain Randomization as Regularization (+30 to +45 pp across all conditions):** Clean-trained `SmolVLA Baseline` severely overfit to synthetic MuJoCo textures and lighting, collapsing to `5.0%` under `dust_haze` and `0.0%` under `low_light` / `cam_jitter`. Injecting quarry dust haze, low-light/glare shifts, Gaussian blur, and cab vibration during training (`--augment-vision`) not only rescued harsh-environment accuracy (`+35` to `+45 pp`) but **more than doubled clean unseen-layout success (`22.5% → 50.0%`)** by forcing `SmolVLM` to ground on semantic object geometry and color rather than pixel statistics.
2. **Action-Chunking Latency & Replanning Horizon (`79.3 Hz`, `p95 < mean`):** Because SmolVLA predicts 50-step flow-matching action chunks, 49/50 control ticks pop from the cached queue (~`5.8 ms`) while 1/50 runs the full VLM + flow-matching pass (~`350 ms`), explaining why `p95 = 5.86 ms < mean = 12.61 ms` (`79.3 Hz` effective throughput). However, executing 50 steps (`5.0 s`) open-loop limits mid-scoop visual correction; both `evaluate_vla.py` and `render_demo.py` expose `--n-action-steps` (e.g., `10–15`) to trade control Hz for tighter closed-loop replanning without retraining.
3. **Bucket Heel Contact & Rock Retention in MuJoCo:** In the initial MJCF bucket design, the rear wall extended `7 mm` below the floor plate, causing ground-heel contact that lifted the cutting lip `10 cm` above the rocks. Aligning all cheek plates flush with the floor, adding a beveled low-friction (`μ=0.10`) cutting blade, and introducing a dedicated 12-step ground-level `curl_close` phase raised scripted expert accuracy from `90%` to **`100.0%` (40/40, 2.00 rocks/scoop, 0 contamination)**.
4. **SmolVLA 3-Camera Alignment & Preprocessor Pipeline:** Pretrained `lerobot/smolvla_base` expects `camera1..3`. Mapping `overhead -> camera1`, `cabin -> camera2`, and setting `empty_cameras=1` preserves pretrained projections, while placing `overhead_cam` behind the loader keeps `+Y` as visual LEFT in both cameras. Checkpoints save `PolicyProcessorPipeline` JSONs alongside weights and auto-sync to Hugging Face Hub (`--hf-repo-id`, `--resume-from-hf`) every `2,500` steps for crash-resilient Colab runs.
