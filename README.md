# VLA Quarry Benchmark — Language-Conditioned Earthmoving & Material Sorting with SmolVLA

An end-to-end **Vision-Language-Action (VLA)** robotics benchmark built with **MuJoCo** and **Hugging Face LeRobot (`lerobot/smolvla_base`)**. A simulated 5-DoF articulated quarry loader perceives a worksite through dual RGB cameras (`overhead_cam` and `cabin_cam`) plus 10-D proprioception and executes continuous hydraulic-style joint control conditioned on natural-language instructions.

---

## Demo Preview & Before/After Robustness Showcase

> **Colab Artifact Placeholders:** After running Cell 5 of [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb), copy `media/quarry_smolvla_demo.gif`, `media/before_after_dust_haze.gif`, and `results/robustness_ablation.png` from Google Drive into `docs/` to display the live counterfactual demo, side-by-side before/after comparison, and ablation chart below.

```text
![VLA Quarry Split-Screen Demo](docs/quarry_smolvla_demo.gif)
![Before vs After Dust Haze Comparison](docs/before_after_dust_haze.gif)
![Harsh-Environment Visual Robustness Ablation](docs/robustness_ablation.png)
```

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

> Paste the auto-generated table from `results/benchmark_table.md` here after running Cell 5 on Colab Pro.

| Model | Standard Success (%) | Counterfactual Switch Acc (%) | Mean Latency (ms) | p95 Latency (ms) | Control Loop (Hz) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Scripted Expert (Oracle)** | *Local verified (100%)* | *100.0%* | — | — | — |
| **SmolVLA Baseline** | *TBD (Colab L4/A100)* | *TBD* | *TBD* | *TBD* | *TBD* |
| **SmolVLA + Vision Aug** | *TBD (Colab L4/A100)* | *TBD* | *TBD* | *TBD* | *TBD* |

| Visual Condition | **SmolVLA Baseline** | **SmolVLA + Vision Aug** | **Delta (Aug - Base)** |
| :--- | :---: | :---: | :---: |
| `clean` | *TBD* | *TBD* | *TBD* |
| `dust_haze` | *TBD* | *TBD* | *TBD* |
| `low_light` | *TBD* | *TBD* | *TBD* |
| `cam_jitter` | *TBD* | *TBD* | *TBD* |

---

## Engineering Notes: Failure Modes & Fixes

1. **Bucket Heel Contact Preventing Ground-Skimming Scoops:** In the initial MJCF bucket design, the rear wall extended `7 mm` below the bucket floor plate, causing the rear heel to contact the ground plane when pitched slightly upward and lifting the cutting edge `10 cm` above the rocks. Aligning all cheek/rear plates flush with the floor bottom and adding a thin beveled, low-friction (`μ=0.10`) leading blade let the scoop skim `5 mm` above the quarry floor.
2. **Rock Spill During Lift Transition:** Lifting and retracting simultaneously after entering a pile caused rocks near the front edge to slide out. Introducing a dedicated 12-step `curl_close` phase (curling to `+0.88 rad` near ground height before boom lift) seated rocks cleanly against the rear wall, raising expert success from `90%` to `>95%`.
3. **SmolVLA Camera Key & Left/Right Viewpoint Alignment:** Pretrained `lerobot/smolvla_base` expects 3 camera streams (`camera1..3`). Mapping `overhead -> camera1`, `cabin -> camera2`, and setting `empty_cameras=1` preserves pretrained visual projections, while placing `overhead_cam` behind the loader ensures `+Y` is visual LEFT in both cameras—matching `SmolVLM`'s pretrained left/right spatial priors.
4. **Colab Pro Session Resilience:** Training checkpoints save policy weights, pre/post-processors, optimizer, cosine LR scheduler, and step counters every `2,500` steps directly to Google Drive, enabling seamless `--resume-from-checkpoint` recovery.
