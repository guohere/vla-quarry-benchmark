# PROJECT_SPEC.md — Language-Conditioned Earthmoving & Material Sorting with SmolVLA

## 1. Overview & Portfolio Objective
This project demonstrates end-to-end **Vision-Language-Action (VLA)** policy learning for heavy off-highway material handling in simulation. A simulated articulated loader/manipulator equipped with a scoop bucket perceives a quarry worksite through dual RGB cameras (`overhead_cam` and `cabin_cam`) plus proprioceptive joint states, and executes continuous motor control conditioned on natural-language instructions.

### Key Capabilities Demonstrated
1. **Language-Conditioned Closed-Loop Control:** Fine-tuning `lerobot/smolvla_base` (450M parameters) to map multi-view RGB images, joint states, and text prompts directly to continuous joint actions.
2. **Counterfactual Language Grounding:** Evaluating whether changing *only* the text instruction on the identical initial visual scene switches the robot's target material and dump zone.
3. **Real-Time Inference Benchmarking:** Measuring control loop frequency (Hz) and per-step latency to validate real-time deployment readiness.
4. **Harsh-Environment Visual Robustness (Ablation):** Stress-testing the trained VLA under synthetic outdoor camera degradations (dust/haze overlay, low-light/glare shifts, and camera jitter) and comparing baseline training vs. domain-augmented visual training.

---

## 2. Repository Structure
```text
vla-quarry-benchmark/
├── AGENTS.md
├── PROJECT_SPEC.md
├── README.md
├── requirements.txt
├── assets/
│   └── quarry_loader.xml          # MuJoCo MJCF scene: loader arm + bucket, 2 material piles, 2 hoppers, 2 cameras
├── src/
│   ├── __init__.py
│   ├── env/
│   │   ├── __init__.py
│   │   └── quarry_env.py          # Gym-style MuJoCo wrapper with dual RGB cameras & visual perturbation hooks
│   ├── data/
│   │   ├── __init__.py
│   │   ├── scripted_expert.py     # Waypoint/IK expert controller for scooping and dumping
│   │   └── collect_demos.py       # Generates randomized episodes and saves in LeRobotDataset format
│   ├── train/
│   │   ├── __init__.py
│   │   └── train_smolvla.py       # Fine-tunes lerobot/smolvla_base (supports baseline & visual-augmented modes)
│   └── eval/
│       ├── __init__.py
│       ├── evaluate_vla.py        # Runs rollouts, counterfactual prompt tests, Hz timing & degradation sweeps
│       └── render_demo.py         # Generates split-screen MP4/GIF with live prompt overlay & status metrics
├── notebooks/
│   └── run_on_colab.ipynb         # 5-step plug-and-play notebook for Google Colab Pro (L4/A100)
└── tests/
    └── test_pipeline.py           # Local CPU smoke tests for env, expert, and data pipeline
```

---

## 3. Detailed Component Specifications

### Milestone 1: MuJoCo Worksite Environment (`assets/quarry_loader.xml` & `src/env/quarry_env.py`)

* **Robot Mechanism:** A 5-DoF articulated earthmoving loader arm mounted on a mobile/turret base (`turret_yaw`, `boom_pitch`, `stick_pitch`, `bucket_curl`, plus base forward/reverse slide `base_x`) with a concave scoop bucket capable of carrying rigid blocks/rocks without clipping.
* **Worksite Layout:**
  * Two distinct material zones in front of the loader:
    * **Grey Aggregate (`grey_rock`):** 3–4 small grey polyhedral/box rigid bodies clustered in a randomized spawn zone.
    * **Red Ore (`red_ore`):** 3–4 small red rigid bodies clustered in a separate randomized spawn zone.
  * Two target dump hoppers on the left and right sides of the workspace (`left_hopper`, `right_hopper`) with clear visual color/shape markers.
* **Observations:**
  * `observation.images.overhead`: RGB image `(256, 256, 3)` `uint8` showing the full worksite.
  * `observation.images.cabin`: RGB image `(256, 256, 3)` `uint8` mounted on the loader chassis facing the bucket and piles.
  * `observation.state`: `float32` vector of joint positions and velocities.
* **Action Space:** Continuous `float32` normalized target joint positions (or position deltas) mapped cleanly to MuJoCo position actuators.
* **Task Prompts (4 canonical instructions + paraphrased variants):**
  * `"scoop the grey rocks into the left hopper"`
  * `"scoop the grey rocks into the right hopper"`
  * `"move the red ore into the left hopper"`
  * `"move the red ore into the right hopper"`
* **Success Criterion:** At least one particle of the instructed material type rests inside the instructed target hopper bounding box by the end of the episode (`max_steps = 250`, control rate `10 Hz`), with zero wrong-material contamination.
* **Visual Perturbation Hook (`perturb_mode`):** Optional evaluation-time camera degradation supporting `"clean"`, `"dust_haze"` (alpha-blended tan particulate noise + Gaussian blur), `"low_light"` (gamma/brightness drop + sensor noise), and `"cam_jitter"` (small random crop/translation).

### Milestone 2: Scripted Expert & LeRobot Dataset Pipeline (`src/data/`)

* **Scripted Expert (`scripted_expert.py`):**
  * Uses forward/inverse kinematics or deterministic waypoint splines in MuJoCo world coordinates to approach the target pile, lower and curl the bucket to scoop, lift, slew to the target hopper, and uncurl to dump.
  * Must achieve **>95% success** across randomized initial pile coordinates (`±0.12 m` jitter).
* **Dataset Builder (`collect_demos.py`):**
  * Collects `--num-episodes` (default `160`, balanced evenly across the 4 task instructions) and writes directly into **Hugging Face `LeRobotDataset`** format (`lerobot.datasets.lerobot_dataset.LeRobotDataset`).
  * Stores dual camera streams, `observation.state`, `action`, and the natural-language `task` string per frame.
  * Include `--dry-run` (collects 4 episodes) for fast local CPU verification.

### Milestone 3: SmolVLA Fine-Tuning (`src/train/train_smolvla.py`)

* **Model & Installation:**
  * Install `lerobot[smolvla]` and load pretrained weights from `lerobot/smolvla_base`.
  * Map `observation.images.overhead` and `observation.images.cabin` to SmolVLA's multi-camera visual inputs, `observation.state` to proprioception, and `task` to the language tokenizer.
* **Training Configurations:**
  * Support `--augment-vision` flag: when enabled, applies random brightness/contrast jitter, Gaussian blur, and synthetic dust overlays during training so we can run a clean ablation against `--no-augment-vision`.
  * Default training hyperparameters tuned for Colab Pro L4/A100 (`batch_size=32`, `steps=15000`, `bf16` mixed precision, cosine LR schedule, checkpoint saving every `2500` steps).

### Milestone 4: Evaluation, Ablation & Demo Rendering (`src/eval/`)

* **Benchmark Suite (`evaluate_vla.py`):**
  1. **Standard Generalization:** 40 unseen randomized layouts (10 per instruction) -> report overall & per-task success rate (%).
  2. **Counterfactual Prompt Grounding:** 20 fixed initial states evaluated twice—once with prompt A (e.g., *"scoop the grey rocks into the left hopper"*) and once with prompt B (e.g., *"move the red ore into the right hopper"*) -> report **Prompt Switch Accuracy (%)**.
  3. **Inference Speed:** Measure mean and p95 inference latency (ms) and control loop throughput (Hz) on GPU.
  4. **Harsh-Environment Stress Test:** Evaluate both the baseline model and the visually augmented model across `"clean"`, `"dust_haze"`, `"low_light"`, and `"cam_jitter"` conditions, outputting a Markdown comparison table (`results/benchmark_table.md`) and JSON metrics (`results/metrics.json`).
* **Visual Artifact (`render_demo.py`):**
  * Renders a side-by-side 1080p/720p MP4 + preview GIF showing:
    * Left: `overhead_cam` view
    * Center: `cabin_cam` view
    * Right: Live HUD displaying the active **Language Prompt**, **Predicted Action Bars**, **Inference Hz**, and **Success/Failure Badge**, showcasing back-to-back counterfactual prompt switching and a `"dust_haze"` stress test rollout.

### Milestone 5: Google Colab Runner & GitHub Documentation

* **`notebooks/run_on_colab.ipynb`:**
  * Cell 1: Check GPU (`nvidia-smi`), mount Google Drive, clone/sync repo, `pip install -r requirements.txt`.
  * Cell 2: Run `pytest` smoke test and render a sample expert rollout video inline to verify physics.
  * Cell 3: Generate full 160-episode dataset (`collect_demos.py`).
  * Cell 4: Train Baseline SmolVLA and Visual-Augmented SmolVLA (`train_smolvla.py`).
  * Cell 5: Run full benchmark suite (`evaluate_vla.py`), render demo video (`render_demo.py`), and print the Markdown results table ready to paste into `README.md`.
* **`README.md`:**
  * Portfolio-ready documentation featuring the architecture diagram, quickstart commands, a placeholder section for the demo GIF, the quantitative benchmark & visual-robustness ablation table, and a concise engineering notes section discussing failure modes and fixes.
