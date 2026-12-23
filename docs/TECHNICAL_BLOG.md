# From Clean Tabletop Demos to Dusty Quarries: Building a Language-Conditioned VLA and 798 FPS 3D Multi-Sensor BEV Fusion Stack

*By Xusheng Guo — Technical Engineering Report for [`vla-quarry-benchmark`](https://github.com/guohere/vla-quarry-benchmark)*

> **This report covers the first two versions only** (single-scoop SmolVLA and the first sensor-fusion model). For the current system, with repeated scooping and residual RL, see the [README](../README.md).

---

## Abstract

Most open-source Vision-Language-Action (VLA) benchmarks evaluate policies in brightly lit indoor tabletop settings where passive RGB cameras never encounter airborne dust, night-shift darkness, or engine vibration. Heavy off-highway autonomy—mining, earthmoving, and quarry material sorting—breaks those assumptions immediately.

In this technical report, I present **`vla-quarry-benchmark`**, an end-to-end simulation, training, perception, and edge-deployment benchmark built in **MuJoCo** and **Hugging Face LeRobot**:

1. **v1 — Language-Conditioned Flow-Matching VLA (`SmolVLA`, 450M):** Fine-tuned on 160 analytical-IK demonstrations (`31,040` frames) for a 5-DoF articulated quarry loader sorting two material types (`grey_rock`, `red_ore`) into two dump hoppers. Adding harsh-environment visual domain randomization and scaling from 5k → 10k steps raised unseen-layout success from **20.0% → 70.0%**, boosted **Counterfactual Prompt Switch Accuracy 11× (5.0% → 55.0%)**, held **55%–65%** success under `dust_haze`, `low_light`, and `cam_jitter` (where clean-trained SmolVLA collapsed to **0.0%**), and ran at **77.8 Hz** amortized on an NVIDIA L4.
2. **v2 — Ego-Mounted 3D LiDAR + 4D Radar + Camera BEV Fusion & TensorRT FP16 Export:** To overcome passive RGB's physical ceiling in opaque dust storms and pitch darkness, I built a synchronized multi-sensor simulator with **both-sided physical sensor weaknesses** (color-blind LiDAR with Beer-Lambert dust attenuation/backscatter; dust-penetrating 77 GHz 4D Doppler Radar with realistic sparsity, angular jitter, and multipath ghosts) and trained a unified static-shape BEV network across 5 strict apples-to-apples modes. Multi-sensor fusion beat every single sensor across all weather regimes (**65.0% mean foreground 3D mIoU** vs. **62.2%** `camera_only` and **63.1%** `lidar_only`, and **+49% relative rock 3D mIoU**), learned a clean monotonic cross-modal reliability shift with **zero weather labels** (`Camera: 0.391 → 0.329`, `Radar: 0.138 → 0.175`), and exported cleanly to **native TensorRT 10 FP16 at `1.25 ms` (`798.2 FPS`, 5.17× speedup, `100.0%` 3D voxel parity)**.

Along the way, I document six concrete engineering bugs and honest negative/nuanced results—from mixed-precision `(-inf)*0 = NaN` focal-loss rounding and `BatchNorm2d` zero-poisoning to why simple channel concatenation slightly beat explicit spatial gating on 60 episodes and why eager PyTorch FP16 ran *slower* than FP32 at `batch=1`.

---

## 1. Motivation: Why Off-Highway Quarry Robotics Breaks Standard VLAs

Modern VLAs such as **SmolVLA** [1] combine pretrained vision-language backbones (`SmolVLM2-500M`) with continuous **Flow-Matching Action Experts** predicting smooth multi-step action chunks. In clean tabletop manipulation, dual RGB views + language instructions are often sufficient.

On a real quarry or open-pit mining worksite, three realities immediately break clean-RGB policies:

1. **Covariate shift under visual degradation:** Airborne dust plumes, dusk/night exposure clipping, sun glare, and diesel cab vibration quickly push clean-trained VLAs out of distribution.
2. **Language-grounding shortcuts:** On small demonstration datasets, a 450M VLM can memorize visual layout shortcuts rather than conditioning on the text instruction—requiring **counterfactual prompt evaluation** (identical initial scene, contrasting prompts) to verify real grounding.
3. **Physical limits of passive RGB:** No amount of RGB data augmentation can recover a pile obscured by an opaque Mie-scattering dust storm or an unlit night shift. Real heavy machines combine **ego-mounted cab cameras**, **3D LiDAR**, and **77 GHz 4D mmWave Radar**—each with complementary strengths and failure modes.

`vla-quarry-benchmark` was designed to test **both** layers of this stack honestly in one reproducible codebase.

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph SIM["MuJoCo 5-DoF Quarry Worksite (10 Hz)"]
        CAM["RGB Cameras\n(v1: overhead+cabin | v2: ego cabin_cam)"]
        PROP["Proprioception\nqpos(5) + qvel(5) = 10-D"]
        LID["v2: 16-Beam 3D LiDAR\n(Beer-Lambert Dust + Backscatter)"]
        RAD["v2: 77 GHz 4D Radar\n(Doppler + RCS + Multipath)"]
        PERT["Weather Perturbations\nclean / dust_haze / dense_dust\nlow_light / dust_low_light / cam_jitter"]
        CAM --> PERT
    end

    TXT["Natural Language Prompt\n(4 Canonical + 16 Paraphrases)"]

    subgraph V1["v1: End-to-End Policy Stack"]
        REG["Model-Agnostic Policy Registry\nSmolVLA (450M) | ACT | Diffusion\n+ Selective VLM LoRA (r=16)"]
    end

    subgraph V2["v2: 3D Multi-Sensor BEV Stack (TensorRT FP16 @ 798 FPS)"]
        PIL["Static-Shape Encoders\nSimple-BEV (grid_sample) +\nPointPillars LiDAR (14ch) + Radar (10ch)"]
        FUSE["L4DR Radar-Guided LiDAR Denoise +\nIndependent Sigmoid Reliability Gate"]
        HEAD["Shared BEV FPN ->\nFlashOcc (7x16x64x64) +\nCenterPoint 3D Boxes (5x8)"]
        BRIDGE["Zero-GT-Leak BEV-VLA Bridge\nBEV Map (256x256) + 25-D State"]
        PIL --> FUSE --> HEAD --> BRIDGE
    end

    PERT --> REG
    PROP --> REG
    TXT --> REG
    REG -->|"5-D Normalized Joint Targets [-1, 1]"| SIM

    PERT --> PIL
    LID --> PIL
    RAD --> PIL
    BRIDGE --> REG
```

### 2.1 Physics Simulation & Hand-Coded Reference Controller (`assets/quarry_loader.xml`, `src/env/`, `src/data/`)
* **5-DoF Articulated Loader:** `base_x`, `turret_yaw`, `boom_pitch`, `stick_pitch`, `bucket_curl` actuated at **10 Hz** with normalized continuous targets in `[-1, 1]`.
* **Worksite & Task Specification:** Two randomized 4-boulder clusters (`grey_rock` and `red_ore`, `±0.12 m` XY jitter) and two color/shape-coded hoppers (`left_hopper` amber square, `right_hopper` cobalt round). Success requires $\ge 1$ target boulder settled inside the target hopper for **10 consecutive steps (`1.0 s`)** with **zero wrong-material contamination**.
* **Camera Spatial Alignment:** Both `overhead_cam` (mounted behind the loader) and `cabin_cam` keep **`+Y` as visual LEFT and `-Y` as visual RIGHT**, preserving zero-shot spatial alignment with `SmolVLM`'s pretrained directional priors.
* **Hand-Coded Reference Controller (closed-form planar IK):** Computes elbow-up 2-link IK (`L_boom = 0.72 m`, `L_stick = 0.62 m`, `bucket_curl = φ - (boom + stick)`) across 12 cosine-eased segments (`u(t) = 0.5(1 - cos(πt))`). Fixing bucket cheek alignment, switching to `condim=6` ellipsoid boulders with a beveled `μ=0.10` cutting blade, and adding a 12-step ground-level `curl_close` phase raised its reliability from **`0% → 90% → 100.0%` (`40/40`, `2.00` rocks/scoop, `0` contamination)**.

### 2.2 v1 Policy Registry, SmolVLA & Selective LoRA (`src/policies/registry.py`, `src/train/train_policy.py`)
* **Pluggable Policy Registry:** Abstracts the four architecture-specific boundaries (`rename_map`, `delta_timestamps`, `PolicyProcessorPipeline`, and selective PEFT/LoRA) behind a single `PolicyAdapter` interface supporting **`SmolVLA`** [1], **`ACT`** [2], and **`DiffusionPolicy`** [3].
* **SmolVLA Integration:** Maps `overhead → camera1`, `cabin → camera2`, sets `empty_cameras=1` to match pretrained `lerobot/smolvla_base` projections, and predicts **50-step continuous flow-matching action chunks**.
* **Selective VLM LoRA:** Attaches LoRA (`r=16, α=32`) exclusively to `model.vlm_with_expert.vlm` while keeping the continuous Flow-Matching Action Expert (`lm_expert`) and state/action projections full-rank, then exports via `merge_and_unload()` for zero inference latency overhead.

### 2.3 v2 Both-Sided Multi-Sensor Physics & Static-Shape 3D BEV Fusion (`src/env/sensors.py`, `src/perception/`)
To ensure fusion gains are *earned* rather than rigged, `QuarrySensorSuite` enforces **both-sided physical weaknesses** plus **50% random pile side-swapping** (`swap_piles=True`) so non-visual sensors cannot memorize coordinates:

| Sensor | Physical Strengths | Built-In Realistic Weaknesses |
| :--- | :--- | :--- |
| **Ego `cabin_cam` RGB** | Distinguishes `grey_rock` vs `red_ore` color | Monocular depth ambiguity, narrow forward FoV (`60°`), fails under night exposure clipping (`low_light`, mean `~0.09`) and opaque Mie-scattering dust (`dense_dust`, `alpha ∈ [0.84, 0.998]`) |
| **16-Beam 3D LiDAR** (`mj_multiRay`, 2,880 rays) | Exact 3D metric geometry (`σ_r = 1.2 cm`), 360° FoV, 100% immune to `low_light` | **Color-blind** (`grey_rock == red_ore` reflectance `0.36`); suffers **Beer-Lambert attenuation** $p_{\text{drop}} = 1 - e^{-\alpha(d - 0.30)}$ and near-field airborne dust backscatter (inspired by *LiDARDustX* [9]) |
| **77 GHz 4D mmWave Radar** (4×72 rays) | Penetrates dense dust & pitch dark (<3% loss), measures radial Doppler velocity $v_r$ | ~10× sparser, coarse angles (`2.5° az`, `5.5° el`), noisy range (`4.5 cm`), metallic multipath ghosts & ambient clutter in *all* weather, **color-blind** (`RCS = 0.34`) |

**Edge-Friendly Static-Shape BEV Architecture (`QuarryBEVFusionNet`, `2.11M` params):**
* **Camera Lifting (Simple-BEV [6]):** Lightweight 2D stem on ego `cabin_cam` lifted across 8 height planes onto the `64×64×16` (`5 cm` isotropic) BEV grid via exact pinhole calibration (`K`, `T_world_to_cam`) and batched `F.grid_sample` — zero custom CUDA voxel-pooling kernels.
* **LiDAR & Radar Pillars (PointPillars [4]):** Vectorized dense pillar tensors — `(14, 64, 64)` for LiDAR (including a 7-bin vertical occupancy histogram separating ground, rocks, mid-air dust, and hoppers) and `(10, 64, 64)` for 4D Radar (including signed/max Doppler $v_r$, RCS, and `3×3` local density to suppress isolated multipath ghosts).
* **Fusion Modules:** Compares `naive_fusion` (BEVFusion-style `1×1` concat [5]) against `gated_fusion` featuring **Radar-Guided LiDAR Dust Denoising** (inspired by *L4DR* [8]) and **Independent Sigmoid Cross-Modal Reliability Gating** fed with pooled BEV features + pre-BatchNorm camera exposure/contrast statistics `(mean, std)` and trained with a **self-supervised feature-level modality-dropout gate penalty** (zero weather labels).
* **Multitask Heads:** **FlashOcc** [7] 2D-to-3D channel-to-height occupancy head `(B, 7×16, 64, 64) → (B, 7, 16, 64, 64)` (Weighted CE with `12×` rock up-weighting + Foreground Dice) paired with a **CenterPoint** [10] 3D detection head (FP32 `F.logsigmoid` focal loss + masked Smooth-L1 6-D box regression).

---

## 3. Experimental Results

### 3.1 v1: End-to-End SmolVLA Benchmark (NVIDIA L4, 160 Episodes / 31,040 Frames)

| Model (`n_action_steps=50`, `bf16`) | Std Success (40 eps) | Counterfactual Switch (20 pairs) | Mean Steps | Mean Latency | p95 Latency | Loop Hz |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hand-Coded Reference Controller (told rock positions)** | 100.0% *(40/40)* | 100.0% | ~185 | — | — | — |
| **SmolVLA Baseline (5k)** | 20.0% | 5.0% | 176.4 | 12.30 ms | 5.61 ms | **81.3 Hz** |
| **SmolVLA + Vision Aug (5k)** | 50.0% | 15.0% | — | 12.61 ms | 5.86 ms | **79.3 Hz** |
| **SmolVLA + Vision Aug (10k)** | **70.0%** | **55.0%** *(11/20)* | **172.7** | 12.86 ms | 5.62 ms | **77.8 Hz** |

**Harsh-Environment Visual Robustness Sweep (Baseline 5k vs. Vision Aug 10k):**

| Visual Condition | Baseline (5k) | Vision Aug (5k) | Vision Aug (10k) | Gain (10k Aug − Base) |
| :--- | :---: | :---: | :---: | :---: |
| `clean` | 10.0% | 55.0% | **70.0%** | **+60.0 pp** |
| `dust_haze` | 0.0% | 50.0% | **60.0%** | **+60.0 pp** |
| `low_light` | 0.0% | 45.0% | **65.0%** | **+65.0 pp** |
| `cam_jitter` | 0.0% | 35.0% | **55.0%** | **+55.0 pp** |

* **Action-Chunking Replanning Sweep (`n_action_steps: 50 → 10`):** Shrinking the chunk horizon dropped throughput **5.8×** (`79.8 Hz → 13.6 Hz`, `p95: 6.16 ms → 683.62 ms`) while slightly *hurting* clean-baseline accuracy (`22.5% → 20.0%` std, `10.0% → 0.0%` counterfactual) because frequent mid-scoop replanning exposed the BC policy to intermediate-state covariate shift.

---

### 3.2 v2: Ego-Mounted 3D BEV Sensor-Fusion Benchmark (30 Epochs, All 5 Modes)

Evaluated on held-out test episodes with **50% random pile side-swapping**, identical BEV FPN backbone, identical loss, and `15%` feature-level modality dropout on both fusion modes:

#### Foreground 3D Semantic Occupancy mIoU (%)

| Model | Params | `clean` | `low_light` | `dense_dust` | `dust_low_light` | **Mean (All)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **radar_only** | 1.54M | 59.3% | 59.3% | 59.1% | 59.1% | **59.2%** |
| **camera_only** *(ego `cabin_cam`)* | 1.53M | 64.9% | 63.9% | 61.2% | 58.8% | **62.2%** |
| **lidar_only** | 1.54M | 64.9% | 64.9% | 61.2% | 61.2% | **63.1%** |
| **gated_fusion** | 2.11M | 66.0% | 64.7% | 61.6% | **61.4%** | **63.4%** |
| **naive_fusion** | 1.91M | **68.9%** | **67.2%** | **62.5%** | **61.4%** | **65.0%** |

#### Rock-Class 3D mIoU (`grey_rock` + `red_ore`) & 3D Detection Localization

| Model | Rock mIoU (`clean`) | Rock mIoU (`dense_dust`) | 3D Loc Err (`clean`) | 3D Loc Err (`dense_dust`) | 3D Recall@15cm (`dense_dust`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **radar_only** | 8.3% | 7.9% | 24.0 cm | 24.4 cm | 68.0% |
| **lidar_only** | 18.1% | 10.2% | 22.9 cm | 22.3 cm | 74.2% |
| **camera_only** | 19.3% | 11.0% | **13.4 cm** | 21.4 cm | 73.4% |
| **gated_fusion** | 21.4% | 11.2% | 19.8 cm | 21.7 cm | 74.8% |
| **naive_fusion** | **28.7%** | **13.6%** | 18.3 cm | **20.7 cm** | **77.1%** |

#### Learned Cross-Modal Reliability Gate Shift (`gated_fusion`, Zero Weather Labels)

| Weather Condition | Camera Weight | LiDAR Weight | 4D Radar Weight |
| :--- | :---: | :---: | :---: |
| `clean` | 0.391 | 0.471 | 0.138 |
| `low_light` | 0.357 *(↓)* | **0.494** *(↑)* | 0.149 *(↑)* |
| `dense_dust` | 0.341 *(↓↓)* | 0.491 | 0.168 *(↑↑)* |
| `dust_low_light` | **0.329** *(↓↓↓)* | **0.496** *(↑)* | **0.175** *(↑↑↑, +27%)* |

### 3.3 Edge Deployment Benchmark (`QuarryBEVFusionNet`, `batch=1`, CUDA, `8.09 MB` ONNX)

| Backend | Mean Latency | p95 Latency | Throughput | Speedup | Max Occ Diff | 3D Voxel Agreement |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32 (Eager)** | 6.47 ms | 6.56 ms | 154.5 FPS | 1.00× | 0.0000 | 100.0% |
| **PyTorch FP16 (AMP)** | 9.11 ms | 9.24 ms | 109.8 FPS | 0.71× | — | 100.0% |
| **ONNX Runtime (CUDA)** | 3.14 ms | 3.23 ms | 318.2 FPS | 2.06× | 0.0048 | 100.0% |
| **TensorRT 10 FP16** | **1.25 ms** | **1.26 ms** | **798.2 FPS** | **5.17×** | 0.0055 | **100.0%** |

---

## 4. Engineering Forensics: 6 Bugs & Honest Findings Worth Sharing

1. **The `p95 < Mean` Action-Chunking Latency Paradox:** With `n_action_steps=50`, 98% of ticks pop from the cached chunk queue (`~5.6 ms`) while 2% trigger the full 450M VLM + flow-matching ODE pass (`~350–680 ms`). Because 2% lies above the 95th percentile, `p95 (5.62 ms) < mean (12.86 ms)`. On a physical excavator, a `680 ms` synchronous replanning stall is unacceptable—real deployment requires **asynchronous chunk execution** overlapping the next VLM pass with the tail of the current chunk.
2. **Mixed-Precision `(-inf) * 0 = NaN` in CenterNet Focal Loss:** Under `torch.amp.autocast`, `torch.clamp(sigmoid(hm_logits), max=1.0 - 1e-4)` silently rounds `0.9999` to exact **`1.0`** in both FP16 (largest `< 1` is `0.9995`) and BF16 (`0.9961`). Once `camera_only` reached confident center logits around epoch 15, `log(1 - 1) * 0` produced `NaN`. Moving `MultitaskBEVLoss` outside `autocast` in FP32 and rewriting focal loss in log-space via `F.logsigmoid(logits)` and `F.logsigmoid(-logits)` eliminated the bug permanently.
3. **`BatchNorm2d` Zero-Poisoning Caused `low_light` to Beat `clean`:** When switching to ego-only perception, initially zeroing `overhead_rgb` in the dataloader still passed all-zero tensors through the shared `CameraBEVEncoder.stem` on 50% of calls, dragging `BatchNorm2d` running stats toward `0.08` so dark `low_light` frames matched eval stats better than `clean` (+6.6 pp inversion!). Skipping `overhead_rgb` inside `CameraBEVEncoder` and moving modality dropout to **feature level** (post-BN) fixed the anomaly completely.
4. **Honest Negative/Nuanced Result — `naive_fusion` (65.0%) vs. `gated_fusion` (63.4%):** Despite `gated_fusion` achieving a lower training loss (`0.2748` vs. `0.2953`), `naive_fusion` generalized `+1.6 pp` better on test (`+7.3 pp` on clean rock mIoU). On a 60-episode dataset, the extra `+202k` parameters in the spatial gating and LiDAR denoising branches slightly overfit, whereas simple channel concatenation + `15%` feature-level modality dropout acted as a stronger regularizer. Meanwhile, `gated_fusion` uniquely delivered monotonic, label-free sensor-health monitoring (`Camera: 0.391 → 0.329`, `Radar: 0.138 → 0.175`) needed for safety-critical perception diagnostics.
5. **Why Eager PyTorch FP16 (`9.11 ms`) Ran Slower Than FP32 (`6.47 ms`) at `batch=1`:** A `2.11M`-parameter CNN at `batch=1` is dominated by CPU kernel launch and Python AMP dispatch overhead rather than Tensor Core math. Exporting static-shape ONNX to **TensorRT 10 FP16** eliminated Python dispatch and fused Conv+BN+SiLU layers, yielding a **5.17× speedup (`1.25 ms` / `798.2 FPS`)** at **100.0%** voxel agreement.
6. **TensorRT 10 API Migration:** TensorRT 10 removed both `NetworkDefinitionCreationFlag.EXPLICIT_BATCH` and `builder.platform_has_fast_fp16`; guarding both with `hasattr`/`getattr` + using `execute_async_v3` with raw PyTorch CUDA pointers enabled clean zero-`pycuda` benchmarking across TRT 8/9/10.

---

## 5. Limitations & Future Work

* **Deformable Granular Physics & Force Feedback:** Rigid `ellipsoid` boulders do not capture cohesive soil resistance or hydraulic cylinder pressure—real earthmoving policies require hydraulic pressure/torque feedback in `observation.state`.
* **Multi-Cycle Full-Pile Clearing (4/4 Rocks):** Current single-cycle demos deliver ~2/4 boulders per scoop. Reaching 4/4 requires multi-cycle closed-loop re-targeting via **DAgger** or a **System-2 VLM supervisor** invoking the `78 Hz` SmolVLA scoop skill until the pad is visually clear.
* **End-to-End Closed-Loop BEV-SmolVLA Benchmarking:** Evaluating the `bev_vla_bridge` with our upgraded 30-epoch ego-camera perception weights against RGB-only SmolVLA under `dense_dust` and `dust_low_light`, plus deploying onto NVIDIA Jetson Orin with asynchronous ROS2 chunking.

---

## 6. References & Source Links

* **Project Codebase:** Xusheng Guo, *VLA Quarry Benchmark*, GitHub: [github.com/guohere/vla-quarry-benchmark](https://github.com/guohere/vla-quarry-benchmark)
* **Pretrained Checkpoints, 160-Episode Dataset & HD Rollouts:** Hugging Face Hub: [huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla](https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla)
* **[1] SmolVLA:** Shukor et al., *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics* (2025) — [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) | [LeRobot GitHub](https://github.com/huggingface/lerobot) | [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base)
* **[2] ACT:** Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (2023) — [arXiv:2304.13705](https://arxiv.org/abs/2304.13705)
* **[3] Diffusion Policy:** Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* (2023) — [arXiv:2303.04137](https://arxiv.org/abs/2303.04137)
* **[4] PointPillars:** Lang et al., *PointPillars: Fast Encoders for Object Detection from Point Clouds* (2019) — [arXiv:1812.05784](https://arxiv.org/abs/1812.05784)
* **[5] BEVFusion:** Liu et al., *BEVFusion: Multi-Task Multi-Sensor Fusion with Unified Bird's-Eye View Representation* (2023) — [arXiv:2205.13542](https://arxiv.org/abs/2205.13542)
* **[6] Simple-BEV:** Harley et al., *Simple-BEV: What Really Matters for Multi-Sensor BEV Perception?* (2023) — [arXiv:2206.07959](https://arxiv.org/abs/2206.07959)
* **[7] FlashOcc:** Yu et al., *FlashOcc: Fast and Memory-Efficient Occupancy Prediction via Channel-to-Height Plugin* (2023) — [arXiv:2311.12058](https://arxiv.org/abs/2311.12058)
* **[8] L4DR:** Huang et al., *L4DR: LiDAR-4DRadar Fusion for Weather-Robust 3D Object Detection* (2024) — [arXiv:2408.03677](https://arxiv.org/abs/2408.03677)
* **[9] LiDARDustX:** *LiDARDustX: A LiDAR Dataset for Dusty Unstructured Road Environments* (2025) — quarry/mining dust backscatter & attenuation inspiration.
* **[10] CenterPoint:** Yin et al., *Center-based 3D Object Detection and Tracking* (2021) — [arXiv:2006.11275](https://arxiv.org/abs/2006.11275)
* **[11] MuJoCo Physics Engine:** Todorov et al. — [mujoco.org](https://mujoco.org/) | [github.com/google-deepmind/mujoco](https://github.com/google-deepmind/mujoco)
* **[12] NVIDIA TensorRT:** [developer.nvidia.com/tensorrt](https://developer.nvidia.com/tensorrt)
