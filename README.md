# VLA Quarry Benchmark

A simulated quarry loader that clears rock piles from a written instruction. A fine-tuned vision-language-action (VLA) model moves the machine, a 3D perception model decides where to dig, and a small reinforcement learning (RL) policy corrects the motion.

**[Project page with videos](https://guohere.github.io/vla-quarry-benchmark/)** · [Models and data](https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla) · [Full results report](docs/stage1_multicycle_diagnostic.md)

![The same simulated scene at four stages of the project](assets/progression.gif)

*The same scene at four stages, from the pretrained model (0 of 4 rocks) to the final system (4 of 4). This is a MuJoCo simulation at 4x speed, not real hardware. I picked the scene because it shows the steps clearly.*

## Problem

The loader gets an instruction such as "move the red ore into the right hopper". It has to pick the right material out of two piles, dump it in the right hopper, and repeat until all 4 target rocks are gone, within 4 scoops. Three things make this hard:

- **Every scoop changes the scene.** Rocks roll and scatter, so the second scoop looks nothing like the first.
- **Small rocks need precise aim.** They are about 7 cm wide, and flat images don't show clearly where they are.
- **Quarries are dark and dusty.** Dust and darkness hide the rocks, and the color that tells grey rock from red ore.

## Method

```mermaid
flowchart LR
    IN["Instruction, 2 cameras,<br/>joint state"] --> VLA["SmolVLA policy<br/>how to move"]
    SENS["2 cameras,<br/>LiDAR, radar"] --> BEV["3D perception model<br/>where to dig"]
    VLA --> RL["RL correction<br/>small, bounded changes"]
    BEV --> RL
    RL --> SIM["5-joint loader<br/>10 Hz"]
    SIM -->|"repeat until no target rocks are seen (max 4 scoops)"| SENS
```

| Part | What it does | Code |
| :--- | :--- | :--- |
| **SmolVLA policy** (450M parameters) | Turns images and the instruction into joint motion. Fine-tuned on 400 demonstrations, replans every 1.5 s. | [`src/train`](src/train), [`src/policies`](src/policies) |
| **3D perception model** (2.1M) | Fuses cameras, LiDAR and radar into a top-down 3D grid, finds the target rocks and steers the dig toward them. | [`src/perception`](src/perception) |
| **RL correction** (2 x 128 MLP) | PPO policy that adjusts the joint commands within fixed limits. It sees joint state, the dig target and the planned command, but no images. | [`src/rl`](src/rl) |
| **Simulator** | MuJoCo loader, two rock piles, two hoppers, and sensors that degrade in dust and darkness. | [`src/env`](src/env) |
| **Hand-coded reference** | A program that is told the exact rock positions and plays a fixed scoop-and-dump sequence. It recorded the demonstrations and serves as a yardstick. | [`src/data/scripted_expert.py`](src/data/scripted_expert.py) |

## Results

### Each step targets the failure found in the one before

20 unseen scenes in clear weather, the same 20 at every step:

| Step | What changed | Scenes fully cleared | Average rocks (of 4) |
| :--- | :--- | :---: | :---: |
| 1. Pretrained SmolVLA | No training on this loader | 0% | 0.00 |
| 2. Fine-tuning | 160 demonstrations, with simulated dust, darkness and camera shake | 0% | 0.90 |
| 3. Scattered-rock training | 240 more demonstrations, half of scenes left over after a scoop | 10% | 1.65 |
| 4. 3D aiming | Perception tells the policy where to dig, and it replans every 1.5 s instead of 5 s | 10% | 2.15 |
| 5. Better perception | Second camera, scattered-rock training scenes, finer target | 60% | 3.20 |
| **6. RL correction (final)** | PPO on top of the frozen system | **75%** | **3.50** |
| *Yardstick: hand-coded reference* | *Told the exact rock positions* | *85%* | *3.85* |

Step 4 with exact rock positions instead of the perception model reached 45% and 3.25 rocks. That showed the weak point was finding the rocks, not moving the arm, and led to step 5.

### Before and after RL, in every weather

| Weather | Scenes fully cleared | Average rocks (of 4) | Scenes with wrong material dumped |
| :--- | :---: | :---: | :---: |
| Clear | 60% → **75%** | 3.20 → **3.50** | 0 → 0 |
| Low light | 60% → **80%** | 3.15 → **3.65** | 0 → 0 |
| Dense dust | 0% → **20%** | 1.55 → **2.10** | 8 → 8 |
| Dust and low light *(not used in training)* | 0% → 0% | 0.65 → 0.90 | 5 → 13 |

- Across the three training weathers, full clears rose from 24 to 35 of 60. 20 scenes are too few to be sure about any single weather.
- SmolVLA's output is partly random. An earlier run of step 5 cleared 70% / 55% / 10% / 0%. The numbers above are a rerun with the same random seeds as step 6, which makes the comparison fair.

## What still fails

In dust, the cameras lose the color that separates the two materials, and LiDAR and radar can't see color. With dust and low light, the perception model aimed at the wrong pile in 39 of 60 test scenes, but in 0 of 60 when only LiDAR and radar were degraded. Every scoop of wrong material followed a wrong target, and RL makes those scoops more effective too.

The next step is perception that recognizes the material in dust, or refuses to dig when it isn't sure.

## Run it

Check the simulator, data pipeline and models on a CPU:

```bash
pip install -r requirements.txt
pytest tests
```

Train the RL correction and compare it with the baseline on a GPU. This downloads the trained models from Hugging Face and takes a few hours on an L4:

```bash
bash scripts/run_step2_residual_rl.sh
```

Commands for the earlier stages (collecting demonstrations, fine-tuning SmolVLA, training perception) are in the [experiment history](docs/EXPERIMENT_HISTORY.md#commands-for-the-earlier-versions) and the [notebooks](notebooks).

## More detail

- [Full results report](docs/stage1_multicycle_diagnostic.md): failure analysis, ablations and statistics.
- [Experiment history](docs/EXPERIMENT_HISTORY.md): every version, setting and table, including perception benchmarks and TensorRT latency.
- [Early technical report](docs/TECHNICAL_BLOG.md): the first two versions, before repeated scooping and RL.
