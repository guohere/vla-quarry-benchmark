# AGENTS.md — Autonomous Coding Rules & Workflow

## Project Mission
Build a complete, reproducible Vision-Language-Action (VLA) robotics portfolio project in Python using **MuJoCo** and **Hugging Face LeRobot (`lerobot/smolvla_base`)**, designed to be authored and smoke-tested locally on CPU and executed end-to-end on **Google Colab Pro (L4/A100 GPU)**.

## Architectural Principles
1. **Modular Python Package + Thin Colab Notebook:**
   - Put all reusable logic inside `src/` as clean, importable Python modules with CLI entry points (`argparse`).
   - Keep `notebooks/run_on_colab.ipynb` thin: each cell should simply invoke the corresponding `src/` module, display inline videos/plots, and save outputs to a configurable `--output-dir` (defaulting to `/content/drive/MyDrive/vla_quarry_benchmark` when Google Drive is mounted, or `./outputs` locally).
2. **Local CPU Verification Before Colab:**
   - The local machine may not have an NVIDIA GPU. Ensure `src/env/` and `src/data/` run fast on CPU and include `--dry-run` / `--num-episodes 2` flags so you can verify physics, camera rendering, and dataset schemas locally before the user runs full training on Colab.
3. **Headless Rendering Compatibility:**
   - Always configure `os.environ.setdefault("MUJOCO_GL", "egl")` (with fallback to `"osmesa"` or `"glfw"` if needed) *before* importing `mujoco` so headless rendering works cleanly on Linux/Colab without an X11 display.
4. **Crash-Resilient Training & Checkpointing:**
   - Colab sessions can disconnect. Configure training to save checkpoints and logs every 2,500 steps directly to `--output-dir`, and support `--resume-from-checkpoint`.
5. **No Hardcoded Absolute Paths:**
   - Resolve all XML assets, dataset paths, and output directories via `pathlib.Path` relative to the repo root or CLI flags.

## Code Quality & Verification Standards
- Target **Python 3.10+**, **PyTorch**, **MuJoCo >= 3.2**, and **`lerobot[smolvla]`**.
- Write unit/smoke tests in `tests/` covering:
  1. Environment reset, action stepping, and dual-camera RGB shapes `(256, 256, 3)`.
  2. Scripted expert policy achieving >95% task success on 5 test episodes.
  3. Dataset export and batch loading compatibility with `SmolVLA`.
- Before finishing any milestone, run the test suite locally and verify zero import or runtime errors.
