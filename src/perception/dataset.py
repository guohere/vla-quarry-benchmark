"""Multi-sensor 3D perception dataset collector and PyTorch DataLoader.

Collects synchronized frames from ``QuarryLoaderEnv`` + ``ScriptedQuarryExpert`` rollouts
with optional 50% pile side-swapping (so LiDAR-only and Radar-only cannot cheat on
``grey_rock`` vs. ``red_ore`` classification via fixed coordinates!).

Each saved frame stores:
- Clean dual RGB images (``overhead``, ``cabin``) + exact pinhole calibrations (``K``, ``T``)
- Pre-simulated ``clean`` and ``dense_dust`` 3D LiDAR and 4D Radar point clouds
- Exact 3D semantic occupancy grid ``(16, 64, 64)`` and 3D bounding boxes ``(5, 8)``

During training/evaluation, ``QuarryPerceptionDataset`` deterministically synthesizes
any of the 4 benchmark weather regimes (``clean``, ``low_light``, ``dense_dust``,
``dust_low_light``), computes fast pillar tensors and camera projection grids, and supports
training-time sensor dropout for reliability-gated fusion.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.scripted_expert import ScriptedQuarryExpert
from src.env.perturbations import apply_visual_perturbation
from src.env.quarry_env import CANONICAL_TASKS, QuarryLoaderEnv
from src.env.sensors import BEVGridSpec, QuarrySensorSuite
from src.perception.bev_fusion import build_detection_targets
from src.perception.pillarizer import (
    compute_voxel_projection_grid,
    pillarize_lidar,
    pillarize_radar,
)

EVAL_WEATHER_CONDITIONS: Tuple[str, ...] = (
    "clean",
    "low_light",
    "dense_dust",
    "dust_low_light",
)


def _place_rock_bodies(
    env: QuarryLoaderEnv,
    qpos_addrs: Sequence[int],
    positions_xyz: Sequence[Tuple[float, float, float]],
) -> None:
    """Place free-joint boulders cleanly at target world (x, y, z) with zero velocity."""
    import mujoco

    for addr, (x, y, z) in zip(qpos_addrs, positions_xyz):
        env.data.qpos[addr : addr + 3] = [float(x), float(y), float(z)]
        env.data.qpos[addr + 3 : addr + 7] = [1.0, 0.0, 0.0, 0.0]
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)


def _sample_pad_xy(rng: np.random.Generator, n: int) -> List[Tuple[float, float]]:
    """Sample ``n`` realistic scattered boulder (x, y) coordinates on the quarry pad (excluding hoppers)."""
    pts: List[Tuple[float, float]] = []
    attempts = 0
    while len(pts) < n and attempts < 200:
        attempts += 1
        x = float(rng.uniform(0.82, 1.66))
        y = float(rng.uniform(-0.74, 0.74))
        in_hopper = False
        for hc in QuarryLoaderEnv.HOPPER_CENTERS.values():
            if abs(x - float(hc[0])) <= 0.42 and abs(y - float(hc[1])) <= 0.42:
                in_hopper = True
                break
        if in_hopper:
            continue
        if any(np.hypot(x - px, y - py) < 0.095 for px, py in pts):
            continue
        pts.append((x, y))
    while len(pts) < n:
        pts.append((float(rng.uniform(0.95, 1.55)), float(rng.uniform(-0.55, 0.55))))
    return pts


def collect_perception_dataset(
    output_dir: Path | str,
    num_episodes: int = 60,
    frame_stride: int = 5,
    val_ratio: float = 0.12,
    test_ratio: float = 0.18,
    seed: int = 100,
    swap_piles: bool = True,
    pile_jitter: float = 0.14,
    num_multicycle_scenes: int = 0,
) -> Dict[str, Any]:
    """Roll out the scripted expert and save synchronized multimodal 3D perception frames."""
    out_root = Path(output_dir)
    frames_dir = out_root / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    env = QuarryLoaderEnv(control_hz=10, max_steps=220, render_cameras=True)
    suite = QuarrySensorSuite(env.model)
    expert = ScriptedQuarryExpert()

    n_test = max(1, int(round(num_episodes * test_ratio))) if num_episodes >= 3 else 0
    n_val = max(1, int(round(num_episodes * val_ratio))) if num_episodes >= 3 else 0
    n_train = max(1, num_episodes - n_val - n_test)
    if num_episodes == 2:
        n_train, n_val, n_test = 1, 0, 1
    elif num_episodes == 1:
        n_train, n_val, n_test = 1, 0, 0

    splits: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    rng_global = np.random.default_rng(seed)
    frame_counter = 0

    try:
        for ep in range(num_episodes):
            if ep < n_train:
                split = "train"
            elif ep < n_train + n_val:
                split = "val"
            else:
                split = "test"

            ep_seed = seed + ep * 37
            task_id = ep % len(CANONICAL_TASKS)
            ep_rng = np.random.default_rng(ep_seed + 5003)

            # 50% randomized side swap eliminates fixed-coordinate shortcuts for LiDAR/Radar!
            swapped = bool(swap_piles and (ep_rng.random() < 0.5))
            if swapped:
                grey_nom = env.RED_NOMINAL_XY
                red_nom = env.GREY_NOMINAL_XY
            else:
                grey_nom = env.GREY_NOMINAL_XY
                red_nom = env.RED_NOMINAL_XY

            grey_xy = grey_nom + ep_rng.uniform(-pile_jitter, pile_jitter, size=2)
            red_xy = red_nom + ep_rng.uniform(-pile_jitter, pile_jitter, size=2)

            env.reset(
                seed=ep_seed,
                options={
                    "task": task_id,
                    "perturb_mode": "clean",
                    "grey_pile_xy": grey_xy,
                    "red_pile_xy": red_xy,
                },
            )
            expert.reset(env)

            settled_steps = 0
            for step_idx in range(env.max_steps):
                if step_idx % frame_stride == 0:
                    pkt_clean = suite.capture(
                        env,
                        weather_mode="clean",
                        rng=np.random.default_rng(ep_seed * 1000 + step_idx),
                        include_depth=False,
                        include_gt=True,
                    )
                    lidar_dust = suite.simulate_lidar(
                        env.data,
                        weather_mode="dense_dust",
                        severity=1.0,
                        rng=np.random.default_rng(ep_seed * 1000 + step_idx + 17),
                    )
                    radar_dust = suite.simulate_radar(
                        env.data,
                        weather_mode="dense_dust",
                        severity=1.0,
                        rng=np.random.default_rng(ep_seed * 1000 + step_idx + 31),
                    )

                    fname = f"ep{ep:04d}_step{step_idx:03d}.npz"
                    np.savez_compressed(
                        frames_dir / fname,
                        overhead_rgb=pkt_clean["cameras"]["overhead"]["rgb"],
                        cabin_rgb=pkt_clean["cameras"]["cabin"]["rgb"],
                        overhead_K=pkt_clean["cameras"]["overhead"]["K"],
                        overhead_T_w2c=pkt_clean["cameras"]["overhead"]["T_world_to_cam"],
                        cabin_K=pkt_clean["cameras"]["cabin"]["K"],
                        cabin_T_w2c=pkt_clean["cameras"]["cabin"]["T_world_to_cam"],
                        lidar_clean=pkt_clean["lidar"]["points"],
                        lidar_dust=lidar_dust["points"],
                        radar_clean=pkt_clean["radar"]["points"],
                        radar_dust=radar_dust["points"],
                        occupancy_3d=pkt_clean["ground_truth"]["occupancy_3d"],
                        boxes_3d=pkt_clean["ground_truth"]["boxes_3d"],
                        state=pkt_clean["state"],
                        swapped=np.uint8(1 if swapped else 0),
                    )
                    splits[split].append(fname)
                    frame_counter += 1

                act = expert.predict()
                _, _, _, truncated, info = env.step(act)
                if info["success"]:
                    settled_steps += 1
                    if settled_steps >= 10:
                        break
                else:
                    settled_steps = 0
                if truncated:
                    break

        # Optional Gap-1 Multi-Cycle HOME_QPOS Inspection Scenes:
        # Teaches BEV-S2 to localize 1-3 scattered boulders anywhere on the pad (x up to 1.66 m)
        # and cleanly detect empty target pads (0 remaining, 4 in hopper -> 0 false loops).
        if num_multicycle_scenes > 0:
            mc_n_test = max(1, int(round(num_multicycle_scenes * test_ratio))) if num_multicycle_scenes >= 3 else 0
            mc_n_val = max(1, int(round(num_multicycle_scenes * val_ratio))) if num_multicycle_scenes >= 3 else 0
            mc_n_train = max(1, num_multicycle_scenes - mc_n_val - mc_n_test)

            for mc_idx in range(num_multicycle_scenes):
                if mc_idx < mc_n_train:
                    split = "train"
                elif mc_idx < mc_n_train + mc_n_val:
                    split = "val"
                else:
                    split = "test"

                sc_seed = seed + 90000 + mc_idx * 41
                sc_rng = np.random.default_rng(sc_seed)
                swapped = bool(swap_piles and (sc_rng.random() < 0.5))
                env.reset(seed=sc_seed, options={"task": mc_idx % len(CANONICAL_TASKS), "perturb_mode": "clean"})

                u = float(sc_rng.random())
                if u < 0.20:
                    # Clustered 4+4 Cycle-1 piles with wider jitter
                    g_nom = env.RED_NOMINAL_XY if swapped else env.GREY_NOMINAL_XY
                    r_nom = env.GREY_NOMINAL_XY if swapped else env.RED_NOMINAL_XY
                    g_c = g_nom + sc_rng.uniform(-0.18, 0.18, size=2)
                    r_c = r_nom + sc_rng.uniform(-0.18, 0.18, size=2)
                    g_pos = [(g_c[0] + sc_rng.uniform(-0.08, 0.08), g_c[1] + sc_rng.uniform(-0.08, 0.08), 0.05) for _ in range(4)]
                    r_pos = [(r_c[0] + sc_rng.uniform(-0.08, 0.08), r_c[1] + sc_rng.uniform(-0.08, 0.08), 0.05) for _ in range(4)]
                elif u < 0.85:
                    # Post-Cycle-1/2 scattered 1-3 remaining rocks for one material (dumped rocks in hopper)
                    n_rem = int(sc_rng.integers(1, 4))
                    hop_name = "left_hopper" if sc_rng.random() < 0.5 else "right_hopper"
                    hc = env.HOPPER_CENTERS[hop_name]
                    active_is_grey = bool(sc_rng.random() < 0.5)
                    scattered = _sample_pad_xy(sc_rng, n_rem)
                    dumped = [
                        (float(hc[0]) + sc_rng.uniform(-0.08, 0.08), float(hc[1]) + sc_rng.uniform(-0.08, 0.08), 0.12 + 0.06 * k)
                        for k in range(4 - n_rem)
                    ]
                    other_pts = _sample_pad_xy(sc_rng, 4)
                    if active_is_grey:
                        g_pos = [(x, y, 0.05) for x, y in scattered] + dumped
                        r_pos = [(x, y, 0.05) for x, y in other_pts]
                    else:
                        r_pos = [(x, y, 0.05) for x, y in scattered] + dumped
                        g_pos = [(x, y, 0.05) for x, y in other_pts]
                else:
                    # Empty-pad cleared case: all 4 of one material in hopper, other material on pad
                    hop_name = "left_hopper" if sc_rng.random() < 0.5 else "right_hopper"
                    hc = env.HOPPER_CENTERS[hop_name]
                    cleared_grey = bool(sc_rng.random() < 0.5)
                    dumped_4 = [
                        (float(hc[0]) + sc_rng.uniform(-0.08, 0.08), float(hc[1]) + sc_rng.uniform(-0.08, 0.08), 0.12 + 0.06 * k)
                        for k in range(4)
                    ]
                    other_pts = _sample_pad_xy(sc_rng, 4)
                    if cleared_grey:
                        g_pos = dumped_4
                        r_pos = [(x, y, 0.05) for x, y in other_pts]
                    else:
                        r_pos = dumped_4
                        g_pos = [(x, y, 0.05) for x, y in other_pts]

                _place_rock_bodies(env, env._grey_qpos_addrs, g_pos)
                _place_rock_bodies(env, env._red_qpos_addrs, r_pos)

                pkt_clean = suite.capture(
                    env,
                    weather_mode="clean",
                    rng=np.random.default_rng(sc_seed + 11),
                    include_depth=False,
                    include_gt=True,
                )
                lidar_dust = suite.simulate_lidar(
                    env.data, weather_mode="dense_dust", severity=1.0, rng=np.random.default_rng(sc_seed + 17)
                )
                radar_dust = suite.simulate_radar(
                    env.data, weather_mode="dense_dust", severity=1.0, rng=np.random.default_rng(sc_seed + 31)
                )

                fname = f"mc{mc_idx:04d}_home.npz"
                np.savez_compressed(
                    frames_dir / fname,
                    overhead_rgb=pkt_clean["cameras"]["overhead"]["rgb"],
                    cabin_rgb=pkt_clean["cameras"]["cabin"]["rgb"],
                    overhead_K=pkt_clean["cameras"]["overhead"]["K"],
                    overhead_T_w2c=pkt_clean["cameras"]["overhead"]["T_world_to_cam"],
                    cabin_K=pkt_clean["cameras"]["cabin"]["K"],
                    cabin_T_w2c=pkt_clean["cameras"]["cabin"]["T_world_to_cam"],
                    lidar_clean=pkt_clean["lidar"]["points"],
                    lidar_dust=lidar_dust["points"],
                    radar_clean=pkt_clean["radar"]["points"],
                    radar_dust=radar_dust["points"],
                    occupancy_3d=pkt_clean["ground_truth"]["occupancy_3d"],
                    boxes_3d=pkt_clean["ground_truth"]["boxes_3d"],
                    state=pkt_clean["state"],
                    swapped=np.uint8(1 if swapped else 0),
                )
                splits[split].append(fname)
                frame_counter += 1
    finally:
        env.close()

    # Deterministic shuffle of train split index (val/test keep episode order)
    rng_global.shuffle(splits["train"])

    manifest = {
        "num_episodes": num_episodes,
        "frame_stride": frame_stride,
        "swap_piles": swap_piles,
        "pile_jitter": pile_jitter,
        "seed": seed,
        "total_frames": frame_counter,
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": splits,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def prepare_model_inputs_from_packet(
    packet: Dict[str, Any],
    grid: Optional[BEVGridSpec] = None,
    ego_camera_only: bool = True,
) -> Dict[str, torch.Tensor]:
    """Convert a live ``QuarrySensorSuite.capture()`` packet into batch=1 model input tensors.

    When ``ego_camera_only=True`` (realistic on-vehicle deployment), ``overhead_rgb`` and
    ``overhead_valid`` are zeroed while preserving the exact 8-tensor static ONNX contract.
    """
    g = grid or packet.get("grid_spec") or BEVGridSpec()
    over_cam = packet["cameras"]["overhead"]
    cab_cam = packet["cameras"]["cabin"]
    h, w = over_cam["rgb"].shape[:2]

    over_grid, over_valid = compute_voxel_projection_grid(
        over_cam["K"], over_cam["T_world_to_cam"], h, w, g, z_stride=2
    )
    cab_grid, cab_valid = compute_voxel_projection_grid(
        cab_cam["K"], cab_cam["T_world_to_cam"], h, w, g, z_stride=2
    )
    lidar_bev = pillarize_lidar(packet["lidar"]["points"], g)
    radar_bev = pillarize_radar(packet["radar"]["points"], g)

    over_rgb = (over_cam["rgb"].astype(np.float32) / 255.0).transpose(2, 0, 1)
    cab_rgb = (cab_cam["rgb"].astype(np.float32) / 255.0).transpose(2, 0, 1)
    if ego_camera_only:
        over_rgb = np.zeros_like(over_rgb)
        over_valid = np.zeros_like(over_valid)

    return {
        "overhead_rgb": torch.from_numpy(over_rgb).unsqueeze(0),
        "cabin_rgb": torch.from_numpy(cab_rgb).unsqueeze(0),
        "overhead_grid": torch.from_numpy(over_grid).unsqueeze(0),
        "overhead_valid": torch.from_numpy(over_valid).unsqueeze(0),
        "cabin_grid": torch.from_numpy(cab_grid).unsqueeze(0),
        "cabin_valid": torch.from_numpy(cab_valid).unsqueeze(0),
        "lidar_bev": torch.from_numpy(lidar_bev).unsqueeze(0),
        "radar_bev": torch.from_numpy(radar_bev).unsqueeze(0),
    }


class QuarryPerceptionDataset(Dataset):
    """PyTorch Dataset for multi-weather 3D BEV occupancy & detection training/evaluation."""

    def __init__(
        self,
        dataset_dir: Path | str,
        split: str = "train",
        weather_mode: str = "mixed",
        modality_dropout_prob: float = 0.0,
        seed: int = 0,
        grid: Optional[BEVGridSpec] = None,
        ego_camera_only: bool = True,
    ) -> None:
        self.root = Path(dataset_dir)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Perception dataset manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.files: List[Path] = [self.root / "frames" / f for f in manifest["splits"][split]]
        if not self.files:
            raise ValueError(f"Split {split!r} in {self.root} has 0 frames.")

        self.split = split
        self.weather_mode = weather_mode
        self.modality_dropout_prob = float(modality_dropout_prob)
        self.seed = int(seed)
        self.grid = grid or BEVGridSpec()
        self.ego_camera_only = bool(ego_camera_only)

    def __len__(self) -> int:
        return len(self.files)

    def _select_weather(self, idx: int, rng: np.random.Generator) -> str:
        if self.weather_mode != "mixed":
            return self.weather_mode
        # Balanced multi-weather exposure during training
        r = rng.random()
        if r < 0.30:
            return "clean"
        if r < 0.50:
            return "low_light"
        if r < 0.78:
            return "dense_dust"
        return "dust_low_light"

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Deterministic RNG during eval/val, stochastic during train
        if self.split == "train" and self.weather_mode == "mixed":
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(self.seed + idx * 131)

        data = np.load(self.files[idx])
        over_rgb = data["overhead_rgb"]
        cab_rgb = data["cabin_rgb"]
        over_K = data["overhead_K"]
        over_T = data["overhead_T_w2c"]
        cab_K = data["cabin_K"]
        cab_T = data["cabin_T_w2c"]
        occ_3d = data["occupancy_3d"]
        boxes_3d = data["boxes_3d"]

        weather = self._select_weather(idx, rng)
        sev = float(rng.uniform(0.75, 1.15)) if (self.split == "train" and weather != "clean") else 1.0

        if weather != "clean":
            over_rgb = apply_visual_perturbation(over_rgb, mode=weather, rng=rng, severity=sev)
            cab_rgb = apply_visual_perturbation(cab_rgb, mode=weather, rng=rng, severity=sev)

        use_dust_pc = weather in ("dense_dust", "dust_low_light", "dust_haze")
        lidar_pts = data["lidar_dust"] if use_dust_pc else data["lidar_clean"]
        radar_pts = data["radar_dust"] if use_dust_pc else data["radar_clean"]

        h, w = over_rgb.shape[:2]
        over_grid, over_valid = compute_voxel_projection_grid(over_K, over_T, h, w, self.grid, z_stride=2)
        cab_grid, cab_valid = compute_voxel_projection_grid(cab_K, cab_T, h, w, self.grid, z_stride=2)
        lidar_bev = pillarize_lidar(lidar_pts, self.grid)
        radar_bev = pillarize_radar(radar_pts, self.grid)

        over_t = (over_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)
        cab_t = (cab_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)
        if self.ego_camera_only:
            over_t = np.zeros_like(over_t)
            over_valid = np.zeros_like(over_valid)

        # Training-time modality dropout (RAF / MetaBEV technique so reliability gates learn real fallback)
        if self.split == "train" and self.modality_dropout_prob > 0.0:
            if rng.random() < self.modality_dropout_prob:
                drop_choice = int(rng.integers(0, 3))
                if drop_choice == 0:
                    over_t = np.zeros_like(over_t)
                    cab_t = np.zeros_like(cab_t)
                elif drop_choice == 1:
                    lidar_bev = np.zeros_like(lidar_bev)
                else:
                    radar_bev = np.zeros_like(radar_bev)

        hm, reg, reg_mask = build_detection_targets(boxes_3d, self.grid)

        return {
            "overhead_rgb": torch.from_numpy(over_t),
            "cabin_rgb": torch.from_numpy(cab_t),
            "overhead_grid": torch.from_numpy(over_grid),
            "overhead_valid": torch.from_numpy(over_valid),
            "cabin_grid": torch.from_numpy(cab_grid),
            "cabin_valid": torch.from_numpy(cab_valid),
            "lidar_bev": torch.from_numpy(lidar_bev),
            "radar_bev": torch.from_numpy(radar_bev),
            "occupancy_3d": torch.from_numpy(occ_3d.astype(np.int64)),
            "boxes_3d": torch.from_numpy(boxes_3d.astype(np.float32)),
            "hm_target": torch.from_numpy(hm),
            "reg_target": torch.from_numpy(reg),
            "reg_mask": torch.from_numpy(reg_mask),
            "weather": weather,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect multi-sensor 3D perception dataset.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/perception_dataset"))
    parser.add_argument("--num-episodes", type=int, default=60)
    parser.add_argument("--frame-stride", type=int, default=5)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--no-swap-piles", action="store_true", help="Keep piles on fixed sides.")
    parser.add_argument(
        "--num-multicycle-scenes",
        type=int,
        default=0,
        help="Optional extra HOME_QPOS scattered/empty multi-cycle pad-inspection scenes.",
    )
    args = parser.parse_args()

    manifest = collect_perception_dataset(
        output_dir=args.output_dir,
        num_episodes=args.num_episodes,
        frame_stride=args.frame_stride,
        seed=args.seed,
        swap_piles=not args.no_swap_piles,
        num_multicycle_scenes=args.num_multicycle_scenes,
    )
    print(
        f"[perception.dataset] Collected {manifest['total_frames']} frames "
        f"(train={manifest['counts']['train']}, val={manifest['counts']['val']}, "
        f"test={manifest['counts']['test']}) -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()
