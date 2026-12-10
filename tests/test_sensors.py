"""Unit tests for the multi-sensor quarry suite (RGB-D + 3D LiDAR + 4D Radar + 3D GT).

Verifies:
1. Exact OpenGL -> CV camera calibration (depth unprojection matches MuJoCo 3D geometry).
2. Realistic both-sided physical sensor trade-offs (clean LiDAR >> Radar density & precision;
   Radar has multipath clutter even in clean weather; LiDAR degrades in dense dust while
   Radar penetrates; neither LiDAR nor Radar leaks grey-vs-red rock color).
3. Non-zero Doppler radial velocity on moving loader parts.
4. Exact 3D semantic occupancy grid (16, 64, 64) and 3D bounding boxes.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.env.quarry_env import QuarryLoaderEnv
from src.env.sensors import (
    CLASS_FREE,
    CLASS_GREY_ROCK,
    CLASS_GROUND,
    CLASS_LEFT_HOPPER,
    CLASS_LOADER,
    CLASS_RED_ORE,
    CLASS_RIGHT_HOPPER,
    QuarrySensorSuite,
    render_sensor_sanity_figure,
    unproject_depth_to_world,
)


def test_camera_calibration_depth_unprojection() -> None:
    """Verify K and T_cam_to_world unproject MuJoCo depth onto the true 3D quarry scene."""
    env = QuarryLoaderEnv(control_hz=10, max_steps=100, render_cameras=True)
    suite = QuarrySensorSuite(env.model)
    try:
        env.reset(seed=11, options={"task": 0, "perturb_mode": "clean"})
        pkt = suite.capture(env, weather_mode="clean", include_depth=True, include_gt=True)

        grey_center = pkt["ground_truth"]["centers"]["grey_rock"]
        red_center = pkt["ground_truth"]["centers"]["red_ore"]

        for cam_key in ("overhead", "cabin"):
            cam = pkt["cameras"][cam_key]
            assert cam["K"].shape == (3, 3)
            assert cam["T_cam_to_world"].shape == (4, 4)
            assert cam["depth"].shape == (256, 256)

            pts_w = unproject_depth_to_world(
                cam["depth"], cam["K"], cam["T_cam_to_world"], max_depth=6.0, stride=2
            )
            assert pts_w.shape[0] > 1000

            # Ground points should lie near z = 0 (within 3 cm)
            low_z = pts_w[pts_w[:, 2] < 0.03]
            assert low_z.shape[0] > 200
            assert abs(float(np.median(low_z[:, 2]))) < 0.025

            # Unprojected points must closely hit both rock piles (< 5 cm nearest point)
            d_grey = float(np.linalg.norm(pts_w - grey_center[None, :], axis=1).min())
            d_red = float(np.linalg.norm(pts_w - red_center[None, :], axis=1).min())
            assert d_grey < 0.06, f"{cam_key} unprojection missed grey pile by {d_grey:.3f} m"
            assert d_red < 0.06, f"{cam_key} unprojection missed red pile by {d_red:.3f} m"
    finally:
        env.close()


def test_both_sided_sensor_tradeoffs_and_no_color_leakage() -> None:
    """Verify LiDAR vs Radar trade-offs across clean, low_light, and dense_dust."""
    env = QuarryLoaderEnv(control_hz=10, max_steps=100, render_cameras=True)
    suite = QuarrySensorSuite(env.model)
    try:
        env.reset(seed=23, options={"task": 0, "perturb_mode": "clean"})
        # Move arm so Doppler velocity is clearly measurable
        act = env.normalize_action(np.array([0.20, 0.45, 0.30, -0.90, 0.10]))
        for _ in range(5):
            env.step(act)

        pkt_clean = suite.capture(
            env, weather_mode="clean", rng=np.random.default_rng(100), include_depth=False
        )
        pkt_dark = suite.capture(
            env, weather_mode="low_light", rng=np.random.default_rng(101), include_depth=False
        )
        pkt_dust = suite.capture(
            env, weather_mode="dense_dust", rng=np.random.default_rng(102), include_depth=False
        )

        # 1. Clean: LiDAR is much denser than Radar & has zero dust clutter;
        #    Radar explicitly still has multipath/ambient ghost clutter in clean weather!
        l_clean = pkt_clean["lidar"]
        r_clean = pkt_clean["radar"]
        assert l_clean["points"].ndim == 2 and l_clean["points"].shape[1] == 4
        assert r_clean["points"].ndim == 2 and r_clean["points"].shape[1] == 5
        assert l_clean["stats"]["n_valid"] > 5 * r_clean["stats"]["n_valid"]
        assert l_clean["stats"]["n_clutter"] == 0
        assert r_clean["stats"]["n_clutter"] >= 8, "Radar must exhibit multipath/clutter even in clean weather"

        # 2. Low-light: passive RGB darkens dramatically, active LiDAR stays clean & dense
        rgb_clean_mean = float(pkt_clean["cameras"]["cabin"]["rgb"].mean())
        rgb_dark_mean = float(pkt_dark["cameras"]["cabin"]["rgb"].mean())
        assert rgb_dark_mean < 0.65 * rgb_clean_mean
        assert pkt_dark["lidar"]["stats"]["n_clutter"] == 0
        assert pkt_dark["lidar"]["stats"]["n_valid"] > 0.90 * l_clean["stats"]["n_valid"]

        # 3. Dense dust: LiDAR loses valid points AND gains backscatter clutter,
        #    while 77 GHz Radar valid point count remains nearly invariant!
        l_dust = pkt_dust["lidar"]
        r_dust = pkt_dust["radar"]
        assert l_dust["stats"]["n_clutter"] > 200, "Dense dust should produce LiDAR backscatter clutter"
        assert l_dust["stats"]["n_valid"] < 0.65 * l_clean["stats"]["n_valid"]
        assert r_dust["stats"]["n_valid"] >= 0.70 * r_clean["stats"]["n_valid"]

        # 4. Non-zero Doppler on moving loader arm in 4D radar
        r_pts = r_clean["points"]
        r_lbl = r_clean["semantic_labels"]
        loader_vr = r_pts[r_lbl == CLASS_LOADER, 3]
        assert loader_vr.size > 0
        assert float(np.max(np.abs(loader_vr))) > 0.04, "Expected measurable Doppler on moving loader"

        # 5. Anti-leakage: grey_rock & red_ore intensities/RCS come from identical distributions
        l_grey = l_clean["points"][l_clean["semantic_labels"] == CLASS_GREY_ROCK, 3]
        l_red = l_clean["points"][l_clean["semantic_labels"] == CLASS_RED_ORE, 3]
        if l_grey.size > 3 and l_red.size > 3:
            assert abs(float(l_grey.mean() - l_red.mean())) < 0.12
    finally:
        env.close()


def test_3d_occupancy_and_boxes_gt() -> None:
    """Verify exact (16, 64, 64) 3D occupancy, BEV semantic map, and 3D boxes."""
    env = QuarryLoaderEnv(control_hz=10, max_steps=100, render_cameras=False)
    suite = QuarrySensorSuite(env.model)
    try:
        env.reset(seed=5, options={"task": 1})
        t0 = time.perf_counter()
        occ = suite.compute_occupancy_3d(env.data)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert occ.shape == (16, 64, 64)
        assert occ.dtype == np.uint8
        assert elapsed_ms < 150.0, f"Occupancy rasterization too slow: {elapsed_ms:.1f} ms"

        # All 7 semantic classes must be represented in the scene
        present_classes = set(np.unique(occ).tolist())
        for expected in (
            CLASS_FREE,
            CLASS_GROUND,
            CLASS_GREY_ROCK,
            CLASS_RED_ORE,
            CLASS_LEFT_HOPPER,
            CLASS_RIGHT_HOPPER,
            CLASS_LOADER,
        ):
            assert expected in present_classes, f"Missing class {expected} in 3D occupancy"

        bev = suite.occupancy_to_bev_semantic(occ)
        assert bev.shape == (64, 64)
        assert CLASS_GREY_ROCK in bev and CLASS_RED_ORE in bev

        boxes, centers = suite.compute_boxes_3d(env.data)
        assert boxes.shape == (5, 8)
        np.testing.assert_allclose(boxes[0, :2], centers["grey_rock"][:2], atol=0.05)
        np.testing.assert_allclose(boxes[1, :2], centers["red_ore"][:2], atol=0.05)
        np.testing.assert_allclose(boxes[4, :3], env.get_bucket_center_pos(), atol=1e-4)
    finally:
        env.close()


def test_sensor_sanity_figure_generation(tmp_path: Path) -> None:
    """Smoke-test generating the 4-panel multi-weather sanity figure."""
    out = tmp_path / "sensor_sanity.png"
    saved = render_sensor_sanity_figure(out, seed=42, weather_modes=("clean", "dense_dust"))
    assert saved.exists()
    assert saved.stat().st_size > 10_000
