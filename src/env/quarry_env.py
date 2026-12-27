"""Gymnasium-compatible MuJoCo Quarry Loader environment with dual RGB cameras."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Configure headless OpenGL rendering *before* importing mujoco (for Linux/Colab)
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from src.env.perturbations import PERTURB_MODES, WEATHER_MODES, apply_visual_perturbation

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_XML_PATH = REPO_ROOT / "assets" / "quarry_loader.xml"


@dataclass(frozen=True)
class TaskSpec:
    """Structured representation of a language-conditioned sorting task."""

    task_id: int
    prompt: str
    target_material: str  # "grey_rock" | "red_ore"
    target_hopper: str  # "left_hopper" | "right_hopper"


CANONICAL_TASKS: Tuple[TaskSpec, ...] = (
    TaskSpec(
        task_id=0,
        prompt="scoop the grey rocks into the left hopper",
        target_material="grey_rock",
        target_hopper="left_hopper",
    ),
    TaskSpec(
        task_id=1,
        prompt="scoop the grey rocks into the right hopper",
        target_material="grey_rock",
        target_hopper="right_hopper",
    ),
    TaskSpec(
        task_id=2,
        prompt="move the red ore into the left hopper",
        target_material="red_ore",
        target_hopper="left_hopper",
    ),
    TaskSpec(
        task_id=3,
        prompt="move the red ore into the right hopper",
        target_material="red_ore",
        target_hopper="right_hopper",
    ),
)

PARAPHRASED_TASKS: Dict[int, Tuple[str, ...]] = {
    0: (
        "scoop the grey rocks into the left hopper",
        "load the grey aggregate into the left yellow hopper",
        "pick up grey stones and dump them in the left chute",
        "transfer the grey rocks to the left hopper",
    ),
    1: (
        "scoop the grey rocks into the right hopper",
        "load the grey aggregate into the right blue hopper",
        "pick up grey stones and dump them in the right chute",
        "transfer the grey rocks to the right hopper",
    ),
    2: (
        "move the red ore into the left hopper",
        "scoop the red ore rocks into the left yellow hopper",
        "pick up the red ore and dump it in the left chute",
        "load the red rocks into the left hopper",
    ),
    3: (
        "move the red ore into the right hopper",
        "scoop the red ore rocks into the right blue hopper",
        "pick up the red ore and dump it in the right chute",
        "load the red rocks into the right hopper",
    ),
}


def resolve_task_spec(task_or_prompt: int | str | TaskSpec) -> TaskSpec:
    """Resolve an integer ID, canonical/paraphrased string prompt, or TaskSpec."""
    if isinstance(task_or_prompt, TaskSpec):
        return task_or_prompt
    if isinstance(task_or_prompt, (int, np.integer)):
        idx = int(task_or_prompt) % len(CANONICAL_TASKS)
        return CANONICAL_TASKS[idx]
    if isinstance(task_or_prompt, str):
        text = task_or_prompt.strip().lower()
        for spec in CANONICAL_TASKS:
            if text == spec.prompt.lower():
                return spec
        for task_id, variants in PARAPHRASED_TASKS.items():
            if any(text == v.lower() for v in variants):
                return CANONICAL_TASKS[task_id]
        # Keyword fallback for arbitrary natural-language paraphrases
        mat = "red_ore" if ("red" in text or "ore" in text) else "grey_rock"
        hop = "right_hopper" if "right" in text else "left_hopper"
        for spec in CANONICAL_TASKS:
            if spec.target_material == mat and spec.target_hopper == hop:
                return TaskSpec(
                    task_id=spec.task_id,
                    prompt=task_or_prompt.strip(),
                    target_material=mat,
                    target_hopper=hop,
                )
    raise ValueError(f"Unsupported task specification: {task_or_prompt!r}")


class QuarryLoaderEnv(gym.Env):
    """5-DoF MuJoCo quarry loader environment with dual RGB cameras and perturbation hooks.

    Observations:
        - ``observation.images.overhead``: ``(256, 256, 3)`` uint8 RGB
        - ``observation.images.cabin``: ``(256, 256, 3)`` uint8 RGB
        - ``observation.state``: ``(10,)`` float32 ``[qpos(5), qvel(5)]``
        - ``task``: natural-language instruction string

    Action Space:
        - ``(5,)`` float32 normalized target joint positions in ``[-1.0, 1.0]`` mapped
          linearly to actuator ``ctrlrange`` for
          ``[base_x, turret_yaw, boom_pitch, stick_pitch, bucket_curl]``.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    JOINT_NAMES: Tuple[str, ...] = (
        "base_x",
        "turret_yaw",
        "boom_pitch",
        "stick_pitch",
        "bucket_curl",
    )
    GREY_BODIES: Tuple[str, ...] = tuple(f"grey_rock_{i}" for i in range(4))
    RED_BODIES: Tuple[str, ...] = tuple(f"red_ore_{i}" for i in range(4))

    # Nominal pile centers & randomization radius (±0.12 m per PROJECT_SPEC.md)
    GREY_NOMINAL_XY = np.array([1.12, 0.42], dtype=np.float64)
    RED_NOMINAL_XY = np.array([1.12, -0.42], dtype=np.float64)
    PILE_JITTER_M = 0.12

    # Relative particle offsets within a 4-rock cluster (non-overlapping, tight scoopable mound)
    CLUSTER_OFFSETS = np.array(
        [
            [-0.055, -0.052, 0.036],
            [0.055, -0.050, 0.036],
            [-0.052, 0.055, 0.036],
            [0.054, 0.052, 0.036],
        ],
        dtype=np.float64,
    )

    # Hopper centers and interior bounding boxes for success detection
    HOPPER_CENTERS: Dict[str, np.ndarray] = {
        "left_hopper": np.array([0.20, 1.05, 0.06], dtype=np.float64),
        "right_hopper": np.array([0.20, -1.05, 0.06], dtype=np.float64),
    }
    HOPPER_HALF_XY = 0.27
    HOPPER_Z_RANGE = (0.02, 0.36)

    # Default neutral home joint pose (arm raised slightly, clear of ground & piles)
    HOME_QPOS = np.array([0.0, 0.0, 0.65, -1.30, 0.55], dtype=np.float64)

    def __init__(
        self,
        xml_path: Optional[Path | str] = None,
        image_size: Tuple[int, int] = (256, 256),
        control_hz: int = 10,
        max_steps: int = 250,
        perturb_mode: str = "clean",
        perturb_severity: float = 1.0,
        use_paraphrases: bool = False,
        render_cameras: bool = True,
    ) -> None:
        super().__init__()
        if perturb_mode not in WEATHER_MODES:
            raise ValueError(f"Invalid perturb_mode={perturb_mode!r}. Expected {WEATHER_MODES}.")

        self.xml_path = Path(xml_path) if xml_path is not None else DEFAULT_XML_PATH
        if not self.xml_path.exists():
            raise FileNotFoundError(f"MuJoCo XML asset not found: {self.xml_path}")

        self.image_height, self.image_width = int(image_size[0]), int(image_size[1])
        self.control_hz = int(control_hz)
        self.max_steps = int(max_steps)
        self.perturb_mode = perturb_mode
        self.perturb_severity = float(perturb_severity)
        self.use_paraphrases = bool(use_paraphrases)
        self.render_cameras = bool(render_cameras)

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        self.sim_dt = float(self.model.opt.timestep)
        self.n_substeps = max(1, int(round((1.0 / self.control_hz) / self.sim_dt)))

        # Cache joint, actuator, body, and camera IDs
        self._joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in self.JOINT_NAMES
        ]
        self._qpos_addrs = np.array(
            [self.model.jnt_qposadr[jid] for jid in self._joint_ids], dtype=np.int32
        )
        self._qvel_addrs = np.array(
            [self.model.jnt_dofadr[jid] for jid in self._joint_ids], dtype=np.int32
        )
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].astype(np.float64).copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].astype(np.float64).copy()

        self._grey_body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.GREY_BODIES
        ]
        self._red_body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.RED_BODIES
        ]
        self._grey_qpos_addrs = [
            int(
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_jnt")
                ]
            )
            for n in self.GREY_BODIES
        ]
        self._red_qpos_addrs = [
            int(
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_jnt")
                ]
            )
            for n in self.RED_BODIES
        ]
        self._bucket_tip_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "bucket_tip"
        )
        self._bucket_center_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "bucket_center"
        )

        self._renderer: Optional[mujoco.Renderer] = None
        if self.render_cameras:
            self._renderer = self._init_renderer(self.image_height, self.image_width)

        # Action and observation spaces
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(len(self.JOINT_NAMES),), dtype=np.float32
        )
        self.observation_space = spaces.Dict(
            {
                "observation.images.overhead": spaces.Box(
                    low=0,
                    high=255,
                    shape=(self.image_height, self.image_width, 3),
                    dtype=np.uint8,
                ),
                "observation.images.cabin": spaces.Box(
                    low=0,
                    high=255,
                    shape=(self.image_height, self.image_width, 3),
                    dtype=np.uint8,
                ),
                "observation.state": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(2 * len(self.JOINT_NAMES),),
                    dtype=np.float32,
                ),
            }
        )

        self._rng = np.random.default_rng(0)
        self._perturb_rng = np.random.default_rng(0)
        self.current_task: TaskSpec = CANONICAL_TASKS[0]
        self.current_prompt: str = self.current_task.prompt
        self._step_count: int = 0
        self._grey_pile_xy = self.GREY_NOMINAL_XY.copy()
        self._red_pile_xy = self.RED_NOMINAL_XY.copy()
        self.piles_swapped: bool = False

    def _init_renderer(self, height: int, width: int) -> mujoco.Renderer:
        """Create MuJoCo offscreen renderer with graceful backend fallback."""
        try:
            return mujoco.Renderer(self.model, height=height, width=width)
        except Exception:
            if sys.platform.startswith("linux"):
                for backend in ("osmesa", "glfw"):
                    try:
                        os.environ["MUJOCO_GL"] = backend
                        return mujoco.Renderer(self.model, height=height, width=width)
                    except Exception:
                        continue
            raise

    # ------------------------------------------------------------------
    # Normalization helpers
    # ------------------------------------------------------------------
    def normalize_action(self, raw_ctrl: np.ndarray) -> np.ndarray:
        """Map raw joint targets in ``[ctrl_low, ctrl_high]`` to ``[-1, 1]``."""
        raw = np.asarray(raw_ctrl, dtype=np.float64)
        norm = 2.0 * (raw - self.ctrl_low) / (self.ctrl_high - self.ctrl_low) - 1.0
        return np.clip(norm, -1.0, 1.0).astype(np.float32)

    def unnormalize_action(self, action: np.ndarray) -> np.ndarray:
        """Map normalized action in ``[-1, 1]`` to actuator ``ctrlrange``."""
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        return self.ctrl_low + 0.5 * (act + 1.0) * (self.ctrl_high - self.ctrl_low)

    # ------------------------------------------------------------------
    # State introspection helpers (used by scripted expert & evaluation)
    # ------------------------------------------------------------------
    def get_joint_qpos(self) -> np.ndarray:
        return self.data.qpos[self._qpos_addrs].copy()

    def get_joint_qvel(self) -> np.ndarray:
        return self.data.qvel[self._qvel_addrs].copy()

    def get_bucket_tip_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._bucket_tip_site_id].copy()

    def get_bucket_center_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._bucket_center_site_id].copy()

    def get_material_positions(self, material: str) -> np.ndarray:
        ids = self._grey_body_ids if material == "grey_rock" else self._red_body_ids
        return np.array([self.data.xpos[bid].copy() for bid in ids], dtype=np.float64)

    def get_pile_center(self, material: str) -> np.ndarray:
        positions = self.get_material_positions(material)
        return positions.mean(axis=0)

    def get_nominal_pile_xy(self, material: str) -> np.ndarray:
        """Return the nominal spawn center for ``material``, respecting ``self.piles_swapped``."""
        if material == "grey_rock":
            return (self.RED_NOMINAL_XY if self.piles_swapped else self.GREY_NOMINAL_XY).copy()
        return (self.GREY_NOMINAL_XY if self.piles_swapped else self.RED_NOMINAL_XY).copy()

    def _in_hopper_mask(self, positions: np.ndarray, hopper: str) -> np.ndarray:
        center = self.HOPPER_CENTERS[hopper]
        in_x = np.abs(positions[:, 0] - center[0]) <= self.HOPPER_HALF_XY
        in_y = np.abs(positions[:, 1] - center[1]) <= self.HOPPER_HALF_XY
        in_z = (positions[:, 2] >= self.HOPPER_Z_RANGE[0]) & (
            positions[:, 2] <= self.HOPPER_Z_RANGE[1]
        )
        return in_x & in_y & in_z

    def _count_in_hopper(self, material: str, hopper: str) -> int:
        positions = self.get_material_positions(material)
        return int(np.sum(self._in_hopper_mask(positions, hopper)))

    def get_remaining_material_positions(self, material: str) -> np.ndarray:
        """Return ``(K, 3)`` positions of target boulders NOT currently inside either hopper."""
        positions = self.get_material_positions(material)
        in_left = self._in_hopper_mask(positions, "left_hopper")
        in_right = self._in_hopper_mask(positions, "right_hopper")
        return positions[~(in_left | in_right)]

    def get_active_pile_center(
        self, material: str, cluster_radius: float = 0.22
    ) -> np.ndarray:
        """Return target scoop centroid for remaining boulders on the quarry pad.

        When all 4 boulders remain clustered (Cycle 1), returns their exact mean.
        When remaining boulders are scattered (Cycle 2+), selects the densest local cluster
        within ``cluster_radius`` (one bucket width) so the loader never aims at empty ground
        between widely separated rocks.
        """
        rem = self.get_remaining_material_positions(material)
        if rem.shape[0] == 0:
            return self.get_pile_center(material)
        if rem.shape[0] == 1:
            return rem[0].copy()

        # Check if all remaining rocks fit inside one scoop cluster
        xy = rem[:, :2]
        dists = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
        if float(dists.max()) <= cluster_radius:
            return rem.mean(axis=0)

        # Otherwise pick the cluster with the most rocks within cluster_radius (tie-break: closest to nominal)
        nominal = self.GREY_NOMINAL_XY if material == "grey_rock" else self.RED_NOMINAL_XY
        best_members = None
        best_key = (-1, -1e9)
        for i in range(rem.shape[0]):
            members = np.nonzero(dists[i] <= cluster_radius)[0]
            centroid_xy = xy[members].mean(axis=0)
            dist_to_nom = float(np.linalg.norm(centroid_xy - nominal))
            key = (int(members.size), -dist_to_nom)
            if key > best_key:
                best_key = key
                best_members = members
        assert best_members is not None
        return rem[best_members].mean(axis=0)

    def evaluate_status(self) -> Dict[str, Any]:
        """Compute task success and contamination metrics for the current physics state."""
        target_mat = self.current_task.target_material
        other_mat = "red_ore" if target_mat == "grey_rock" else "grey_rock"
        target_hop = self.current_task.target_hopper
        other_hop = "right_hopper" if target_hop == "left_hopper" else "left_hopper"

        target_in_target = self._count_in_hopper(target_mat, target_hop)
        wrong_mat_in_target = self._count_in_hopper(other_mat, target_hop)
        target_in_wrong_hop = self._count_in_hopper(target_mat, other_hop)
        wrong_mat_in_wrong_hop = self._count_in_hopper(other_mat, other_hop)

        contamination = wrong_mat_in_target + target_in_wrong_hop + wrong_mat_in_wrong_hop
        success = bool(target_in_target >= 1 and wrong_mat_in_target == 0 and target_in_wrong_hop == 0)

        return {
            "success": success,
            "target_in_target_hopper": target_in_target,
            "wrong_material_in_target_hopper": wrong_mat_in_target,
            "target_in_wrong_hopper": target_in_wrong_hop,
            "wrong_material_in_wrong_hopper": wrong_mat_in_wrong_hop,
            "contamination_count": contamination,
            "target_material": target_mat,
            "target_hopper": target_hop,
            "task_id": self.current_task.task_id,
            "task_prompt": self.current_prompt,
        }

    # ------------------------------------------------------------------
    # Camera rendering (RGB + metric depth)
    # ------------------------------------------------------------------
    def render_camera(
        self,
        camera_name: str,
        apply_perturbation: bool = True,
        perturb_mode: Optional[str] = None,
        severity: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        if self._renderer is None:
            self._renderer = self._init_renderer(self.image_height, self.image_width)
        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(self.data, camera=camera_name)
        rgb = self._renderer.render()
        mode = perturb_mode if perturb_mode is not None else self.perturb_mode
        sev = float(severity if severity is not None else self.perturb_severity)
        use_rng = rng if rng is not None else self._perturb_rng
        if apply_perturbation and mode != "clean":
            rgb = apply_visual_perturbation(
                rgb,
                mode=mode,
                rng=use_rng,
                severity=sev,
            )
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    def render_depth(self, camera_name: str) -> np.ndarray:
        """Render exact metric depth in meters ``(H, W)`` float32 for the named camera."""
        if self._renderer is None:
            self._renderer = self._init_renderer(self.image_height, self.image_width)
        self._renderer.enable_depth_rendering()
        try:
            self._renderer.update_scene(self.data, camera=camera_name)
            depth = self._renderer.render()
        finally:
            self._renderer.disable_depth_rendering()
        return np.ascontiguousarray(depth, dtype=np.float32)

    def _get_obs(self) -> Dict[str, Any]:
        state = np.concatenate([self.get_joint_qpos(), self.get_joint_qvel()]).astype(np.float32)
        if self.render_cameras:
            overhead = self.render_camera("overhead_cam", apply_perturbation=True)
            cabin = self.render_camera("cabin_cam", apply_perturbation=True)
        else:
            overhead = np.zeros((self.image_height, self.image_width, 3), dtype=np.uint8)
            cabin = np.zeros((self.image_height, self.image_width, 3), dtype=np.uint8)

        return {
            "observation.images.overhead": overhead,
            "observation.images.cabin": cabin,
            "observation.state": state,
            "task": self.current_prompt,
        }

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}

        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._perturb_rng = np.random.default_rng(seed + 10007)

        if "perturb_mode" in options:
            mode = str(options["perturb_mode"])
            if mode not in WEATHER_MODES:
                raise ValueError(f"Unknown perturb_mode={mode!r}")
            self.perturb_mode = mode

        # Reset simulation to default XML state
        mujoco.mj_resetData(self.model, self.data)

        # Sample or apply task instruction
        if "task" in options:
            self.current_task = resolve_task_spec(options["task"])
            if isinstance(options["task"], str):
                self.current_prompt = options["task"].strip()
            else:
                self.current_prompt = self.current_task.prompt
        else:
            task_idx = int(self._rng.integers(0, len(CANONICAL_TASKS)))
            self.current_task = CANONICAL_TASKS[task_idx]
            if self.use_paraphrases:
                variants = PARAPHRASED_TASKS[self.current_task.task_id]
                self.current_prompt = str(variants[int(self._rng.integers(0, len(variants)))])
            else:
                self.current_prompt = self.current_task.prompt

        # Place loader at neutral home pose
        self.data.qpos[self._qpos_addrs] = self.HOME_QPOS
        self.data.qvel[self._qvel_addrs] = 0.0
        self.data.ctrl[:] = self.HOME_QPOS

        # Randomize pile centers (±0.12 m jitter), with optional 50% side-swapping (anti-shortcut!)
        swap_opt = options.get("swap_piles", False)
        if swap_opt == "random":
            self.piles_swapped = bool(self._rng.random() < 0.5)
        else:
            self.piles_swapped = bool(swap_opt)

        grey_nom = self.RED_NOMINAL_XY if self.piles_swapped else self.GREY_NOMINAL_XY
        red_nom = self.GREY_NOMINAL_XY if self.piles_swapped else self.RED_NOMINAL_XY

        jitter = float(options.get("pile_jitter", self.PILE_JITTER_M))
        if "grey_pile_xy" in options:
            self._grey_pile_xy = np.asarray(options["grey_pile_xy"], dtype=np.float64).copy()
        else:
            self._grey_pile_xy = grey_nom + self._rng.uniform(-jitter, jitter, size=2)

        if "red_pile_xy" in options:
            self._red_pile_xy = np.asarray(options["red_pile_xy"], dtype=np.float64).copy()
        else:
            self._red_pile_xy = red_nom + self._rng.uniform(-jitter, jitter, size=2)

        # Spawn 4 grey rocks and 4 red ore pieces with tiny deterministic-from-seed micro-jitter
        self._place_pile(self._grey_qpos_addrs, self._grey_pile_xy)
        self._place_pile(self._red_qpos_addrs, self._red_pile_xy)

        # Settle rocks onto the quarry floor while holding arm at home pose
        for _ in range(40):
            self.data.ctrl[:] = self.HOME_QPOS
            mujoco.mj_step(self.model, self.data)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        obs = self._get_obs()
        info = self.evaluate_status()
        info["step"] = self._step_count
        info["grey_pile_xy"] = self._grey_pile_xy.tolist()
        info["red_pile_xy"] = self._red_pile_xy.tolist()
        info["piles_swapped"] = self.piles_swapped
        return obs, info

    def _place_pile(self, qpos_addrs: List[int], center_xy: np.ndarray) -> None:
        for i, addr in enumerate(qpos_addrs):
            micro = self._rng.uniform(-0.012, 0.012, size=2)
            pos = np.array(
                [
                    center_xy[0] + self.CLUSTER_OFFSETS[i, 0] + micro[0],
                    center_xy[1] + self.CLUSTER_OFFSETS[i, 1] + micro[1],
                    self.CLUSTER_OFFSETS[i, 2],
                ],
                dtype=np.float64,
            )
            yaw = float(self._rng.uniform(-np.pi, np.pi))
            quat = np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)
            self.data.qpos[addr : addr + 3] = pos
            self.data.qpos[addr + 3 : addr + 7] = quat

    def step(self, action: np.ndarray) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        ctrl = self.unnormalize_action(action)
        self.data.ctrl[:] = ctrl
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        status = self.evaluate_status()
        reward = 1.0 if status["success"] else 0.0
        terminated = False  # Keep full episode or allow early stop at caller's discretion
        truncated = self._step_count >= self.max_steps

        obs = self._get_obs()
        status["step"] = self._step_count
        status["bucket_tip_pos"] = self.get_bucket_tip_pos().tolist()
        return obs, reward, terminated, truncated, status

    def render(self) -> np.ndarray:
        return self.render_camera("overhead_cam", apply_perturbation=True)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
