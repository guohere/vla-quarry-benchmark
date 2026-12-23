"""Parallel multi-cycle rollouts with one batched, frozen SmolVLA in the parent process.

Each worker process runs the unmodified ``run_multi_cycle_episode`` benchmark loop. Its System-1
runner asks the parent for an action chunk only when the queue is empty (every ``n_action_steps``)
so cameras are rendered, and the 450M VLA is called, once per chunk instead of once per step.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback
from collections import deque
from dataclasses import dataclass, field
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.data.scripted_expert import ScriptedQuarryExpert
from src.env.quarry_env import QuarryLoaderEnv
from src.eval.evaluate_vla import BasePolicyRunner
from src.eval.multi_cycle_eval import (
    BaseSystem2Supervisor,
    BEVSystem2Supervisor,
    MultiCycleEpisodeResult,
    OracleSystem2Supervisor,
    SupervisorDecision,
    run_multi_cycle_episode,
)
from src.rl.residual_policy import (
    ACTION_DIM,
    ResidualConfig,
    ResidualPolicyHook,
    build_actor_obs,
    numpy_mean,
)

TRAIN_WEATHERS: Tuple[str, ...] = ("clean", "low_light", "dense_dust")
_WEATHER_INDEX = {"clean": 0, "low_light": 1, "dense_dust": 2, "dust_low_light": 3}
CRITIC_OBS_DIM = 41


@dataclass(frozen=True)
class RewardConfig:
    """Weights of the scene potential. The reward is its change between two decisions."""

    rock: float = 1.0
    clear_bonus: float = 4.0
    contamination: float = 2.0
    scatter: float = 0.5
    scatter_x_m: float = 1.45
    # Small credit for boulders held in the raised bucket; it is repaid when they leave it.
    carry: float = 0.25


def scene_potential(env: QuarryLoaderEnv, cfg: RewardConfig) -> float:
    """Value of the current scene: rocks dumped + 4/4 bonus - contamination - far scatter."""
    status = env.evaluate_status()
    dumped = int(status["target_in_target_hopper"])
    contam = int(status["contamination_count"])
    rem = env.get_remaining_material_positions(env.current_task.target_material)
    scattered = int(np.sum(rem[:, 0] > cfg.scatter_x_m))
    carried = 0
    if rem.shape[0]:
        near = np.linalg.norm(rem - env.get_bucket_center_pos()[None], axis=1) < 0.30
        carried = int(np.sum(near & (rem[:, 2] > 0.30)))
    return (
        cfg.rock * dumped
        + cfg.clear_bonus * float(dumped >= 4 and contam == 0)
        - cfg.contamination * contam
        - cfg.scatter * scattered
        + cfg.carry * carried
    )


@dataclass(frozen=True)
class EpisodeSpec:
    seed: int
    task_id: int
    weather: str


@dataclass(frozen=True)
class WorkerConfig:
    residual: ResidualConfig = field(default_factory=ResidualConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    base: str = "smolvla"  # "smolvla" (chunks from parent) | "surrogate" (CPU smoke tests)
    supervisor: str = "bev"  # "bev" | "oracle"
    bev_checkpoint: Optional[str] = None
    n_action_steps: int = 15
    max_cycles: int = 4
    max_steps_per_cycle: int = 220
    use_s2_residual: bool = True


class _RecordingHook(ResidualPolicyHook):
    """Residual policy that explores and records one transition per held decision."""

    def __init__(self, cfg: WorkerConfig) -> None:
        super().__init__(cfg.residual, {"layers": [], "std": np.zeros(ACTION_DIM)})
        self.reward_cfg = cfg.reward
        self.explore = False
        self.rng = np.random.default_rng(0)
        self.buffer: List[Dict[str, Any]] = []
        self._open: Optional[Dict[str, Any]] = None
        self._phi = 0.0
        self._cycle = 0
        self._step = 0
        self._max_steps = 220
        self._weather = "clean"

    def begin_episode(self, env: QuarryLoaderEnv, weather_mode: str, max_steps_per_cycle: int) -> None:
        self.buffer, self._open = [], None
        self._phi = scene_potential(env, self.reward_cfg)
        self._weather = weather_mode
        self._max_steps = max_steps_per_cycle

    def begin_cycle(self, env: QuarryLoaderEnv, decision: SupervisorDecision, cycle_index: int) -> None:
        super().begin_cycle(env, decision, cycle_index)
        self._cycle = cycle_index
        self._step = 0

    def critic_obs(self, env: QuarryLoaderEnv) -> np.ndarray:
        """Privileged simulator state. Used only by the value function during training."""
        task = env.current_task
        proprio = build_actor_obs(env, self.target_xy, np.zeros(ACTION_DIM), ResidualConfig())[:12]
        rocks = env.get_material_positions(task.target_material)
        in_hopper = env._in_hopper_mask(rocks, task.target_hopper).astype(np.float64)
        status = env.evaluate_status()
        weather = np.zeros(4)
        weather[_WEATHER_INDEX.get(self._weather, 0)] = 1.0
        bucket = env.get_bucket_center_pos()
        extra = np.array(
            [
                in_hopper.sum() / 4.0,
                float(status["contamination_count"]),
                self._cycle / 4.0,
                self._step / self._max_steps,
                1.0 if task.target_hopper == "left_hopper" else -1.0,
                float(self.target_xy is not None),
            ]
        )
        obs = np.concatenate(
            [proprio, (rocks - bucket[None]).reshape(-1), in_hopper, weather, bucket, extra]
        )
        return np.clip(obs, -5.0, 5.0).astype(np.float32)

    def _decide(self, env: QuarryLoaderEnv, base_action: np.ndarray, step_idx: int) -> np.ndarray:
        self.close_transition(env)
        self._step = step_idx
        obs = build_actor_obs(env, self.target_xy, base_action, self.config)
        u = numpy_mean(self.weights, obs)
        if self.explore:
            u = u + self.weights["std"] * self.rng.standard_normal(ACTION_DIM)
        self._open = {"obs": obs, "critic_obs": self.critic_obs(env), "u": u.astype(np.float32)}
        return u

    def close_transition(self, env: QuarryLoaderEnv) -> None:
        if self._open is None:
            return
        phi = scene_potential(env, self.reward_cfg)
        self.buffer.append({**self._open, "reward": phi - self._phi, "done": False})
        self._phi, self._open = phi, None

    def end_cycle(self, env: QuarryLoaderEnv) -> None:
        self.close_transition(env)

    def end_episode(self, env: QuarryLoaderEnv) -> None:
        if self.buffer:
            self.buffer[-1]["done"] = True

    def drain(self) -> List[Dict[str, Any]]:
        out, self.buffer = self.buffer, []
        return out


class SurrogateBase:
    """Stand-in for SmolVLA on machines without a GPU: the scripted expert with a fixed bias.

    Constant boom offsets (bucket too low) make it lose most boulders in simulated dust.
    It exists to exercise and sanity-check the RL code and says nothing about SmolVLA itself.
    """

    BIAS = {
        "clean": np.zeros(ACTION_DIM),
        "low_light": np.array([0.0, 0.0, -0.025, 0.0, 0.0]),
        "dense_dust": np.array([0.0, 0.0, -0.05, 0.0, 0.0]),
        "dust_low_light": np.array([0.0, 0.0, -0.10, 0.0, 0.0]),
    }

    def __init__(self) -> None:
        self.expert = ScriptedQuarryExpert()
        self._bias = np.zeros(ACTION_DIM)

    def reset(self, env: QuarryLoaderEnv, seed: int) -> None:
        self.expert.reset(env, seed=seed)
        self._bias = self.BIAS.get(env.perturb_mode, self.BIAS["clean"])

    def chunk(self, n: int) -> np.ndarray:
        acts = [self.expert.predict() for _ in range(n) if not self.expert.is_done()]
        return np.clip(np.asarray(acts) + self._bias, -1.0, 1.0).astype(np.float32)


class _RemoteRunner(BasePolicyRunner):
    """System-1 runner that fetches action chunks (and fresh residual weights) from the parent."""

    name = "SmolVLA (batched)"

    def __init__(self, conn: Any, cfg: WorkerConfig, hook: _RecordingHook) -> None:
        self.conn, self.cfg, self.hook = conn, cfg, hook
        self.surrogate = SurrogateBase() if cfg.base == "surrogate" else None
        self._queue: Deque[np.ndarray] = deque()
        self._env: Optional[QuarryLoaderEnv] = None
        self._noise_key: List[int] = [0, 0]

    def reset(self, env: QuarryLoaderEnv, seed: int) -> None:
        self._env = env
        self._queue.clear()
        self._noise_key = [seed, 0]
        if self.surrogate is not None:
            self.surrogate.reset(env, seed)

    def predict(self, obs: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        if not self._queue:
            self._replan()
        return self._queue.popleft(), 0.0

    def _replan(self) -> None:
        env, vla_obs = self._env, None
        assert env is not None
        self.hook.close_transition(env)
        if self.surrogate is None:
            env.render_cameras = True
            vla_obs = env._get_obs()
            env.render_cameras = False
        self.conn.send(
            {
                "kind": "replan",
                "vla_obs": vla_obs,
                "noise_key": tuple(self._noise_key),
                "critic_obs": self.hook.critic_obs(env),
                "transitions": self.hook.drain(),
            }
        )
        self._noise_key[1] += 1
        reply = self.conn.recv()
        if reply is None:
            raise _Shutdown
        if reply.get("abort"):
            raise _Abort
        if reply.get("weights") is not None:
            self.hook.weights = reply["weights"]
        chunk = reply["chunk"] if self.surrogate is None else self.surrogate.chunk(self.cfg.n_action_steps)
        self._queue.extend(chunk)

    def is_finished(self) -> bool:
        return self.surrogate is not None and not self._queue and self.surrogate.expert.is_done()


class _Shutdown(Exception):
    """The pool is closing."""


class _Abort(Exception):
    """Drop the current episode and wait for the next one."""


def _build_supervisor(env: QuarryLoaderEnv, cfg: WorkerConfig) -> BaseSystem2Supervisor:
    if cfg.supervisor == "oracle":
        return OracleSystem2Supervisor()
    if not cfg.bev_checkpoint or not Path(cfg.bev_checkpoint).exists():
        raise FileNotFoundError(f"BEV System-2 checkpoint not found: {cfg.bev_checkpoint}")
    return BEVSystem2Supervisor(env=env, bev_checkpoint=cfg.bev_checkpoint, device="cpu")


def _worker_main(conn: Any, cfg: WorkerConfig, worker_id: int) -> None:
    import torch

    torch.set_num_threads(1)
    try:
        env = QuarryLoaderEnv(control_hz=10, max_steps=10**9, render_cameras=False)
        supervisor = _build_supervisor(env, cfg)
        hook = _RecordingHook(cfg)
        runner = _RemoteRunner(conn, cfg, hook)
        while True:
            msg = conn.recv()
            if msg is None:
                return
            spec: EpisodeSpec = msg["spec"]
            hook.explore = bool(msg["explore"])
            hook.weights = msg["weights"]
            hook.rng = np.random.default_rng([spec.seed, worker_id, 77])
            try:
                result = run_multi_cycle_episode(
                    env=env,
                    runner=runner,
                    supervisor=supervisor,
                    seed=spec.seed,
                    task_id=spec.task_id,
                    max_cycles=cfg.max_cycles,
                    max_steps_per_cycle=cfg.max_steps_per_cycle,
                    weather_mode=spec.weather,
                    use_s2_residual=cfg.use_s2_residual,
                    residual_hook=hook,
                )
            except _Abort:
                hook.drain()
                continue
            final = scene_potential(env, cfg.reward)
            conn.send(
                {"kind": "episode", "result": result, "transitions": hook.drain(), "score": final}
            )
    except (_Shutdown, EOFError, KeyboardInterrupt):
        return
    except Exception:
        conn.send({"kind": "error", "traceback": traceback.format_exc()})


class BatchedSmolVLA:
    """Frozen SmolVLA answering many workers with one forward pass per batch."""

    def __init__(self, checkpoint: Path | str, n_action_steps: int = 15) -> None:
        from src.eval.evaluate_vla import SmolVLARunner

        self.runner = SmolVLARunner(checkpoint, n_action_steps=n_action_steps)
        self.runner.policy.requires_grad_(False)
        self.n = int(n_action_steps)

    def _noise(self, keys: Sequence[Tuple[int, int]], device: Any) -> Any:
        """Flow-matching start noise fixed by (cycle seed, chunk index).

        Makes results independent of how requests were batched, and gives the baseline and the
        residual policy the same noise on the same seed.
        """
        import torch

        c = self.runner.policy.config
        shape = (int(c.chunk_size), int(c.max_action_dim))
        draws = [np.random.default_rng([*k, 31]).standard_normal(shape, dtype=np.float32) for k in keys]
        return torch.from_numpy(np.stack(draws)).to(device)

    def chunks(
        self, observations: Sequence[Dict[str, Any]], noise_keys: Sequence[Tuple[int, int]]
    ) -> List[np.ndarray]:
        """Same preprocessing, sampling and clipping as ``SmolVLARunner.predict``, batched."""
        import torch

        r = self.runner
        with torch.inference_mode():
            singles = [r._obs_to_batch(o) for o in observations]
            batch: Dict[str, Any] = {}
            for key, first in singles[0].items():
                if isinstance(first, torch.Tensor):
                    batch[key] = torch.cat([s[key] for s in singles], dim=0)
                else:
                    batch[key] = [s[key][0] for s in singles]
            if r.preprocessor is not None:
                batch = r.preprocessor(batch)
            noise = self._noise(noise_keys, r.device)
            acts = r.policy.predict_action_chunk(batch, noise=noise)[:, : self.n]
            b, n, d = acts.shape
            flat = acts.reshape(b * n, d)
            if r.postprocessor is not None:
                out = r.postprocessor(flat)
                flat = out["action"] if isinstance(out, dict) else out
        arr = flat.float().cpu().numpy().reshape(b, n, -1)[..., :ACTION_DIM]
        return list(np.clip(arr, -1.0, 1.0).astype(np.float32))


@dataclass
class _Slot:
    conn: Any
    proc: Any
    pending: Optional[Dict[str, Any]] = None  # replan message waiting for a reply
    busy: bool = False
    transitions: List[Dict[str, Any]] = field(default_factory=list)


class RolloutPool:
    """Owns the simulator processes and routes chunk requests to the frozen VLA in batches."""

    def __init__(self, cfg: WorkerConfig, num_workers: int, vla: Optional[BatchedSmolVLA]) -> None:
        if cfg.base == "smolvla" and vla is None:
            raise ValueError("base='smolvla' needs a BatchedSmolVLA instance.")
        self.cfg, self.vla = cfg, vla
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        ctx = mp.get_context("spawn")
        self.slots: List[_Slot] = []
        for i in range(num_workers):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker_main, args=(child, cfg, i), daemon=True)
            proc.start()
            child.close()
            self.slots.append(_Slot(conn=parent, proc=proc))

    def __enter__(self) -> "RolloutPool":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        for s in self.slots:
            try:
                s.conn.send(None)
            except (BrokenPipeError, OSError):
                pass
        for s in self.slots:
            s.proc.join(timeout=5)
            if s.proc.is_alive():
                s.proc.terminate()

    # ------------------------------------------------------------------
    def _start(self, slot: _Slot, spec: EpisodeSpec, weights: Dict[str, Any], explore: bool) -> None:
        slot.conn.send({"spec": spec, "weights": weights, "explore": explore})
        slot.busy = True

    def _receive(self) -> List[Tuple[_Slot, Dict[str, Any]]]:
        """Block until a worker reports, then take everything that is already waiting."""
        waiting = {s.conn: s for s in self.slots if s.busy and s.pending is None}
        out = []
        for conn in wait(list(waiting)):
            slot = waiting[conn]
            try:
                msg = conn.recv()
            except EOFError as exc:
                raise RuntimeError("A simulator process died (often out of memory).") from exc
            if msg["kind"] == "error":
                raise RuntimeError(f"Simulator process failed:\n{msg['traceback']}")
            slot.transitions.extend(msg["transitions"])
            if msg["kind"] == "replan":
                slot.pending = msg
            else:
                slot.busy = False
            out.append((slot, msg))
        return out

    def _answer(self, weights: Dict[str, Any], min_batch: int) -> None:
        """Send chunks to waiting workers once enough of them can share one VLA call."""
        ready = [s for s in self.slots if s.pending is not None]
        running = sum(1 for s in self.slots if s.busy and s.pending is None)
        if not ready or (len(ready) < min_batch and running > 0):
            return
        if self.vla is not None:
            chunks: List[Any] = self.vla.chunks(
                [s.pending["vla_obs"] for s in ready], [s.pending["noise_key"] for s in ready]
            )
        else:
            chunks = [None] * len(ready)
        for s, chunk in zip(ready, chunks):
            s.conn.send({"chunk": chunk, "weights": weights})
            s.pending = None

    @property
    def _min_batch(self) -> int:
        return max(1, len(self.slots) // 2) if self.vla is not None else 1

    def abort_episodes(self) -> None:
        """Drop unfinished episodes. Between calls every busy worker is parked at a replan."""
        for s in self.slots:
            if s.busy:
                s.conn.send({"abort": True})
                s.busy, s.pending = False, None

    # ------------------------------------------------------------------
    def collect(
        self, weights: Dict[str, Any], num_decisions: int, next_spec: Any
    ) -> Tuple[List[Tuple[List[Dict[str, Any]], Optional[np.ndarray]]], List[Tuple[MultiCycleEpisodeResult, float]]]:
        """Collect exploratory transitions; episodes continue across calls.

        Returns ``(trajectories, episodes)`` where each trajectory carries the critic input used to
        bootstrap its unfinished tail (``None`` when it ended with an episode).
        """
        episodes: List[Tuple[MultiCycleEpisodeResult, float]] = []
        for s in self.slots:
            s.transitions = []
        while True:
            enough = sum(len(s.transitions) for s in self.slots) >= num_decisions
            if enough and all(s.pending is not None or not s.busy for s in self.slots):
                break
            if not enough:
                for s in self.slots:
                    if not s.busy:
                        self._start(s, next_spec(), weights, explore=True)
                self._answer(weights, self._min_batch)
            for _, msg in self._receive():
                if msg["kind"] == "episode":
                    episodes.append((msg["result"], msg["score"]))
        trajectories = [
            (s.transitions, s.pending["critic_obs"] if s.pending is not None else None)
            for s in self.slots
            if s.transitions
        ]
        for s in self.slots:
            s.transitions = []
        return trajectories, episodes

    def evaluate(
        self, weights: Dict[str, Any], specs: Sequence[EpisodeSpec]
    ) -> List[Tuple[MultiCycleEpisodeResult, float]]:
        """Run ``specs`` deterministically and return results in the same order."""
        self.abort_episodes()
        todo = deque(enumerate(specs))
        owner: Dict[int, int] = {}
        results: List[Any] = [None] * len(specs)
        while todo or any(s.busy for s in self.slots):
            for s in self.slots:
                if not s.busy and todo:
                    idx, spec = todo.popleft()
                    owner[id(s)] = idx
                    self._start(s, spec, weights, explore=False)
            self._answer(weights, min(self._min_batch, sum(s.busy for s in self.slots)))
            for s, msg in self._receive():
                if msg["kind"] == "episode":
                    idx = owner[id(s)]
                    msg["result"].episode_index = idx
                    results[idx] = (msg["result"], msg["score"])
                    s.transitions = []
        return results
