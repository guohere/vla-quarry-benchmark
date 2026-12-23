"""State-only residual actor for the frozen System-2 / System-1 quarry stack.

The executed command is ``clip(a_base + scale * tanh(u), -1, 1)`` where ``a_base`` is the action
the v2.2 stack would have executed (SmolVLA plus the System-2 dig residual). The actor's output
layer starts at zero, so the untrained policy reproduces the v2.2 baseline exactly.

Actor input (17-D, no pixels, no ground truth):
    qpos (5, scaled to actuator range), qvel (5, scaled), System-2 target minus bucket centre
    ``(target_dx, target_dy)`` in metres, and the 5-D base action.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from src.env.quarry_env import QuarryLoaderEnv
from src.eval.multi_cycle_eval import CycleResidualHook, SupervisorDecision

ACTOR_OBS_DIM = 17
ACTION_DIM = 5
QVEL_SCALE = np.array([0.5, 1.5, 1.5, 2.0, 3.0], dtype=np.float64)


@dataclass(frozen=True)
class ResidualConfig:
    """Everything needed to run a trained residual actor."""

    hidden: Tuple[int, ...] = (128, 128)
    # Maximum change per joint in normalized units: base_x, turret_yaw, boom, stick, bucket.
    # Yaw and stick are tighter: the scoop is most sensitive to them, and exploration noise is
    # proportional to this scale.
    scale: Tuple[float, ...] = (0.25, 0.10, 0.25, 0.10, 0.25)
    # Control steps each residual is held for (5 steps = 0.5 s at 10 Hz).
    hold_steps: int = 5
    # Optional 18th input: +1 left hopper / -1 right hopper, read from the instruction.
    hopper_input: bool = False

    @property
    def obs_dim(self) -> int:
        return ACTOR_OBS_DIM + int(self.hopper_input)


def build_actor_obs(
    env: QuarryLoaderEnv,
    target_xy: Optional[Tuple[float, float]],
    base_action: np.ndarray,
    config: ResidualConfig,
) -> np.ndarray:
    """Assemble the actor input from proprioception, the System-2 target and the base action."""
    span = env.ctrl_high - env.ctrl_low
    qpos = 2.0 * (env.get_joint_qpos() - env.ctrl_low) / span - 1.0
    qvel = env.get_joint_qvel() / QVEL_SCALE
    if target_xy is None:
        target_delta = np.zeros(2)
    else:
        target_delta = np.asarray(target_xy, dtype=np.float64) - env.get_bucket_center_pos()[:2]
    parts = [qpos, qvel, target_delta, np.asarray(base_action, dtype=np.float64)]
    if config.hopper_input:
        side = 1.0 if env.current_task.target_hopper == "left_hopper" else -1.0
        parts.append(np.array([side]))
    return np.clip(np.concatenate(parts), -5.0, 5.0).astype(np.float32)


class ResidualActor(nn.Module):
    """Tanh MLP producing the mean of the pre-squash residual, with a zero-initialized output."""

    def __init__(self, config: ResidualConfig, init_std: float = 0.15) -> None:
        super().__init__()
        self.config = config
        layers: List[nn.Module] = []
        width = config.obs_dim
        for hidden in config.hidden:
            layers += [nn.Linear(width, hidden), nn.Tanh()]
            width = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, ACTION_DIM)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), float(np.log(init_std))))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(obs))

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self(obs), self.log_std.exp())

    def export_numpy(self) -> Dict[str, Any]:
        """Weights as plain arrays so simulator processes can act without a torch round trip."""
        linears = [m for m in self.body if isinstance(m, nn.Linear)] + [self.head]
        return {
            "layers": [
                (m.weight.detach().cpu().numpy().copy(), m.bias.detach().cpu().numpy().copy())
                for m in linears
            ],
            "std": self.log_std.detach().exp().cpu().numpy().copy(),
        }


def numpy_mean(weights: Dict[str, Any], obs: np.ndarray) -> np.ndarray:
    """NumPy twin of :meth:`ResidualActor.forward` for a single observation."""
    x = obs
    layers = weights["layers"]
    for i, (w, b) in enumerate(layers):
        x = w @ x + b
        if i < len(layers) - 1:
            x = np.tanh(x)
    return x


def compose_action(base_action: np.ndarray, u: np.ndarray, config: ResidualConfig) -> np.ndarray:
    """Add the squashed, scaled residual to a normalized base action."""
    delta = np.asarray(config.scale, dtype=np.float64) * np.tanh(u)
    return np.clip(np.asarray(base_action, dtype=np.float64) + delta, -1.0, 1.0).astype(np.float32)


class ResidualPolicyHook(CycleResidualHook):
    """Runs a residual actor deterministically inside ``run_multi_cycle_episode``."""

    def __init__(self, config: ResidualConfig, weights: Dict[str, Any]) -> None:
        self.config = config
        self.weights = weights
        self.target_xy: Optional[Tuple[float, float]] = None
        self._u = np.zeros(ACTION_DIM)

    @classmethod
    def from_checkpoint(cls, path: Path | str) -> "ResidualPolicyHook":
        actor = load_actor(path)
        return cls(actor.config, actor.export_numpy())

    def begin_cycle(self, env: QuarryLoaderEnv, decision: SupervisorDecision, cycle_index: int) -> None:
        self.target_xy = decision.target_xy

    def _decide(self, env: QuarryLoaderEnv, base_action: np.ndarray, step_idx: int) -> np.ndarray:
        return numpy_mean(self.weights, build_actor_obs(env, self.target_xy, base_action, self.config))

    def apply(self, env: QuarryLoaderEnv, base_action: np.ndarray, step_idx: int) -> np.ndarray:
        if step_idx % self.config.hold_steps == 0:
            self._u = self._decide(env, base_action, step_idx)
        return compose_action(base_action, self._u, self.config)


def save_actor(path: Path | str, actor: ResidualActor, meta: Optional[Dict[str, Any]] = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"config": asdict(actor.config), "actor": actor.state_dict(), "meta": meta or {}}, path
    )


def load_actor(path: Path | str) -> ResidualActor:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = dict(ckpt["config"])
    cfg["hidden"] = tuple(cfg["hidden"])
    cfg["scale"] = tuple(cfg["scale"])
    actor = ResidualActor(ResidualConfig(**cfg))
    actor.load_state_dict(ckpt["actor"])
    return actor.eval()
