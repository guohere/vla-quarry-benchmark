"""PPO training and evaluation of the mixed-weather residual policy (Step 2).

    python -m src.rl.train_residual_ppo train --vla-checkpoint ... --bev-checkpoint ...
    python -m src.rl.train_residual_ppo eval  --vla-checkpoint ... --bev-checkpoint ... \
        --residual-checkpoint outputs/residual_rl/best.pt

``train`` starts from the zero residual (the v2.2 baseline), scores it on held-out validation
seeds, and only replaces ``best.pt`` when a later policy scores higher there. ``eval`` runs the
baseline and the residual policy on the 20 benchmark seeds, which training never touches.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from src.eval.multi_cycle_eval import (
    MultiCycleEpisodeResult,
    format_stage1_markdown,
    summarize_multi_cycle_results,
)
from src.rl.residual_policy import ResidualActor, ResidualConfig, load_actor, save_actor
from src.rl.rollout import (
    CRITIC_OBS_DIM,
    TRAIN_WEATHERS,
    BatchedSmolVLA,
    EpisodeSpec,
    RewardConfig,
    RolloutPool,
    WorkerConfig,
)

TEST_SEED = 5000  # 20 benchmark seeds: 5000, 5031, ..., 5589
VAL_SEED = 900_000
TRAIN_SEED = 1_000_000


def test_specs(weathers: Sequence[str], num_episodes: int) -> List[EpisodeSpec]:
    """The published protocol: seed 5000 + 31 i, tasks in rotation."""
    return [EpisodeSpec(TEST_SEED + 31 * i, i % 4, w) for w in weathers for i in range(num_episodes)]


def val_specs(weathers: Sequence[str], per_weather: int) -> List[EpisodeSpec]:
    return [EpisodeSpec(VAL_SEED + 31 * i, i % 4, w) for w in weathers for i in range(per_weather)]


def train_specs(weathers: Sequence[str], start: int = 0) -> Iterator[EpisodeSpec]:
    """Endless, balanced over every weather x instruction pair, never repeating a seed."""
    i = start
    while True:
        yield EpisodeSpec(TRAIN_SEED + i, (i // len(weathers)) % 4, weathers[i % len(weathers)])
        i += 1


def compute_gae(
    rewards: np.ndarray, dones: np.ndarray, values: np.ndarray, last_value: float, gamma: float, lam: float
) -> Tuple[np.ndarray, np.ndarray]:
    adv = np.zeros_like(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        next_value = values[t + 1] if t + 1 < len(rewards) else last_value
        alive = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * alive - values[t]
        running = delta + gamma * lam * alive * running
        adv[t] = running
    return adv, adv + values


def make_critic(hidden: int = 256) -> nn.Module:
    return nn.Sequential(
        nn.Linear(CRITIC_OBS_DIM, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, 1),
    )


class PPOTrainer:
    """Actor sees only deployable inputs; the critic also sees simulator state."""

    def __init__(self, config: ResidualConfig, args: argparse.Namespace) -> None:
        self.args = args
        self.actor = ResidualActor(config, init_std=args.init_std)
        self.critic = make_critic()
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=args.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "config": asdict(self.actor.config),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])

    def update(self, trajectories: Sequence[Any], train_actor: bool) -> Dict[str, float]:
        a = self.args
        obs, cobs, us, advs, rets = [], [], [], [], []
        with torch.no_grad():
            for steps, tail in trajectories:
                c = torch.from_numpy(np.stack([s["critic_obs"] for s in steps]))
                v = self.critic(c).squeeze(-1).numpy().astype(np.float64)
                last = 0.0 if tail is None else self.critic(torch.from_numpy(tail[None])).item()
                adv, ret = compute_gae(
                    np.array([s["reward"] for s in steps], dtype=np.float64),
                    np.array([s["done"] for s in steps], dtype=np.float64),
                    v, last, a.gamma, a.gae_lambda,
                )
                obs.append(torch.from_numpy(np.stack([s["obs"] for s in steps])))
                us.append(torch.from_numpy(np.stack([s["u"] for s in steps])))
                cobs.append(c)
                advs.append(torch.from_numpy(adv).float())
                rets.append(torch.from_numpy(ret).float())
            obs_t, cobs_t, u_t = torch.cat(obs), torch.cat(cobs), torch.cat(us)
            adv_t, ret_t = torch.cat(advs), torch.cat(rets)
            old_logp = self.actor.distribution(obs_t).log_prob(u_t).sum(-1)
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        n = len(ret_t)
        v_loss_sum, v_batches, kl = 0.0, 0, 0.0
        actor_active = train_actor
        for _ in range(a.epochs):
            perm = torch.randperm(n)
            for idx in perm.split(a.minibatch):
                v_loss = 0.5 * (self.critic(cobs_t[idx]).squeeze(-1) - ret_t[idx]).pow(2).mean()
                self.critic_opt.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.critic_opt.step()
                v_loss_sum += v_loss.item()
                v_batches += 1
                if not actor_active:
                    continue
                dist = self.actor.distribution(obs_t[idx])
                ratio = (dist.log_prob(u_t[idx]).sum(-1) - old_logp[idx]).exp()
                surr = torch.min(
                    ratio * adv_t[idx], ratio.clamp(1 - a.clip, 1 + a.clip) * adv_t[idx]
                ).mean()
                loss = -surr + a.residual_l2 * dist.mean.pow(2).sum(-1).mean()
                self.actor_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_opt.step()
                with torch.no_grad():
                    self.actor.log_std.clamp_(float(np.log(0.05)), float(np.log(0.5)))
            if actor_active:
                with torch.no_grad():
                    log_ratio = self.actor.distribution(obs_t).log_prob(u_t).sum(-1) - old_logp
                    kl = float((log_ratio.exp() - 1 - log_ratio).mean())
                if kl > a.target_kl:
                    actor_active = False
        with torch.no_grad():
            mean_abs = float(torch.tanh(self.actor(obs_t)).abs().mean())
        return {
            "value_loss": v_loss_sum / max(1, v_batches),
            "kl": kl,
            "std": self.actor.log_std.exp().mean().item(),
            "mean_abs_residual": mean_abs,
            "decisions": n,
        }


def summarize_by_weather(
    label: str, specs: Sequence[EpisodeSpec], results: Sequence[Tuple[MultiCycleEpisodeResult, float]]
) -> List[Dict[str, Any]]:
    out = []
    for w in dict.fromkeys(s.weather for s in specs):
        eps = [r for s, (r, _) in zip(specs, results) if s.weather == w]
        out.append(summarize_multi_cycle_results(f"{label} ({w})", eps))
    return out


def mean_score(results: Sequence[Tuple[MultiCycleEpisodeResult, float]]) -> float:
    return float(np.mean([score for _, score in results]))


def _short(summaries: Sequence[Dict[str, Any]]) -> str:
    return " | ".join(
        f"{s['weather_mode']}: 4/4={s['clear_4of4_rate_pct']:.0f}% rocks={s['mean_rocks_cleared']:.2f} "
        f"contam={s['failure_taxonomy']['contamination']}"
        for s in summaries
    )


def _atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _upload(out_dir: Path, repo_id: Optional[str], path_in_repo: str) -> None:
    """Best-effort Hub backup; a network problem must not end a training run."""
    if not repo_id or not os.getenv("HF_TOKEN"):
        return
    try:
        from huggingface_hub import HfApi

        HfApi().upload_folder(
            folder_path=str(out_dir), repo_id=repo_id, repo_type="model", path_in_repo=path_in_repo
        )
        print(f"[residual_rl] Uploaded {out_dir} -> {repo_id}/{path_in_repo}")
    except Exception as exc:
        print(f"[WARN] Hub upload failed, continuing: {exc}")


def _make_pool(args: argparse.Namespace, residual: ResidualConfig) -> RolloutPool:
    if args.n_action_steps % residual.hold_steps:
        raise SystemExit("--n-action-steps must be a multiple of the residual hold steps.")
    cfg = WorkerConfig(
        residual=residual,
        reward=RewardConfig(
            rock=args.w_rock, clear_bonus=args.w_clear, contamination=args.w_contam,
            scatter=args.w_scatter, carry=args.w_carry,
        ),
        base=args.base,
        supervisor=args.supervisor,
        bev_checkpoint=str(args.bev_checkpoint) if args.bev_checkpoint else None,
        n_action_steps=args.n_action_steps,
        max_cycles=args.max_cycles,
        max_steps_per_cycle=args.max_steps_per_cycle,
    )
    vla = None
    if args.base == "smolvla":
        if args.vla_checkpoint is None:
            raise SystemExit("--vla-checkpoint is required with --base smolvla.")
        vla = BatchedSmolVLA(args.vla_checkpoint, n_action_steps=args.n_action_steps)
    workers = args.num_workers or max(1, min(16, os.cpu_count() or 1))
    print(f"[residual_rl] {workers} simulator processes, base={args.base}, supervisor={args.supervisor}")
    return RolloutPool(cfg, workers, vla)


def run_train(args: argparse.Namespace) -> Path:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    config = ResidualConfig(
        scale=tuple(args.scale), hold_steps=args.hold_steps, hopper_input=args.hopper_input
    )
    trainer = PPOTrainer(config, args)
    latest, best_path = out / "latest.pt", out / "best.pt"
    iteration, decisions, best = 0, 0, -float("inf")
    baseline: Optional[float] = None
    history: List[Dict[str, Any]] = []
    spent_min = 0.0
    if args.resume and latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["trainer"]["config"] != asdict(config):
            raise SystemExit(f"{latest} was trained with a different residual config; use a new --output-dir.")
        trainer.load_state_dict(state["trainer"])
        iteration, decisions = state["iteration"], state["decisions"]
        best, baseline, history = state["best"], state["baseline"], state["history"]
        spent_min = state["spent_min"]
        print(f"[residual_rl] Resumed at iteration {iteration} ({decisions} decisions)")

    specs = train_specs(args.train_weathers, start=iteration * 10_000)
    vals = val_specs(args.train_weathers, args.val_episodes)
    t0 = time.time()
    with _make_pool(args, config) as pool:

        def validate(tag: str) -> float:
            nonlocal best
            results = pool.evaluate(trainer.actor.export_numpy(), vals)
            score = mean_score(results)
            summ = summarize_by_weather("val", vals, results)
            print(f"[val {tag}] score={score:.3f} (best {max(best, score):.3f}) | {_short(summ)}", flush=True)
            if score > best:
                best = score
                save_actor(best_path, trainer.actor, {"iteration": iteration, "val_score": score})
            return score

        if baseline is None:
            baseline = validate("zero residual")
            best = baseline
        while decisions < args.total_decisions:
            if args.time_budget_min and spent_min + (time.time() - t0) / 60.0 > args.time_budget_min:
                print("[residual_rl] Time budget reached.")
                break
            t_iter = time.time()
            trajs, episodes = pool.collect(
                trainer.actor.export_numpy(), args.rollout_decisions, lambda: next(specs)
            )
            t_roll = time.time() - t_iter
            stats = trainer.update(trajs, train_actor=iteration >= args.critic_warmup)
            iteration += 1
            decisions += int(stats["decisions"])
            stats.update(
                iteration=iteration,
                total_decisions=decisions,
                train_score=mean_score(episodes) if episodes else float("nan"),
                train_rocks=float(np.mean([r.final_target_rocks for r, _ in episodes])) if episodes else float("nan"),
                rollout_s=round(t_roll, 1),
            )
            print(
                f"[iter {iteration}] decisions={decisions} score={stats['train_score']:.2f} "
                f"rocks={stats['train_rocks']:.2f} kl={stats['kl']:.4f} vloss={stats['value_loss']:.3f} "
                f"|res|={stats['mean_abs_residual']:.3f} std={stats['std']:.2f} "
                f"{stats['decisions'] / max(t_roll, 1e-6):.0f} dec/s",
                flush=True,
            )
            validated = iteration % args.val_every == 0 or decisions >= args.total_decisions
            if validated:
                stats["val_score"] = validate(f"iter {iteration}")
            history.append(stats)
            _atomic_save(
                {
                    "trainer": trainer.state_dict(), "iteration": iteration, "decisions": decisions,
                    "best": best, "baseline": baseline, "history": history,
                    "spent_min": spent_min + (time.time() - t0) / 60.0,
                },
                latest,
            )
            (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            if validated:
                _upload(out, args.hf_repo_id, args.hf_path)
    if best <= baseline:
        print("[residual_rl] No policy beat the zero residual on validation seeds; best.pt is the baseline.")
    print(f"[residual_rl] Validation score: baseline {baseline:.3f} -> best {best:.3f}. Saved {best_path}")
    return best_path


def run_eval(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Baseline vs. residual policy on the 20 benchmark seeds, same VLA noise for both."""
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    actor = load_actor(args.residual_checkpoint)
    zero = ResidualActor(actor.config)
    specs = test_specs(args.eval_weathers, args.num_episodes)
    summaries: List[Dict[str, Any]] = []
    with _make_pool(args, actor.config) as pool:
        for label, net in (("v2.2 baseline", zero), ("v2.2 + RL residual", actor)):
            t = time.time()
            summ = summarize_by_weather(label, specs, pool.evaluate(net.export_numpy(), specs))
            print(f"[eval] {label} ({time.time() - t:.0f}s): {_short(summ)}", flush=True)
            summaries += summ
    report = format_stage1_markdown(summaries).replace(
        "# Stage 1 Diagnostic: Hierarchical System-2 / System-1 Multi-Cycle Clearing (Zero-Retrain)",
        f"# Step 2: Mixed-Weather Residual RL vs. v2.2 Baseline ({args.num_episodes} seeds per weather)",
    )
    (out / "residual_eval.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    (out / "residual_eval.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    _upload(out, args.hf_repo_id, args.hf_path)
    return summaries


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--vla-checkpoint", type=Path, default=None)
    common.add_argument("--bev-checkpoint", type=Path, default=None)
    common.add_argument("--output-dir", type=Path, default=Path("outputs/residual_rl"))
    common.add_argument("--base", choices=("smolvla", "surrogate"), default="smolvla")
    common.add_argument("--supervisor", choices=("bev", "oracle"), default="bev")
    common.add_argument("--n-action-steps", type=int, default=15)
    common.add_argument("--max-cycles", type=int, default=4)
    common.add_argument("--max-steps-per-cycle", type=int, default=220)
    common.add_argument("--num-workers", type=int, default=0, help="0 = one per CPU core, at most 16.")
    common.add_argument("--hf-repo-id", type=str, default=None, help="Needs HF_TOKEN in the environment.")
    common.add_argument("--hf-path", type=str, default="stage2_multicycle/residual_rl")
    common.add_argument("--w-rock", type=float, default=1.0)
    common.add_argument("--w-clear", type=float, default=4.0)
    common.add_argument("--w-contam", type=float, default=2.0)
    common.add_argument("--w-scatter", type=float, default=0.5, help="Per target rock beyond x=1.45 m.")
    common.add_argument("--w-carry", type=float, default=0.25, help="Repaid credit for rocks in the raised bucket.")

    tr = sub.add_parser("train", parents=[common])
    tr.add_argument("--train-weathers", nargs="+", default=list(TRAIN_WEATHERS))
    tr.add_argument("--total-decisions", type=int, default=200_000, help="Residual decisions (5 control steps each).")
    tr.add_argument("--time-budget-min", type=float, default=0.0, help="Total training time, counted across --resume (0 = off).")
    tr.add_argument("--rollout-decisions", type=int, default=4096)
    tr.add_argument("--minibatch", type=int, default=512)
    tr.add_argument("--epochs", type=int, default=6)
    tr.add_argument("--actor-lr", type=float, default=3e-4)
    tr.add_argument("--critic-lr", type=float, default=1e-3)
    tr.add_argument("--gamma", type=float, default=0.995)
    tr.add_argument("--gae-lambda", type=float, default=0.95)
    tr.add_argument("--clip", type=float, default=0.2)
    tr.add_argument("--target-kl", type=float, default=0.03)
    tr.add_argument("--init-std", type=float, default=0.15, help="Pre-tanh std; larger values break the scoop.")
    tr.add_argument("--residual-l2", type=float, default=1e-3)
    tr.add_argument("--critic-warmup", type=int, default=2, help="Iterations before the actor moves.")
    tr.add_argument("--scale", type=float, nargs=5, default=list(ResidualConfig().scale))
    tr.add_argument("--hold-steps", type=int, default=ResidualConfig().hold_steps)
    tr.add_argument("--hopper-input", action="store_true", help="Add the instructed hopper side as an 18th input.")
    tr.add_argument("--val-every", type=int, default=5)
    tr.add_argument("--val-episodes", type=int, default=12, help="Validation episodes per weather.")
    tr.add_argument("--resume", action="store_true")
    tr.add_argument("--seed", type=int, default=0)

    ev = sub.add_parser("eval", parents=[common])
    ev.add_argument("--residual-checkpoint", type=Path, required=True)
    ev.add_argument("--eval-weathers", nargs="+", default=[*TRAIN_WEATHERS, "dust_low_light"])
    ev.add_argument("--num-episodes", type=int, default=20)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        run_train(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
