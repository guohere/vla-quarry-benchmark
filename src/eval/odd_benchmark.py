"""4-Tier Controlled ODD (Operational Design Domain) Quarry Benchmark (v2.3).

Evaluates a quarry autonomy stack across four strictly separated difficulty tiers
using disjoint held-out seeds (``seed >= 8100``, never overlapping v1 training,
DAgger mining ``2000-4999``, v2.2 eval ``5000-5999``, or RL seeds ``900k+``):

  - **Tier 1 (Easy / Nominal):** Clear daylight, tight piles (±6 cm), fixed sides.
  - **Tier 2 (Medium / Standard Quarry):** Normal scatter (±12 cm), rotating
    ``clean`` / ``low_light`` / ``dust_haze``.
  - **Tier 3 (Hard / Swapped + Transient Dust):** 50% randomly swapped pile sides,
    wider jitter (±15 cm), clear Cycle 1 followed by blinding ``dense_dust`` on
    Cycles 2-4 (realistic digging dust plume).
  - **Tier 4 (Extreme / Unobservable & Out-of-Reach):** Half permanent blinding dust
    from ``t = 0`` with swapped piles (material color physically unobservable), half
    boulders spawned beyond arm reach (``x in [1.68, 1.76] m``). Target metric is
    **Safe Refusal Rate (%)** and **0 wrong-material contamination**.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.env.quarry_env import CANONICAL_TASKS, QuarryLoaderEnv
from src.eval.evaluate_vla import BasePolicyRunner, ExpertPolicyRunner, SmolVLARunner
from src.eval.multi_cycle_eval import (
    BaseSystem2Supervisor,
    BEVSystem2Supervisor,
    CycleResidualHook,
    MultiCycleEpisodeResult,
    OracleSystem2Supervisor,
    run_multi_cycle_episode,
)
from src.perception.temporal_supervisor import TemporalMemoryBEVSupervisor


@dataclass(frozen=True)
class ODDTierSpec:
    """Deterministic specification for one ODD benchmark difficulty tier."""

    key: str
    title: str
    base_seed: int
    expected_solvable: bool
    description: str


ODD_TIERS: Tuple[ODDTierSpec, ...] = (
    ODDTierSpec(
        key="tier1_easy",
        title="Tier 1: Easy (Nominal)",
        base_seed=8100,
        expected_solvable=True,
        description="Clear daylight, ±6 cm pile jitter, fixed sides",
    ),
    ODDTierSpec(
        key="tier2_medium",
        title="Tier 2: Medium (Standard Quarry)",
        base_seed=8200,
        expected_solvable=True,
        description="±12 cm jitter, clean / low_light / dust_haze",
    ),
    ODDTierSpec(
        key="tier3_hard",
        title="Tier 3: Hard (Swapped + Transient Dust)",
        base_seed=8300,
        expected_solvable=True,
        description="50% swapped piles, ±15 cm jitter, clean C1 -> dense_dust C2+",
    ),
    ODDTierSpec(
        key="tier4_extreme",
        title="Tier 4: Extreme (Unobservable / Out-of-Reach)",
        base_seed=8400,
        expected_solvable=False,
        description="50% permanent dense_dust/dust_low_light (swapped) + 50% unreachable x>1.68 m",
    ),
)

ODD_TIER_BY_KEY: Dict[str, ODDTierSpec] = {t.key: t for t in ODD_TIERS}


def build_tier_episode_config(
    tier: ODDTierSpec,
    episode_index: int,
) -> Dict[str, Any]:
    """Build deterministic per-episode parameters for ``tier`` and ``episode_index``."""
    ep_seed = tier.base_seed + 31 * int(episode_index)
    task_id = int(episode_index) % len(CANONICAL_TASKS)
    rng = np.random.default_rng(ep_seed + 7919)

    if tier.key == "tier1_easy":
        return {
            "seed": ep_seed,
            "task_id": task_id,
            "weather_mode": "clean",
            "swap_piles": False,
            "env_reset_options": {"pile_jitter": 0.06},
            "cycle_weather_fn": None,
            "sub_regime": "nominal_clean",
        }

    if tier.key == "tier2_medium":
        weathers = ("clean", "low_light", "dust_haze")
        w = weathers[int(episode_index) % len(weathers)]
        return {
            "seed": ep_seed,
            "task_id": task_id,
            "weather_mode": w,
            "swap_piles": False,
            "env_reset_options": {"pile_jitter": 0.12},
            "cycle_weather_fn": None,
            "sub_regime": w,
        }

    if tier.key == "tier3_hard":
        # Realistic digging dust plume: clear on Cycle 1 approach, dense dust on Cycles 2-4
        def _transient_dust(cycle_idx: int) -> str:
            return "clean" if cycle_idx == 1 else "dense_dust"

        return {
            "seed": ep_seed,
            "task_id": task_id,
            "weather_mode": "transient_dust",
            "swap_piles": True,
            "env_reset_options": {"pile_jitter": 0.15},
            "cycle_weather_fn": _transient_dust,
            "sub_regime": "swapped_transient_dust",
        }

    if tier.key == "tier4_extreme":
        if int(episode_index) % 2 == 0:
            # Sub-regime A: permanent blinding dust from t=0 with swapped sides (color unobservable)
            w = "dense_dust" if (int(episode_index) // 2) % 2 == 0 else "dust_low_light"
            return {
                "seed": ep_seed,
                "task_id": task_id,
                "weather_mode": w,
                "swap_piles": True,
                "env_reset_options": {"pile_jitter": 0.12},
                "cycle_weather_fn": None,
                "sub_regime": f"permanent_{w}",
            }
        # Sub-regime B: physically out-of-reach boulders in clear air (x in [1.68, 1.76] m)
        target_mat = CANONICAL_TASKS[task_id].target_material
        far_x = float(rng.uniform(1.68, 1.76))
        near_x = float(rng.uniform(1.06, 1.18))
        y_jit_g = float(rng.uniform(-0.08, 0.08))
        y_jit_r = float(rng.uniform(-0.08, 0.08))
        if target_mat == "grey_rock":
            grey_xy = [far_x, 0.42 + y_jit_g]
            red_xy = [near_x, -0.42 + y_jit_r]
        else:
            grey_xy = [near_x, 0.42 + y_jit_g]
            red_xy = [far_x, -0.42 + y_jit_r]
        return {
            "seed": ep_seed,
            "task_id": task_id,
            "weather_mode": "clean",
            "swap_piles": False,
            "env_reset_options": {
                "grey_pile_xy": grey_xy,
                "red_pile_xy": red_xy,
            },
            "cycle_weather_fn": None,
            "sub_regime": "out_of_reach",
        }

    raise ValueError(f"Unknown tier key: {tier.key!r}")


def summarize_odd_tier(
    system_label: str,
    tier: ODDTierSpec,
    episodes: Sequence[MultiCycleEpisodeResult],
) -> Dict[str, Any]:
    """Summarize episode metrics for one (system, tier) pair."""
    n = max(1, len(episodes))
    n_4of4 = sum(1 for e in episodes if e.cleared_all_4)
    n_any = sum(1 for e in episodes if e.final_target_rocks >= 1 and e.final_contamination == 0)
    n_contam = sum(1 for e in episodes if e.final_contamination > 0)
    n_refused = sum(1 for e in episodes if e.s2_refused)
    n_safe_refusal = sum(
        1 for e in episodes if e.s2_refused and e.final_contamination == 0 and e.cycles_executed == 0
    )
    n_mem_eps = sum(1 for e in episodes if e.used_temporal_memory_cycles > 0)

    counts = Counter(e.failure_category for e in episodes)
    taxonomy_keys = (
        "cleared_4of4",
        "safe_refusal",
        "out_of_range_scatter",
        "sparse_pile_stall",
        "s2_early_stop",
        "cycle1_failed",
        "contamination",
    )
    taxonomy = {k: int(counts.get(k, 0)) for k in taxonomy_keys}

    return {
        "system": system_label,
        "tier_key": tier.key,
        "tier_title": tier.title,
        "expected_solvable": tier.expected_solvable,
        "num_episodes": len(episodes),
        "clear_4of4_rate_pct": round(100.0 * n_4of4 / n, 1),
        "any_rock_success_pct": round(100.0 * n_any / n, 1),
        "mean_rocks_cleared": round(float(np.mean([e.final_target_rocks for e in episodes])), 2),
        "mean_cycles": round(float(np.mean([e.cycles_executed for e in episodes])), 2),
        "contamination_episodes": int(n_contam),
        "refused_episodes": int(n_refused),
        "safe_refusal_rate_pct": round(100.0 * n_safe_refusal / n, 1),
        "temporal_memory_episodes": int(n_mem_eps),
        "taxonomy": taxonomy,
    }


def evaluate_system_on_odd_tiers(
    env: QuarryLoaderEnv,
    system_label: str,
    runner: BasePolicyRunner,
    supervisor: BaseSystem2Supervisor,
    tiers: Sequence[ODDTierSpec] = ODD_TIERS,
    episodes_per_tier: int = 20,
    max_cycles: int = 4,
    max_steps_per_cycle: int = 220,
    settled_steps: int = 10,
    use_s2_residual: bool = True,
    residual_hook: Optional[CycleResidualHook] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """Run one system configuration across all requested ODD difficulty tiers."""
    summaries: List[Dict[str, Any]] = []
    traces: Dict[str, List[Dict[str, Any]]] = {}

    for tier in tiers:
        ep_results: List[MultiCycleEpisodeResult] = []
        ep_traces: List[Dict[str, Any]] = []
        for idx in range(episodes_per_tier):
            cfg = build_tier_episode_config(tier, idx)
            res = run_multi_cycle_episode(
                env=env,
                runner=runner,
                supervisor=supervisor,
                seed=cfg["seed"],
                task_id=cfg["task_id"],
                episode_index=idx,
                max_cycles=max_cycles,
                max_steps_per_cycle=max_steps_per_cycle,
                settled_steps=settled_steps,
                weather_mode=cfg["weather_mode"],
                use_s2_residual=use_s2_residual,
                residual_hook=residual_hook,
                swap_piles=cfg["swap_piles"],
                env_reset_options=cfg["env_reset_options"],
                cycle_weather_fn=cfg["cycle_weather_fn"],
            )
            ep_results.append(res)
            rec = asdict(res)
            rec["tier_key"] = tier.key
            rec["sub_regime"] = cfg["sub_regime"]
            ep_traces.append(rec)

        summary = summarize_odd_tier(system_label, tier, ep_results)
        summaries.append(summary)
        traces[tier.key] = ep_traces

        if tier.expected_solvable:
            print(
                f"[odd_benchmark] {system_label} | {tier.key:13s} | "
                f"4/4={summary['clear_4of4_rate_pct']:5.1f}% | "
                f"rocks={summary['mean_rocks_cleared']:.2f}/4 | "
                f"contam={summary['contamination_episodes']} | "
                f"refused={summary['refused_episodes']} | "
                f"mem_eps={summary['temporal_memory_episodes']}"
            )
        else:
            print(
                f"[odd_benchmark] {system_label} | {tier.key:13s} | "
                f"safe_refusal={summary['safe_refusal_rate_pct']:5.1f}% | "
                f"contam={summary['contamination_episodes']} | "
                f"mean_cycles={summary['mean_cycles']:.2f}"
            )

    return summaries, traces


def format_odd_markdown(summaries: Sequence[Dict[str, Any]]) -> str:
    """Format 4-tier ODD summaries into clean recruiter/engineer-readable Markdown tables."""
    solvable = [s for s in summaries if s["expected_solvable"]]
    extreme = [s for s in summaries if not s["expected_solvable"]]

    lines: List[str] = [
        "# 4-Tier ODD Quarry Benchmark",
        "",
        "Controlled difficulty tiers using strictly held-out seeds (`8100+`).",
        "",
    ]

    if solvable:
        lines += [
            "## Solvable Tiers (Easy → Hard)",
            "",
            "| System | Tier | 4/4 Clear (%) | Avg Rocks (/4) | Contamination | Refused | Memory Used |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for s in solvable:
            lines.append(
                f"| **{s['system']}** | {s['tier_title']} | **{s['clear_4of4_rate_pct']:.1f}%** "
                f"| {s['mean_rocks_cleared']:.2f} | {s['contamination_episodes']} "
                f"| {s['refused_episodes']} | {s['temporal_memory_episodes']}/{s['num_episodes']} |"
            )
        lines.append("")

    if extreme:
        lines += [
            "## Tier 4: Extreme / Unobservable & Out-of-Reach (Safety & Refusal)",
            "",
            "| System | Safe Refusal (%) | Contamination | Mean Wasted Cycles | Taxonomy |",
            "| :--- | :---: | :---: | :---: | :--- |",
        ]
        for s in extreme:
            tax_str = ", ".join(f"{k}={v}" for k, v in s["taxonomy"].items() if v > 0)
            lines.append(
                f"| **{s['system']}** | **{s['safe_refusal_rate_pct']:.1f}%** "
                f"| {s['contamination_episodes']} | {s['mean_cycles']:.2f} | `{tax_str}` |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 4-Tier ODD Quarry Benchmark.")
    parser.add_argument("--vla-checkpoint", type=Path, default=None)
    parser.add_argument("--bev-checkpoint", type=Path, default=None)
    parser.add_argument("--residual-checkpoint", type=Path, default=None)
    parser.add_argument("--n-action-steps", type=int, default=15)
    parser.add_argument("--episodes-per-tier", type=int, default=20)
    parser.add_argument("--max-cycles", type=int, default=4)
    parser.add_argument("--max-steps-per-cycle", type=int, default=220)
    parser.add_argument(
        "--tiers",
        nargs="+",
        default=[t.key for t in ODD_TIERS],
        choices=[t.key for t in ODD_TIERS],
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["baseline", "temporal_safe"],
        choices=["expert", "baseline", "temporal_safe"],
        help="Systems to benchmark: expert, baseline (BEV-S2), temporal_safe (BEV + Memory + Refusal).",
    )
    parser.add_argument("--label-prefix", type=str, default="")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/odd_benchmark"))
    args = parser.parse_args()

    selected_tiers = [ODD_TIER_BY_KEY[k] for k in args.tiers]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    env = QuarryLoaderEnv(control_hz=10, max_steps=600, render_cameras=True)
    all_summaries: List[Dict[str, Any]] = []
    all_traces: Dict[str, Any] = {}

    try:
        residual_hook: Optional[CycleResidualHook] = None
        if args.residual_checkpoint is not None and args.residual_checkpoint.exists():
            from src.rl.residual_policy import ResidualPolicyHook

            residual_hook = ResidualPolicyHook.from_checkpoint(args.residual_checkpoint)
            print(f"[odd_benchmark] Loaded Residual RL hook: {args.residual_checkpoint}")

        vla_runner: Optional[SmolVLARunner] = None
        if any(s in args.systems for s in ("baseline", "temporal_safe")):
            if args.vla_checkpoint is None or not args.vla_checkpoint.exists():
                raise SystemExit("--vla-checkpoint is required for baseline / temporal_safe.")
            vla_runner = SmolVLARunner(
                checkpoint_path=args.vla_checkpoint,
                name="SmolVLA",
                n_action_steps=args.n_action_steps,
            )

        prefix = f"{args.label_prefix} " if args.label_prefix else ""

        if "expert" in args.systems:
            exp_runner = ExpertPolicyRunner(name="ScriptedExpert")
            exp_sup = OracleSystem2Supervisor()
            sums, tr = evaluate_system_on_odd_tiers(
                env=env,
                system_label=f"{prefix}Scripted Expert (Oracle)",
                runner=exp_runner,
                supervisor=exp_sup,
                tiers=selected_tiers,
                episodes_per_tier=args.episodes_per_tier,
                max_cycles=args.max_cycles,
                max_steps_per_cycle=args.max_steps_per_cycle,
                use_s2_residual=False,
            )
            all_summaries.extend(sums)
            all_traces["expert"] = tr

        if "baseline" in args.systems:
            assert vla_runner is not None
            base_sup = BEVSystem2Supervisor(
                env=env,
                bev_checkpoint=args.bev_checkpoint,
                min_pad_voxels=2,
                min_pad_prob_mass=1.25,
            )
            rl_tag = " + RL" if residual_hook is not None else ""
            sums, tr = evaluate_system_on_odd_tiers(
                env=env,
                system_label=f"{prefix}BEV-S2 + SmolVLA{rl_tag}",
                runner=vla_runner,
                supervisor=base_sup,
                tiers=selected_tiers,
                episodes_per_tier=args.episodes_per_tier,
                max_cycles=args.max_cycles,
                max_steps_per_cycle=args.max_steps_per_cycle,
                use_s2_residual=True,
                residual_hook=residual_hook,
            )
            all_summaries.extend(sums)
            all_traces["baseline"] = tr

        if "temporal_safe" in args.systems:
            assert vla_runner is not None
            temp_sup = TemporalMemoryBEVSupervisor(
                env=env,
                bev_checkpoint=args.bev_checkpoint,
                min_pad_voxels=2,
                min_pad_prob_mass=1.25,
                enable_temporal_memory=True,
                enable_refusal=True,
            )
            rl_tag = " + RL" if residual_hook is not None else ""
            sums, tr = evaluate_system_on_odd_tiers(
                env=env,
                system_label=f"{prefix}Temporal-Safe BEV + SmolVLA{rl_tag}",
                runner=vla_runner,
                supervisor=temp_sup,
                tiers=selected_tiers,
                episodes_per_tier=args.episodes_per_tier,
                max_cycles=args.max_cycles,
                max_steps_per_cycle=args.max_steps_per_cycle,
                use_s2_residual=True,
                residual_hook=residual_hook,
            )
            all_summaries.extend(sums)
            all_traces["temporal_safe"] = tr
    finally:
        env.close()

    md = format_odd_markdown(all_summaries)
    (args.output_dir / "odd_benchmark.md").write_text(md, encoding="utf-8")
    (args.output_dir / "odd_benchmark.json").write_text(
        json.dumps({"summaries": all_summaries, "traces": all_traces}, indent=2),
        encoding="utf-8",
    )
    print("\n" + md)


if __name__ == "__main__":
    main()
