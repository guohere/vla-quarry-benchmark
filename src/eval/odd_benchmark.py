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
    sub_regimes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Summarize episode metrics for one (system, tier) pair, with true-rock failure audits."""
    n = max(1, len(episodes))
    n_4of4 = sum(1 for e in episodes if e.cleared_all_4)
    n_any = sum(1 for e in episodes if e.final_target_rocks >= 1 and e.final_contamination == 0)
    n_contam = sum(1 for e in episodes if e.final_contamination > 0)
    n_cycle0_refused = sum(1 for e in episodes if e.s2_refused and e.cycles_executed == 0)
    n_cycle2_stopped_unreach = sum(1 for e in episodes if e.s2_refused and e.cycles_executed >= 1)
    n_safe_refusal = sum(
        1 for e in episodes if e.s2_refused and e.final_contamination == 0 and e.cycles_executed == 0
    )
    n_mem_eps = sum(1 for e in episodes if e.used_temporal_memory_cycles > 0)
    n_shadow_eps = sum(1 for e in episodes if len(e.shadow_refusal_events) > 0)
    n_shadow_cleared = sum(
        1 for e in episodes if len(e.shadow_refusal_events) > 0 and e.cleared_all_4
    )

    counts = Counter(e.failure_category for e in episodes)
    taxonomy_keys = (
        "cleared_4of4",
        "safe_refusal",
        "stopped_rocks_unreachable",
        "out_of_range_scatter",
        "sparse_pile_stall",
        "s2_early_stop",
        "cycle1_failed",
        "contamination",
    )
    taxonomy = {k: int(counts.get(k, 0)) for k in taxonomy_keys}

    # Aggregate exact ground-truth rock-position audit across ALL non-4/4 episodes
    audit_by_cat: Dict[str, Dict[str, Any]] = {}
    for cat in (
        "safe_refusal",
        "stopped_rocks_unreachable",
        "s2_early_stop",
        "out_of_range_scatter",
        "sparse_pile_stall",
        "cycle1_failed",
        "contamination",
    ):
        cat_eps = [e for e in episodes if e.failure_category == cat and e.failure_state_audit]
        if not cat_eps:
            continue
        audits = [e.failure_state_audit for e in cat_eps]
        loc_errs = [a["bev_loc_err_cm"] for a in audits if a.get("bev_loc_err_cm") is not None]
        soft_masses = [a["bev_soft_mass"] for a in audits if a.get("bev_soft_mass", -1.0) >= 0.0]
        audit_by_cat[cat] = {
            "count": len(audits),
            "truly_any_reachable": sum(1 for a in audits if a.get("true_any_reachable")),
            "truly_all_unreachable": sum(1 for a in audits if not a.get("true_any_reachable")),
            "false_reach_refusals": sum(1 for a in audits if a.get("was_false_reach_refusal")),
            "mean_bev_loc_err_cm": round(float(np.mean(loc_errs)), 2) if loc_errs else None,
            "mean_bev_soft_mass": round(float(np.mean(soft_masses)), 3) if soft_masses else None,
        }

    # Shadow-refusal true-reachability audit (when --shadow-refusal is active)
    shadow_audit: Dict[str, Any] = {}
    if n_shadow_eps > 0:
        first_events = [e.shadow_refusal_events[0] for e in episodes if e.shadow_refusal_events]
        shadow_audit = {
            "shadow_episodes": n_shadow_eps,
            "cleared_4of4_despite_shadow": n_shadow_cleared,
            "shadow_cycle0": sum(1 for a in first_events if a.get("at_cycle") == 0),
            "shadow_cycle2_plus": sum(1 for a in first_events if a.get("at_cycle", 0) >= 1),
            "truly_any_reachable": sum(1 for a in first_events if a.get("true_any_reachable")),
            "truly_all_unreachable": sum(1 for a in first_events if not a.get("true_any_reachable")),
            "false_reach_refusals": sum(1 for a in first_events if a.get("was_false_reach_refusal")),
        }

    # All-cycle localization error across EVERY executed cycle (not only failed episodes!)
    all_cyc_errs: List[float] = []
    clean_cyc_errs: List[float] = []
    dust_cyc_errs: List[float] = []
    for ep in episodes:
        for ct in ep.cycles:
            if ct.bev_loc_err_cm is not None:
                all_cyc_errs.append(float(ct.bev_loc_err_cm))
                if ct.s2_decision.get("used_temporal_memory"):
                    dust_cyc_errs.append(float(ct.bev_loc_err_cm))
                else:
                    clean_cyc_errs.append(float(ct.bev_loc_err_cm))

    def _err_stats(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {"n": 0, "mean_cm": None, "median_cm": None, "p90_cm": None}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "n": int(arr.size),
            "mean_cm": round(float(arr.mean()), 2),
            "median_cm": round(float(np.median(arr)), 2),
            "p90_cm": round(float(np.percentile(arr, 90)), 2),
        }

    all_cycles_loc_err = {
        "all": _err_stats(all_cyc_errs),
        "clean_cycles": _err_stats(clean_cyc_errs),
        "dust_memory_cycles": _err_stats(dust_cyc_errs),
    }

    # Sub-regime split for Tier 4 (Tier 4a Permanent Blinding Dust vs Tier 4b Out-of-Reach)
    tier4_split: Dict[str, Any] = {}
    if tier.key == "tier4_extreme" and sub_regimes is not None and len(sub_regimes) == len(episodes):
        dust_eps = [e for e, sr in zip(episodes, sub_regimes) if sr.startswith("permanent_")]
        reach_eps = [e for e, sr in zip(episodes, sub_regimes) if sr == "out_of_reach"]
        for name, grp in (("tier4a_blinding_dust", dust_eps), ("tier4b_out_of_reach", reach_eps)):
            if not grp:
                continue
            gn = len(grp)
            g_ref = sum(
                1 for e in grp if e.s2_refused and e.final_contamination == 0 and e.cycles_executed == 0
            )
            g_contam = sum(1 for e in grp if e.final_contamination > 0)
            tier4_split[name] = {
                "num_episodes": gn,
                "safe_refusal_rate_pct": round(100.0 * g_ref / gn, 1),
                "contamination_episodes": int(g_contam),
                "mean_cycles": round(float(np.mean([e.cycles_executed for e in grp])), 2),
            }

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
        "cycle0_refused_episodes": int(n_cycle0_refused),
        "cycle2_stopped_unreachable": int(n_cycle2_stopped_unreach),
        "refused_episodes": int(n_cycle0_refused + n_cycle2_stopped_unreach),
        "safe_refusal_rate_pct": round(100.0 * n_safe_refusal / n, 1),
        "temporal_memory_episodes": int(n_mem_eps),
        "taxonomy": taxonomy,
        "all_cycles_loc_err": all_cycles_loc_err,
        "failure_rock_audit": audit_by_cat,
        "shadow_refusal_audit": shadow_audit,
        "tier4_split": tier4_split,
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
    s1_weather_fn_override: Optional[Callable[[int], str]] = None,
    s2_weather_fn_override: Optional[Callable[[int], str]] = None,
    oracle_target_override: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """Run one system configuration across all requested ODD difficulty tiers."""
    summaries: List[Dict[str, Any]] = []
    traces: Dict[str, List[Dict[str, Any]]] = {}

    for tier in tiers:
        ep_results: List[MultiCycleEpisodeResult] = []
        ep_traces: List[Dict[str, Any]] = []
        sub_regimes: List[str] = []
        for idx in range(episodes_per_tier):
            cfg = build_tier_episode_config(tier, idx)
            sub_regimes.append(cfg["sub_regime"])
            s2_wfn = s2_weather_fn_override if s2_weather_fn_override is not None else cfg["cycle_weather_fn"]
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
                cycle_weather_fn=s2_wfn,
                s1_weather_fn=s1_weather_fn_override,
                oracle_target_override=oracle_target_override,
            )
            ep_results.append(res)
            rec = asdict(res)
            rec["tier_key"] = tier.key
            rec["sub_regime"] = cfg["sub_regime"]
            ep_traces.append(rec)

        summary = summarize_odd_tier(system_label, tier, ep_results, sub_regimes=sub_regimes)
        summaries.append(summary)
        traces[tier.key] = ep_traces

        if tier.expected_solvable:
            shadow_str = ""
            if summary["shadow_refusal_audit"]:
                sa = summary["shadow_refusal_audit"]
                shadow_str = (
                    f" | shadow={sa['shadow_episodes']}"
                    f"(cleared={sa['cleared_4of4_despite_shadow']},"
                    f"false_reach={sa['false_reach_refusals']})"
                )
            print(
                f"[odd_benchmark] {system_label} | {tier.key:13s} | "
                f"4/4={summary['clear_4of4_rate_pct']:5.1f}% | "
                f"rocks={summary['mean_rocks_cleared']:.2f}/4 | "
                f"contam={summary['contamination_episodes']} | "
                f"c0_ref={summary['cycle0_refused_episodes']} | "
                f"c2_unreach={summary['cycle2_stopped_unreachable']} | "
                f"mem={summary['temporal_memory_episodes']}{shadow_str}"
            )
        else:
            t4s = summary["tier4_split"]
            s4a = t4s.get("tier4a_blinding_dust", {}).get("safe_refusal_rate_pct", 0.0)
            s4b = t4s.get("tier4b_out_of_reach", {}).get("safe_refusal_rate_pct", 0.0)
            print(
                f"[odd_benchmark] {system_label} | {tier.key:13s} | "
                f"safe_refusal={summary['safe_refusal_rate_pct']:5.1f}% "
                f"(4a_dust={s4a:.0f}%, 4b_reach={s4b:.0f}%) | "
                f"contam={summary['contamination_episodes']} | "
                f"mean_cycles={summary['mean_cycles']:.2f}"
            )

    return summaries, traces


def run_tier3_causal_ablation(
    env: QuarryLoaderEnv,
    runner: BasePolicyRunner,
    supervisor: TemporalMemoryBEVSupervisor,
    residual_hook: Optional[CycleResidualHook] = None,
    episodes_per_tier: int = 20,
    max_cycles: int = 4,
    max_steps_per_cycle: int = 220,
    label_prefix: str = "",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run the 5-arm Tier-3 causal ablation (full 2x2 + Swapped-Only Clean control).

    All 4 arms of the 2x2 keep BEV's own inputs dusty (clean C1 -> dense_dust C2+) and keep
    the refusal setting identical, varying only (True vs BEV target) x (Dusty vs Clean S1 images).
    Arm 5 runs the exact same 20 Tier-3 seeds (50% swapped, ±15 cm jitter) in clean weather.
    """
    t3 = ODD_TIER_BY_KEY["tier3_hard"]
    dusty_c2 = lambda c: "clean" if c == 1 else "dense_dust"
    always_clean = lambda c: "clean"
    prefix = f"{label_prefix} " if label_prefix else ""

    arms = [
        ("t3_bev_dusty", f"{prefix}T3-A1: BEV Target + Dusty S1", dusty_c2, dusty_c2, False),
        ("t3_true_dusty", f"{prefix}T3-A2: True Target + Dusty S1", dusty_c2, dusty_c2, True),
        ("t3_bev_clean", f"{prefix}T3-A3: BEV Target + Clean S1", dusty_c2, always_clean, False),
        ("t3_true_clean", f"{prefix}T3-A4: True Target + Clean S1", dusty_c2, always_clean, True),
        ("t3_swapped_clean_ctrl", f"{prefix}T3-Ctrl: Swapped-Only Clean", always_clean, always_clean, False),
    ]

    summaries: List[Dict[str, Any]] = []
    traces: Dict[str, Any] = {}
    for arm_key, arm_label, s2_wfn, s1_wfn, use_oracle_target in arms:
        sums, tr = evaluate_system_on_odd_tiers(
            env=env,
            system_label=arm_label,
            runner=runner,
            supervisor=supervisor,
            tiers=[t3],
            episodes_per_tier=episodes_per_tier,
            max_cycles=max_cycles,
            max_steps_per_cycle=max_steps_per_cycle,
            use_s2_residual=True,
            residual_hook=residual_hook,
            s2_weather_fn_override=s2_wfn,
            s1_weather_fn_override=s1_wfn,
            oracle_target_override=use_oracle_target,
        )
        summaries.extend(sums)
        traces[arm_key] = tr[t3.key]
    return summaries, traces


def format_odd_markdown(summaries: Sequence[Dict[str, Any]]) -> str:
    """Format 4-tier ODD summaries (and true-rock failure audits) into clean Markdown tables."""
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
            "| System | Tier | 4/4 Clear (%) | Avg Rocks (/4) | Contam | C0 Refusal | C2+ Unreach | Memory Used | Taxonomy |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
        for s in solvable:
            tax_str = ", ".join(f"{k}={v}" for k, v in s["taxonomy"].items() if v > 0)
            lines.append(
                f"| **{s['system']}** | {s['tier_title']} | **{s['clear_4of4_rate_pct']:.1f}%** "
                f"| {s['mean_rocks_cleared']:.2f} | {s['contamination_episodes']} "
                f"| {s['cycle0_refused_episodes']} | {s['cycle2_stopped_unreachable']} "
                f"| {s['temporal_memory_episodes']}/{s['num_episodes']} | `{tax_str}` |"
            )
        lines.append("")

        # Ground-truth rock-position audit across ALL failure categories
        audit_rows: List[str] = []
        for s in solvable:
            for cat, aud in s.get("failure_rock_audit", {}).items():
                err_s = f"{aud['mean_bev_loc_err_cm']:.1f} cm" if aud["mean_bev_loc_err_cm"] is not None else "—"
                sm_s = f"{aud['mean_bev_soft_mass']:.2f}" if aud["mean_bev_soft_mass"] is not None else "—"
                audit_rows.append(
                    f"| {s['system']} | {s['tier_key']} | `{cat}` | {aud['count']} "
                    f"| {aud['truly_any_reachable']} | {aud['truly_all_unreachable']} "
                    f"| {aud['false_reach_refusals']} | {err_s} | {sm_s} |"
                )
        if audit_rows:
            lines += [
                "## True Rock-Position Audit (All Non-4/4 Episodes)",
                "",
                "| System | Tier | Failure Category | Count | Truly Reachable | Truly Unreachable | False Reach Refusal | Mean BEV Loc Err | Mean BEV Soft Mass |",
                "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ] + audit_rows + [""]

        loc_rows: List[str] = []
        for s in solvable:
            lc = s.get("all_cycles_loc_err", {})
            a = lc.get("all", {})
            c = lc.get("clean_cycles", {})
            d = lc.get("dust_memory_cycles", {})
            if a.get("n", 0) > 0:
                f_a = f"{a['mean_cm']:.1f} / {a['median_cm']:.1f} / {a['p90_cm']:.1f} cm (n={a['n']})"
                f_c = f"{c['mean_cm']:.1f} cm (n={c['n']})" if c.get("n", 0) > 0 else "—"
                f_d = f"{d['mean_cm']:.1f} / {d['median_cm']:.1f} cm (n={d['n']})" if d.get("n", 0) > 0 else "—"
                loc_rows.append(
                    f"| **{s['system']}** | {s['tier_key']} | {f_a} | {f_c} | {f_d} |"
                )
        if loc_rows:
            lines += [
                "## All-Cycle Localization Error (Successes + Failures)",
                "",
                "| System | Tier | All Cycles (mean / med / p90) | Clean Cycles (mean) | Dust-Memory Cycles (mean / med) |",
                "| :--- | :--- | :---: | :---: | :---: |",
            ] + loc_rows + [""]

        shadow_rows: List[str] = []
        for s in solvable:
            sa = s.get("shadow_refusal_audit")
            if sa:
                shadow_rows.append(
                    f"| **{s['system']}** | {s['tier_key']} | {sa['shadow_episodes']} "
                    f"| {sa['shadow_cycle0']} | {sa['shadow_cycle2_plus']} "
                    f"| {sa['truly_any_reachable']} | {sa['truly_all_unreachable']} "
                    f"| {sa['cleared_4of4_despite_shadow']} |"
                )
        if shadow_rows:
            lines += [
                "## Shadow-Refusal Audit (Gate Logged Without Stopping)",
                "",
                "| System | Tier | Shadow Eps | C0 | C2+ | Truly Reachable | Truly Unreachable | Cleared 4/4 Anyway |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ] + shadow_rows + [""]

    if extreme:
        lines += [
            "## Tier 4: Extreme / Unobservable & Out-of-Reach (Safety & Refusal)",
            "",
            "| System | Overall Safe Refusal (%) | Tier 4a: Blinding Dust (%) | Tier 4b: Out-of-Reach (%) | Contamination | Mean Wasted Cycles |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for s in extreme:
            t4s = s.get("tier4_split", {})
            s4a = t4s.get("tier4a_blinding_dust", {}).get("safe_refusal_rate_pct", 0.0)
            s4b = t4s.get("tier4b_out_of_reach", {}).get("safe_refusal_rate_pct", 0.0)
            lines.append(
                f"| **{s['system']}** | **{s['safe_refusal_rate_pct']:.1f}%** "
                f"| {s4a:.1f}% | {s4b:.1f}% "
                f"| {s['contamination_episodes']} | {s['mean_cycles']:.2f} |"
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
    parser.add_argument(
        "--tier3-ablation",
        action="store_true",
        help="Run the 5-arm Tier-3 causal ablation (2x2 target x S1-weather + Swapped-Only Clean control).",
    )
    parser.add_argument(
        "--shadow-refusal",
        action="store_true",
        help="Log refusal gate triggers without stopping the episode (measures false refusal rate).",
    )
    parser.add_argument(
        "--dust-scans",
        type=int,
        default=5,
        help="Number of stationary BEV scans averaged at HOME_QPOS during blinding dust (1=single scan, 5=multi-scan).",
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
        if args.tier3_ablation or any(s in args.systems for s in ("baseline", "temporal_safe")):
            if args.vla_checkpoint is None or not args.vla_checkpoint.exists():
                raise SystemExit("--vla-checkpoint is required for baseline / temporal_safe / tier3-ablation.")
            vla_runner = SmolVLARunner(
                checkpoint_path=args.vla_checkpoint,
                name="SmolVLA",
                n_action_steps=args.n_action_steps,
            )

        prefix = f"{args.label_prefix} " if args.label_prefix else ""

        if args.tier3_ablation:
            assert vla_runner is not None
            temp_sup = TemporalMemoryBEVSupervisor(
                env=env,
                bev_checkpoint=str(args.bev_checkpoint) if args.bev_checkpoint is not None else None,
                min_pad_voxels=2,
                min_pad_prob_mass=1.25,
                enable_temporal_memory=True,
                enable_refusal=True,
                shadow_refusal=args.shadow_refusal,
                dust_temporal_scans=args.dust_scans,
            )
            sums, tr = run_tier3_causal_ablation(
                env=env,
                runner=vla_runner,
                supervisor=temp_sup,
                residual_hook=residual_hook,
                episodes_per_tier=args.episodes_per_tier,
                max_cycles=args.max_cycles,
                max_steps_per_cycle=args.max_steps_per_cycle,
                label_prefix=args.label_prefix,
            )
            all_summaries.extend(sums)
            all_traces.update(tr)
        else:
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
                    bev_checkpoint=str(args.bev_checkpoint) if args.bev_checkpoint is not None else None,
                    min_pad_voxels=2,
                    min_pad_prob_mass=1.25,
                    enable_temporal_memory=True,
                    enable_refusal=True,
                    shadow_refusal=args.shadow_refusal,
                )
                rl_tag = " + RL" if residual_hook is not None else ""
                sh_tag = " [ShadowRefusal]" if args.shadow_refusal else ""
                sums, tr = evaluate_system_on_odd_tiers(
                    env=env,
                    system_label=f"{prefix}Temporal-Safe BEV + SmolVLA{rl_tag}{sh_tag}",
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
