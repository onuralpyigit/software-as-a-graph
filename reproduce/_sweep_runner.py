"""
reproduce/_sweep_runner.py — shared helpers for multi-variant LOSO and K-Fold sweeps
====================================================================================

Deduplicates result-staleness checks, small-sample t-distribution intervals,
paired scenario delta aggregation, and console summary-table printing across
``reproduce/loso_all_variants.py`` and ``reproduce/kfold_all_variants.py``.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import t as t_dist


def ago(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def check_staleness(
    results_path: Path, cache_dir: Path, max_age_days: float
) -> Optional[str]:
    """Return reason why *results_path* cannot be reused, or None when fresh."""
    if not results_path.exists():
        return "no results.json"
    result_mtime = results_path.stat().st_mtime

    newest_input, newest_name = 0.0, ""
    for artefact in cache_dir.rglob("*.json"):
        m = artefact.stat().st_mtime
        if m > newest_input:
            newest_input, newest_name = m, str(artefact)
    if newest_input > result_mtime:
        return (
            f"cache artefact {newest_name} is newer "
            f"({ago(newest_input)} vs result {ago(result_mtime)})"
        )

    age_days = (time.time() - result_mtime) / 86400
    if age_days > max_age_days:
        return f"result is {age_days:.1f} days old (limit {max_age_days})"
    return None


def t_confidence_interval(
    values: Sequence[float], confidence: float = 0.95
) -> Tuple[Optional[float], Optional[float]]:
    """Small-sample t-distribution confidence interval rounded to 4 decimals."""
    n = len(values)
    if n == 0:
        return (None, None)
    if n == 1:
        v = round(float(values[0]), 4)
        return (v, v)

    mean = float(np.mean(values))
    sem = float(np.std(values, ddof=1)) / (n ** 0.5)
    if sem < 1e-12:
        v = round(mean, 4)
        return (v, v)
    half_width = float(t_dist.ppf((1.0 + confidence) / 2.0, df=n - 1)) * sem
    return (round(mean - half_width, 4), round(mean + half_width, 4))


def paired_scenario_deltas(
    a_by_scenario: Mapping[str, float], b_by_scenario: Mapping[str, float]
) -> Optional[Dict[str, Any]]:
    """Per-scenario (a - b) deltas matched by scenario id, plus mean and 95% t-CI."""
    common = sorted(set(a_by_scenario) & set(b_by_scenario))
    if not common:
        return None
    deltas = [float(a_by_scenario[s]) - float(b_by_scenario[s]) for s in common]
    lo, hi = t_confidence_interval(deltas)
    return {
        "n_paired_scenarios": len(common),
        "mean_delta": round(sum(deltas) / len(deltas), 4),
        "ci_95": [lo, hi],
        "per_scenario_delta": {s: round(d, 4) for s, d in zip(common, deltas)},
    }


def print_variant_comparison_table(
    title: str,
    table: Mapping[str, Mapping[str, Any]],
    variant_order: Sequence[str],
    baseline_id: str,
    plus_on_zero: bool = False,
) -> None:
    """Print a formatted console comparison table for LOSO or K-Fold sweeps."""
    print("\n  ═══════════════════════════════════════════════════════════════")
    print(f"  {title}")
    print(
        f"  {'Variant':<25} {'Mean ρ':<10} {'Std ρ':<10} {'F1@K':<8} "
        f"{'Δρ vs ' + baseline_id}"
    )
    print("  " + "─" * 65)
    for variant in variant_order:
        if variant not in table:
            continue
        r = table[variant]
        rho = f"{r.get('mean_rho', 0):.4f}" if r.get("mean_rho") is not None else "—"
        std = f"{r.get('std_rho', 0):.4f}" if r.get("std_rho") is not None else "—"
        f1 = f"{r.get('mean_f1', 0):.4f}" if r.get("mean_f1") is not None else "—"
        delta = r.get("delta_vs_baseline")
        if delta is None:
            delta_s = "—"
        elif plus_on_zero:
            delta_s = f"{delta:+.4f}"
        else:
            delta_s = f"+{delta:.4f}" if delta > 0 else f"{delta:.4f}"
        label = r.get("label", variant)
        print(f"  {label:<25} {rho:<10} {std:<10} {f1:<8} {delta_s}")
    print("  ═══════════════════════════════════════════════════════════════")
