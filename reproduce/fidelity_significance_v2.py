#!/usr/bin/env python3
"""
Statistical analysis for Study 2 (docs/research/fidelity/PREREGISTRATION_V2.md).

Evaluates:
  - H2.1 (Primary): Steady-state p50 latency error reduction, S0 - S2 (n=13, kappa=1)
  - H2.2a (Secondary, Holm): Infrastructure (broker+host) rank agreement rho(S2) - 0.85
  - H2.2b (Secondary, Holm): Infrastructure stall-set Jaccard J(S2) - 0.85
  - H2.3 (Secondary, Holm): Perturbed-counterpart delivery error reduction, S2 - S3
  - H2.4 (Secondary, Holm): Gray-failure (omission) impact error reduction vs crash ref

Usage:
    python3 reproduce/fidelity_significance_v2.py --input results/fidelity_study_v2/summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping

from reproduce._stats import (
    exact_wilcoxon,
    hodges_lehmann_ci,
    holm_adjust,
    rank_biserial,
    tost_wilcoxon_exact as tost_wilcoxon,
)


def analyze_study2(summary: Mapping[str, Any], delta_lat: float = 0.05, alpha: float = 0.05) -> Dict[str, Any]:
    """Run all Study 2 confirmatory tests from a scenario-level summary dict."""
    scenarios = summary.get("scenarios", {})

    # H2.1: Primary — steady-state p50 latency error reduction (S0 - S2), kappa == 1 only
    d_lat = [
        float(s["latency_p50_err_S0"]) - float(s["latency_p50_err_S2"])
        for s in scenarios.values()
        if abs(float(s.get("kappa", 1.0)) - 1.0) < 1e-6
        and s.get("latency_p50_err_S0") is not None
        and s.get("latency_p50_err_S2") is not None
    ]
    hl_lat, ci_lat = hodges_lehmann_ci(d_lat, alpha=alpha)
    p_sup = exact_wilcoxon(d_lat, alternative="greater")
    p_tost = tost_wilcoxon(d_lat, delta=delta_lat)
    p_two = exact_wilcoxon(d_lat, alternative="two-sided")
    if p_sup < alpha:
        h21_outcome = "Better"
    elif p_tost < alpha:
        h21_outcome = "Equivalent"
    elif hl_lat < 0 and ci_lat[1] < 0 and p_two < alpha:
        h21_outcome = "Worse"
    else:
        h21_outcome = "Inconclusive"

    # Secondary family (two-sided exact Wilcoxon, Holm-corrected)
    sec_diffs: Dict[str, List[float]] = {
        "H2.2a_infra_rho": [
            float(s["infra_rho_S2"]) - 0.85
            for s in scenarios.values()
            if s.get("infra_rho_S2") is not None
        ],
        "H2.2b_infra_stall_J": [
            float(s["infra_stall_J_S2"]) - 0.85
            for s in scenarios.values()
            if s.get("infra_stall_J_S2") is not None
        ],
        "H2.3_perturbed_cal_delivery": [
            float(s["perturbed_delivery_err_S2"]) - float(s["perturbed_delivery_err_S3"])
            for s in scenarios.values()
            if s.get("perturbed_delivery_err_S2") is not None
            and s.get("perturbed_delivery_err_S3") is not None
        ],
        "H2.4_gray_omission_err": [
            float(s["omission_err_crash_ref"]) - float(s["omission_err_S2"])
            for s in scenarios.values()
            if s.get("omission_err_crash_ref") is not None
            and s.get("omission_err_S2") is not None
        ],
    }

    raw_p = {k: exact_wilcoxon(v, alternative="two-sided") for k, v in sec_diffs.items() if v}
    holm = holm_adjust(raw_p, alpha=alpha)
    secondary_out: Dict[str, Any] = {}
    for k, vals in sec_diffs.items():
        if not vals:
            secondary_out[k] = {"n": 0, "skipped": True}
            continue
        hl, ci = hodges_lehmann_ci(vals, alpha=alpha)
        secondary_out[k] = {
            "n": len(vals),
            "hl": hl,
            "hl_ci": list(ci),
            "rank_biserial": rank_biserial(vals),
            **holm[k],
        }

    return {
        "H2.1_latency_p50": {
            "n": len(d_lat),
            "delta": delta_lat,
            "hl": hl_lat,
            "hl_ci": list(ci_lat),
            "rank_biserial": rank_biserial(d_lat),
            "p_superiority": p_sup,
            "p_tost": p_tost,
            "p_two_sided": p_two,
            "outcome": h21_outcome,
        },
        "secondary": secondary_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--delta", type=float, default=0.05)
    args = ap.parse_args()

    summary = json.loads(args.input.read_text())
    result = analyze_study2(summary, delta_lat=args.delta)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
