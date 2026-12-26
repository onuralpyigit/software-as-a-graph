#!/usr/bin/env python3
"""
Service-time-only baseline for the latency agreement of the confirmatory study (EDT-SoSyM, Table S31).

Post-hoc: defined after the Part V results were known, but fixed (baseline, margin and decision rule)
before it was computed. Reads the sealed Part V traces; no Docker, no simulation.

    python reproduce/latency_baselines.py [--study-dir results/confirmatory_study_v1_20261214]

For each topic, the baseline predicts p50 and p95 latency as quantiles of the equal-weight mixture of
its subscribers' service-time distributions. It has no queueing, no transport and no simulated time.

  service_cal   same fitted mean, CV and family as arm S3_S1 (calibrated independent stations)
  service_plan  planned (exponential) service times, as in arm S1
  cal_run       observed p50/p95 of the calibration run itself: run-to-run noise, reference only

Errors follow Part V: median relative error over topics, then the median over the evaluation runs.
Simulator errors are taken from the committed Part V ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from scipy.optimize import brentq
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reproduce._stats import exact_wilcoxon, hodges_lehmann_ci  # noqa: E402
from reproduce.confirmatory_study_part5 import (  # noqa: E402
    CH1_SCENARIOS,
    CH2_SCENARIOS,
    DEFAULT_OUT,
    _load_sealed_trace,
    _verify_sealed_manifest,
    build_ch1_plan,
    build_ch2_plan,
)
from saag.simulation.calibration import TelemetryCalibrator  # noqa: E402
from saag.testbed.study import subscribers_of  # noqa: E402
from saag.validation.fidelity import DEFAULT_TOLERANCES, _rel_errors, summarize  # noqa: E402

SUMMARY = ROOT / "results" / "confirmatory_study_v1_20261214" / "summary.json"
METRICS = {"latency_p50": 50, "latency_p95": 95}
MARGIN = 0.05
ALPHA = 0.05
SATURATED_CPU = 100.0


def _cdf(fit: Mapping[str, Any], x: float) -> float:
    mean = float(fit["mean_s"])
    if fit.get("dist") == "exponential":
        return 1.0 - math.exp(-x / mean)
    sigma = math.sqrt(math.log(1.0 + float(fit["cv"]) ** 2))
    if sigma == 0.0:
        return float(x >= mean)
    return float(norm.cdf((math.log(x) - math.log(mean) + sigma * sigma / 2.0) / sigma))


def mixture_quantile(fits: Sequence[Mapping[str, Any]], q: float) -> float:
    """q-th percentile (0-100) of the equal-weight mixture of service-time distributions."""
    target = q / 100.0
    hi = max(float(f["mean_s"]) for f in fits)
    while statistics.fmean(_cdf(f, hi) for f in fits) < target:
        hi *= 2.0
    return float(brentq(lambda x: statistics.fmean(_cdf(f, x) for f in fits) - target, 1e-12, hi))


def predict(plan: Mapping[str, Any], fits: Mapping[str, Mapping[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Per-topic latency quantiles (ms) from service times alone."""
    out: Dict[str, Dict[str, float]] = {m: {} for m in METRICS}
    for topic, subs in subscribers_of(plan).items():
        known = [fits[a] for a in sorted(subs) if a in fits]
        if known:
            for m, q in METRICS.items():
                out[m][topic] = 1000.0 * mixture_quantile(known, q)
    return out


def error(pred: Mapping[str, Mapping[str, float]], observed: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    return {m: round(statistics.median(
        statistics.median(_rel_errors(pred[m], obs[m]).values()) for obs in observed), 4) for m in METRICS}


def decide(hl: float, p: float) -> str:
    """Rule fixed before the baseline was computed."""
    if hl <= MARGIN:
        return "explained_by_baseline"
    return "simulator_adds_value" if p < ALPHA else "inconclusive"


def compare(baseline: Sequence[float], simulator: Sequence[float]) -> Dict[str, Any]:
    """Paired differences baseline - simulator; positive values favour the simulator."""
    d = [round(b - s, 4) for b, s in zip(baseline, simulator)]
    hl, ci = hodges_lehmann_ci(d)
    p = exact_wilcoxon(d, alternative="greater")
    return {"simulator_wins": sum(x > 0 for x in d), "n": len(d),
            "median_baseline": round(statistics.median(baseline), 4),
            "median_simulator": round(statistics.median(simulator), 4),
            "hl": round(hl, 4), "ci95": [round(c, 4) for c in ci], "p_one_sided": round(p, 6),
            "decision": decide(hl, p)}


def arm_counts(summary: Mapping[str, Any]) -> Dict[str, Any]:
    """Topologies inside the declared tolerances for every Part V arm, split by CPU saturation."""
    out: Dict[str, Any] = {}
    for block in ("ch1", "ch2"):
        rows = summary[block]["per_scenario"]
        groups = {"all": list(rows)}
        if block == "ch1":
            sat = [s for s in rows if rows[s]["peak_cpu_p95"] >= SATURATED_CPU]
            groups.update(saturated=sat, unsaturated=[s for s in rows if s not in sat])
        arms = [a for a in next(iter(rows.values())) if a.startswith("S")]
        out[block] = {g: {"n": len(names), **{a: {
            m: sum(rows[s][a][m] <= DEFAULT_TOLERANCES[m] for s in names) for m in METRICS} for a in arms}}
            for g, names in groups.items()}
    return out


def analyse(study_dir: Path) -> Dict[str, Any]:
    summary = json.loads(SUMMARY.read_text())
    completed = _verify_sealed_manifest(study_dir)["completed"]
    out: Dict[str, Any] = {
        "_note": "Post-hoc. Baseline, margin and decision rule were fixed before computation, "
                 "but after the Part V results were known. ch2 is descriptive only.",
        "margin": MARGIN, "alpha": ALPHA, "arm_counts": arm_counts(summary)}
    with tempfile.TemporaryDirectory() as tmp:
        for block, names, build in (("ch1", CH1_SCENARIOS, build_ch1_plan), ("ch2", CH2_SCENARIOS, build_ch2_plan)):
            rows: Dict[str, Any] = {}
            for sc in names:
                _, plan = build(sc, Path(tmp))
                cal = _load_sealed_trace(study_dir, completed[f"{block}__{sc}__cal0"])
                obs = [summarize(_load_sealed_trace(study_dir, completed[f"{block}__{sc}__eval{r}"]))
                       for r in range(3)]
                fitted = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(cal).service_time_dist
                planned = {a: {"dist": "exponential", "mean_s": s["service_mean_s"], "cv": 1.0}
                           for a, s in plan["apps"].items() if s["service_mean_s"] > 0}
                preds = {"service_cal": predict(plan, fitted), "service_plan": predict(plan, planned),
                         "cal_run": summarize(cal)}
                rows[sc] = {k: error(p, obs) for k, p in preds.items()}
                rows[sc]["n_topics"] = {k: len(set(p["latency_p95"]) & set(obs[0]["latency_p95"]))
                                        for k, p in preds.items()}
                rows[sc]["n_topics"]["observed"] = len(obs[0]["latency_p95"])
            pairs = ([("service_cal", "S3_S1"), ("service_plan", "S1")] if block == "ch1"
                     else [("service_cal", "S3_abstain"), ("service_plan", "S2")])
            sims = summary[block]["per_scenario"]
            comps: Dict[str, Any] = {}
            for base, arm in pairs:
                for m in METRICS:
                    vals: List[float] = [rows[s][base][m] for s in names]
                    comps[f"{base}_vs_{arm}:{m}"] = compare(vals, [sims[s][arm][m] for s in names])
            out[block] = {"per_scenario": rows, "comparisons": comps, "within_tolerance": {
                k: {m: sum(rows[s][k][m] <= DEFAULT_TOLERANCES[m] for s in names) for m in METRICS}
                for k in ("service_cal", "service_plan", "cal_run")}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study-dir", type=Path, default=DEFAULT_OUT, help="folder with manifest.json and traces/")
    res = analyse(ap.parse_args().study_dir)
    dest = ROOT / "results" / "latency_baselines" / "results.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
