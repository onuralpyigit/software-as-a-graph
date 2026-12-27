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

Two extensions follow docs/research/fidelity/LATENCY_BASELINE_RULE.md, which was committed before they
were computed:

  broker_*      MQTT: adds the service time of the topic's broker, without queueing
  standalone    the three standalone applications (descriptive: one application allows no test)

Errors follow Part V: median relative error over topics, then the median over the evaluation runs.
Simulator errors are taken from the committed Part V ``summary.json``; for the standalone applications
they are recomputed from the traces and checked against the stored results.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reproduce._fidelity import trim_trace  # noqa: E402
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
from saag.core.graph_io import load_graph  # noqa: E402
from saag.simulation.calibration import TelemetryCalibrator, TelemetryTrace  # noqa: E402
from saag.testbed.deployment import build_deployment  # noqa: E402
from saag.testbed.study import subscribers_of  # noqa: E402
from saag.validation.fidelity import DEFAULT_TOLERANCES, _rel_errors, summarize  # noqa: E402

SUMMARY = ROOT / "results" / "confirmatory_study_v1_20261214" / "summary.json"
METRICS = {"latency_p50": 50, "latency_p95": 95}
MARGIN = 0.05
ALPHA = 0.05
SATURATED_CPU = 100.0

#: MQTT: baseline -> simulator version with the same application and broker times.
BROKER_PAIRS = [("broker_plan", "S2"), ("broker_abstain", "S3_abstain"), ("broker_transit", "S3_transit")]
#: Standalone application -> (example folder, result folder, transport, stored simulator errors).
STANDALONE = {
    "pipeline": ("independent_dds_pipeline", "independent_dds_latency_repeat", "dds", None),
    "mesh": ("independent_dds_mesh", "independent_dds_mesh_eval", "dds", "calibrated_S3"),
    "mqtt_iot": ("independent_mqtt_iot", "independent_mqtt_iot_eval", "mqtt", "calibrated_S3_transit"),
}
DURATION_S, WARMUP_S = 35.0, 5.0
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(400)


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


def _sum_cdf(broker_mean_s: float, fit: Mapping[str, Any], x: float) -> float:
    """P(B + S <= x) for an exponential broker time B and an independent service time S."""
    top = 1.0 - math.exp(-x / broker_mean_s)
    u = 0.5 * top * (_NODES + 1.0)
    rest = np.maximum(x + broker_mean_s * np.log1p(-u), 1e-15)
    return float(0.5 * top * sum(w * _cdf(fit, float(y)) for w, y in zip(_WEIGHTS, rest)))


def broker_quantile(broker_mean_s: float, fits: Sequence[Mapping[str, Any]], q: float) -> float:
    """As ``mixture_quantile``, with one broker service time added to every delivery. No queueing."""
    target = q / 100.0
    hi = broker_mean_s + max(float(f["mean_s"]) for f in fits)
    while statistics.fmean(_sum_cdf(broker_mean_s, f, hi) for f in fits) < target:
        hi *= 2.0
    return float(brentq(lambda x: statistics.fmean(_sum_cdf(broker_mean_s, f, x) for f in fits) - target,
                        1e-12, hi, xtol=1e-8))


def broker_of(plan: Mapping[str, Any]) -> Dict[str, Optional[str]]:
    """The broker that carries each topic in a fault-free run: the first routing broker, as in the simulator."""
    return {t: (spec["routers"][0] if spec.get("routers") else None) for t, spec in plan["topics"].items()}


def planned_broker_times(plan: Mapping[str, Any], rates: Mapping[str, float]) -> Dict[str, float]:
    """Mean broker service time (s) as the simulator plans it: target utilisation / arriving message rate."""
    load: Dict[str, float] = {}
    for topic, broker in broker_of(plan).items():
        if broker is not None:
            load[broker] = load.get(broker, 0.0) + float(rates.get(topic, plan["topics"][topic]["rate_hz"]))
    return {b: float(plan["target_utilization"]) / x for b, x in load.items() if x > 0}


def predict(plan: Mapping[str, Any], fits: Mapping[str, Mapping[str, Any]],
            broker_s: Optional[Mapping[str, float]] = None) -> Dict[str, Dict[str, float]]:
    """Per-topic latency quantiles (ms) from service times alone; *broker_s* adds the broker's time."""
    out: Dict[str, Dict[str, float]] = {m: {} for m in METRICS}
    brokers = broker_of(plan) if broker_s else {}
    for topic, subs in subscribers_of(plan).items():
        known = [fits[a] for a in sorted(subs) if a in fits]
        hop = broker_s.get(brokers.get(topic) or "", 0.0) if broker_s else 0.0
        if known:
            for m, q in METRICS.items():
                out[m][topic] = 1000.0 * (broker_quantile(hop, known, q) if hop > 0 else mixture_quantile(known, q))
    return out


def error(pred: Mapping[str, Mapping[str, float]], observed: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    return {m: round(statistics.median(
        statistics.median(_rel_errors(pred[m], obs[m]).values()) for obs in observed), 4) for m in METRICS}


def decide(hl: float, p: float) -> str:
    """Rule fixed before the baseline was computed. A small advantage does not prove equivalence."""
    if hl <= MARGIN:
        return "advantage_below_margin"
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


def calibrate(trace: TelemetryTrace, plan: Optional[Mapping[str, Any]] = None, broker_transit: bool = False) -> Any:
    return TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(
        trace, plan=plan, infer_broker_transit=broker_transit)


def analyse(study_dir: Path) -> Dict[str, Any]:
    summary = json.loads(SUMMARY.read_text())
    completed = _verify_sealed_manifest(study_dir)["completed"]
    out: Dict[str, Any] = {
        "_note": "Post-hoc. Baseline, margin and decision rule were fixed before computation, "
                 "but after the Part V results were known. In ch2, the service_* baselines have no broker and "
                 "are descriptive only; the broker_* baselines follow LATENCY_BASELINE_RULE.md.",
        "margin": MARGIN, "alpha": ALPHA, "arm_counts": arm_counts(summary)}
    with tempfile.TemporaryDirectory() as tmp:
        for block, names, build in (("ch1", CH1_SCENARIOS, build_ch1_plan), ("ch2", CH2_SCENARIOS, build_ch2_plan)):
            rows: Dict[str, Any] = {}
            for sc in names:
                _, plan = build(sc, Path(tmp))
                cal = _load_sealed_trace(study_dir, completed[f"{block}__{sc}__cal0"])
                obs = [summarize(_load_sealed_trace(study_dir, completed[f"{block}__{sc}__eval{r}"]))
                       for r in range(3)]
                fitted = calibrate(cal).service_time_dist
                planned = {a: {"dist": "exponential", "mean_s": s["service_mean_s"], "cv": 1.0}
                           for a, s in plan["apps"].items() if s["service_mean_s"] > 0}
                preds = {"service_cal": predict(plan, fitted), "service_plan": predict(plan, planned),
                         "cal_run": summarize(cal)}
                if block == "ch2":
                    abstain, transit = calibrate(cal, plan), calibrate(cal, plan, broker_transit=True)
                    by_plan = planned_broker_times(plan, {})
                    by_abstain = planned_broker_times(plan, abstain.msg_rate_per_sec)
                    by_transit = {**by_abstain, **{b: float(f["mean_s"])
                                                   for b, f in transit.broker_service_time_dist.items()}}
                    preds.update(broker_plan=predict(plan, planned, by_plan),
                                 broker_abstain=predict(plan, fitted, by_abstain),
                                 broker_transit=predict(plan, fitted, by_transit))
                rows[sc] = {k: error(p, obs) for k, p in preds.items()}
                rows[sc]["n_topics"] = {k: len(set(p["latency_p95"]) & set(obs[0]["latency_p95"]))
                                        for k, p in preds.items()}
                rows[sc]["n_topics"]["observed"] = len(obs[0]["latency_p95"])
            pairs = ([("service_cal", "S3_S1"), ("service_plan", "S1")] if block == "ch1"
                     else [("service_cal", "S3_abstain"), ("service_plan", "S2"), *BROKER_PAIRS])
            sims = summary[block]["per_scenario"]
            comps: Dict[str, Any] = {}
            for base, arm in pairs:
                for m in METRICS:
                    vals: List[float] = [rows[s][base][m] for s in names]
                    comps[f"{base}_vs_{arm}:{m}"] = compare(vals, [sims[s][arm][m] for s in names])
            out[block] = {"per_scenario": rows, "comparisons": comps, "within_tolerance": {
                k: {m: sum(rows[s][k][m] <= DEFAULT_TOLERANCES[m] for s in names) for m in METRICS}
                for k in preds}}
    return out


def load_standalone_run(work: Path) -> TelemetryTrace:
    """One fault-free run of a standalone application, without its warm-up."""
    t0 = json.loads((work / "control" / "start.json").read_text())["start_unix"]
    records = []
    for f in sorted((work / "telemetry").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                r["time_unix_s"] = float(r["time_unix_s"]) - t0
                if r["time_unix_s"] <= DURATION_S:
                    records.append(r)
    return trim_trace(TelemetryTrace.from_records(records, start_s=0.0, end_s=DURATION_S), WARMUP_S)


def analyse_standalone(results_dir: Path) -> Dict[str, Any]:
    """Descriptive only: a single application allows no test, so no verdict on fidelity follows."""
    from reproduce.independent_mqtt_iot_eval import _sim  # same simulator call for all three applications

    out: Dict[str, Any] = {}
    for name, (example, folder, transport, stored_key) in STANDALONE.items():
        arch = ROOT / "examples" / example / "architecture.json"
        plan = build_deployment(arch, open_loop=False, qos_semantics="dds", transport=transport)
        work = results_dir / folder / "work"
        cal, obs = load_standalone_run(work / "cal"), [load_standalone_run(work / f"ss_{r}") for r in range(3)]
        prof = calibrate(cal, plan, broker_transit=True) if transport == "mqtt" else calibrate(cal)
        sim = summarize(trim_trace(_sim(load_graph(arch), DURATION_S, profile=prof), WARMUP_S))
        observed = [summarize(o) for o in obs]
        brokers = {b: float(f["mean_s"]) for b, f in prof.broker_service_time_dist.items()}
        preds = {"simulator": {m: sim[m] for m in METRICS}, "service_cal": predict(plan, prof.service_time_dist)}
        if transport == "mqtt":
            preds["broker_transit"] = predict(plan, prof.service_time_dist, brokers)
        errors = {k: error(p, observed) for k, p in preds.items()}
        if stored_key:
            stored = json.loads((ROOT / "results" / folder / "results.json").read_text())["steady_state"][stored_key]
            if any(abs(stored[m] - errors["simulator"][m]) > 1e-3 for m in METRICS):
                raise RuntimeError(f"{name}: recomputed simulator errors {errors['simulator']} != stored {stored}")
        base = "broker_transit" if transport == "mqtt" else "service_cal"
        out[name] = {"baseline": base, "errors": errors,
                     "advantage": {m: round(errors[base][m] - errors["simulator"][m], 4) for m in METRICS},
                     "above_margin": {m: errors[base][m] - errors["simulator"][m] > MARGIN for m in METRICS},
                     "inputs": {"service_time_dist": prof.service_time_dist, "broker_mean_s": brokers,
                                "predicted_ms": preds, "observed_ms": [{m: o[m] for m in METRICS} for o in observed]}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study-dir", type=Path, default=DEFAULT_OUT, help="folder with manifest.json and traces/")
    ap.add_argument("--standalone-dir", type=Path, default=ROOT / "results",
                    help="folder that holds the result folders of the standalone applications, with their traces")
    args = ap.parse_args()
    res = {**analyse(args.study_dir), "standalone": analyse_standalone(args.standalone_dir)}
    dest = ROOT / "results" / "latency_baselines" / "results.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
