#!/usr/bin/env python3
"""
M3 Drift-Detection Audits:
  1. `tolerances-and-cis` (Zero Docker):
     Reads `results/fidelity_controls_and_audits/drift_audit.json` and
     `results/drift_calibrated_eval/results.json`, exports the full per-scenario
     calibrated tolerance table (`latency_p50`, `latency_p95`, `topic_rate`,
     `delivery_rate`, `deadline_miss_share`), and computes **scenario-level**
     (cluster-safe, non-pseudoreplicated) FP/TP rates and exact Clopper-Pearson
     95% CIs on each pool and on the deduplicated union of 11 unique topologies.
  2. `sensitivity` (Docker):
     Runs a moderate-to-severe service-time slowdown dose-response sweep
     (`service_mult` in [1.25, 1.5, 1.75, 2.0, 3.0], zero rate shift) across
     the 4 fresh Docker topologies (`tiny_system`, `atm`,
     `realworld_autoware_ros2`, `realworld_edgex`) using tolerances calibrated
     on 3 disjoint nominal baselines, reporting per-multiplier delivery-family,
     latency-family, and overall recall alongside peak host utilization.

Usage:
    python3 reproduce/drift_sensitivity_and_cis.py tolerances-and-cis
    python3 reproduce/drift_sensitivity_and_cis.py sensitivity --mode docker
    python3 reproduce/drift_sensitivity_and_cis.py all --mode docker
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reproduce._fidelity import (  # noqa: E402
    measured_run,
    resolve_scenario_path,
    run_idyn_sim as _run_sim,
    trim_trace as _trim,
)
from reproduce._stats import clopper_pearson_ci  # noqa: E402
from saag.core.graph_io import load_graph  # noqa: E402
from saag.testbed import study  # noqa: E402
from saag.testbed.collect import load_run  # noqa: E402
from saag.testbed.compose import write_testbed  # noqa: E402
from saag.testbed.deployment import build_deployment  # noqa: E402
from saag.validation.fidelity import calibrate_tolerances, detect_drift  # noqa: E402

logging.disable(logging.WARNING)

OUT_DIR = ROOT / "results" / "fidelity_controls_and_audits"
DOCKER_SCENARIOS: Tuple[str, ...] = (
    "tiny_system",
    "atm",
    "realworld_autoware_ros2",
    "realworld_edgex",
)
MULTIPLIERS: Tuple[float, ...] = (1.25, 1.5, 1.75, 2.0, 3.0)
BASE_SEED = 20261601


def _frac(k: int, n: int) -> Dict[str, Any]:
    lo, hi = clopper_pearson_ci(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else 0.0, "cp_95_ci": [lo, hi]}


def compute_scenario_level_summary(
    drift_audit: Mapping[str, Any],
    drift_eval: Mapping[str, Any],
) -> Dict[str, Any]:
    """Export full calibrated tolerances and scenario-level (non-pseudoreplicated) CIs."""
    p1_scen = drift_audit["per_scenario"]
    p2_scen = drift_eval["part2_fresh_docker"]["per_scenario"]

    tol_table: List[Dict[str, Any]] = []
    for name, row in p1_scen.items():
        t = row["calibrated_tolerances"]
        tol_table.append({
            "pool": "study1_cv",
            "scenario": name,
            "topic_rate": t["topic_rate"],
            "delivery_rate": t["delivery_rate"],
            "latency_p50": t["latency_p50"],
            "latency_p95": t["latency_p95"],
            "deadline_miss_share": t["deadline_miss_share"],
            "fp_any_rep": any(row["heldout_fp_flags"]),
            "h23_tp": bool(row["followup_h23_tp_flag"]),
            "h23_latency_tp": any(m in ("latency_p50", "latency_p95") for m in row["followup_h23_drifted_metrics"]),
        })
    for name, row in p2_scen.items():
        t = row["calibrated_tolerances"]
        tol_table.append({
            "pool": "fresh_docker",
            "scenario": name,
            "topic_rate": t["topic_rate"],
            "delivery_rate": t["delivery_rate"],
            "latency_p50": t["latency_p50"],
            "latency_p95": t["latency_p95"],
            "deadline_miss_share": t["deadline_miss_share"],
            "fp_any_rep": any(x["calibrated"] for x in row["heldout_unperturbed"]),
            "rate_service_tp_all_reps": all(x["calibrated"] for x in row["rate_plus_service_drift"]),
            "rate_service_latency_tp_all_reps": all(
                any(m in ("latency_p50", "latency_p95") for m in x["metrics"])
                for x in row["rate_plus_service_drift"]
            ),
            "latonly_3x_tp_all_reps": all(x["calibrated"] for x in row["latency_only_drift"]),
            "latonly_3x_delivery_triggered_all_reps": all(
                any(m in ("topic_rate", "delivery_rate", "deadline_miss_share") for m in x["metrics"])
                for x in row["latency_only_drift"]
            ),
        })

    # Scenario-level (unit = topology, avoiding run-level pseudoreplication)
    s1_fp = sum(1 for r in tol_table if r["pool"] == "study1_cv" and r["fp_any_rep"])
    s1_tp = sum(1 for r in tol_table if r["pool"] == "study1_cv" and r["h23_tp"])
    s1_lat_tp = sum(1 for r in tol_table if r["pool"] == "study1_cv" and r["h23_latency_tp"])

    p2_fp = sum(1 for r in tol_table if r["pool"] == "fresh_docker" and r["fp_any_rep"])
    p2_rate_tp = sum(1 for r in tol_table if r["pool"] == "fresh_docker" and r["rate_service_tp_all_reps"])
    p2_rate_lat_tp = sum(1 for r in tol_table if r["pool"] == "fresh_docker" and r["rate_service_latency_tp_all_reps"])
    p2_lat3x_tp = sum(1 for r in tol_table if r["pool"] == "fresh_docker" and r["latonly_3x_tp_all_reps"])

    # Deduplicated union of unique scenarios (11 unique topologies: 8 Study-1 + 3 non-overlapping Fresh Docker)
    unique_fp: Dict[str, bool] = {}
    unique_rate_tp: Dict[str, bool] = {}
    for r in tol_table:
        sc = r["scenario"]
        unique_fp[sc] = unique_fp.get(sc, False) or bool(r["fp_any_rep"])
        if r["pool"] == "study1_cv":
            unique_rate_tp[sc] = bool(r["h23_tp"])
        elif sc not in unique_rate_tp:
            unique_rate_tp[sc] = bool(r["rate_service_tp_all_reps"])

    all_p50_tols = [r["latency_p50"] for r in tol_table]
    all_p95_tols = [r["latency_p95"] for r in tol_table]
    return {
        "computed_utc": datetime.now(timezone.utc).isoformat(),
        "tolerance_ranges": {
            "latency_p50_min": min(all_p50_tols),
            "latency_p50_median": round(statistics.median(all_p50_tols), 4),
            "latency_p50_max": max(all_p50_tols),
            "latency_p95_min": min(all_p95_tols),
            "latency_p95_median": round(statistics.median(all_p95_tols), 4),
            "latency_p95_max": max(all_p95_tols),
        },
        "scenario_level_cis": {
            "study1_cv_n8": {
                "fp_any_rep": _frac(s1_fp, 8),
                "h23_tp": _frac(s1_tp, 8),
                "h23_latency_family_tp": _frac(s1_lat_tp, 8),
            },
            "fresh_docker_n4": {
                "fp_any_rep": _frac(p2_fp, 4),
                "rate_plus_service_tp": _frac(p2_rate_tp, 4),
                "rate_plus_service_latency_family_tp": _frac(p2_rate_lat_tp, 4),
                "latency_only_3x_tp": _frac(p2_lat3x_tp, 4),
            },
            "unique_topologies_n11": {
                "scenarios": sorted(unique_fp),
                "fp_any_rep": _frac(sum(unique_fp.values()), len(unique_fp)),
                "rate_plus_service_tp": _frac(sum(unique_rate_tp.values()), len(unique_rate_tp)),
            },
        },
        "per_scenario_tolerances": tol_table,
    }


def _service_slowdown_plan(plan: Mapping[str, Any], service_mult: float) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Scale service_mean_s on subscribing apps on the two busiest hosts (zero rate change)."""
    out = copy.deepcopy(dict(plan))
    loads = study.host_loads(plan)
    ranked_hosts = sorted(loads.keys(), key=lambda h: (-loads[h], h))
    shifted_apps: List[str] = []
    target_hosts: List[str] = []
    for h in ranked_hosts:
        subs = [a for a in out["hosts"][h]["apps"] if out["apps"][a].get("subscribes")]
        if subs:
            target_hosts.append(h)
            for a in sorted(subs):
                cur = float(out["apps"][a].get("service_mean_s", 0.0))
                if cur > 0:
                    out["apps"][a]["service_mean_s"] = cur * service_mult
                    shifted_apps.append(a)
        if len(target_hosts) >= 2:
            break
    return out, {
        "target_hosts": target_hosts,
        "shifted_apps": sorted(set(shifted_apps)),
        "service_mult": service_mult,
        "implied_station_utilization": round(float(plan.get("target_utilization", 0.65)) * service_mult, 3),
    }


def run_sensitivity(
    mode: str = "docker",
    duration_s: float = 35.0,
    warmup_s: float = 5.0,
    margin: float = 1.25,
    quantile: float = 0.85,
) -> Dict[str, Any]:
    t0 = time.time()
    work_root = OUT_DIR / "drift_sensitivity"
    per_scen: Dict[str, Any] = {}

    agg_by_mult: Dict[str, Dict[str, int]] = {
        f"{m:.2f}x": {
            "n_scenarios": 0,
            "any_flagged": 0,
            "delivery_flagged": 0,
            "latency_flagged": 0,
            "latency_only_flagged": 0,
        }
        for m in MULTIPLIERS
    }

    for s_idx, name in enumerate(DOCKER_SCENARIOS):
        src = resolve_scenario_path(name)
        graph = load_graph(src)
        plan_nom = build_deployment(src, open_loop=True, qos_semantics="dds")
        plan_nom["source_scenario"] = str(src)
        sim = _trim(_run_sim(graph, plan_nom, duration_s, seed=42), warmup_s)

        tb_nom = write_testbed(plan_nom, work_root / name / "tb_nominal", duration_s, seed=BASE_SEED + s_idx)
        cal_traces = []
        for r in range(3):
            measured_run(tb_nom, duration_s, warmup_s, BASE_SEED + s_idx * 100 + r, mode)
            cal_traces.append(_trim(load_run(tb_nom), warmup_s))
        tols = calibrate_tolerances(sim, cal_traces, margin=margin, quantile=quantile)

        # 1 held-out nominal check
        measured_run(tb_nom, duration_s, warmup_s, BASE_SEED + s_idx * 100 + 50, mode)
        obs_nom_eval = _trim(load_run(tb_nom), warmup_s)
        d_nom = detect_drift(sim, obs_nom_eval, tolerances=tols)

        mult_rows: Dict[str, Any] = {}
        for m_idx, mult in enumerate(MULTIPLIERS):
            key = f"{mult:.2f}x"
            plan_m, meta_m = _service_slowdown_plan(plan_nom, mult)
            tb_m = write_testbed(plan_m, work_root / name / f"tb_m{m_idx}", duration_s, seed=BASE_SEED + s_idx * 100 + 200 + m_idx)
            rr = measured_run(tb_m, duration_s, warmup_s, BASE_SEED + s_idx * 100 + 300 + m_idx, mode)
            obs_m = _trim(load_run(tb_m), warmup_s)
            dc = detect_drift(sim, obs_m, tolerances=tols)
            lat_only = bool(dc["latency_drifted"] and not dc["delivery_drifted"])
            mult_rows[key] = {
                "service_mult": mult,
                "implied_station_utilization": meta_m["implied_station_utilization"],
                "peak_cpu_p95": max((v for v in rr.get("cpu_p95", {}).values() if v is not None), default=None),
                "drifted": dc["drifted"],
                "delivery_drifted": dc["delivery_drifted"],
                "latency_drifted": dc["latency_drifted"],
                "latency_only_without_delivery_collapse": lat_only,
                "drifted_metrics": dc["drifted_metrics"],
                "median_p50_rel_err": dc["steady_state"]["metrics"]["latency_p50"]["median_rel_error"],
                "median_p95_rel_err": dc["steady_state"]["metrics"]["latency_p95"]["median_rel_error"],
                "median_deliv_rel_err": dc["steady_state"]["metrics"]["delivery_rate"]["median_rel_error"],
            }
            agg = agg_by_mult[key]
            agg["n_scenarios"] += 1
            agg["any_flagged"] += int(dc["drifted"])
            agg["delivery_flagged"] += int(dc["delivery_drifted"])
            agg["latency_flagged"] += int(dc["latency_drifted"])
            agg["latency_only_flagged"] += int(lat_only)
            print(
                f"[drift-sens] {name:24s} {key} (u={meta_m['implied_station_utilization']:.2f}) "
                f"any={dc['drifted']} deliv={dc['delivery_drifted']} lat={dc['latency_drifted']} "
                f"metrics={dc['drifted_metrics']}",
                flush=True,
            )

        per_scen[name] = {
            "calibrated_tolerances": tols,
            "heldout_nominal_fp": d_nom["drifted"],
            "multipliers": mult_rows,
        }

    return {
        "computed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.time() - t0, 2),
        "mode": mode,
        "duration_s": duration_s,
        "warmup_s": warmup_s,
        "margin": margin,
        "quantile": quantile,
        "aggregate_by_multiplier": agg_by_mult,
        "per_scenario": per_scen,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("tolerances-and-cis", "sensitivity", "all"))
    ap.add_argument("--mode", choices=("docker", "local"), default="docker")
    ap.add_argument("--duration", type=float, default=35.0)
    ap.add_argument("--warmup", type=float, default=5.0)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "drift_sensitivity_and_cis.json"
    combined: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    if args.cmd in ("tolerances-and-cis", "all"):
        da = json.loads((OUT_DIR / "drift_audit.json").read_text(encoding="utf-8"))
        de = json.loads((ROOT / "results" / "drift_calibrated_eval" / "results.json").read_text(encoding="utf-8"))
        combined["tolerances_and_scenario_cis"] = compute_scenario_level_summary(da, de)
        out_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
        print(json.dumps(combined["tolerances_and_scenario_cis"]["scenario_level_cis"], indent=2))
        print(json.dumps(combined["tolerances_and_scenario_cis"]["tolerance_ranges"], indent=2))

    if args.cmd in ("sensitivity", "all"):
        combined["sensitivity"] = run_sensitivity(
            mode=args.mode, duration_s=args.duration, warmup_s=args.warmup
        )
        out_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
