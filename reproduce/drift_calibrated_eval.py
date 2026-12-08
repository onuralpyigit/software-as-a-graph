#!/usr/bin/env python3
"""
Experiment E2: Out-of-sample evaluation of noise-calibrated R7 batch drift detection.

Addresses PEER_REVIEW.md M7 without fitting on the evaluation set:
  Part 1 (Archived Study 1 + Study 2 cross-validation, zero Docker cost):
    For each of Study 1's 8 scenarios (5 nominal O-open baselines each), calibrate
    per-metric tolerances on reps 0..2 and evaluate strictly out-of-sample on:
      - Held-out unperturbed baselines (reps 3..4 -> 16 runs) for FP rate.
      - Surviving Study 2 perturbed runs (8 runs) for TP rate.
  Part 2 (Fresh Docker held-out evaluation across 4 topologies):
    Across tiny_system, atm, realworld_autoware_ros2, realworld_edgex:
      - Calibrate tolerances on 3 nominal Docker baselines.
      - Evaluate FP on 3 disjoint held-out unperturbed Docker runs.
      - Evaluate TP on 2 disjoint drift regimes (2 reps each):
          (a) rate + service-time shift (+50%/-35% on 40% of topics + 2x busiest-host service),
          (b) latency-only shift (3x busiest-host service time, ZERO rate change).

Usage:
    python3 reproduce/drift_calibrated_eval.py --mode docker
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reproduce._fidelity import (  # noqa: E402
    perturb_plan,
    resolve_scenario_path,
    run_idyn_sim as _run_sim,
    trim_trace as _trim,
)
from saag.core.graph_io import load_graph  # noqa: E402
from saag.testbed import orchestrate, study  # noqa: E402
from saag.testbed.collect import load_run  # noqa: E402
from saag.testbed.compose import write_testbed  # noqa: E402
from saag.testbed.deployment import build_deployment  # noqa: E402
from saag.validation.fidelity import calibrate_tolerances, detect_drift  # noqa: E402

logging.disable(logging.WARNING)

STUDY1_SCENARIOS = (
    "iot_smart_city",
    "healthcare",
    "hub_and_spoke",
    "microservices",
    "telecom_ran",
    "realtime_gaming",
    "logistics_fleet",
    "atm",
)
DOCKER_SCENARIOS = (
    "tiny_system",
    "atm",
    "realworld_autoware_ros2",
    "realworld_edgex",
)
BASE_SEED = 20261201


def _latency_only_perturb(plan: Mapping[str, Any], service_mult: float = 3.0) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Scale service_mean_s on ALL subscribing apps on the two busiest hosts (zero rate change)."""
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
    return out, {"target_hosts": target_hosts, "shifted_apps": shifted_apps, "service_mult": service_mult}


def part1_study1_cv(results_root: Path, margin: float, quantile: float) -> Dict[str, Any]:
    s1 = results_root / "fidelity_study" / "sweep"
    s2 = results_root / "fidelity_study_v2"
    per_scen: Dict[str, Any] = {}
    fp_def, fp_cal, fp_deliv, fp_lat = [], [], [], []
    tp_def, tp_cal, tp_deliv, tp_lat = [], [], [], []

    for name in STUDY1_SCENARIOS:
        src = ROOT / "data" / "scenarios" / f"{name}_system.json"
        graph = load_graph(src)
        plan = build_deployment(src, open_loop=True, qos_semantics="dds")
        sim = _trim(_run_sim(graph, plan, 60.0, seed=42), 5.0)
        rows = sorted(
            json.loads((s1 / f"baseline_{name}_O-open.json").read_text()).items(),
            key=lambda kv: int(kv[0]),
        )
        traces = [
            _trim(study.load_archived(s1 / "traces" / name / r["trace"], r["start_unix"], r["duration_s"]), 5.0)
            for _, r in rows if r.get("valid")
        ]
        train_tr, test_tr = traces[:3], traces[3:]
        tols = calibrate_tolerances(sim, train_tr, margin=margin, quantile=quantile)

        scen_fp_cal = []
        for tr in test_tr:
            d0 = detect_drift(sim, tr)
            dc = detect_drift(sim, tr, tolerances=tols)
            fp_def.append(d0["drifted"])
            fp_cal.append(dc["drifted"])
            fp_deliv.append(dc["delivery_drifted"])
            fp_lat.append(dc["latency_drifted"])
            scen_fp_cal.append(dc["drifted"])

        # Surviving Study 2 perturbed trace for this scenario
        tb_pert = s2 / name / "tb_perturbed"
        pert_flag_cal = None
        if (tb_pert / "telemetry").exists():
            obs_p = _trim(load_run(tb_pert), 5.0)
            d0 = detect_drift(sim, obs_p)
            dc = detect_drift(sim, obs_p, tolerances=tols)
            tp_def.append(d0["drifted"])
            tp_cal.append(dc["drifted"])
            tp_deliv.append(dc["delivery_drifted"])
            tp_lat.append(dc["latency_drifted"])
            pert_flag_cal = dc["drifted"]

        per_scen[name] = {
            "calibrated_tolerances": tols,
            "heldout_fp_flags": scen_fp_cal,
            "study2_perturbed_tp_flag": pert_flag_cal,
        }

    def _r(xs: List[bool]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    return {
        "n_heldout_unperturbed": len(fp_cal),
        "n_perturbed": len(tp_cal),
        "default_tolerances": {"fp_rate": _r(fp_def), "tp_rate": _r(tp_def)},
        "calibrated_tolerances": {
            "fp_rate": _r(fp_cal),
            "fp_delivery_rate": _r(fp_deliv),
            "fp_latency_rate": _r(fp_lat),
            "tp_rate": _r(tp_cal),
            "tp_delivery_rate": _r(tp_deliv),
            "tp_latency_rate": _r(tp_lat),
        },
        "per_scenario": per_scen,
    }


def part2_fresh_docker(
    mode: str, duration_s: float, warmup_s: float, margin: float, quantile: float, out_dir: Path
) -> Dict[str, Any]:
    per_scen: Dict[str, Any] = {}
    agg = {
        "fp_default": [], "fp_cal": [], "fp_cal_deliv": [], "fp_cal_lat": [],
        "tp_rate_default": [], "tp_rate_cal": [], "tp_rate_deliv": [], "tp_rate_lat": [],
        "tp_latonly_default": [], "tp_latonly_cal": [], "tp_latonly_deliv": [], "tp_latonly_lat": [],
    }

    for name in DOCKER_SCENARIOS:
        src = resolve_scenario_path(name)
        graph = load_graph(src)
        plan_nom = build_deployment(src, open_loop=True, qos_semantics="dds")
        plan_nom["source_scenario"] = str(src)
        plan_rate, _ = perturb_plan(plan_nom)
        plan_lat, lat_meta = _latency_only_perturb(plan_nom, service_mult=3.0)

        wdir = out_dir / name
        tb_nom = write_testbed(plan_nom, wdir / "tb_nominal", duration_s, seed=BASE_SEED)
        tb_rate = write_testbed(plan_rate, wdir / "tb_rate_shift", duration_s, seed=BASE_SEED + 1)
        tb_lat = write_testbed(plan_lat, wdir / "tb_lat_only", duration_s, seed=BASE_SEED + 2)
        sim = _trim(_run_sim(graph, plan_nom, duration_s, seed=42), warmup_s)

        # 1. Calibrate tolerances on 3 nominal baseline runs
        cal_traces = []
        for r in range(3):
            orchestrate.run(tb_nom, duration_s, [], mode=mode, seed=BASE_SEED + 10 + r)
            cal_traces.append(_trim(load_run(tb_nom), warmup_s))
        tols = calibrate_tolerances(sim, cal_traces, margin=margin, quantile=quantile)

        # 2. Disjoint held-out unperturbed runs (3 reps)
        s_fp = []
        for r in range(3):
            orchestrate.run(tb_nom, duration_s, [], mode=mode, seed=BASE_SEED + 100 + r)
            obs = _trim(load_run(tb_nom), warmup_s)
            d0 = detect_drift(sim, obs)
            dc = detect_drift(sim, obs, tolerances=tols)
            agg["fp_default"].append(d0["drifted"])
            agg["fp_cal"].append(dc["drifted"])
            agg["fp_cal_deliv"].append(dc["delivery_drifted"])
            agg["fp_cal_lat"].append(dc["latency_drifted"])
            s_fp.append({"default": d0["drifted"], "calibrated": dc["drifted"], "metrics": dc["drifted_metrics"]})

        # 3. Rate + service-time drift (2 reps)
        s_tp_rate = []
        for r in range(2):
            orchestrate.run(tb_rate, duration_s, [], mode=mode, seed=BASE_SEED + 200 + r)
            obs = _trim(load_run(tb_rate), warmup_s)
            d0 = detect_drift(sim, obs)
            dc = detect_drift(sim, obs, tolerances=tols)
            agg["tp_rate_default"].append(d0["drifted"])
            agg["tp_rate_cal"].append(dc["drifted"])
            agg["tp_rate_deliv"].append(dc["delivery_drifted"])
            agg["tp_rate_lat"].append(dc["latency_drifted"])
            s_tp_rate.append({"default": d0["drifted"], "calibrated": dc["drifted"], "metrics": dc["drifted_metrics"]})

        # 4. Latency-only drift: 3x service time on top-2 hosts, ZERO rate shift (2 reps)
        s_tp_lat = []
        for r in range(2):
            orchestrate.run(tb_lat, duration_s, [], mode=mode, seed=BASE_SEED + 300 + r)
            obs = _trim(load_run(tb_lat), warmup_s)
            d0 = detect_drift(sim, obs)
            dc = detect_drift(sim, obs, tolerances=tols)
            agg["tp_latonly_default"].append(d0["drifted"])
            agg["tp_latonly_cal"].append(dc["drifted"])
            agg["tp_latonly_deliv"].append(dc["delivery_drifted"])
            agg["tp_latonly_lat"].append(dc["latency_drifted"])
            s_tp_lat.append({"default": d0["drifted"], "calibrated": dc["drifted"], "metrics": dc["drifted_metrics"]})

        per_scen[name] = {
            "calibrated_tolerances": tols,
            "latency_only_meta": lat_meta,
            "heldout_unperturbed": s_fp,
            "rate_plus_service_drift": s_tp_rate,
            "latency_only_drift": s_tp_lat,
        }
        print(
            f"[E2 docker] {name}: tols(p50={tols['latency_p50']}, p95={tols['latency_p95']}) | "
            f"FP={sum(x['calibrated'] for x in s_fp)}/{len(s_fp)} | "
            f"TP_rate={sum(x['calibrated'] for x in s_tp_rate)}/{len(s_tp_rate)} | "
            f"TP_latOnly={sum(x['calibrated'] for x in s_tp_lat)}/{len(s_tp_lat)}",
            flush=True,
        )

    def _r(xs: List[bool]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    return {
        "n_heldout_unperturbed": len(agg["fp_cal"]),
        "n_rate_shift": len(agg["tp_rate_cal"]),
        "n_latency_only": len(agg["tp_latonly_cal"]),
        "rates": {k: _r(v) for k, v in agg.items()},
        "per_scenario": per_scen,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("docker", "local"), default="docker")
    ap.add_argument("--duration", type=float, default=35.0)
    ap.add_argument("--warmup", type=float, default=5.0)
    ap.add_argument("--margin", type=float, default=1.25)
    ap.add_argument("--quantile", type=float, default=0.85)
    ap.add_argument("--output", type=Path, default=ROOT / "results" / "drift_calibrated_eval")
    args = ap.parse_args()

    t0 = time.time()
    args.output.mkdir(parents=True, exist_ok=True)
    p1 = part1_study1_cv(ROOT / "results", margin=args.margin, quantile=args.quantile)
    print(f"[E2 Part 1 Study1-CV] {json.dumps(p1['calibrated_tolerances'])} (default: {p1['default_tolerances']})", flush=True)
    p2 = part2_fresh_docker(args.mode, args.duration, args.warmup, args.margin, args.quantile, args.output)

    out = {
        "wall_s": round(time.time() - t0, 2),
        "margin": args.margin,
        "quantile": args.quantile,
        "part1_study1_cv": p1,
        "part2_fresh_docker": p2,
    }
    out_file = args.output / "results.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"Saved E2 results to {out_file} (wall={out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
