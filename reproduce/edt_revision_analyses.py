#!/usr/bin/env python3
"""
Post-hoc, exploratory analyses for the SoSyM revision (docs/research/edt-sosym/PEER_REVIEW.md).

None of these is part of either pre-registration. All run on saved artefacts; no Docker.

    python reproduce/edt_revision_analyses.py [--results-root PATH] [--only a1s1,a1s2,a2,a3,a5]

  a1s1  Structural infrastructure reference R_infra vs I_obs on Study 1 (8 scenarios).
  a1s2  R_infra vs the S2 simulator on Study 2's 14 scaled scenarios (simulated side only).
  a2    H2.2b stall-rule sensitivity: Study 1 infra stall Jaccard, old vs current rule.
  a3    Drift detection FP/TP split into delivery-family and latency-family flags.
  a5    Study 2 planned vs actual runs and machine time.

R_infra (closed form, from the shared deployment plan only): a crash of *target*
stalls exactly the publishing components ``_failed_with`` removes (the scope of
``stalled_in_trace``, which only sees publishers fall silent), and loses the deliveries
of their published topics plus every topic whose routers all fail, as a share of
the declared deliveries to surviving readers.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reproduce._fidelity import run_idyn_sim as _run_sim, trim_trace as _trim  # noqa: E402
from reproduce.fidelity_significance import _rho, load_arms, load_observed  # noqa: E402
from saag.core.graph_io import load_graph  # noqa: E402
from saag.testbed import study  # noqa: E402
from saag.testbed.collect import load_run  # noqa: E402
from saag.testbed.deployment import build_deployment  # noqa: E402
from saag.validation.fidelity import detect_drift, stalled_in_trace  # noqa: E402

logging.disable(logging.WARNING)

DEFAULT_RESULTS = Path("/home/onuralpyigit/Workspace/software-as-a-graph/results")
STUDY1_SCENARIOS = ("iot_smart_city", "healthcare", "hub_and_spoke", "microservices",
                    "telecom_ran", "realtime_gaming", "logistics_fleet", "atm")
S1_DURATION, S1_FAULT, S1_WARM = 60.0, 30.0, 5.0
LATENCY = {"latency_p50", "latency_p95"}


def jaccard(a: Set[str], b: Set[str]) -> float:
    return len(a & b) / len(a | b) if (a | b) else 1.0


def r_infra(plan: Mapping[str, Any], target: str) -> Dict[str, Any]:
    failed = set(study._failed_with(plan, target))
    subs = study.subscribers_of(plan)
    lost = total = 0.0
    for t, spec in plan["topics"].items():
        readers = [s for s in subs[t] if s not in failed]
        demand = spec["rate_hz"] * len(readers)
        total += demand
        routers = spec.get("routers") or []
        if routers and all(r in failed for r in routers):
            lost += demand
        else:
            pubs = spec["publishers"]
            lost += demand * (sum(p in failed for p in pubs) / len(pubs) if pubs else 0.0)
    # Same scope as stalled_in_trace: only components that publish can be seen to stall.
    stalled = {a for a in failed - {target} if plan["apps"].get(a, {}).get("publishes")}
    return {"impact": lost / total if total else 0.0, "stalled": stalled}


def _median(xs: List[Optional[float]]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


# ── A1 on Study 1 + A2 ───────────────────────────────────────────────────────

def study1_infra(res_root: Path, recompute_stalls: bool) -> Dict[str, Any]:
    out = res_root / "fidelity_study"
    arms = load_arms(out)
    rows: Dict[str, Any] = {}
    for name in STUDY1_SCENARIOS:
        src = ROOT / "data" / "scenarios" / f"{name}_system.json"
        plan = build_deployment(src, open_loop=True)
        apps = [n for n, d in load_graph(src).nodes(data=True) if d.get("type") == "Application"]
        targets = study.select_targets(plan, apps)
        observed = load_observed(out, name, "O-open")
        infra = [t for t in targets["brokers"] + targets["hosts"] if len(observed.get(t, {})) == 3]
        i_obs = {t: statistics.mean(observed[t][r]["i_obs"] for r in observed[t]) for t in infra}
        s2 = arms[(name, "O-open", "S2")]
        ref = {t: r_infra(plan, t) for t in infra}
        obs_old = {t: set(observed[t][0].get("stalled", [])) for t in infra}
        row: Dict[str, Any] = {
            "n_targets": len(infra),
            "n_brokers": sum(t in plan["brokers"] for t in infra),
            "broker_targets_with_empty_observed_stall": sum(
                1 for t in infra if t in plan["brokers"] and not obs_old[t]),
            "rho": {"S2": _rho({t: s2["impact"][t] for t in infra if t in s2["impact"]}, i_obs),
                    "R_infra": _rho({t: ref[t]["impact"] for t in infra}, i_obs)},
            "stall_J_old_rule": {
                "S2": statistics.mean(jaccard(s2["stalled"][t][0], obs_old[t]) for t in infra
                                      if s2["stalled"].get(t)),
                "R_infra": statistics.mean(jaccard(ref[t]["stalled"], obs_old[t]) for t in infra)},
        }
        hosts = [t for t in infra if t in plan["hosts"]]
        row["rho_hosts_only"] = {"S2": _rho({t: s2["impact"][t] for t in hosts if t in s2["impact"]},
                                            {t: i_obs[t] for t in hosts}),
                                 "R_infra": _rho({t: ref[t]["impact"] for t in hosts},
                                                 {t: i_obs[t] for t in hosts})}
        if recompute_stalls:           # A2: both sides under the current stalled_in_trace
            graph = load_graph(src)
            traces = out / "sweep" / "traces" / name
            obs_new, sim_new = {}, {}
            for t in infra:
                rec = observed[t][0]
                tr = study.load_archived(traces / rec["trace"], rec["start_unix"], rec["duration_s"])
                obs_new[t] = stalled_in_trace(tr, rec["fault_s"]) - {t}
                sim_new[t] = set(study.simulate_arm(graph, plan, "S2", t, S1_DURATION, S1_FAULT,
                                                    S1_WARM, seed=42)["stalled"])
            row["stall_J_current_rule"] = {
                "S2": statistics.mean(jaccard(sim_new[t], obs_new[t]) for t in infra),
                "R_infra": statistics.mean(jaccard(ref[t]["stalled"], obs_new[t]) for t in infra)}
        rows[name] = row
        print(f"[a1s1] {name}: {json.dumps(row, default=str)}", flush=True)
    return rows


# ── A1 on Study 2 (simulated side) ───────────────────────────────────────────

def study2_sim_vs_reference(res_root: Path) -> Dict[str, Any]:
    rows: Dict[str, Any] = {}
    for scaled in sorted((res_root / "fidelity_study_v2" / "scaled").glob("*.json")):
        name, kappa = scaled.stem.rsplit("_k", 1)
        kappa_f = float(kappa)
        graph = load_graph(scaled)
        plan = build_deployment(scaled, open_loop=True, qos_semantics="dds")
        dur, warm = 60.0 / kappa_f, 5.0 / kappa_f
        targets = sorted(plan["brokers"]) + sorted(plan["hosts"])
        sim, ref = {}, {}
        for t in targets:
            sim[t] = study.simulate_arm(graph, plan, "S2", t, dur, dur / 2.0, warm, seed=42)
            ref[t] = r_infra(plan, t)
        rows[name] = {
            "n_targets": len(targets),
            "n_brokers": len(plan["brokers"]),
            "broker_targets_with_empty_S2_stall": sum(1 for b in plan["brokers"] if not sim[b]["stalled"]),
            "rho_S2_vs_R_infra": _rho({t: sim[t]["impact"] for t in targets},
                                      {t: ref[t]["impact"] for t in targets}),
            "stall_J_S2_vs_R_infra": statistics.mean(
                jaccard(set(sim[t]["stalled"]), ref[t]["stalled"]) for t in targets),
        }
        print(f"[a1s2] {name}: {json.dumps(rows[name])}", flush=True)
    return rows


# ── A3 drift split ───────────────────────────────────────────────────────────

def _families(d: Mapping[str, Any]) -> Dict[str, bool]:
    m = set(d["drifted_metrics"])
    return {"any": bool(d["drifted"]), "latency": bool(m & LATENCY), "delivery": bool(m - LATENCY)}


def _rate(flags: List[Dict[str, bool]], key: str) -> Optional[float]:
    return sum(f[key] for f in flags) / len(flags) if flags else None


def drift_split(res_root: Path) -> Dict[str, Any]:
    fp: List[Dict[str, bool]] = []
    tp: List[Dict[str, bool]] = []
    detail: Dict[str, Any] = {"fp": {}, "tp": {}}
    # FP pool 1: Study 1 fault-free O-open baselines (5 per scenario, 60 s).
    s1 = res_root / "fidelity_study" / "sweep"
    for name in STUDY1_SCENARIOS:
        src = ROOT / "data" / "scenarios" / f"{name}_system.json"
        graph = load_graph(src)
        plan = build_deployment(src, open_loop=True, qos_semantics="dds")
        sim = _trim(_run_sim(graph, plan, S1_DURATION, seed=42), S1_WARM)
        for row in json.loads((s1 / f"baseline_{name}_O-open.json").read_text()).values():
            if not row.get("valid"):
                continue
            obs = _trim(study.load_archived(s1 / "traces" / name / row["trace"], row["start_unix"],
                                            row["duration_s"]), S1_WARM)
            f = _families(detect_drift(sim, obs))
            fp.append(f)
            detail["fp"].setdefault(f"study1/{name}", []).append(f)
    # FP and TP pools 2: calibration_drift_eval (40 s, 5 s warm-up), surviving last runs.
    cde = res_root / "calibration_drift_eval"
    for scen_dir in sorted(p for p in cde.iterdir() if p.is_dir()):
        from reproduce.calibration_drift_eval import resolve_scenario_path
        src = resolve_scenario_path(scen_dir.name)
        graph = load_graph(src)
        plan = build_deployment(src, open_loop=True, qos_semantics="dds")
        sim = _trim(_run_sim(graph, plan, 40.0, seed=42), 5.0)
        for kind, pool in (("tb_nominal", fp), ("tb_perturbed", tp)):
            if (scen_dir / kind / "telemetry").exists():
                f = _families(detect_drift(sim, _trim(load_run(scen_dir / kind), 5.0)))
                pool.append(f)
                detail["fp" if kind == "tb_nominal" else "tp"][f"drift_eval/{scen_dir.name}"] = [f]
    # TP pool 3: Study 2 perturbed evaluation runs vs uncalibrated S2 on the nominal plan.
    for scaled in sorted((res_root / "fidelity_study_v2" / "scaled").glob("*.json")):
        name, kappa = scaled.stem.rsplit("_k", 1)
        tb = res_root / "fidelity_study_v2" / name / "tb_perturbed"
        if not (tb / "telemetry").exists():
            continue
        k = float(kappa)
        graph = load_graph(scaled)
        plan = build_deployment(scaled, open_loop=True, qos_semantics="dds")
        sim = _trim(study.simulate_fault_free(graph, plan, "S2", 60.0 / k, seed=42), 5.0 / k)
        f = _families(detect_drift(sim, _trim(load_run(tb), 5.0 / k)))
        tp.append(f)
        detail["tp"][f"study2/{name}"] = [f]
    summary = {key: {"fp_rate": _rate(fp, key), "tp_rate": _rate(tp, key)}
               for key in ("any", "delivery", "latency")}
    summary["n_fp_runs"], summary["n_tp_runs"] = len(fp), len(tp)
    print(f"[a3] {json.dumps(summary)}", flush=True)
    return {"summary": summary, "detail": detail}


# ── A5 deviations ────────────────────────────────────────────────────────────

def study2_deviations(res_root: Path) -> Dict[str, Any]:
    summ = json.loads((res_root / "fidelity_study_v2" / "summary.json").read_text())
    scen = summ.get("scenarios", summ)
    rows = scen.values() if isinstance(scen, dict) else scen
    rows = [r for r in rows if isinstance(r, dict) and "wall_s" in r]
    reps = 3
    infra = sum(r.get("infra_n_targets", 0) for r in rows) * reps
    latency = sum(reps for r in rows)
    perturbed = 2 * len(rows)
    omission = 3 * len(rows)
    out = {"planned": {"runs": "300-360", "machine_hours": "5-7"},
           "actual": {"scenarios": len(rows), "machine_hours": sum(r["wall_s"] for r in rows) / 3600.0,
                      "runs": {"latency": latency, "infra": infra, "perturbed": perturbed,
                               "omission": omission, "total": latency + infra + perturbed + omission}},
           "not_executed": ["multi-scenario partition rediscovery lag (descriptive)",
                            "R7 drift TP/FP on H2.3 runs (descriptive)",
                            "S0 p95 attainment / share within tolerance (descriptive)",
                            "infra instrument check (arm N)",
                            "per-run trace archiving"]}
    print(f"[a5] {json.dumps(out)}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--only", default="a1s1,a1s2,a2,a3,a5")
    args = ap.parse_args()
    todo = set(args.only.split(","))
    dest = args.results_root / "edt_revision" / "analyses.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = json.loads(dest.read_text()) if dest.exists() else {}
    res["_note"] = "Post-hoc, exploratory; not part of either pre-registration."
    if todo & {"a1s1", "a2"}:
        res["a1_study1"] = study1_infra(args.results_root, recompute_stalls="a2" in todo)
        dest.write_text(json.dumps(res, indent=2, default=str))
    if "a1s2" in todo:
        res["a1_study2_sim"] = study2_sim_vs_reference(args.results_root)
        dest.write_text(json.dumps(res, indent=2, default=str))
    if "a3" in todo:
        res["a3_drift"] = drift_split(args.results_root)
        dest.write_text(json.dumps(res, indent=2, default=str))
    if "a5" in todo:
        res["a5_deviations"] = study2_deviations(args.results_root)
        dest.write_text(json.dumps(res, indent=2, default=str))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
