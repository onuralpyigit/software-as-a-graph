#!/usr/bin/env python3
"""
SoSyM R2 Peer-Review Response Analyses & Targeted Docker Controls.

Implements five reproducible analyses addressing Major Comments M1, M3, and M4:
  1. `diagnose-h21-regressions` (Zero Docker, M1a):
     Loads sealed H2.1-rep archived traces and compares signed per-topic latency bias
     across S0, S1, S2_brokers, and S2_full split by broker-routed vs. direct topics,
     diagnosing why `healthcare` and `iot_smart_city` worsened under S2.
  2. `c1-vs-observed` (Zero Docker, M3b):
     Evaluates C1's graph simulators (I* and I_comp) and derived dependency view
     (G_an weighted in-degree / PageRank) against Study 1's archived observed
     counterpart crash impacts across all 8 scenarios, alongside I_dyn (S2) and
     closed-form R / R_infra.
  3. `baseline-relative-drift` (Zero Docker, M4b):
     Evaluates `calibrate_baseline_relative_tolerances` and
     `detect_baseline_relative_drift` on Study 1 CV (n=8 archived baselines +
     re-executed H2.3 traces) and compares calibrated latency tolerances & recall
     against raw simulator-vs-observed `calibrate_tolerances`.
  4. `brokerless-dds-control` (Docker, M1b):
     Strips Broker vertices and ROUTES edges from 4 representative topologies
     (`atm`, `healthcare`, `iot_smart_city`, `realworld_edgex`) and runs pure
     peer-to-peer native Cyclone DDS (3 reps each under `sleep` and 1-core `cpu`
     modes), comparing S0, S1, and S2_full without M2S synthetic broker relays.
  5. `drift-dose-high-tol` (Docker, M4a):
     Extends the 1.25x--3.00x pure service-slowdown dose-response sweep (zero rate
     shift) to the two highest-tolerance topologies (`microservices` 104.8% and
     `healthcare` 99.4%), archiving all 3 nominal baselines + held-out nominal +
     5 slowdown runs, and compares raw vs. baseline-relative drift across all 6
     dose-response topologies.

Usage:
    python3 reproduce/sosym_r2_analyses.py zero-docker
    python3 reproduce/sosym_r2_analyses.py brokerless-dds-control --mode docker
    python3 reproduce/sosym_r2_analyses.py drift-dose-high-tol --mode docker
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reproduce._fidelity import (  # noqa: E402
    archive_telemetry,
    measured_run,
    resolve_scenario_path,
    run_idyn_sim as _run_sim,
    trim_trace as _trim,
)
from reproduce._stats import clopper_pearson_ci, exact_wilcoxon, hodges_lehmann_ci  # noqa: E402
from reproduce.drift_sensitivity_and_cis import MULTIPLIERS, _service_slowdown_plan  # noqa: E402
from reproduce.edt_revision_analyses import r_infra  # noqa: E402
from reproduce.fidelity_significance import _rho, load_arms, load_observed  # noqa: E402
from reproduce.h2_1_ablation_and_cpu_control import ABLATION_ARMS, _sim_arm  # noqa: E402
from saag.core.graph_io import load_graph  # noqa: E402
from saag.infrastructure.memory_repo import MemoryRepository  # noqa: E402
from saag.simulation.failure_simulator import FailureSimulator  # noqa: E402
from saag.simulation.fault_injector import FaultInjector  # noqa: E402
from saag.simulation.graph import SimulationGraph  # noqa: E402
from saag.simulation.message_flow_simulator import MessageFlowSimulator  # noqa: E402
from saag.simulation.models import FailureMode, FailureScenario  # noqa: E402
from saag.testbed import study  # noqa: E402
from saag.testbed.collect import load_run  # noqa: E402
from saag.testbed.compose import write_testbed  # noqa: E402
from saag.testbed.deployment import build_deployment  # noqa: E402
from saag.validation.fidelity import (  # noqa: E402
    calibrate_baseline_relative_tolerances,
    calibrate_tolerances,
    compare_steady_state,
    detect_baseline_relative_drift,
    detect_drift,
    summarize,
)

logging.disable(logging.WARNING)

OUT_DIR = ROOT / "results" / "sosym_r2_analyses"
H21_DIR = ROOT / "results" / "h2_1_faithful_replication"
STUDY1_DIR = ROOT / "results" / "fidelity_study"
CONTROLS_DIR = ROOT / "results" / "fidelity_controls_and_audits"

STUDY1_SCENARIOS: Tuple[str, ...] = (
    "iot_smart_city",
    "healthcare",
    "hub_and_spoke",
    "microservices",
    "telecom_ran",
    "realtime_gaming",
    "logistics_fleet",
    "atm",
)
BROKERLESS_SCENARIOS: Tuple[str, ...] = (
    "atm",
    "healthcare",
    "iot_smart_city",
    "realworld_edgex",
)
HIGH_TOL_SCENARIOS: Tuple[str, ...] = (
    "microservices",
    "healthcare",
)
SIM_SEEDS: Tuple[int, ...] = study.SIM_SEEDS


def _frac(k: int, n: int) -> Dict[str, Any]:
    lo, hi = clopper_pearson_ci(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else 0.0, "cp_95_ci": [lo, hi]}


def _load_h21_obs_traces(scenario: str) -> List[Any]:
    manifest = json.loads((H21_DIR / "manifest.json").read_text())
    traces = []
    for rec in manifest["completed"].values():
        if rec["scenario"] == scenario and rec.get("valid", True):
            tpath = H21_DIR / rec["trace_rel"]
            tr = study.load_archived(tpath, rec["start_unix"], rec["duration_s"])
            traces.append(_trim(tr, rec.get("warmup_s", 5.0)))
    return traces


# ── 1. Diagnose H2.1-rep S2 Regressions (M1a, Zero Docker) ──────────────────

def cmd_diagnose_h21_regressions() -> Dict[str, Any]:
    t0 = time.time()
    manifest = json.loads((H21_DIR / "manifest.json").read_text())
    by_scen: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in manifest["completed"].values():
        if rec.get("valid", True):
            by_scen[rec["scenario"]].append(rec)

    per_scenario: Dict[str, Any] = {}
    for scen in sorted(by_scen):
        src = resolve_scenario_path(scen)
        graph = load_graph(src)
        plan = build_deployment(src, open_loop=True, qos_semantics="dds")
        recs = by_scen[scen]
        dur = float(recs[0]["duration_s"])
        warm = float(recs[0].get("warmup_s", 5.0))

        # Observed per-topic median p50 across the 3 archived reps
        obs_by_topic: Dict[str, List[float]] = defaultdict(list)
        for rec in recs:
            tr = _trim(study.load_archived(H21_DIR / rec["trace_rel"], rec["start_unix"], dur), warm)
            s = summarize(tr)
            for t, v in s["latency_p50"].items():
                if v is not None:
                    obs_by_topic[t].append(float(v))
        obs_med = {t: statistics.median(vs) for t, vs in obs_by_topic.items() if vs}

        routed_topics = {t for t, sp in plan["topics"].items() if sp.get("routers")}
        direct_topics = {t for t, sp in plan["topics"].items() if not sp.get("routers")}

        arm_diag: Dict[str, Any] = {}
        for arm in ("S0", "S1", "S2_brokers", "S2_full"):
            sim_by_topic: Dict[str, List[float]] = defaultdict(list)
            for seed in SIM_SEEDS:
                tr_s = _trim(_sim_arm(graph, plan, arm, dur, seed), warm)
                ss = summarize(tr_s)
                for t, v in ss["latency_p50"].items():
                    if v is not None:
                        sim_by_topic[t].append(float(v))
            sim_med = {t: statistics.median(vs) for t, vs in sim_by_topic.items() if vs}

            def _group_stats(tset: set) -> Dict[str, Any]:
                common = sorted(tset & set(obs_med) & set(sim_med))
                if not common:
                    return {"n": 0}
                signed = [(sim_med[t] - obs_med[t]) / obs_med[t] for t in common if obs_med[t] > 0]
                abs_e = [abs(x) for x in signed]
                sim_ms = [sim_med[t] for t in common]
                obs_ms = [obs_med[t] for t in common]
                n_over = sum(1 for x in signed if x > 0)
                return {
                    "n": len(signed),
                    "med_signed_bias": round(statistics.median(signed), 4),
                    "med_abs_err": round(statistics.median(abs_e), 4),
                    "med_sim_ms": round(statistics.median(sim_ms), 2),
                    "med_obs_ms": round(statistics.median(obs_ms), 2),
                    "frac_overpredict": round(n_over / len(signed), 3),
                }

            arm_diag[arm] = {
                "all": _group_stats(set(plan["topics"])),
                "routed": _group_stats(routed_topics),
                "direct": _group_stats(direct_topics),
            }

        # Service time & broker stats from deployment plan
        broker_st = [float(b.get("service_mean_s", 0.0)) * 1000.0 for b in plan.get("brokers", {}).values()]
        app_st = [float(a.get("service_mean_s", 0.0)) * 1000.0 for a in plan.get("apps", {}).values() if a.get("service_mean_s")]
        per_scenario[scen] = {
            "n_topics": len(plan["topics"]),
            "n_routed": len(routed_topics),
            "n_direct": len(direct_topics),
            "n_brokers": len(plan.get("brokers", {})),
            "med_broker_service_ms": round(statistics.median(broker_st), 2) if broker_st else 0.0,
            "med_app_service_ms": round(statistics.median(app_st), 2) if app_st else 0.0,
            "arms": arm_diag,
        }

    out = {
        "computed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.time() - t0, 2),
        "per_scenario": per_scenario,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "h21_regression_diagnosis.json").write_text(json.dumps(out, indent=2))
    print(f"[diagnose-h21] Saved {OUT_DIR / 'h21_regression_diagnosis.json'} ({out['wall_s']}s)")
    for k in ("healthcare", "iot_smart_city", "atm", "realworld_edgex"):
        r = per_scenario[k]
        print(
            f"  {k:18s} routed={r['n_routed']}/{r['n_topics']} brk_st={r['med_broker_service_ms']:.1f}ms "
            f"S0_bias={r['arms']['S0']['routed'].get('med_signed_bias')} "
            f"S2b_bias={r['arms']['S2_brokers']['routed'].get('med_signed_bias')} "
            f"S2f_bias={r['arms']['S2_full']['routed'].get('med_signed_bias')} "
            f"(S0_abs={r['arms']['S0']['all']['med_abs_err']}, S2f_abs={r['arms']['S2_full']['all']['med_abs_err']})"
        )
    return out


# ── 2. C1 Graph Simulators & G_an vs Study 1 Observed Crashes (M3b, Zero Docker) ─

def _r_pub(plan: Mapping[str, Any], app: str) -> float:
    subs = study.subscribers_of(plan)
    tot = 0.0
    for t, spec in plan["topics"].items():
        pubs = spec.get("publishers") or []
        if app in pubs:
            readers = [s for s in subs[t] if s != app]
            tot += (float(spec["rate_hz"]) / len(pubs)) * len(readers)
    return tot


def cmd_c1_vs_observed() -> Dict[str, Any]:
    t0 = time.time()
    arms = load_arms(STUDY1_DIR)
    per_scenario: Dict[str, Any] = {}

    for name in STUDY1_SCENARIOS:
        src = ROOT / "data" / "scenarios" / f"{name}_system.json"
        raw_json = json.loads(src.read_text())
        graph = load_graph(src)
        plan = build_deployment(src, open_loop=True)
        apps = [n for n, d in graph.nodes(data=True) if d.get("type") == "Application"]
        targets = study.select_targets(plan, apps)
        observed = load_observed(STUDY1_DIR, name, "O-open")

        # 1) Derived G_an (MemoryRepository Rules 1-7)
        repo = MemoryRepository()
        repo.save_graph(raw_json, clear=True)
        repo.derive_dependencies()
        g_an = nx.DiGraph()
        for rel in repo.data["relationships"].get("depends_on", []):
            u = rel.get("from") or rel.get("source")
            v = rel.get("to") or rel.get("target")
            w = float(rel.get("weight", 0.01))
            if u and v:
                if g_an.has_edge(u, v):
                    g_an[u][v]["weight"] = max(g_an[u][v]["weight"], w)
                else:
                    g_an.add_edge(u, v, weight=w)
        # In-degree over DEPENDS_ON: components with many/heavy dependents (u -> v means u depends on v)
        gan_indeg: Dict[str, float] = {n: 0.0 for n in graph.nodes}
        for u, v, d in g_an.edges(data=True):
            gan_indeg[v] = gan_indeg.get(v, 0.0) + float(d.get("weight", 0.0))
        gan_pr = nx.pagerank(g_an, weight="weight") if g_an.number_of_edges() else {}

        # 2) I* (FaultInjector, 5 seeds) on Applications + Brokers
        fi = FaultInjector(graph, seeds=list(SIM_SEEDS), replica_aware=True)
        fi_res = fi.run(node_types=["Application", "Broker"])
        recs_iter = fi_res.records.values() if isinstance(fi_res.records, dict) else fi_res.records
        istar_scores = {r.node_id: float(r.impact_score) for r in recs_iter}

        # 3) I_comp (FailureSimulator) on all observed targets (Apps, Brokers, Nodes)
        gdata = repo.get_graph_data(include_raw=True)
        sim_g = SimulationGraph(gdata)
        fsim = FailureSimulator(sim_g, replica_aware=True)
        icomp_comp: Dict[str, float] = {}
        icomp_tput: Dict[str, float] = {}
        all_target_ids = sorted(set(targets["publishers"] + targets["brokers"] + targets["hosts"]))
        for tid in all_target_ids:
            if tid in sim_g.components:
                res = fsim.simulate(FailureScenario(target_ids=[tid], failure_mode=FailureMode.CRASH))
                icomp_comp[tid] = float(res.impact.composite_impact)
                icomp_tput[tid] = float(res.impact.throughput_loss)

        s2 = arms[(name, "O-open", "S2")]

        # Publisher targets with 3 observed reps
        pub_targets = [t for t in targets["publishers"] if len(observed.get(t, {})) == 3]
        pub_obs = {t: statistics.mean(observed[t][r]["i_obs"] for r in observed[t]) for t in pub_targets}
        pub_r = {t: _r_pub(plan, t) for t in pub_targets}

        # Infrastructure targets (brokers + hosts) with 3 observed reps
        infra_targets = [t for t in targets["brokers"] + targets["hosts"] if len(observed.get(t, {})) == 3]
        infra_obs = {t: statistics.mean(observed[t][r]["i_obs"] for r in observed[t]) for t in infra_targets}
        infra_r = {t: r_infra(plan, t)["impact"] for t in infra_targets}

        def _safe_rho(pred: Mapping[str, float], obs: Mapping[str, float]) -> Optional[float]:
            common = [k for k in obs if k in pred]
            if len(common) < 3:
                return None
            r = _rho({k: pred[k] for k in common}, {k: obs[k] for k in common})
            return round(float(r), 4) if r is not None and math.isfinite(r) else None

        per_scenario[name] = {
            "n_pub": len(pub_targets),
            "n_infra": len(infra_targets),
            "pub_rho": {
                "I_star": _safe_rho(istar_scores, pub_obs),
                "I_comp_composite": _safe_rho(icomp_comp, pub_obs),
                "I_comp_throughput": _safe_rho(icomp_tput, pub_obs),
                "G_an_weighted_indeg": _safe_rho(gan_indeg, pub_obs),
                "G_an_pagerank": _safe_rho(gan_pr, pub_obs),
                "I_dyn_S2": _safe_rho(s2["impact"], pub_obs),
                "R_closed_form": _safe_rho(pub_r, pub_obs),
            },
            "infra_rho": {
                "I_comp_composite": _safe_rho(icomp_comp, infra_obs),
                "I_comp_throughput": _safe_rho(icomp_tput, infra_obs),
                "G_an_weighted_indeg": _safe_rho(gan_indeg, infra_obs),
                "G_an_pagerank": _safe_rho(gan_pr, infra_obs),
                "I_dyn_S2": _safe_rho(s2["impact"], infra_obs),
                "R_infra_closed_form": _safe_rho(infra_r, infra_obs),
            },
        }

    def _med_summary(block: str) -> Dict[str, Optional[float]]:
        keys = list(next(iter(per_scenario.values()))[block].keys())
        meds = {}
        for k in keys:
            vals = [per_scenario[s][block][k] for s in STUDY1_SCENARIOS if per_scenario[s][block][k] is not None]
            meds[k] = round(statistics.median(vals), 4) if vals else None
        return meds

    out = {
        "computed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.time() - t0, 2),
        "medians": {
            "pub_rho": _med_summary("pub_rho"),
            "infra_rho": _med_summary("infra_rho"),
        },
        "per_scenario": per_scenario,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "c1_vs_observed.json").write_text(json.dumps(out, indent=2))
    print(f"[c1-vs-observed] Saved {OUT_DIR / 'c1_vs_observed.json'} ({out['wall_s']}s)")
    print("  Pub medians  :", out["medians"]["pub_rho"])
    print("  Infra medians:", out["medians"]["infra_rho"])
    return out


# ── 3. Baseline-Relative Drift on Study 1 CV (M4b, Zero Docker) ──────────────

def cmd_baseline_relative_drift() -> Dict[str, Any]:
    t0 = time.time()
    audit_json = json.loads((CONTROLS_DIR / "drift_audit.json").read_text())
    per_scen: Dict[str, Any] = {}

    for name in STUDY1_SCENARIOS:
        src = resolve_scenario_path(name)
        graph = load_graph(src)
        plan = build_deployment(src, open_loop=True, qos_semantics="dds")
        sim = _trim(_run_sim(graph, plan, 60.0, seed=42), 5.0)

        tdir = STUDY1_DIR / "sweep" / "traces" / name
        # Study 1 archived baselines: reps 0, 1, 2 for calibration; reps 3, 4 held-out FP
        # Extract start_unix / duration from study1 sweep metadata or trace timestamps
        def _load_gz(p: Path, dur: float = 60.0, warm: float = 5.0) -> Any:
            import gzip
            recs = []
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        recs.append(json.loads(line))
            t_min = min(float(r["time_unix_s"]) for r in recs) if recs else 0.0
            for r in recs:
                r["time_unix_s"] = float(r["time_unix_s"]) - t_min
            from saag.simulation.calibration import TelemetryTrace
            return _trim(TelemetryTrace.from_records(recs, start_s=0.0, end_s=dur), warm)

        cal_traces = [_load_gz(tdir / f"baseline_O-open_{r}.jsonl.gz", 60.0, 5.0) for r in (0, 1, 2)]
        eval_nom = [_load_gz(tdir / f"baseline_O-open_{r}.jsonl.gz", 60.0, 5.0) for r in (3, 4)]

        # Re-executed H2.3 perturbed trace (35s run, 5s warmup)
        pert_path = CONTROLS_DIR / "drift_h23_followup" / "traces" / f"{name}_h23_pert.jsonl.gz"
        pert_meta = audit_json["per_scenario"][name]
        pert_dur = float(pert_meta.get("followup_h23_duration_s", 35.0))
        eval_pert = _load_gz(pert_path, pert_dur, 5.0)

        raw_tol = calibrate_tolerances(sim, cal_traces, margin=1.25, quantile=0.85)
        rel_tol = calibrate_baseline_relative_tolerances(cal_traces, margin=1.25, quantile=0.85)

        raw_fp = [detect_drift(sim, tr, tolerances=raw_tol)["drifted"] for tr in eval_nom]
        rel_fp = [detect_baseline_relative_drift(cal_traces, tr, tolerances=rel_tol)["drifted"] for tr in eval_nom]

        raw_tp_res = detect_drift(sim, eval_pert, tolerances=raw_tol)
        rel_tp_res = detect_baseline_relative_drift(cal_traces, eval_pert, tolerances=rel_tol)

        per_scen[name] = {
            "raw_tolerances": raw_tol,
            "rel_tolerances": rel_tol,
            "raw_fp_any": any(raw_fp),
            "rel_fp_any": any(rel_fp),
            "raw_h23_tp": bool(raw_tp_res["drifted"]),
            "raw_h23_lat_tp": bool(raw_tp_res["latency_drifted"]),
            "rel_h23_tp": bool(rel_tp_res["drifted"]),
            "rel_h23_lat_tp": bool(rel_tp_res["latency_drifted"]),
            "rel_h23_metrics": rel_tp_res["drifted_metrics"],
        }

    n = len(STUDY1_SCENARIOS)
    raw_p50 = [per_scen[s]["raw_tolerances"]["latency_p50"] for s in STUDY1_SCENARIOS]
    rel_p50 = [per_scen[s]["rel_tolerances"]["latency_p50"] for s in STUDY1_SCENARIOS]
    rel_p95 = [per_scen[s]["rel_tolerances"]["latency_p95"] for s in STUDY1_SCENARIOS]

    summary = {
        "raw_p50_tol_range": [min(raw_p50), round(statistics.median(raw_p50), 4), max(raw_p50)],
        "rel_p50_tol_range": [min(rel_p50), round(statistics.median(rel_p50), 4), max(rel_p50)],
        "rel_p95_tol_range": [min(rel_p95), round(statistics.median(rel_p95), 4), max(rel_p95)],
        "raw_fp": _frac(sum(1 for s in per_scen.values() if s["raw_fp_any"]), n),
        "rel_fp": _frac(sum(1 for s in per_scen.values() if s["rel_fp_any"]), n),
        "raw_h23_tp": _frac(sum(1 for s in per_scen.values() if s["raw_h23_tp"]), n),
        "raw_h23_lat_tp": _frac(sum(1 for s in per_scen.values() if s["raw_h23_lat_tp"]), n),
        "rel_h23_tp": _frac(sum(1 for s in per_scen.values() if s["rel_h23_tp"]), n),
        "rel_h23_lat_tp": _frac(sum(1 for s in per_scen.values() if s["rel_h23_lat_tp"]), n),
    }

    out = {
        "computed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.time() - t0, 2),
        "study1_cv_n8_summary": summary,
        "per_scenario": per_scen,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "baseline_relative_drift_study1.json").write_text(json.dumps(out, indent=2))
    print(f"[baseline-relative-drift] Saved ({out['wall_s']}s)")
    print("  Study 1 CV (n=8):", json.dumps(summary, indent=2))
    return out


# ── 4. Brokerless Native Cyclone DDS Control (M1b, Docker) ──────────────────

def _make_brokerless_scenario(src_path: Path, dst_path: Path) -> None:
    """Strip all Broker vertices and broker-incident edges so topics run peer-to-peer."""
    data = json.loads(src_path.read_text())
    broker_ids = {b["id"] for b in data.get("brokers", [])}
    data["brokers"] = []
    rels = data.get("relationships", {})
    rels["routes"] = []
    if "runs_on" in rels:
        rels["runs_on"] = [r for r in rels["runs_on"] if r.get("from") not in broker_ids]
    data["relationships"] = rels
    dst_path.write_text(json.dumps(data, indent=2))


def cmd_brokerless_dds_control(mode: str = "docker", duration_s: float = 35.0, warmup_s: float = 5.0, reps: int = 3) -> Dict[str, Any]:
    t0 = time.time()
    work_root = OUT_DIR / "brokerless_dds_control"
    work_root.mkdir(parents=True, exist_ok=True)
    per_scenario: Dict[str, Any] = {}

    for s_idx, name in enumerate(BROKERLESS_SCENARIOS):
        src = resolve_scenario_path(name)
        brk_json = work_root / f"{name}_brokerless.json"
        _make_brokerless_scenario(src, brk_json)
        graph = load_graph(brk_json)

        scen_modes: Dict[str, Any] = {}
        for work_mode in ("sleep", "cpu"):
            if work_mode == "sleep":
                plan = build_deployment(brk_json, open_loop=True, qos_semantics="dds")
                plan["source_scenario"] = str(brk_json)
                plan["service_work"] = "sleep"
                sim_graph = graph
            else:
                # 1-core CPU-capped peer-to-peer control (matching Table 5b utilization scaling)
                plan = build_deployment(brk_json, open_loop=True, qos_semantics="dds")
                max_res = max(len(h.get("apps", [])) for h in plan["hosts"].values())
                target_u = round(min(0.65, 0.75 / max(1, max_res)), 4)
                plan = build_deployment(brk_json, open_loop=True, qos_semantics="dds", target_utilization=target_u)
                plan["source_scenario"] = str(brk_json)
                plan["service_work"] = "cpu"
                for h_id in plan["hosts"]:
                    plan["hosts"][h_id]["cpu_cores"] = 1
                sim_graph = copy.deepcopy(graph)
                for n, d in sim_graph.nodes(data=True):
                    if d.get("type") == "Node":
                        d["cpu_cores"] = 1

            tb_dir = work_root / f"{name}_{work_mode}"
            write_testbed(plan, tb_dir, duration_s, seed=20262000 + s_idx * 10)

            obs_traces = []
            peak_cpus = []
            for r in range(reps):
                rr = measured_run(tb_dir, duration_s, warmup_s, 20262100 + s_idx * 100 + r, mode)
                obs_traces.append(_trim(load_run(tb_dir), warmup_s))
                pc = max((v for v in rr.get("cpu_p95", {}).values() if v is not None), default=None)
                if pc is not None:
                    peak_cpus.append(pc)

            arm_results: Dict[str, Any] = {}
            for arm in ("S0", "S1", "S2_full"):
                p50_by_seed, p95_by_seed, rate_by_seed = [], [], []
                for seed in SIM_SEEDS:
                    sim_tr = _trim(_sim_arm(sim_graph, plan, arm, duration_s, seed), warmup_s)
                    rep_p50, rep_p95, rep_rate = [], [], []
                    for obs_tr in obs_traces:
                        cmp = compare_steady_state(sim_tr, obs_tr)
                        if cmp["metrics"]["latency_p50"]["median_rel_error"] is not None:
                            rep_p50.append(cmp["metrics"]["latency_p50"]["median_rel_error"])
                        if cmp["metrics"]["latency_p95"]["median_rel_error"] is not None:
                            rep_p95.append(cmp["metrics"]["latency_p95"]["median_rel_error"])
                        if cmp["metrics"]["topic_rate"]["median_rel_error"] is not None:
                            rep_rate.append(cmp["metrics"]["topic_rate"]["median_rel_error"])
                    if rep_p50:
                        p50_by_seed.append(statistics.median(rep_p50))
                    if rep_p95:
                        p95_by_seed.append(statistics.median(rep_p95))
                    if rep_rate:
                        rate_by_seed.append(statistics.median(rep_rate))
                arm_results[arm] = {
                    "p50_err": round(statistics.median(p50_by_seed), 4) if p50_by_seed else None,
                    "p95_err": round(statistics.median(p95_by_seed), 4) if p95_by_seed else None,
                    "rate_err": round(statistics.median(rate_by_seed), 4) if rate_by_seed else None,
                }
            scen_modes[work_mode] = {
                "target_utilization": plan["target_utilization"],
                "max_apps_per_host": max(len(h.get("apps", [])) for h in plan["hosts"].values()),
                "peak_cpu_p95": round(max(peak_cpus), 1) if peak_cpus else None,
                "arms": arm_results,
            }
            print(
                f"[brokerless] {name:16s} ({work_mode:5s}, cpu={scen_modes[work_mode]['peak_cpu_p95']}%) "
                f"p50: S0={arm_results['S0']['p50_err']} S1={arm_results['S1']['p50_err']} S2={arm_results['S2_full']['p50_err']} | "
                f"p95: S0={arm_results['S0']['p95_err']} S1={arm_results['S1']['p95_err']} S2={arm_results['S2_full']['p95_err']}",
                flush=True,
            )
        per_scenario[name] = scen_modes

    out = {
        "computed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.time() - t0, 2),
        "mode": mode,
        "duration_s": duration_s,
        "warmup_s": warmup_s,
        "reps": reps,
        "per_scenario": per_scenario,
    }
    (OUT_DIR / "brokerless_dds_control.json").write_text(json.dumps(out, indent=2))
    print(f"[brokerless-dds-control] Saved {OUT_DIR / 'brokerless_dds_control.json'} ({out['wall_s']}s)")
    return out


# ── 5. Extended High-Tolerance Drift Dose-Response (M4a + M4b, Docker) ──────

def cmd_drift_dose_high_tol(mode: str = "docker", duration_s: float = 35.0, warmup_s: float = 5.0) -> Dict[str, Any]:
    t0 = time.time()
    work_root = OUT_DIR / "drift_dose_high_tol"
    work_root.mkdir(parents=True, exist_ok=True)
    per_scen: Dict[str, Any] = {}

    # Run full fresh 35s sweep on microservices & healthcare (highest raw p50 tolerances: 104.8%, 99.4%),
    # AND collect 3 fresh 35s nominal baselines for the 4 prior dose-response topologies so all 6 topologies
    # can be scored identically with both raw `detect_drift` and `detect_baseline_relative_drift`!
    prior_sens = json.loads((CONTROLS_DIR / "drift_sensitivity_and_cis.json").read_text())["sensitivity"]

    # First: high-tolerance topologies (full Docker runs)
    for s_idx, name in enumerate(HIGH_TOL_SCENARIOS):
        src = resolve_scenario_path(name)
        graph = load_graph(src)
        plan_nom = build_deployment(src, open_loop=True, qos_semantics="dds")
        plan_nom["source_scenario"] = str(src)
        sim = _trim(_run_sim(graph, plan_nom, duration_s, seed=42), warmup_s)

        tb_nom = write_testbed(plan_nom, work_root / name / "tb_nominal", duration_s, seed=20263000 + s_idx)
        cal_traces = []
        for r in range(3):
            measured_run(tb_nom, duration_s, warmup_s, 20263100 + s_idx * 100 + r, mode)
            cal_traces.append(_trim(load_run(tb_nom), warmup_s))
        raw_tol = calibrate_tolerances(sim, cal_traces, margin=1.25, quantile=0.85)
        rel_tol = calibrate_baseline_relative_tolerances(cal_traces, margin=1.25, quantile=0.85)

        measured_run(tb_nom, duration_s, warmup_s, 20263100 + s_idx * 100 + 50, mode)
        obs_nom_eval = _trim(load_run(tb_nom), warmup_s)
        d_raw_nom = detect_drift(sim, obs_nom_eval, tolerances=raw_tol)
        d_rel_nom = detect_baseline_relative_drift(cal_traces, obs_nom_eval, tolerances=rel_tol)

        mult_rows: Dict[str, Any] = {}
        for m_idx, mult in enumerate(MULTIPLIERS):
            key = f"{mult:.2f}x"
            plan_m, meta_m = _service_slowdown_plan(plan_nom, mult)
            tb_m = write_testbed(plan_m, work_root / name / f"tb_m{m_idx}", duration_s, seed=20263200 + s_idx * 100 + m_idx)
            measured_run(tb_m, duration_s, warmup_s, 20263300 + s_idx * 100 + m_idx, mode)
            obs_m = _trim(load_run(tb_m), warmup_s)
            dc_raw = detect_drift(sim, obs_m, tolerances=raw_tol)
            dc_rel = detect_baseline_relative_drift(cal_traces, obs_m, tolerances=rel_tol)
            mult_rows[key] = {
                "service_mult": mult,
                "u": meta_m["implied_station_utilization"],
                "raw": {
                    "drifted": dc_raw["drifted"],
                    "delivery_drifted": dc_raw["delivery_drifted"],
                    "latency_drifted": dc_raw["latency_drifted"],
                    "latency_only": bool(dc_raw["latency_drifted"] and not dc_raw["delivery_drifted"]),
                    "metrics": dc_raw["drifted_metrics"],
                },
                "baseline_relative": {
                    "drifted": dc_rel["drifted"],
                    "delivery_drifted": dc_rel["delivery_drifted"],
                    "latency_drifted": dc_rel["latency_drifted"],
                    "latency_only": bool(dc_rel["latency_drifted"] and not dc_rel["delivery_drifted"]),
                    "metrics": dc_rel["drifted_metrics"],
                },
            }
            print(
                f"[drift-high-tol] {name:14s} {key} | "
                f"raw(any={dc_raw['drifted']}, lat={dc_raw['latency_drifted']}, deliv={dc_raw['delivery_drifted']}) | "
                f"rel(any={dc_rel['drifted']}, lat={dc_rel['latency_drifted']}, deliv={dc_rel['delivery_drifted']})",
                flush=True,
            )

        per_scen[name] = {
            "source": "fresh_high_tol",
            "raw_tolerances": raw_tol,
            "rel_tolerances": rel_tol,
            "raw_nom_fp": d_raw_nom["drifted"],
            "rel_nom_fp": d_rel_nom["drifted"],
            "multipliers": mult_rows,
        }

    # Second: score the 4 prior dose-response topologies' saved tb_m{0..4} traces under baseline-relative drift
    # using 3 archived nominal baselines (from H2.1-rep for atm/autoware/edgex; 3 quick fresh runs for tiny_system)
    prior_dir = CONTROLS_DIR / "drift_sensitivity"
    for name in ("tiny_system", "atm", "realworld_autoware_ros2", "realworld_edgex"):
        if name == "tiny_system":
            src = resolve_scenario_path(name)
            plan_nom = build_deployment(src, open_loop=True, qos_semantics="dds")
            plan_nom["source_scenario"] = str(src)
            tb_nom = write_testbed(plan_nom, work_root / name / "tb_nominal", duration_s, seed=20263500)
            cal_traces = []
            for r in range(3):
                measured_run(tb_nom, duration_s, warmup_s, 20263510 + r, mode)
                cal_traces.append(_trim(load_run(tb_nom), warmup_s))
            measured_run(tb_nom, duration_s, warmup_s, 20263550, mode)
            obs_nom_eval = _trim(load_run(tb_nom), warmup_s)
        else:
            cal_traces = _load_h21_obs_traces(name)
            obs_nom_eval = _trim(load_run(prior_dir / name / "tb_nominal"), warmup_s)

        rel_tol = calibrate_baseline_relative_tolerances(cal_traces, margin=1.25, quantile=0.85)
        d_rel_nom = detect_baseline_relative_drift(cal_traces, obs_nom_eval, tolerances=rel_tol)
        prior_row = prior_sens["per_scenario"][name]
        mult_rows = {}
        for m_idx, mult in enumerate(MULTIPLIERS):
            key = f"{mult:.2f}x"
            obs_m = _trim(load_run(prior_dir / name / f"tb_m{m_idx}"), warmup_s)
            dc_rel = detect_baseline_relative_drift(cal_traces, obs_m, tolerances=rel_tol)
            pr = prior_row["multipliers"][key]
            mult_rows[key] = {
                "service_mult": mult,
                "u": pr["implied_station_utilization"],
                "raw": {
                    "drifted": pr["drifted"],
                    "delivery_drifted": pr["delivery_drifted"],
                    "latency_drifted": pr["latency_drifted"],
                    "latency_only": pr["latency_only_without_delivery_collapse"],
                    "metrics": pr["drifted_metrics"],
                },
                "baseline_relative": {
                    "drifted": dc_rel["drifted"],
                    "delivery_drifted": dc_rel["delivery_drifted"],
                    "latency_drifted": dc_rel["latency_drifted"],
                    "latency_only": bool(dc_rel["latency_drifted"] and not dc_rel["delivery_drifted"]),
                    "metrics": dc_rel["drifted_metrics"],
                },
            }
        per_scen[name] = {
            "source": "prior_plus_rel",
            "raw_tolerances": prior_row["calibrated_tolerances"],
            "rel_tolerances": rel_tol,
            "raw_nom_fp": prior_row["heldout_nominal_fp"],
            "rel_nom_fp": d_rel_nom["drifted"],
            "multipliers": mult_rows,
        }

    # Aggregate across all 6 topologies
    agg: Dict[str, Any] = {}
    for mult in MULTIPLIERS:
        key = f"{mult:.2f}x"
        agg[key] = {}
        for kind in ("raw", "baseline_relative"):
            rows = [per_scen[s]["multipliers"][key][kind] for s in per_scen]
            agg[key][kind] = {
                "n": len(rows),
                "any": sum(1 for r in rows if r["drifted"]),
                "delivery": sum(1 for r in rows if r["delivery_drifted"]),
                "latency": sum(1 for r in rows if r["latency_drifted"]),
                "latency_only": sum(1 for r in rows if r["latency_only"]),
            }

    out = {
        "computed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.time() - t0, 2),
        "n_topologies": len(per_scen),
        "raw_nom_fp": sum(1 for r in per_scen.values() if r["raw_nom_fp"]),
        "rel_nom_fp": sum(1 for r in per_scen.values() if r["rel_nom_fp"]),
        "aggregate_6_topologies": agg,
        "per_scenario": per_scen,
    }
    (OUT_DIR / "drift_dose_6topos.json").write_text(json.dumps(out, indent=2))
    print(f"[drift-dose-high-tol] Saved {OUT_DIR / 'drift_dose_6topos.json'} ({out['wall_s']}s)")
    print("  6-topology aggregate:", json.dumps(agg, indent=2))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "cmd",
        choices=("zero-docker", "diagnose-h21-regressions", "c1-vs-observed", "baseline-relative-drift",
                 "brokerless-dds-control", "drift-dose-high-tol"),
    )
    p.add_argument("--mode", default="docker")
    args = p.parse_args()
    if args.cmd == "zero-docker":
        cmd_diagnose_h21_regressions()
        cmd_c1_vs_observed()
        cmd_baseline_relative_drift()
    elif args.cmd == "diagnose-h21-regressions":
        cmd_diagnose_h21_regressions()
    elif args.cmd == "c1-vs-observed":
        cmd_c1_vs_observed()
    elif args.cmd == "baseline-relative-drift":
        cmd_baseline_relative_drift()
    elif args.cmd == "brokerless-dds-control":
        cmd_brokerless_dds_control(mode=args.mode)
    elif args.cmd == "drift-dose-high-tol":
        cmd_drift_dose_high_tol(mode=args.mode)


if __name__ == "__main__":
    main()
