#!/usr/bin/env python3
"""
M1 Causal Ablation on Archived H2.1-rep Traces + CPU-Bound Contention Control.

Part 1 (Zero Docker, reads sealed results/h2_1_faithful_replication/):
  Decomposes S0 -> S1 (DDS semantics) -> S2_brokers (broker relay stations + per-process RNG
  + replica awareness, NO host CPU sharing) -> S2_full (deployment_model='stations') across
  all 13 full-rate topologies (5-seed median) and the n=10 unsaturated subset.

Part 2 (Docker --service-work cpu with explicit cpu_cores < resident stations):
  Constructs CPU-contended variants (declared cpu_cores=1 per host, target_utilization scaled
  to keep per-host aggregate CPU utilization ~0.70-0.80 so containers experience genuine
  inter-app CPU queueing without runaway saturation) on 4 topologies x 3 reps = 12 Docker runs,
  comparing S0, S1, S2_brokers, and S2_full when real host CPU contention is present.

Usage:
    python3 reproduce/h2_1_ablation_and_cpu_control.py ablation
    python3 reproduce/h2_1_ablation_and_cpu_control.py cpu-control --mode docker
    python3 reproduce/h2_1_ablation_and_cpu_control.py all --mode docker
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
    archive_telemetry,
    measured_run,
    resolve_scenario_path,
    trim_trace,
)
from reproduce._stats import (  # noqa: E402
    exact_wilcoxon,
    hodges_lehmann_ci,
    rank_biserial,
)
from saag.core.graph_io import load_graph  # noqa: E402
from saag.simulation.calibration import TelemetryTrace  # noqa: E402
from saag.simulation.message_flow_simulator import MessageFlowSimulator  # noqa: E402
from saag.testbed import study  # noqa: E402
from saag.testbed.collect import load_run  # noqa: E402
from saag.testbed.compose import write_testbed  # noqa: E402
from saag.testbed.deployment import build_deployment  # noqa: E402
from saag.validation.fidelity import compare_steady_state  # noqa: E402

logging.disable(logging.WARNING)

H21_DIR = ROOT / "results" / "h2_1_faithful_replication"
OUT_DIR = ROOT / "results" / "fidelity_controls_and_audits"
SIM_SEEDS: Tuple[int, ...] = study.SIM_SEEDS
SATURATED_SCENARIOS = frozenset({"realworld_autoware_ros2", "realworld_edgex", "realworld_homeassistant"})

ABLATION_ARMS: Dict[str, Dict[str, Any]] = {
    "S0": {},
    "S1": {"qos_semantics": "dds"},
    "S1_rng": {"qos_semantics": "dds", "rng_streams": "per_process", "replica_aware": True},
    "S2_brokers": {
        "behavior_model": "open_loop",
        "deployment_model": "brokers",
        "qos_semantics": "dds",
        "rng_streams": "per_process",
        "replica_aware": True,
    },
    "S2_full": {
        "behavior_model": "open_loop",
        "deployment_model": "stations",
        "qos_semantics": "dds",
        "rng_streams": "per_process",
        "replica_aware": True,
    },
}

CPU_CONTROL_SCENARIOS: Tuple[str, ...] = (
    "tiny_system",
    "atm",
    "realworld_trainticket",
    "realworld_edgex",
)


def _sim_arm(graph: Any, plan: Mapping[str, Any], arm: str, duration_s: float, seed: int) -> TelemetryTrace:
    res = MessageFlowSimulator(
        graph,
        duration=duration_s,
        seed=seed,
        record_events=True,
        target_utilization=plan["target_utilization"],
        **ABLATION_ARMS[arm],
    ).run()
    return TelemetryTrace.from_records(res.events, start_s=0.0, end_s=duration_s)


def _pair_stats(vals_a: Sequence[float], vals_b: Sequence[float]) -> Dict[str, Any]:
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    hl, ci = hodges_lehmann_ci(diffs)
    return {
        "n": len(diffs),
        "wins": sum(1 for d in diffs if d > 0.0),
        "ties": sum(1 for d in diffs if abs(d) < 1e-12),
        "hl": round(hl, 4),
        "hl_ci": [round(ci[0], 4), round(ci[1], 4)],
        "p_greater": round(exact_wilcoxon(diffs, alternative="greater"), 6),
        "rank_biserial": round(rank_biserial(diffs), 4),
    }


def run_ablation() -> Dict[str, Any]:
    t0 = time.time()
    manifest = json.loads((H21_DIR / "manifest.json").read_text(encoding="utf-8"))
    duration_s = float(manifest["duration_s"])
    warmup_s = float(manifest["warmup_s"])

    by_sc: Dict[str, List[Dict[str, Any]]] = {}
    for rec in manifest["completed"].values():
        if rec.get("valid"):
            by_sc.setdefault(rec["scenario"], []).append(rec)

    per_scenario: Dict[str, Dict[str, Any]] = {}
    for sc in manifest["scenarios"]:
        src = resolve_scenario_path(sc)
        graph = load_graph(src)
        plan = build_deployment(src, open_loop=True, qos_semantics="dds")

        sims: Dict[str, Dict[int, TelemetryTrace]] = {arm: {} for arm in ABLATION_ARMS}
        for arm in ABLATION_ARMS:
            for s_seed in SIM_SEEDS:
                sims[arm][s_seed] = trim_trace(_sim_arm(graph, plan, arm, duration_s, s_seed), warmup_s)

        recs = sorted(by_sc[sc], key=lambda r: int(r["rep"]))
        arm_p50_reps: Dict[str, List[float]] = {arm: [] for arm in ABLATION_ARMS}
        arm_p95_reps: Dict[str, List[float]] = {arm: [] for arm in ABLATION_ARMS}

        for r in recs:
            obs = trim_trace(
                study.load_archived(H21_DIR / r["trace_rel"], start_s=float(r["start_unix"]), end_s=duration_s),
                warmup_s,
            )
            for arm in ABLATION_ARMS:
                s50, s95 = [], []
                for s_seed in SIM_SEEDS:
                    c = compare_steady_state(sims[arm][s_seed], obs)["metrics"]
                    if c["latency_p50"]["median_rel_error"] is not None:
                        s50.append(float(c["latency_p50"]["median_rel_error"]))
                    if c["latency_p95"]["median_rel_error"] is not None:
                        s95.append(float(c["latency_p95"]["median_rel_error"]))
                if s50:
                    arm_p50_reps[arm].append(statistics.median(s50))
                if s95:
                    arm_p95_reps[arm].append(statistics.median(s95))

        row: Dict[str, Any] = {
            "scenario": sc,
            "unsaturated": sc not in SATURATED_SCENARIOS,
            "n_brokers": len(plan["brokers"]),
            "p50": {arm: round(statistics.median(arm_p50_reps[arm]), 4) for arm in ABLATION_ARMS},
            "p95": {arm: round(statistics.median(arm_p95_reps[arm]), 4) for arm in ABLATION_ARMS},
        }
        row["max_abs_diff_brokers_vs_full_p50"] = round(
            abs(row["p50"]["S2_brokers"] - row["p50"]["S2_full"]), 6
        )
        per_scenario[sc] = row
        print(
            f"[ablation] {sc:25s} p50: S0={row['p50']['S0']:.4f} -> S1={row['p50']['S1']:.4f} "
            f"-> S1_rng={row['p50']['S1_rng']:.4f} -> S2_brk={row['p50']['S2_brokers']:.4f} "
            f"-> S2_full={row['p50']['S2_full']:.4f}",
            flush=True,
        )

    def _summarize_subset(keys: Sequence[str]) -> Dict[str, Any]:
        med_p50 = {arm: round(statistics.median(per_scenario[k]["p50"][arm] for k in keys), 4) for arm in ABLATION_ARMS}
        med_p95 = {arm: round(statistics.median(per_scenario[k]["p95"][arm] for k in keys), 4) for arm in ABLATION_ARMS}
        within25 = {arm: sum(1 for k in keys if per_scenario[k]["p50"][arm] <= 0.25) for arm in ABLATION_ARMS}
        within35 = {arm: sum(1 for k in keys if per_scenario[k]["p95"][arm] <= 0.35) for arm in ABLATION_ARMS}
        contrasts = {
            "S0_vs_S1": _pair_stats([per_scenario[k]["p50"]["S0"] for k in keys], [per_scenario[k]["p50"]["S1"] for k in keys]),
            "S1_vs_S1_rng": _pair_stats([per_scenario[k]["p50"]["S1"] for k in keys], [per_scenario[k]["p50"]["S1_rng"] for k in keys]),
            "S1_rng_vs_S2_brokers": _pair_stats([per_scenario[k]["p50"]["S1_rng"] for k in keys], [per_scenario[k]["p50"]["S2_brokers"] for k in keys]),
            "S2_brokers_vs_S2_full": _pair_stats([per_scenario[k]["p50"]["S2_brokers"] for k in keys], [per_scenario[k]["p50"]["S2_full"] for k in keys]),
            "S0_vs_S2_full": _pair_stats([per_scenario[k]["p50"]["S0"] for k in keys], [per_scenario[k]["p50"]["S2_full"] for k in keys]),
        }
        return {
            "n": len(keys),
            "median_p50": med_p50,
            "median_p95": med_p95,
            "within_25pct_p50": within25,
            "within_35pct_p95": within35,
            "p50_contrasts": contrasts,
        }

    all_keys = list(manifest["scenarios"])
    unsat_keys = [k for k in all_keys if k not in SATURATED_SCENARIOS]
    return {
        "computed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.time() - t0, 2),
        "sim_seeds": list(SIM_SEEDS),
        "all_n13": _summarize_subset(all_keys),
        "unsaturated_n10": _summarize_subset(unsat_keys),
        "per_scenario": per_scenario,
    }


def _make_contended_scenario(src: Path, dst: Path, cpu_cores: int = 1) -> Tuple[Path, float, Dict[str, Any]]:
    """Write a copy of *src* with explicit cpu_cores on every Node and compute a non-saturating
    per-station target_utilization so the busiest host sits near ~0.75 aggregate CPU utilization
    when its resident stations genuinely compete for *cpu_cores* container CPUs.
    """
    raw = json.loads(src.read_text(encoding="utf-8"))
    for node in raw.get("nodes", []):
        node["cpu_cores"] = int(cpu_cores)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    # Count max active subscribing stations per host
    base_plan = build_deployment(dst, open_loop=True, qos_semantics="dds", service_work="cpu")
    stations_per_host = {
        h: sum(
            1 for a in spec["apps"]
            if base_plan["apps"][a]["subscribes"] and base_plan["apps"][a]["hosts"][0] == h
        )
        for h, spec in base_plan["hosts"].items()
    }
    max_stations = max(stations_per_host.values(), default=1)
    # Target aggregate CPU utilization ~0.75 on the busiest host (per-station u = 0.75 * cores / max_stations)
    per_station_u = min(0.65, round(0.75 * cpu_cores / max(1, max_stations), 4))
    meta = {
        "cpu_cores_per_host": cpu_cores,
        "n_hosts": len(base_plan["hosts"]),
        "total_container_cpus": sum(base_plan["cpus"].values()),
        "stations_per_host": stations_per_host,
        "max_stations_on_host": max_stations,
        "per_station_target_utilization": per_station_u,
    }
    return dst, per_station_u, meta


def run_cpu_control(mode: str = "docker", duration_s: float = 40.0, warmup_s: float = 5.0, reps: int = 3) -> Dict[str, Any]:
    """Run CPU-burning Docker containers with explicit cpu_cores=1 caps to test genuine host CPU contention."""
    t0 = time.time()
    work_root = OUT_DIR / "cpu_contention_control"
    traces_dir = work_root / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    per_scenario: Dict[str, Dict[str, Any]] = {}
    for idx, sc in enumerate(CPU_CONTROL_SCENARIOS):
        src = resolve_scenario_path(sc)
        mod_path, per_station_u, meta = _make_contended_scenario(
            src, work_root / "scenarios" / f"{sc}_cpu1.json", cpu_cores=1
        )
        graph = load_graph(mod_path)
        plan = build_deployment(
            mod_path,
            target_utilization=per_station_u,
            open_loop=True,
            qos_semantics="dds",
            service_work="cpu",
        )
        tb_dir = write_testbed(plan, work_root / "work" / sc, duration_s, seed=20261500 + idx)

        # Pre-simulate all arms across 5 seeds
        arms_to_run = ("S0", "S1", "S2_brokers", "S2_full")
        sims: Dict[str, Dict[int, TelemetryTrace]] = {arm: {} for arm in arms_to_run}
        for arm in arms_to_run:
            for s_seed in SIM_SEEDS:
                sims[arm][s_seed] = trim_trace(_sim_arm(graph, plan, arm, duration_s, s_seed), warmup_s)

        rep_rows: List[Dict[str, Any]] = []
        arm_p50_reps: Dict[str, List[float]] = {arm: [] for arm in arms_to_run}
        arm_p95_reps: Dict[str, List[float]] = {arm: [] for arm in arms_to_run}

        for r in range(reps):
            run_seed = 20261500 + idx * 100 + r
            rr = measured_run(tb_dir, duration_s, warmup_s, run_seed, mode)
            obs_full = load_run(tb_dir)
            obs = trim_trace(obs_full, warmup_s)
            arch_path = traces_dir / f"{sc}_cpu1_rep{r}.jsonl.gz"
            sha = archive_telemetry(tb_dir, arch_path)

            att = study.attainment(obs_full, plan, warmup_s)
            row_r: Dict[str, Any] = {
                "rep": r,
                "seed": run_seed,
                "median_rate_error": att.get("median_rate_error"),
                "peak_cpu_p95": max((v for v in rr.get("cpu_p95", {}).values() if v is not None), default=None),
                "trace_rel": str(arch_path.relative_to(OUT_DIR)),
                "trace_sha256": sha,
                "p50": {},
                "p95": {},
            }
            for arm in arms_to_run:
                s50, s95 = [], []
                for s_seed in SIM_SEEDS:
                    c = compare_steady_state(sims[arm][s_seed], obs)["metrics"]
                    if c["latency_p50"]["median_rel_error"] is not None:
                        s50.append(float(c["latency_p50"]["median_rel_error"]))
                    if c["latency_p95"]["median_rel_error"] is not None:
                        s95.append(float(c["latency_p95"]["median_rel_error"]))
                m50 = round(statistics.median(s50), 4) if s50 else None
                m95 = round(statistics.median(s95), 4) if s95 else None
                row_r["p50"][arm] = m50
                row_r["p95"][arm] = m95
                if m50 is not None:
                    arm_p50_reps[arm].append(m50)
                if m95 is not None:
                    arm_p95_reps[arm].append(m95)
            rep_rows.append(row_r)

        med_p50 = {arm: round(statistics.median(arm_p50_reps[arm]), 4) for arm in arms_to_run}
        med_p95 = {arm: round(statistics.median(arm_p95_reps[arm]), 4) for arm in arms_to_run}
        peak_cpus = [x["peak_cpu_p95"] for x in rep_rows if x["peak_cpu_p95"] is not None]
        rate_errs = [x["median_rate_error"] for x in rep_rows if x["median_rate_error"] is not None]
        per_scenario[sc] = {
            "scenario": sc,
            "meta": meta,
            "median_rate_error": round(statistics.median(rate_errs), 4) if rate_errs else None,
            "max_peak_cpu_p95": round(max(peak_cpus), 2) if peak_cpus else None,
            "p50": med_p50,
            "p95": med_p95,
            "diff_p50_brokers_minus_full": round(med_p50["S2_brokers"] - med_p50["S2_full"], 4),
            "diff_p95_brokers_minus_full": round(med_p95["S2_brokers"] - med_p95["S2_full"], 4),
            "reps": rep_rows,
        }
        print(
            f"[cpu-control] {sc:22s} maxCPU={per_scenario[sc]['max_peak_cpu_p95']}% "
            f"p50: S0={med_p50['S0']:.4f} S1={med_p50['S1']:.4f} "
            f"S2_brk={med_p50['S2_brokers']:.4f} S2_full={med_p50['S2_full']:.4f} "
            f"| p95: S2_brk={med_p95['S2_brokers']:.4f} S2_full={med_p95['S2_full']:.4f}",
            flush=True,
        )

    return {
        "computed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.time() - t0, 2),
        "mode": mode,
        "duration_s": duration_s,
        "warmup_s": warmup_s,
        "reps": reps,
        "sim_seeds": list(SIM_SEEDS),
        "per_scenario": per_scenario,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("ablation", "cpu-control", "all"))
    ap.add_argument("--mode", choices=("docker", "local"), default="docker")
    ap.add_argument("--duration", type=float, default=40.0)
    ap.add_argument("--warmup", type=float, default=5.0)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "h21_ablation_and_cpu.json"
    combined: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    if args.cmd in ("ablation", "all"):
        combined["ablation"] = run_ablation()
        out_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    if args.cmd in ("cpu-control", "all"):
        combined["cpu_control"] = run_cpu_control(
            mode=args.mode, duration_s=args.duration, warmup_s=args.warmup, reps=args.reps
        )
        out_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
