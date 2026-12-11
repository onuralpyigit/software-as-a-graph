#!/usr/bin/env python3
"""
SoSyM Option A: Native MQTT 5.0 / Eclipse Mosquitto M2S Back-End Evaluation.

Compiles 3 naturally brokered corpus topologies onto native Eclipse Mosquitto
C daemons via ``--transport mqtt`` (zero Python BrokerRelay sleep stubs):
  1. ``realworld_homeassistant`` (6 hosts, 3 brokers on N0, 22 topics, 0 unrouted)
  2. ``realworld_edgex``         (6 hosts, 3 brokers on N0, 24 topics, 2 unrouted)
  3. ``healthcare``              (9 hosts, 3 brokers across N3 & N7, 25 topics, 0 unrouted)

For each topology, evaluates:
  1. M2S caveats logged deterministically (QoS mismatches, unrouted fallbacks, black-box broker).
  2. Steady-state fidelity (1 cal + 3 disjoint 35 s runs, 5 s warm-up):
       - S0 (no broker station)
       - S2 (uncalibrated synthetic plan broker service_mean_s: 1.9-59.1 ms)
       - S3_abstain (S2M default abstention on internal broker service time)
       - S3_transit (S2M black-box broker transit calibration from saag.transit_ms)
  3. Native Mosquitto broker crashes (SIGKILL on individual mosquitto PIDs) and
     broker-host crashes (docker kill, Rule 6 shared host fate), benchmarked against
     calibrated I_dyn (S3_transit) and closed-form R_infra.
  4. 10 s tc network partition isolating the primary broker host (2 reps):
     measures real TCP/MQTT keepalive disconnect + reconnect/resubscribe recovery lag
     and cross-partition loss, contrasted against Cyclone DDS SPDP rediscovery lag.

Usage:
    python3 reproduce/mqtt_backend_eval.py
    python3 reproduce/mqtt_backend_eval.py --scenarios realworld_homeassistant --smoke
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reproduce._fidelity import trim_trace as _trim  # noqa: E402
from reproduce.partition_rediscovery_eval import _post_partition_delivery_loss  # noqa: E402
from saag.core.graph_io import load_graph  # noqa: E402
from saag.simulation.calibration import (  # noqa: E402
    TelemetryCalibrator,
    TelemetryTrace,
    estimate_rediscovery_lag,
)
from saag.simulation.message_flow_simulator import MessageFlowSimulator  # noqa: E402
from saag.simulation.runtime.faults import FaultSpec, RuntimeFaultMode  # noqa: E402
from saag.testbed import orchestrate, study  # noqa: E402
from saag.testbed.collect import load_run  # noqa: E402
from saag.validation.fidelity import (  # noqa: E402
    compare_steady_state,
    observed_impact,
    stalled_in_trace,
)

logging.disable(logging.WARNING)

SCENARIOS: Dict[str, Tuple[str, List[str], str]] = {
    # name: (json_path, broker_host_crash_targets, partition_broker_host)
    "realworld_homeassistant": (
        "data/scenarios/scenario_14_realworld_homeassistant.json",
        ["N0"],
        "N0",
    ),
    "realworld_edgex": (
        "data/scenarios/scenario_15_realworld_edgex.json",
        ["N0"],
        "N0",
    ),
    "healthcare": (
        "data/scenarios/scenario_04_healthcare.json",
        ["N3", "N7"],
        "N7",
    ),
}

SEEDS = (42, 123, 456, 789, 2024)


def _r_infra(plan: Dict[str, Any], target: str) -> float:
    """Closed-form Eq. (2) infrastructure crash loss for a broker or host target."""
    failed = set(study._failed_with(plan, target)) | {target}
    num = 0.0
    den = 0.0
    for t, tspec in plan["topics"].items():
        r = float(tspec["rate_hz"])
        subs = [a for a, aspec in plan["apps"].items() if t in aspec["subscribes"] and a not in failed]
        if not subs:
            continue
        routers = set(tspec.get("routers") or [])
        pubs = list(tspec.get("publishers") or [])
        if routers and routers <= failed:
            loss = 1.0
        elif pubs:
            loss = len(set(pubs) & failed) / len(pubs)
        else:
            loss = 0.0
        den += r * len(subs)
        num += r * len(subs) * loss
    return (num / den) if den > 0 else 0.0


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else 1.0


def _sim(
    graph: Any,
    duration_s: float,
    arm: str = "S2",
    profile: Any = None,
    faults: Optional[List[FaultSpec]] = None,
    rediscovery_delay_s: float = 0.0,
    seed: int = 42,
) -> TelemetryTrace:
    if arm == "S0":
        kw: Dict[str, Any] = {
            "behavior_model": "open_loop",
            "deployment_model": "none",
            "rng_streams": "shared",
            "replica_aware": False,
            "qos_semantics": "engine",
        }
    else:
        kw = {
            "behavior_model": "open_loop",
            "deployment_model": "stations",
            "rng_streams": "per_process",
            "replica_aware": True,
            "qos_semantics": "dds",
            "liveliness_lease_s": 1.0,
            "rediscovery_delay_s": rediscovery_delay_s,
        }
    res = MessageFlowSimulator(
        graph,
        duration=duration_s,
        seed=seed,
        faults=faults,
        target_utilization=0.65,
        telemetry_profile=profile,
        record_events=True,
        **kw,
    ).run()
    return TelemetryTrace.from_records(res.events, start_s=0.0, end_s=duration_s)


def _median_metrics(sim_traces: List[TelemetryTrace], obs_traces: List[TelemetryTrace]) -> Dict[str, Optional[float]]:
    keys = ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")
    buckets: Dict[str, List[float]] = {k: [] for k in keys}
    for obs in obs_traces:
        seed_vals: Dict[str, List[float]] = {k: [] for k in keys}
        for sim_t in sim_traces:
            m = compare_steady_state(sim_t, obs)["metrics"]
            for k in keys:
                v = m[k]["median_rel_error"]
                if v is not None:
                    seed_vals[k].append(float(v))
        for k in keys:
            if seed_vals[k]:
                buckets[k].append(statistics.median(seed_vals[k]))
    return {k: (round(statistics.median(buckets[k]), 4) if buckets[k] else None) for k in keys}


def _mosquitto_version() -> str:
    try:
        res = subprocess.run(
            ["docker", "run", "--rm", "saag-testbed-mqtt:latest", "sh", "-c", "mosquitto -h 2>&1 | head -n 3"],
            capture_output=True, text=True, timeout=15,
        )
        for line in (res.stdout + "\n" + res.stderr).splitlines():
            if "version" in line.lower():
                return line.strip()
        return (res.stdout or res.stderr).strip().splitlines()[0]
    except Exception as exc:
        return f"unknown ({exc})"


def evaluate_scenario(
    name: str,
    rel_path: str,
    host_targets: List[str],
    part_host: str,
    work_root: Path,
    duration_s: float,
    warmup_s: float,
    ss_reps: int,
    fault_reps: int,
) -> Dict[str, Any]:
    sc_path = ROOT / rel_path
    tb_dir = work_root / name
    if tb_dir.exists():
        shutil.rmtree(tb_dir)
    orchestrate.build(
        sc_path, tb_dir, duration_s=duration_s, seed=42,
        target_utilization=0.65, qos_semantics="dds", open_loop=True,
        transport="mqtt",
    )
    plan = json.loads((tb_dir / "deployment.json").read_text())
    graph = load_graph(sc_path)
    subs = study.subscribers_of(plan)

    print(
        f"\n[mqtt:{name}] hosts={len(plan['hosts'])}, apps={len(plan['apps'])}, "
        f"brokers={sorted(plan['brokers'])}, topics={len(plan['topics'])}, "
        f"caveats={len(plan['mqtt']['caveats'])}",
        flush=True,
    )

    # 1. Calibration trace + disjoint steady-state runs
    print(f"[mqtt:{name}] Running calibration trace ({duration_s:.0f}s)...", flush=True)
    meta_cal = orchestrate.run(tb_dir, duration_s, faults=[], mode="docker", seed=100)
    cal_tr = _trim(load_run(tb_dir), warmup_s)

    prof_abstain = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(
        cal_tr, source=f"mqtt_{name}_cal", plan=plan, infer_broker_transit=False,
    )
    prof_transit = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(
        cal_tr, source=f"mqtt_{name}_cal", plan=plan, infer_broker_transit=True,
    )

    obs_transit_ms = {
        b: round(float(fit.get("observed_transit_mean_s", fit["mean_s"])) * 1000.0, 3)
        for b, fit in sorted(prof_transit.broker_service_time_dist.items())
    }
    inv_broker_svc_ms = {
        b: round(float(fit["mean_s"]) * 1000.0, 3)
        for b, fit in sorted(prof_transit.broker_service_time_dist.items())
    }
    plan_broker_ms = {
        b: round(float(spec["service_mean_s"]) * 1000.0, 3)
        for b, spec in sorted(plan["brokers"].items())
    }
    print(
        f"[mqtt:{name}] Plan broker svc (ms)={plan_broker_ms} vs. "
        f"obs Mosquitto transit W (ms)={obs_transit_ms} -> M/M/1 inverted S (ms)={inv_broker_svc_ms}",
        flush=True,
    )

    obs_ss: List[TelemetryTrace] = []
    cpu_peaks: List[float] = []
    for rep in range(ss_reps):
        m = orchestrate.run(tb_dir, duration_s, faults=[], mode="docker", seed=200 + rep)
        obs_ss.append(_trim(load_run(tb_dir), warmup_s))
        cpus = [v for v in (m.get("docker_cpu_p95") or {}).values() if v is not None]
        if cpus:
            cpu_peaks.append(max(cpus))

    sim_s0 = [_trim(_sim(graph, duration_s, arm="S0", seed=s), warmup_s) for s in SEEDS]
    sim_s2 = [_trim(_sim(graph, duration_s, arm="S2", seed=s), warmup_s) for s in SEEDS]
    sim_s3_abs = [_trim(_sim(graph, duration_s, arm="S2", profile=prof_abstain, seed=s), warmup_s) for s in SEEDS]
    sim_s3_trn = [_trim(_sim(graph, duration_s, arm="S2", profile=prof_transit, seed=s), warmup_s) for s in SEEDS]

    ss_summary = {
        "S0": _median_metrics(sim_s0, obs_ss),
        "S2_uncal": _median_metrics(sim_s2, obs_ss),
        "S3_abstain": _median_metrics(sim_s3_abs, obs_ss),
        "S3_transit": _median_metrics(sim_s3_trn, obs_ss),
        "peak_cpu_p95_pct": round(max(cpu_peaks), 1) if cpu_peaks else None,
        "cal_cpu_p95_pct": round(max((v for v in (meta_cal.get("docker_cpu_p95") or {}).values() if v is not None), default=0.0), 1),
    }
    print(
        f"[mqtt:{name}] Steady-state p50 err: S0={ss_summary['S0']['latency_p50']} "
        f"S2={ss_summary['S2_uncal']['latency_p50']} "
        f"S3_abs={ss_summary['S3_abstain']['latency_p50']} "
        f"S3_trn={ss_summary['S3_transit']['latency_p50']}",
        flush=True,
    )

    # 2. Native Mosquitto broker crashes & broker-host crashes
    fault_s = duration_s / 2.0
    crash_targets = sorted(plan["brokers"]) + host_targets
    crash_results: Dict[str, Any] = {}
    for tgt in crash_targets:
        failed = study._failed_with(plan, tgt)
        obs_imps: List[float] = []
        obs_stalls = set()
        for rep in range(fault_reps):
            fspec = [FaultSpec(tgt, RuntimeFaultMode.CRASH, start_s=fault_s)]
            orchestrate.run(tb_dir, duration_s, faults=fspec, mode="docker", seed=300 + rep)
            tr_o = load_run(tb_dir)
            obs_imps.append(observed_impact(tr_o, subs, tgt, fault_s, warmup_s=warmup_s, failed=failed))
            obs_stalls |= (stalled_in_trace(tr_o, fault_s) - {tgt})

        sim_imps: List[float] = []
        sim_stalls = set()
        for s in SEEDS:
            tr_s = _sim(
                graph, duration_s, arm="S2", profile=prof_transit,
                faults=[FaultSpec(tgt, RuntimeFaultMode.CRASH, start_s=fault_s)], seed=s,
            )
            sim_imps.append(observed_impact(tr_s, subs, tgt, fault_s, warmup_s=warmup_s, failed=failed))
            if s == SEEDS[0]:
                sim_stalls = stalled_in_trace(tr_s, fault_s) - {tgt}

        obs_med = statistics.median(obs_imps)
        sim_med = statistics.median(sim_imps)
        r_inf = _r_infra(plan, tgt)
        jacc = _jaccard(sim_stalls, obs_stalls)
        crash_results[tgt] = {
            "kind": "broker" if tgt in plan["brokers"] else "host",
            "obs_impact": round(obs_med, 4),
            "sim_impact": round(sim_med, 4),
            "r_infra": round(r_inf, 4),
            "abs_err_sim": round(abs(sim_med - obs_med), 4),
            "abs_err_r_infra": round(abs(r_inf - obs_med), 4),
            "obs_stalled": sorted(obs_stalls),
            "sim_stalled": sorted(sim_stalls),
            "stall_jaccard": round(jacc, 4),
        }
        print(
            f"[mqtt:{name}] Crash {tgt:4s} ({crash_results[tgt]['kind']:6s}): "
            f"obs={obs_med:.3f} sim={sim_med:.3f} R_inf={r_inf:.3f} J={jacc:.2f}",
            flush=True,
        )

    # 3. 10 s tc network partition isolating the primary broker host
    p_dur_total = max(45.0, duration_s + 10.0)
    p_start, p_len = 15.0, 10.0
    p_end = p_start + p_len
    orchestrate.build(
        sc_path, tb_dir, duration_s=p_dur_total, seed=42,
        target_utilization=0.65, qos_semantics="dds", open_loop=True,
        transport="mqtt",
    )
    other_hosts = [h for h in sorted(plan["hosts"]) if h != part_host]
    part_faults = [
        FaultSpec(f"{part_host}|{oh}", RuntimeFaultMode.LINK_FLAP, start_s=p_start, duration_s=p_len,
                  params={"deterministic": True})
        for oh in other_hosts
    ]
    obs_lags: List[float] = []
    obs_losses: List[float] = []
    obs_outs: List[float] = []
    resumed_counts: List[Tuple[int, int]] = []
    for rep in range(fault_reps):
        orchestrate.run(tb_dir, p_dur_total, faults=part_faults, mode="docker", seed=400 + rep)
        tr_p = load_run(tb_dir)
        est = estimate_rediscovery_lag(tr_p, p_start, p_end, [part_host], plan, warmup_s=warmup_s)
        cross = _post_partition_delivery_loss(tr_p, plan, [part_host], warmup_s, p_start, p_end)
        if est["rediscovery_delay_s"] is not None:
            obs_lags.append(float(est["rediscovery_delay_s"]))
        obs_losses.append(float(cross["cross_rel_loss"]))
        obs_outs.append(float(cross["effective_outage_s"]))
        resumed_counts.append((est["n_resumed"], est["n_cross_streams_pre"]))

    tr_sim_part0 = _sim(
        graph, p_dur_total, arm="S2", profile=prof_transit,
        faults=part_faults, rediscovery_delay_s=0.0, seed=42,
    )
    sim_cross0 = _post_partition_delivery_loss(tr_sim_part0, plan, [part_host], warmup_s, p_start, p_end)
    med_lag = round(statistics.median(obs_lags), 3) if obs_lags else None
    sim_cross_cal = None
    if med_lag is not None:
        tr_sim_part_cal = _sim(
            graph, p_dur_total, arm="S2", profile=prof_transit,
            faults=part_faults, rediscovery_delay_s=med_lag, seed=42,
        )
        sim_cross_cal = _post_partition_delivery_loss(tr_sim_part_cal, plan, [part_host], warmup_s, p_start, p_end)

    part_summary = {
        "isolated_broker_host": part_host,
        "partition_s": [p_start, p_end],
        "obs_median_reconnect_lag_s": med_lag,
        "obs_reconnect_lags_s": [round(x, 3) for x in obs_lags],
        "obs_cross_rel_loss": round(statistics.median(obs_losses), 5),
        "obs_effective_outage_s": round(statistics.median(obs_outs), 3),
        "sim_tau0_cross_rel_loss": sim_cross0["cross_rel_loss"],
        "sim_tau0_effective_outage_s": sim_cross0["effective_outage_s"],
        "sim_calibrated_tau_outage_s": sim_cross_cal["effective_outage_s"] if sim_cross_cal else None,
        "resumed_streams": resumed_counts,
    }
    print(
        f"[mqtt:{name}] 10s tc partition on {part_host}: "
        f"obs_lag={med_lag}s, obs_outage={part_summary['obs_effective_outage_s']}s "
        f"(sim_tau0={sim_cross0['effective_outage_s']}s)",
        flush=True,
    )

    return {
        "scenario": name,
        "hosts": len(plan["hosts"]),
        "apps": len(plan["apps"]),
        "brokers": sorted(plan["brokers"]),
        "topics": len(plan["topics"]),
        "mqtt_caveats": plan["mqtt"]["caveats"],
        "plan_broker_service_ms": plan_broker_ms,
        "obs_mosquitto_transit_ms": obs_transit_ms,
        "mm1_inverted_broker_svc_ms": inv_broker_svc_ms,
        "steady_state": ss_summary,
        "crashes": crash_results,
        "partition": part_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "mqtt_backend_eval"))
    ap.add_argument("--scenarios", default=",".join(SCENARIOS.keys()))
    ap.add_argument("--duration", type=float, default=35.0)
    ap.add_argument("--warmup", type=float, default=5.0)
    ap.add_argument("--ss-reps", type=int, default=3)
    ap.add_argument("--fault-reps", type=int, default=2)
    ap.add_argument("--smoke", action="store_true", help="Fast smoke run (15s, 1 rep)")
    args = ap.parse_args()

    if args.smoke:
        args.duration, args.warmup, args.ss_reps, args.fault_reps = 15.0, 3.0, 1, 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = out_dir / "work"
    t0 = time.time()

    chosen = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    per_scenario: Dict[str, Any] = {}
    for name in chosen:
        rel_path, host_targets, part_host = SCENARIOS[name]
        per_scenario[name] = evaluate_scenario(
            name, rel_path, host_targets, part_host, work_root,
            duration_s=args.duration, warmup_s=args.warmup,
            ss_reps=args.ss_reps, fault_reps=args.fault_reps,
        )

    payload = {
        "mosquitto_version": _mosquitto_version(),
        "paho_mqtt_version": "2.1.0",
        "duration_s": args.duration,
        "warmup_s": args.warmup,
        "ss_reps": args.ss_reps,
        "fault_reps": args.fault_reps,
        "wall_time_s": round(time.time() - t0, 1),
        "scenarios": per_scenario,
    }
    out_json = out_dir / "results.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\n[mqtt] Saved results -> {out_json} (wall={payload['wall_time_s']}s)", flush=True)


if __name__ == "__main__":
    main()
