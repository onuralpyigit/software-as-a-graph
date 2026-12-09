#!/usr/bin/env python3
"""
SoSyM R2 M2 Follow-Up: Validation against an independently authored 7-container
non-linear branching & fan-in Cyclone DDS robotics mesh
(examples/independent_dds_mesh/).

Evaluates:
  1. S2M calibration from one 35 s fault-free trace -> steady-state fidelity on
     3 disjoint runs (uncalibrated S2 vs. calibrated S3).
  2. All 6 upstream/midstream host crashes (docker kill on H_lidar, H_radar,
     H_vision, H_tracker, H_planner, H_safety; 2 reps each -> n = 6 targets,
     supporting non-trivial Spearman rho alongside per-target residuals and
     selective all_of / any_of reactive stall sets).
  3. S2M reactive trigger-policy inference across both conjunctive (all_of) and
     disjunctive (any_of) fan-in nodes from observed crash traces.
  4. 10 s tc network partition isolating H_tracker (2 reps): out-of-sample
     transfer of E1's rediscovery lag (0.592 s).

Usage:
    python3 reproduce/independent_dds_mesh_eval.py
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
from typing import Any, Dict, List, Optional

from scipy.stats import spearmanr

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
from saag.testbed import study  # noqa: E402
from saag.testbed.deployment import build_deployment  # noqa: E402
from saag.validation.fidelity import (  # noqa: E402
    compare_steady_state,
    observed_impact,
    stalled_in_trace,
)

logging.disable(logging.WARNING)

MESH_DIR = ROOT / "examples" / "independent_dds_mesh"
ARCH_JSON = MESH_DIR / "architecture.json"
HOSTS = ("H_lidar", "H_radar", "H_vision", "H_tracker", "H_planner", "H_safety", "H_actuator")
CRASH_HOSTS = ("H_lidar", "H_radar", "H_vision", "H_tracker", "H_planner", "H_safety")


def _container(host: str) -> str:
    return f"mesh-{host.lower()}"


def _write_compose(work_dir: Path, duration_s: float) -> Path:
    services = []
    for h in HOSTS:
        services.append(
            f"  {h}:\n"
            f"    image: saag-testbed:latest\n"
            f"    container_name: {_container(h)}\n"
            f"    entrypoint: [\"python3\", \"/app/mesh_node.py\"]\n"
            f"    cap_add: [NET_ADMIN]\n"
            f"    environment:\n"
            f"      HOST_ID: \"{h}\"\n"
            f"      CONTROL_DIR: \"/control\"\n"
            f"      TELEMETRY_DIR: \"/telemetry\"\n"
            f"      RUN_DURATION_S: \"{duration_s}\"\n"
            f"      DDS_DOMAIN_ID: \"78\"\n"
            f"    volumes:\n"
            f"      - {MESH_DIR}:/app:ro\n"
            f"      - {work_dir / 'control'}:/control\n"
            f"      - {work_dir / 'telemetry'}:/telemetry\n"
            f"    networks: [meshnet]\n"
        )
    yml = "services:\n" + "".join(services) + "networks:\n  meshnet:\n    driver: bridge\n"
    path = work_dir / "docker-compose.yml"
    path.write_text(yml)
    return path


def _container_ip(host: str) -> str:
    res = subprocess.run(
        ["docker", "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", _container(host)],
        capture_output=True, text=True, check=True,
    )
    return res.stdout.strip()


def _apply_tc_isolate(target: str, peers: List[str], block: bool) -> None:
    ips = {h: _container_ip(h) for h in [target] + peers}
    for h in [target] + peers:
        want = [ips[p] for p in peers] if h == target else [ips[target]]
        cmd = "tc qdisc del dev eth0 ingress 2>/dev/null; true"
        if block:
            rules = ["tc qdisc add dev eth0 handle ffff: ingress"]
            rules += [f"tc filter add dev eth0 parent ffff: protocol ip u32 match ip src {ip}/32 action drop" for ip in want]
            cmd += "; " + " && ".join(rules)
        subprocess.run(["docker", "exec", _container(h), "sh", "-c", cmd], check=True)


def run_mesh(
    work_dir: Path,
    duration_s: float,
    kill_host: Optional[str] = None,
    kill_at_s: Optional[float] = None,
    partition_host: Optional[str] = None,
    part_start_s: Optional[float] = None,
    part_dur_s: Optional[float] = None,
) -> TelemetryTrace:
    for sub in ("control", "telemetry"):
        d = work_dir / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    compose_file = _write_compose(work_dir, duration_s)
    compose = ["docker", "compose", "-f", str(compose_file)]
    subprocess.run(compose + ["up", "-d"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 60.0
        while [h for h in HOSTS if not (work_dir / "control" / f"ready-{h}").exists()]:
            if time.time() > deadline:
                raise TimeoutError("Independent DDS mesh containers did not become ready")
            time.sleep(0.1)
        t0 = time.time() + 4.5
        (work_dir / "control" / "start.json").write_text(json.dumps({"start_unix": t0}))

        if kill_host and kill_at_s is not None:
            wait = t0 + kill_at_s - time.time()
            if wait > 0:
                time.sleep(wait)
            subprocess.run(["docker", "kill", _container(kill_host)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif partition_host and part_start_s is not None and part_dur_s is not None:
            peers = [h for h in HOSTS if h != partition_host]
            wait = t0 + part_start_s - time.time()
            if wait > 0:
                time.sleep(wait)
            _apply_tc_isolate(partition_host, peers, block=True)
            wait2 = t0 + part_start_s + part_dur_s - time.time()
            if wait2 > 0:
                time.sleep(wait2)
            _apply_tc_isolate(partition_host, peers, block=False)

        rem = t0 + duration_s + 2.0 - time.time()
        if rem > 0:
            time.sleep(rem)
    finally:
        subprocess.run(compose + ["down", "--remove-orphans"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    records = []
    for f in sorted((work_dir / "telemetry").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                r["time_unix_s"] = float(r["time_unix_s"]) - t0
                records.append(r)
    return TelemetryTrace.from_records(records, start_s=0.0, end_s=duration_s)


def _sim(graph, duration_s: float, profile=None, faults=None, seed: int = 42,
         rediscovery_delay_s: float = 0.0, behavior_model: str = "reactive"):
    res = MessageFlowSimulator(
        graph,
        duration=duration_s,
        seed=seed,
        record_events=True,
        behavior_model=behavior_model,
        deployment_model="stations",
        qos_semantics="dds",
        rng_streams="per_process",
        replica_aware=True,
        telemetry_profile=profile,
        rediscovery_delay_s=rediscovery_delay_s,
    ).run(faults=faults or [])
    return res, TelemetryTrace.from_records(res.events, start_s=0.0, end_s=duration_s)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "results" / "independent_dds_mesh_eval"))
    p.add_argument("--duration", type=float, default=35.0)
    p.add_argument("--warmup", type=float, default=5.0)
    p.add_argument("--e1-rediscovery-s", type=float, default=0.592)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    t_start = time.time()

    graph = load_graph(ARCH_JSON)
    plan = build_deployment(ARCH_JSON, open_loop=False, qos_semantics="dds")

    # 1. Calibration trace + 3 disjoint steady-state evaluation runs
    print("[mesh] Running 35s calibration trace...", flush=True)
    cal_tr = _trim(run_mesh(work_dir / "cal", args.duration), args.warmup)
    profile = TelemetryCalibrator().fit(cal_tr, graph=graph, infer_policies=False)
    print(f"[mesh] Calibrated rates={profile.topic_rate_hz}, service_s={profile.service_time_mean_s}", flush=True)

    _, sim_uncal = _sim(graph, args.duration, profile=None, behavior_model="open_loop")
    _, sim_cal = _sim(graph, args.duration, profile=profile, behavior_model="open_loop")
    sim_uncal_t = _trim(sim_uncal, args.warmup)
    sim_cal_t = _trim(sim_cal, args.warmup)

    ss_uncal, ss_cal = [], []
    for rep in range(3):
        obs = _trim(run_mesh(work_dir / f"ss_{rep}", args.duration), args.warmup)
        c_u = compare_steady_state(sim_uncal_t, obs)
        c_c = compare_steady_state(sim_cal_t, obs)
        ss_uncal.append({m: c_u["metrics"][m]["median_rel_error"] for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")})
        ss_cal.append({m: c_c["metrics"][m]["median_rel_error"] for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")})

    ss_summary = {
        "uncalibrated_median": {m: round(statistics.median(r[m] for r in ss_uncal if r[m] is not None), 4) for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")},
        "calibrated_median": {m: round(statistics.median(r[m] for r in ss_cal if r[m] is not None), 4) for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")},
    }
    print(f"[mesh] Steady-state S2->S3: {ss_summary}", flush=True)

    # 2. All 6 host crashes (2 reps each) -> n=6 Spearman rho + reactive stalls + policy inference
    crash_dur, crash_at = 35.0, 17.0
    crash_results: Dict[str, Any] = {}
    inferred_policies: Dict[str, Dict[str, str]] = {}

    for host in CRASH_HOSTS:
        obs_impacts, obs_stall_sets = [], []
        last_tr = None
        for rep in range(2):
            tr = run_mesh(work_dir / f"crash_{host}_{rep}", crash_dur, kill_host=host, kill_at_s=crash_at)
            last_tr = tr
            obs_impacts.append(observed_impact(tr, crash_at, args.warmup, plan, host))
            obs_stall_sets.append(stalled_in_trace(tr, after=crash_at) - set(study._failed_with(plan, host)))

        # Check S2M trigger-policy inference on crash traces (e.g., H_lidar, H_radar, H_vision, H_tracker)
        if last_tr is not None:
            prof_inf = TelemetryCalibrator().fit(_trim(last_tr, args.warmup), graph=graph, infer_policies=True)
            if prof_inf.trigger_policy:
                inferred_policies[host] = dict(prof_inf.trigger_policy)

        fspec = FaultSpec(target=host, mode=RuntimeFaultMode.CRASH, start=crash_at)
        sim_imps, sim_stalls = [], []
        for seed in (42, 123, 456, 789, 2024):
            res_s, _ = _sim(graph, crash_dur, profile=profile, faults=[fspec], seed=seed, behavior_model="reactive")
            sim_imps.append(float(res_s.delivery_loss))
            sim_stalls.append(set(res_s.stalled_apps) - set(study._failed_with(plan, host)))

        obs_med = statistics.median(obs_impacts)
        sim_med = statistics.median(sim_imps)
        obs_st = obs_stall_sets[0] | obs_stall_sets[1]
        sim_st = sim_stalls[0]
        jacc = (len(obs_st & sim_st) / len(obs_st | sim_st)) if (obs_st | sim_st) else 1.0
        crash_results[host] = {
            "obs_impact": round(obs_med, 4),
            "sim_impact": round(sim_med, 4),
            "abs_err": round(abs(sim_med - obs_med), 4),
            "obs_stalled": sorted(obs_st),
            "sim_stalled": sorted(sim_st),
            "stall_jaccard": round(jacc, 4),
        }
        print(
            f"[mesh] Crash {host:10s}: obs={obs_med:.3f} sim={sim_med:.3f} "
            f"obs_st={sorted(obs_st)} sim_st={sorted(sim_st)} J={jacc:.2f}",
            flush=True,
        )

    obs_vec = [crash_results[h]["obs_impact"] for h in CRASH_HOSTS]
    sim_vec = [crash_results[h]["sim_impact"] for h in CRASH_HOSTS]
    rho_val = float(spearmanr(sim_vec, obs_vec).correlation)
    j_med = statistics.median(crash_results[h]["stall_jaccard"] for h in CRASH_HOSTS)
    j_mean = statistics.mean(crash_results[h]["stall_jaccard"] for h in CRASH_HOSTS)
    print(f"[mesh] Host crashes (n=6): Spearman rho={rho_val:.4f}, median J={j_med:.4f}, mean J={j_mean:.4f}", flush=True)
    print(f"[mesh] Inferred reactive policies: {inferred_policies}", flush=True)

    # 3. 10s tc partition isolating H_tracker (2 reps) + out-of-sample E1 rediscovery lag transfer
    part_dur, part_start, part_len = 50.0, 20.0, 10.0
    part_lags, part_outages, part_obs_cl = [], [], []
    part_topics = {"lidar_scan", "radar_scan", "fused_tracks"}
    for rep in range(2):
        tr = run_mesh(work_dir / f"part_H_tracker_{rep}", part_dur,
                      partition_host="H_tracker", part_start_s=part_start, part_dur_s=part_len)
        lag = estimate_rediscovery_lag(tr, part_start + part_len, part_start, part_topics)
        if lag is not None:
            part_lags.append(float(lag))
        cl, eff_out = _post_partition_delivery_loss(tr, part_start, part_len, args.warmup, part_topics)
        part_obs_cl.append(float(cl))
        part_outages.append(float(eff_out))

    f_part = FaultSpec(target="H_tracker", mode=RuntimeFaultMode.LINK_FLAP, start=part_start, duration=part_len,
                       params={"deterministic": True})
    _, tr_sim0 = _sim(graph, part_dur, profile=profile, faults=[f_part], rediscovery_delay_s=0.0, behavior_model="reactive")
    _, tr_sim1 = _sim(graph, part_dur, profile=profile, faults=[f_part], rediscovery_delay_s=args.e1_rediscovery_s, behavior_model="reactive")
    cl_sim0, out_sim0 = _post_partition_delivery_loss(tr_sim0, part_start, part_len, args.warmup, part_topics)
    cl_sim1, out_sim1 = _post_partition_delivery_loss(tr_sim1, part_start, part_len, args.warmup, part_topics)

    obs_lag = statistics.median(part_lags) if part_lags else None
    obs_out = statistics.median(part_outages)
    obs_cl = statistics.median(part_obs_cl)
    part_summary = {
        "target": "H_tracker",
        "obs_median_lag_s": round(obs_lag, 3) if obs_lag is not None else None,
        "obs_effective_outage_s": round(obs_out, 2),
        "sim_outage_tau0_s": round(out_sim0, 2),
        "sim_outage_tau_e1_s": round(out_sim1, 2),
        "outage_err_tau0_s": round(abs(out_sim0 - obs_out), 2),
        "outage_err_tau_e1_s": round(abs(out_sim1 - obs_out), 2),
        "cross_loss_err_tau0": round(abs(cl_sim0 - obs_cl), 4),
        "cross_loss_err_tau_e1": round(abs(cl_sim1 - obs_cl), 4),
    }
    print(f"[mesh] Partition H_tracker: {part_summary}", flush=True)

    result = {
        "wall_s": round(time.time() - t_start, 2),
        "n_containers": len(HOSTS),
        "n_crash_targets": len(CRASH_HOSTS),
        "calibrated_profile": {
            "topic_rate_hz": profile.topic_rate_hz,
            "service_time_mean_s": profile.service_time_mean_s,
        },
        "steady_state": ss_summary,
        "crashes": {
            "spearman_rho": round(rho_val, 4),
            "median_stall_jaccard": round(j_med, 4),
            "mean_stall_jaccard": round(j_mean, 4),
            "per_host": crash_results,
            "inferred_policies": inferred_policies,
        },
        "partition": part_summary,
    }
    (out_dir / "results.json").write_text(json.dumps(result, indent=2))
    print(f"[mesh] Done in {result['wall_s']}s -> {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
