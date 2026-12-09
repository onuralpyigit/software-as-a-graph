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


def _sim(
    graph: Any,
    duration_s: float,
    profile: Any = None,
    behavior_model: str = "reactive",
    faults: Optional[List[FaultSpec]] = None,
    rediscovery_delay_s: float = 0.0,
    seed: int = 42,
) -> TelemetryTrace:
    res = MessageFlowSimulator(
        graph,
        duration=duration_s,
        seed=seed,
        faults=faults,
        behavior_model=behavior_model,
        deployment_model="stations",
        qos_semantics="dds",
        rng_streams="per_process",
        replica_aware=True,
        telemetry_profile=profile,
        liveliness_lease_s=1.0,
        rediscovery_delay_s=rediscovery_delay_s,
        record_events=True,
    ).run()
    return TelemetryTrace.from_records(res.events, start_s=0.0, end_s=duration_s)


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else 1.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "results" / "independent_dds_mesh_eval"))
    p.add_argument("--duration", type=float, default=35.0)
    p.add_argument("--warmup", type=float, default=5.0)
    p.add_argument("--tau-hat", type=float, default=None)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    t_start = time.time()

    graph = load_graph(ARCH_JSON)
    plan = build_deployment(ARCH_JSON, open_loop=False, qos_semantics="dds")
    subs = study.subscribers_of(plan)

    tau_hat = args.tau_hat
    e1_path = ROOT / "results" / "partition_rediscovery" / "results.json"
    if tau_hat is None and e1_path.exists():
        tau_hat = json.loads(e1_path.read_text()).get("tau_hat_s")
    tau_hat = float(tau_hat or 0.592)

    # 1. Calibration trace + 3 disjoint steady-state evaluation runs
    print("[mesh] Running 35s calibration trace...", flush=True)
    cal_tr = _trim(run_mesh(work_dir / "cal", args.duration), args.warmup)
    prof = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(cal_tr, source="independent_dds_mesh_cal")
    print(f"[mesh] Calibrated rates={prof.msg_rate_per_sec} service={prof.service_time_dist}", flush=True)

    sim_uncal_t = _trim(_sim(graph, args.duration, profile=None, behavior_model="reactive"), args.warmup)
    sim_cal_t = _trim(_sim(graph, args.duration, profile=prof, behavior_model="reactive"), args.warmup)

    ss_uncal, ss_cal = [], []
    for rep in range(3):
        obs = _trim(run_mesh(work_dir / f"ss_{rep}", args.duration), args.warmup)
        c_u = compare_steady_state(sim_uncal_t, obs)["metrics"]
        c_c = compare_steady_state(sim_cal_t, obs)["metrics"]
        ss_uncal.append({m: c_u[m]["median_rel_error"] for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")})
        ss_cal.append({m: c_c[m]["median_rel_error"] for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")})

    def _med(rows, k):
        vs = [x[k] for x in rows if x[k] is not None]
        return round(statistics.median(vs), 4) if vs else None

    ss_summary = {
        "uncalibrated_S2": {m: _med(ss_uncal, m) for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")},
        "calibrated_S3": {m: _med(ss_cal, m) for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")},
    }
    print(f"[mesh] Steady-state S2->S3: {json.dumps(ss_summary)}", flush=True)

    # 2. All 6 host crashes (2 reps each) -> n=6 Spearman rho + reactive stalls + policy inference
    fault_s = args.duration / 2.0
    crash_results: Dict[str, Any] = {}
    inferred_policies: Dict[str, Dict[str, str]] = {}

    for tgt in CRASH_HOSTS:
        failed = study._failed_with(plan, tgt)
        obs_imps, obs_stalls = [], set()
        last_tr = None
        for rep in range(2):
            tr_o = run_mesh(work_dir / f"crash_{tgt}_{rep}", args.duration, kill_host=tgt, kill_at_s=fault_s)
            last_tr = tr_o
            obs_imps.append(observed_impact(tr_o, subs, tgt, fault_s, warmup_s=args.warmup, failed=failed))
            obs_stalls |= (stalled_in_trace(tr_o, fault_s) - {tgt})

        if last_tr is not None:
            prof_inf = TelemetryCalibrator(warmup_s=args.warmup, infer_policies=True).calibrate(
                last_tr, source=f"mesh_crash_{tgt}"
            )
            if prof_inf.trigger_policy:
                inferred_policies[tgt] = dict(prof_inf.trigger_policy)

        sim_imps = []
        sim_stalls = set()
        for seed in (42, 123, 456, 789, 2024):
            tr_s = _sim(graph, args.duration, profile=prof, behavior_model="reactive",
                        faults=[FaultSpec(tgt, RuntimeFaultMode.CRASH, start_s=fault_s)], seed=seed)
            sim_imps.append(observed_impact(tr_s, subs, tgt, fault_s, warmup_s=args.warmup, failed=failed))
            if seed == 42:
                sim_stalls = stalled_in_trace(tr_s, fault_s) - {tgt}

        obs_mean = statistics.mean(obs_imps)
        sim_med = statistics.median(sim_imps)
        # Note: exclude the directly killed host's resident app when comparing downstream stalls,
        # AND keep full stall-set Jaccard (same convention as independent_dds_eval.py).
        jacc = _jaccard(sim_stalls, obs_stalls)
        crash_results[tgt] = {
            "obs_impact": round(obs_mean, 4),
            "sim_impact": round(sim_med, 4),
            "abs_impact_err": round(abs(sim_med - obs_mean), 4),
            "obs_stalled": sorted(obs_stalls),
            "sim_stalled": sorted(sim_stalls),
            "stall_jaccard": round(jacc, 4),
        }
        print(
            f"[mesh] Crash {tgt:10s}: obs={obs_mean:.3f} sim={sim_med:.3f} "
            f"obs_st={sorted(obs_stalls)} sim_st={sorted(sim_stalls)} J={jacc:.2f}",
            flush=True,
        )

    obs_vec = [crash_results[h]["obs_impact"] for h in CRASH_HOSTS]
    sim_vec = [crash_results[h]["sim_impact"] for h in CRASH_HOSTS]
    rho_val = float(spearmanr(sim_vec, obs_vec).correlation)
    j_med = statistics.median(crash_results[h]["stall_jaccard"] for h in CRASH_HOSTS)
    j_mean = statistics.mean(crash_results[h]["stall_jaccard"] for h in CRASH_HOSTS)
    print(f"[mesh] Host crashes (n=6): Spearman rho={rho_val:.4f}, median J={j_med:.4f}, mean J={j_mean:.4f}", flush=True)
    print(f"[mesh] Inferred reactive policies: {json.dumps(inferred_policies)}", flush=True)

    # 3. 10 s tc partition isolating H_tracker (2 reps) + out-of-sample E1 lag transfer
    p_dur_total, p_start, p_len = 45.0, 15.0, 10.0
    p_end = p_start + p_len
    part_obs_lags, part_obs_losses, part_obs_outs = [], [], []
    for rep in range(2):
        tr_p = run_mesh(
            work_dir / f"part_H_tracker_{rep}", p_dur_total,
            partition_host="H_tracker", part_start_s=p_start, part_dur_s=p_len,
        )
        lag = estimate_rediscovery_lag(tr_p, p_start, p_end, ["H_tracker"], plan, warmup_s=args.warmup)["rediscovery_delay_s"]
        cross = _post_partition_delivery_loss(tr_p, plan, ["H_tracker"], args.warmup, p_start, p_end)
        if lag is not None:
            part_obs_lags.append(lag)
        part_obs_losses.append(cross["cross_rel_loss"])
        part_obs_outs.append(cross["effective_outage_s"])

    part_faults = [
        FaultSpec(f"H_tracker|{oh}", RuntimeFaultMode.LINK_FLAP, start_s=p_start, duration_s=p_len,
                  params={"deterministic": True})
        for oh in HOSTS if oh != "H_tracker"
    ]
    tr_su = _sim(graph, p_dur_total, profile=prof, behavior_model="reactive", faults=part_faults, rediscovery_delay_s=0.0)
    tr_sp = _sim(graph, p_dur_total, profile=prof, behavior_model="reactive", faults=part_faults, rediscovery_delay_s=tau_hat)
    cu = _post_partition_delivery_loss(tr_su, plan, ["H_tracker"], args.warmup, p_start, p_end)
    cp = _post_partition_delivery_loss(tr_sp, plan, ["H_tracker"], args.warmup, p_start, p_end)
    obs_med_loss = statistics.median(part_obs_losses)
    obs_med_out = statistics.median(part_obs_outs)
    part_summary = {
        "isolated_host": "H_tracker",
        "tau_hat_from_E1_s": tau_hat,
        "obs_median_rediscovery_lag_s": round(statistics.median(part_obs_lags), 3) if part_obs_lags else None,
        "obs_cross_rel_loss": round(obs_med_loss, 5),
        "obs_effective_outage_s": round(obs_med_out, 3),
        "sim_unpatched_cross_rel_loss": cu["cross_rel_loss"],
        "sim_unpatched_outage_s": cu["effective_outage_s"],
        "sim_unpatched_abs_loss_err": round(abs(cu["cross_rel_loss"] - obs_med_loss), 5),
        "sim_unpatched_abs_outage_err_s": round(abs(cu["effective_outage_s"] - obs_med_out), 3),
        "sim_closed_loop_cross_rel_loss": cp["cross_rel_loss"],
        "sim_closed_loop_outage_s": cp["effective_outage_s"],
        "sim_closed_loop_abs_loss_err": round(abs(cp["cross_rel_loss"] - obs_med_loss), 5),
        "sim_closed_loop_abs_outage_err_s": round(abs(cp["effective_outage_s"] - obs_med_out), 3),
    }
    print(f"[mesh] Partition H_tracker: {json.dumps(part_summary)}", flush=True)

    result = {
        "wall_s": round(time.time() - t_start, 2),
        "n_containers": len(HOSTS),
        "n_crash_targets": len(CRASH_HOSTS),
        "calibrated_profile": {
            "msg_rate_per_sec": prof.msg_rate_per_sec,
            "service_time_dist": prof.service_time_dist,
        },
        "steady_state": ss_summary,
        "host_crashes": {
            "n_targets": len(CRASH_HOSTS),
            "spearman_rho": round(rho_val, 4),
            "median_stall_jaccard": round(j_med, 4),
            "mean_stall_jaccard": round(j_mean, 4),
            "inferred_policies": inferred_policies,
            "per_target": crash_results,
        },
        "partition": part_summary,
    }
    (out_dir / "results.json").write_text(json.dumps(result, indent=2))
    print(f"[mesh] Done in {result['wall_s']}s -> {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
