#!/usr/bin/env python3
"""
Experiment E3: Validation of the digital twin prototype against an independently
authored, non-stub Cyclone DDS application (examples/independent_dds_pipeline/).

Addresses PEER_REVIEW.md M6 (external validity): the 4-container robotics pipeline
uses real Cyclone DDS IDL structs, real SHA-256/filtering CPU work (no time.sleep),
and genuine event-driven callbacks, importing ZERO code from saag.

Evaluates:
  1. S2M calibration from a 35 s fault-free trace -> steady-state fidelity on 3 disjoint
     runs (uncalibrated declared model vs. S2M-calibrated I_dyn).
  2. Host-crash impact ranking and reactive stall-set fidelity (docker kill on H_sensor,
     H_perception, H_planner; 2 reps each) against real event-driven cascades.
  3. 10 s tc network partition isolating H_perception (2 reps): checks whether the
     closed-loop rediscovery lag calibrated in E1 (on SaG's own topologies, zero
     refitting on this app) reduces post-partition delivery-loss error on an
     independent DDS application.

Usage:
    python3 reproduce/independent_dds_eval.py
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

PIPELINE_DIR = ROOT / "examples" / "independent_dds_pipeline"
ARCH_JSON = PIPELINE_DIR / "architecture.json"
HOSTS = ("H_sensor", "H_perception", "H_planner", "H_monitor")
SCRIPT_BY_HOST = {
    "H_sensor": "sensor_node.py",
    "H_perception": "perception_node.py",
    "H_planner": "planner_node.py",
    "H_monitor": "monitor_node.py",
}


def _write_compose(work_dir: Path, duration_s: float) -> Path:
    services = []
    for h in HOSTS:
        cname = f"indep-{h.lower()}"
        services.append(
            f"  {h}:\n"
            f"    image: saag-testbed:latest\n"
            f"    container_name: {cname}\n"
            f"    entrypoint: [\"python3\", \"/app/{SCRIPT_BY_HOST[h]}\"]\n"
            f"    cap_add: [NET_ADMIN]\n"
            f"    environment:\n"
            f"      HOST_ID: \"{h}\"\n"
            f"      CONTROL_DIR: \"/control\"\n"
            f"      TELEMETRY_DIR: \"/telemetry\"\n"
            f"      RUN_DURATION_S: \"{duration_s}\"\n"
            f"      DDS_DOMAIN_ID: \"77\"\n"
            f"    volumes:\n"
            f"      - {PIPELINE_DIR}:/app:ro\n"
            f"      - {work_dir / 'control'}:/control\n"
            f"      - {work_dir / 'telemetry'}:/telemetry\n"
            f"    networks: [ddsnet]\n"
        )
    yml = "services:\n" + "".join(services) + "networks:\n  ddsnet:\n    driver: bridge\n"
    path = work_dir / "docker-compose.yml"
    path.write_text(yml)
    return path


def _container(host: str) -> str:
    return f"indep-{host.lower()}"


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


def run_independent_pipeline(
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
        # Wait for all 4 independent containers to signal ready
        deadline = time.time() + 60.0
        while [h for h in HOSTS if not (work_dir / "control" / f"ready-{h}").exists()]:
            if time.time() > deadline:
                raise TimeoutError("Independent DDS containers did not become ready")
            time.sleep(0.1)
        t0 = time.time() + 4.0  # discovery settle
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
                if 0.0 <= r["time_unix_s"] <= duration_s:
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duration", type=float, default=35.0)
    ap.add_argument("--warmup", type=float, default=5.0)
    ap.add_argument("--tau-hat", type=float, default=None,
                    help="Override E1 rediscovery lag; defaults to reading results/partition_rediscovery/results.json")
    ap.add_argument("--output", type=Path, default=ROOT / "results" / "independent_dds_eval")
    args = ap.parse_args()

    t0 = time.time()
    args.output.mkdir(parents=True, exist_ok=True)
    graph = load_graph(ARCH_JSON)
    plan = build_deployment(ARCH_JSON, open_loop=False, qos_semantics="dds")
    subs = study.subscribers_of(plan)

    tau_hat = args.tau_hat
    e1_path = ROOT / "results" / "partition_rediscovery" / "results.json"
    if tau_hat is None and e1_path.exists():
        tau_hat = json.loads(e1_path.read_text()).get("tau_hat_s")
    tau_hat = float(tau_hat or 0.0)

    # 1. Calibration run (35 s fault-free)
    obs_cal_full = run_independent_pipeline(args.output / "work", args.duration)
    obs_cal = _trim(obs_cal_full, args.warmup)
    cal = TelemetryCalibrator(warmup_s=0.0, infer_policies=False)
    prof = cal.calibrate(obs_cal, source="independent_dds_cal")
    print(f"[E3 cal] calibrated rates={prof.msg_rate_per_sec} service={prof.service_time_dist}", flush=True)

    # 2. Disjoint steady-state evaluation (3 reps)
    sim_uncal = _trim(_sim(graph, args.duration, profile=None, behavior_model="reactive"), args.warmup)
    sim_cal = _trim(_sim(graph, args.duration, profile=prof, behavior_model="reactive"), args.warmup)
    ss_uncal, ss_cal = [], []
    for r in range(3):
        obs = _trim(run_independent_pipeline(args.output / "work", args.duration), args.warmup)
        c_u = compare_steady_state(sim_uncal, obs)["metrics"]
        c_c = compare_steady_state(sim_cal, obs)["metrics"]
        ss_uncal.append({m: c_u[m]["median_rel_error"] for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")})
        ss_cal.append({m: c_c[m]["median_rel_error"] for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")})

    def _med(rows, k):
        vs = [x[k] for x in rows if x[k] is not None]
        return round(statistics.median(vs), 4) if vs else None

    steady_summary = {
        "uncalibrated_S2": {m: _med(ss_uncal, m) for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")},
        "calibrated_S3": {m: _med(ss_cal, m) for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")},
    }
    print(f"[E3 steady] {json.dumps(steady_summary)}", flush=True)

    # 3. Host crashes (docker kill H_sensor, H_perception, H_planner; 2 reps each)
    fault_s = args.duration / 2.0
    crash_targets = ("H_sensor", "H_perception", "H_planner")
    crash_rows: Dict[str, Any] = {}
    obs_imp_map, sim_imp_map = {}, {}
    h_perception_traces: List[TelemetryTrace] = []
    for tgt in crash_targets:
        failed = study._failed_with(plan, tgt)
        obs_imps, obs_stalls = [], set()
        for r in range(2):
            tr_o = run_independent_pipeline(args.output / "work", args.duration, kill_host=tgt, kill_at_s=fault_s)
            if tgt == "H_perception":
                h_perception_traces.append(tr_o)
            obs_imps.append(observed_impact(tr_o, subs, tgt, fault_s, warmup_s=args.warmup, failed=failed))
            obs_stalls |= (stalled_in_trace(tr_o, fault_s) - {tgt})
        tr_s = _sim(graph, args.duration, profile=prof, behavior_model="reactive",
                    faults=[FaultSpec(tgt, RuntimeFaultMode.CRASH, start_s=fault_s)])
        sim_imp = observed_impact(tr_s, subs, tgt, fault_s, warmup_s=args.warmup, failed=failed)
        sim_stalls = stalled_in_trace(tr_s, fault_s) - {tgt}
        obs_mean = statistics.mean(obs_imps)
        obs_imp_map[tgt] = obs_mean
        sim_imp_map[tgt] = sim_imp
        crash_rows[tgt] = {
            "obs_impact": round(obs_mean, 4),
            "sim_impact": round(sim_imp, 4),
            "abs_impact_err": round(abs(sim_imp - obs_mean), 4),
            "obs_stalled": sorted(obs_stalls),
            "sim_stalled": sorted(sim_stalls),
            "stall_jaccard": round(_jaccard(sim_stalls, obs_stalls), 4),
        }
        print(f"[E3 crash] {tgt}: obs={obs_mean:.3f} sim={sim_imp:.3f} J={crash_rows[tgt]['stall_jaccard']}", flush=True)

    # 3b. S2M trigger-policy inference diagnostic on H_perception crash trace (testing S2M recovery of planner's all_of)
    cal_inf = TelemetryCalibrator(warmup_s=args.warmup, infer_policies=True)
    prof_inf = cal_inf.calibrate(h_perception_traces[0], source="independent_dds_h_perception_crash") if h_perception_traces else None
    inferred_policies = dict(prof_inf.trigger_policy) if prof_inf is not None else {}
    print(f"[E3 S2M policy inference on H_perception crash] {inferred_policies}", flush=True)

    rho = float(spearmanr([sim_imp_map[t] for t in crash_targets], [obs_imp_map[t] for t in crash_targets]).correlation)

    # 4. 10 s tc partition isolating H_perception (zero refitting of tau_hat from E1)
    p_dur_total, p_start, p_len = 45.0, 15.0, 10.0
    p_end = p_start + p_len
    part_obs_lags, part_obs_losses, part_obs_outs = [], [], []
    for r in range(2):
        tr_p = run_independent_pipeline(
            args.output / "work", p_dur_total,
            partition_host="H_perception", part_start_s=p_start, part_dur_s=p_len,
        )
        lag = estimate_rediscovery_lag(tr_p, p_start, p_end, ["H_perception"], plan, warmup_s=args.warmup)["rediscovery_delay_s"]
        cross = _post_partition_delivery_loss(tr_p, plan, ["H_perception"], args.warmup, p_start, p_end)
        if lag is not None:
            part_obs_lags.append(lag)
        part_obs_losses.append(cross["cross_rel_loss"])
        part_obs_outs.append(cross["effective_outage_s"])

    part_faults = [
        FaultSpec(f"H_perception|{oh}", RuntimeFaultMode.LINK_FLAP, start_s=p_start, duration_s=p_len,
                  params={"deterministic": True})
        for oh in HOSTS if oh != "H_perception"
    ]
    tr_su = _sim(graph, p_dur_total, profile=prof, behavior_model="reactive", faults=part_faults, rediscovery_delay_s=0.0)
    tr_sp = _sim(graph, p_dur_total, profile=prof, behavior_model="reactive", faults=part_faults, rediscovery_delay_s=tau_hat)
    cu = _post_partition_delivery_loss(tr_su, plan, ["H_perception"], args.warmup, p_start, p_end)
    cp = _post_partition_delivery_loss(tr_sp, plan, ["H_perception"], args.warmup, p_start, p_end)
    obs_med_loss = statistics.median(part_obs_losses)
    obs_med_out = statistics.median(part_obs_outs)
    partition_summary = {
        "isolated_host": "H_perception",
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
    print(f"[E3 partition] {json.dumps(partition_summary)}", flush=True)

    result = {
        "wall_s": round(time.time() - t0, 2),
        "calibrated_profile": {
            "msg_rate_per_sec": prof.msg_rate_per_sec,
            "service_time_dist": prof.service_time_dist,
        },
        "steady_state": steady_summary,
        "host_crashes": {
            "n_targets": len(crash_targets),
            "spearman_rho": round(rho, 4),
            "median_stall_jaccard": round(statistics.median(v["stall_jaccard"] for v in crash_rows.values()), 4),
            "s2m_inferred_policies_from_h_perception_crash": inferred_policies,
            "per_target": crash_rows,
        },
        "partition": partition_summary,
    }
    out_file = args.output / "results.json"
    out_file.write_text(json.dumps(result, indent=2))
    print(f"Saved E3 results to {out_file} (wall={result['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
