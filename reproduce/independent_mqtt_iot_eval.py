#!/usr/bin/env python3
"""
SoSyM Option A: Validation against an independently authored 7-container native
MQTT 5.0 / Eclipse Mosquitto smart-building IoT mesh
(examples/independent_mqtt_iot/).

Uses two dedicated official ``eclipse-mosquitto:2.0`` broker containers
(H_broker_ingest, H_broker_control) + five independent paho-mqtt Python app
containers with real SHA-256 CPU work and ZERO ``saag`` imports.

Evaluates:
  1. S2M calibration from one 35 s fault-free trace -> steady-state fidelity on
     3 disjoint runs (uncalibrated S2 vs. S3_abstain vs. S3_transit).
  2. All 6 host & broker crashes (docker kill on H_broker_ingest, H_broker_control,
     H_temp, H_motion, H_aggregator, H_controller; 2 reps each -> n = 6 targets,
     Spearman rho, exact reactive all_of/any_of & broker-induced stall sets).
  3. S2M reactive trigger-policy inference across both conjunctive (all_of) and
     disjunctive (any_of) services from observed crash traces.
  4. 10 s tc network partition isolating H_broker_ingest (2 reps): measures real
     TCP/MQTT keepalive disconnect + reconnect/resubscribe recovery lag and
     compares against I_dyn (tau = 0 vs. calibrated tau).

Usage:
    python3 reproduce/independent_mqtt_iot_eval.py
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

IOT_DIR = ROOT / "examples" / "independent_mqtt_iot"
ARCH_JSON = IOT_DIR / "architecture.json"
BROKER_HOSTS = ("H_broker_ingest", "H_broker_control")
APP_HOSTS = ("H_temp", "H_motion", "H_aggregator", "H_controller", "H_actuator")
ALL_HOSTS = BROKER_HOSTS + APP_HOSTS
CRASH_HOSTS = ("H_broker_ingest", "H_broker_control", "H_temp", "H_motion", "H_aggregator", "H_controller")
MOSQUITTO_IMAGE = "eclipse-mosquitto:2.0"


def _container(host: str) -> str:
    return f"iot-{host.lower()}"


def _write_compose(work_dir: Path, duration_s: float) -> Path:
    conf = work_dir / "mosquitto.conf"
    conf.write_text(
        "listener 1883 0.0.0.0\n"
        "allow_anonymous true\n"
        "max_queued_messages 1000\n"
        "persistence false\n"
        "log_dest none\n"
    )
    services = []
    for bh in BROKER_HOSTS:
        services.append(
            f"  {bh}:\n"
            f"    image: {MOSQUITTO_IMAGE}\n"
            f"    container_name: {_container(bh)}\n"
            f"    hostname: {_container(bh)}\n"
            f"    volumes:\n"
            f"      - {conf}:/mosquitto/config/mosquitto.conf:ro\n"
            f"    networks: [iotnet]\n"
        )
    for ah in APP_HOSTS:
        services.append(
            f"  {ah}:\n"
            f"    image: saag-testbed-mqtt:latest\n"
            f"    container_name: {_container(ah)}\n"
            f"    hostname: {_container(ah)}\n"
            f"    entrypoint: [\"python3\", \"/app/iot_node.py\"]\n"
            f"    cap_add: [NET_ADMIN]\n"
            f"    depends_on: [H_broker_ingest, H_broker_control]\n"
            f"    environment:\n"
            f"      HOST_ID: \"{ah}\"\n"
            f"      CONTROL_DIR: \"/control\"\n"
            f"      TELEMETRY_DIR: \"/telemetry\"\n"
            f"      RUN_DURATION_S: \"{duration_s}\"\n"
            f"      MQTT_KEEPALIVE_S: \"2\"\n"
            f"    volumes:\n"
            f"      - {IOT_DIR}:/app:ro\n"
            f"      - {work_dir / 'control'}:/control\n"
            f"      - {work_dir / 'telemetry'}:/telemetry\n"
            f"    networks: [iotnet]\n"
        )
    yml = "services:\n" + "".join(services) + "networks:\n  iotnet:\n    driver: bridge\n"
    path = work_dir / "docker-compose.yml"
    path.write_text(yml)
    return path


def _container_ip(host: str) -> str:
    res = subprocess.run(
        ["docker", "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", _container(host)],
        capture_output=True, text=True, check=True,
    )
    return res.stdout.strip()


def _apply_tc_isolate_broker(broker_host: str, app_hosts: List[str], block: bool) -> None:
    """Block/unblock both ingress and egress traffic to *broker_host* from every app container."""
    bip = _container_ip(broker_host)
    for ah in app_hosts:
        cmd = "tc qdisc del dev eth0 ingress 2>/dev/null; tc qdisc del dev eth0 root 2>/dev/null; true"
        if block:
            cmd += (
                "; tc qdisc add dev eth0 handle ffff: ingress && "
                f"tc filter add dev eth0 parent ffff: protocol ip u32 match ip src {bip}/32 action drop && "
                "tc qdisc add dev eth0 root handle 1: prio && "
                f"tc filter add dev eth0 parent 1: protocol ip u32 match ip dst {bip}/32 action drop"
            )
        subprocess.run(["docker", "exec", _container(ah), "sh", "-c", cmd], check=True)


def run_iot(
    work_dir: Path,
    duration_s: float,
    kill_host: Optional[str] = None,
    kill_at_s: Optional[float] = None,
    partition_broker: Optional[str] = None,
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
        while [h for h in APP_HOSTS if not (work_dir / "control" / f"ready-{h}").exists()]:
            if time.time() > deadline:
                raise TimeoutError("Independent MQTT IoT containers did not become ready")
            time.sleep(0.1)
        t0 = time.time() + 3.0
        (work_dir / "control" / "start.json").write_text(json.dumps({"start_unix": t0}))

        if kill_host and kill_at_s is not None:
            wait = t0 + kill_at_s - time.time()
            if wait > 0:
                time.sleep(wait)
            subprocess.run(["docker", "kill", _container(kill_host)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif partition_broker and part_start_s is not None and part_dur_s is not None:
            wait = t0 + part_start_s - time.time()
            if wait > 0:
                time.sleep(wait)
            _apply_tc_isolate_broker(partition_broker, list(APP_HOSTS), block=True)
            wait2 = t0 + part_start_s + part_dur_s - time.time()
            if wait2 > 0:
                time.sleep(wait2)
            _apply_tc_isolate_broker(partition_broker, list(APP_HOSTS), block=False)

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
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "independent_mqtt_iot_eval"))
    ap.add_argument("--duration", type=float, default=35.0)
    ap.add_argument("--warmup", type=float, default=5.0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    t_start = time.time()

    graph = load_graph(ARCH_JSON)
    plan = build_deployment(ARCH_JSON, open_loop=False, qos_semantics="dds", transport="mqtt")
    subs = study.subscribers_of(plan)

    # 1. Calibration trace + 3 disjoint steady-state runs
    print("[mqtt-iot] Running 35s calibration trace...", flush=True)
    cal_tr = _trim(run_iot(work_dir / "cal", args.duration), args.warmup)
    prof_abs = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(
        cal_tr, source="independent_mqtt_iot_cal", plan=plan, infer_broker_transit=False
    )
    prof_trn = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(
        cal_tr, source="independent_mqtt_iot_cal", plan=plan, infer_broker_transit=True
    )
    print(
        f"[mqtt-iot] Calibrated rates={prof_trn.msg_rate_per_sec} "
        f"app_svc={ {k: round(v['mean_s']*1000, 2) for k, v in prof_trn.service_time_dist.items()} } "
        f"broker_transit_ms={ {k: round(v['mean_s']*1000, 2) for k, v in prof_trn.broker_service_time_dist.items()} }",
        flush=True,
    )

    sim_uncal = _trim(_sim(graph, args.duration, profile=None), args.warmup)
    sim_abs = _trim(_sim(graph, args.duration, profile=prof_abs), args.warmup)
    sim_trn = _trim(_sim(graph, args.duration, profile=prof_trn), args.warmup)

    ss_u, ss_a, ss_t = [], [], []
    for rep in range(3):
        obs = _trim(run_iot(work_dir / f"ss_{rep}", args.duration), args.warmup)
        for bucket, sim_t in ((ss_u, sim_uncal), (ss_a, sim_abs), (ss_t, sim_trn)):
            m = compare_steady_state(sim_t, obs)["metrics"]
            bucket.append({k: m[k]["median_rel_error"] for k in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")})

    def _med(rows, k):
        vs = [x[k] for x in rows if x[k] is not None]
        return round(statistics.median(vs), 4) if vs else None

    ss_summary = {
        "uncalibrated_S2": {k: _med(ss_u, k) for k in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")},
        "calibrated_S3_abstain": {k: _med(ss_a, k) for k in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")},
        "calibrated_S3_transit": {k: _med(ss_t, k) for k in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")},
    }
    print(f"[mqtt-iot] Steady-state S2 -> S3_abstain -> S3_transit: {json.dumps(ss_summary)}", flush=True)

    # 2. All 6 host/broker crashes (2 reps each) -> n=6 Spearman rho + reactive stalls + policy inference
    fault_s = args.duration / 2.0
    crash_results: Dict[str, Any] = {}
    inferred_policies: Dict[str, Dict[str, str]] = {}
    all_crash_traces: List[TelemetryTrace] = []

    for tgt in CRASH_HOSTS:
        failed = study._failed_with(plan, tgt)
        obs_imps, obs_stalls = [], set()
        last_tr = None
        for rep in range(2):
            tr_o = run_iot(work_dir / f"crash_{tgt}_{rep}", args.duration, kill_host=tgt, kill_at_s=fault_s)
            last_tr = tr_o
            obs_imps.append(observed_impact(tr_o, subs, tgt, fault_s, warmup_s=args.warmup, failed=failed))
            obs_stalls |= (stalled_in_trace(tr_o, fault_s) - {tgt})

        if last_tr is not None:
            all_crash_traces.append(last_tr)
            prof_inf = TelemetryCalibrator(warmup_s=args.warmup, infer_policies=True).calibrate(
                last_tr, source=f"mqtt_iot_crash_{tgt}"
            )
            if prof_inf.trigger_policy:
                inferred_policies[tgt] = dict(prof_inf.trigger_policy)

        sim_imps = []
        sim_stalls = set()
        for seed in (42, 123, 456, 789, 2024):
            tr_s = _sim(
                graph, args.duration, profile=prof_trn, behavior_model="reactive",
                faults=[FaultSpec(tgt, RuntimeFaultMode.CRASH, start_s=fault_s)], seed=seed,
            )
            sim_imps.append(observed_impact(tr_s, subs, tgt, fault_s, warmup_s=args.warmup, failed=failed))
            if seed == 42:
                sim_stalls = stalled_in_trace(tr_s, fault_s) - {tgt}

        obs_mean = statistics.mean(obs_imps)
        sim_med = statistics.median(sim_imps)
        jacc = _jaccard(sim_stalls, obs_stalls)
        crash_results[tgt] = {
            "kind": "broker_host" if tgt in BROKER_HOSTS else "app_host",
            "obs_impact": round(obs_mean, 4),
            "sim_impact": round(sim_med, 4),
            "abs_impact_err": round(abs(sim_med - obs_mean), 4),
            "obs_stalled": sorted(obs_stalls),
            "sim_stalled": sorted(sim_stalls),
            "stall_jaccard": round(jacc, 4),
        }
        print(
            f"[mqtt-iot] Crash {tgt:16s}: obs={obs_mean:.3f} sim={sim_med:.3f} "
            f"obs_st={sorted(obs_stalls)} sim_st={sorted(sim_stalls)} J={jacc:.2f}",
            flush=True,
        )

    obs_vec = [crash_results[h]["obs_impact"] for h in CRASH_HOSTS]
    sim_vec = [crash_results[h]["sim_impact"] for h in CRASH_HOSTS]
    rho_val = float(spearmanr(sim_vec, obs_vec).correlation)
    j_med = statistics.median(crash_results[h]["stall_jaccard"] for h in CRASH_HOSTS)
    j_mean = statistics.mean(crash_results[h]["stall_jaccard"] for h in CRASH_HOSTS)
    print(f"[mqtt-iot] Crashes (n=6): Spearman rho={rho_val:.4f}, median J={j_med:.4f}, mean J={j_mean:.4f}", flush=True)
    print(f"[mqtt-iot] Inferred reactive policies: {json.dumps(inferred_policies)}", flush=True)

    # 3. 10 s tc network partition isolating H_broker_ingest (2 reps)
    p_dur_total, p_start, p_len = 45.0, 15.0, 10.0
    p_end = p_start + p_len
    part_lags, part_losses, part_outs = [], [], []
    for rep in range(2):
        tr_p = run_iot(
            work_dir / f"part_H_broker_ingest_{rep}", p_dur_total,
            partition_broker="H_broker_ingest", part_start_s=p_start, part_dur_s=p_len,
        )
        est = estimate_rediscovery_lag(tr_p, p_start, p_end, ["H_broker_ingest"], plan, warmup_s=args.warmup)
        # Note: all app->app traffic over B_ingest crosses H_broker_ingest; compute lag directly
        # across all B_ingest-routed streams if cross-host estimate is empty (apps are all outside H_broker_ingest).
        lag = est["rediscovery_delay_s"]
        if lag is None:
            ing_topics = set(plan["brokers"]["B_ingest"]["routes"])
            first_after: Dict[tuple, float] = {}
            pre_set = set()
            for e in tr_p.events:
                if e["kind"] != "deliver" or e.get("topic") not in ing_topics:
                    continue
                k = (e["app"], e["topic"])
                t = float(e["t"])
                if args.warmup <= t < p_start:
                    pre_set.add(k)
                elif t >= p_end and k not in first_after:
                    first_after[k] = t
            vals = [max(0.0, first_after[k] - p_end) for k in pre_set if k in first_after]
            lag = statistics.median(vals) if vals else None
        if lag is not None:
            part_lags.append(float(lag))
        # Effective outage across B_ingest-routed deliveries
        ing_topics = set(plan["brokers"]["B_ingest"]["routes"])
        pre_n = sum(1 for e in tr_p.events if e["kind"] == "deliver" and e.get("topic") in ing_topics and args.warmup <= e["t"] < p_start)
        post_n = sum(1 for e in tr_p.events if e["kind"] == "deliver" and e.get("topic") in ing_topics and p_start <= e["t"] < p_dur_total)
        pre_rate = pre_n / max(1e-9, p_start - args.warmup)
        post_dur = p_dur_total - p_start
        exp_post = pre_rate * post_dur
        rel_loss = max(0.0, 1.0 - post_n / exp_post) if exp_post > 0 else 0.0
        part_losses.append(rel_loss)
        part_outs.append(rel_loss * post_dur)

    part_faults = [
        FaultSpec(f"H_broker_ingest|{ah}", RuntimeFaultMode.LINK_FLAP, start_s=p_start, duration_s=p_len,
                  params={"deterministic": True})
        for ah in APP_HOSTS
    ]
    med_lag = round(statistics.median(part_lags), 3) if part_lags else None

    def _sim_ing_outage(tau: float) -> Dict[str, float]:
        tr_s = _sim(graph, p_dur_total, profile=prof_trn, behavior_model="reactive",
                    faults=part_faults, rediscovery_delay_s=tau, seed=42)
        ing_topics = set(plan["brokers"]["B_ingest"]["routes"])
        pre_n = sum(1 for e in tr_s.events if e["kind"] == "deliver" and e.get("topic") in ing_topics and args.warmup <= e["t"] < p_start)
        post_n = sum(1 for e in tr_s.events if e["kind"] == "deliver" and e.get("topic") in ing_topics and p_start <= e["t"] < p_dur_total)
        pre_rate = pre_n / max(1e-9, p_start - args.warmup)
        post_dur = p_dur_total - p_start
        exp_post = pre_rate * post_dur
        rl = max(0.0, 1.0 - post_n / exp_post) if exp_post > 0 else 0.0
        return {"rel_loss": round(rl, 5), "effective_outage_s": round(rl * post_dur, 3)}

    s0_out = _sim_ing_outage(0.0)
    mqtt_eval_path = ROOT / "results" / "mqtt_backend_eval" / "results.json"
    tau_oos = 0.885
    if mqtt_eval_path.exists():
        mdata = json.loads(mqtt_eval_path.read_text())
        mlags = [
            float(v["partition"]["obs_median_reconnect_lag_s"])
            for v in (mdata.get("scenarios") or {}).values()
            if (v.get("partition") or {}).get("obs_median_reconnect_lag_s") is not None
        ]
        if mlags:
            tau_oos = round(statistics.median(mlags), 3)
    soos_out = _sim_ing_outage(tau_oos)
    sc_out = _sim_ing_outage(med_lag) if med_lag is not None else None
    part_summary = {
        "isolated_broker_host": "H_broker_ingest",
        "tau_oos_from_mqtt_corpus_s": tau_oos,
        "obs_median_reconnect_lag_s": med_lag,
        "obs_reconnect_lags_s": [round(x, 3) for x in part_lags],
        "obs_rel_loss": round(statistics.median(part_losses), 5),
        "obs_effective_outage_s": round(statistics.median(part_outs), 3),
        "sim_tau0": s0_out,
        "sim_oos_tau": soos_out,
        "sim_calibrated_tau": sc_out,
    }
    print(f"[mqtt-iot] 10s tc broker partition: {json.dumps(part_summary)}", flush=True)

    payload = {
        "application": "independent_mqtt_iot",
        "mosquitto_image": MOSQUITTO_IMAGE,
        "containers": len(ALL_HOSTS),
        "brokers": list(BROKER_HOSTS),
        "crash_targets": len(CRASH_HOSTS),
        "wall_time_s": round(time.time() - t_start, 1),
        "calibrated_rates_hz": {k: round(v, 3) for k, v in prof_trn.msg_rate_per_sec.items()},
        "calibrated_app_service_ms": {k: round(v["mean_s"] * 1000.0, 3) for k, v in prof_trn.service_time_dist.items()},
        "calibrated_broker_transit_ms": {k: round(v["mean_s"] * 1000.0, 3) for k, v in prof_trn.broker_service_time_dist.items()},
        "steady_state": ss_summary,
        "crashes": crash_results,
        "crash_summary": {
            "n_targets": len(CRASH_HOSTS),
            "spearman_rho": round(rho_val, 4),
            "median_stall_jaccard": round(j_med, 4),
            "mean_stall_jaccard": round(j_mean, 4),
            "max_abs_impact_err": round(max(v["abs_impact_err"] for v in crash_results.values()), 4),
        },
        "inferred_trigger_policies": inferred_policies,
        "partition": part_summary,
    }
    out_json = out_dir / "results.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\n[mqtt-iot] Saved results -> {out_json} (wall={payload['wall_time_s']}s)", flush=True)


if __name__ == "__main__":
    main()
