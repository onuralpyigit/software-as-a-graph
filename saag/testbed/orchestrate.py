"""
Testbed workflow: build -> run (with chaos) -> collect -> calibrate -> fidelity.

``run`` has two modes. ``local`` runs the whole scenario in this process over
`LocalTransport` -- no containers, no DDS, application-level faults only -- and
is the quick path for checking the loop end to end. ``docker`` brings the
containers up with ``docker compose``, applies the chaos plan on schedule and
tears them down; it needs Docker and builds an image that downloads
``cyclonedds`` from PyPI.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from saag.core.graph_io import load_graph
from saag.simulation.calibration import TelemetryCalibrator, TelemetryTrace
from saag.simulation.runtime.faults import FaultSpec

from .agent import START_FILE
from .chaos import execute, plan_actions
from .collect import load_run
from .compose import write_testbed
from .deployment import build_deployment

#: Every container must have created its DDS entities within this time.
READY_TIMEOUT_S = 180.0
#: Time for discovery to finish between the last host being ready and the first sample.
DISCOVERY_SETTLE_S = 5.0


def build(scenario: Path, out_dir: Path, duration_s: float, seed: int = 0,
          target_utilization: float = 0.65, qos_semantics: str = "engine",
          open_loop: bool = False, service_work: str = "sleep", carry_payload: bool = False,
          network_gating: bool = False, transport: str = "dds") -> Path:
    plan = build_deployment(scenario, target_utilization=target_utilization,
                            qos_semantics=qos_semantics, open_loop=open_loop,
                            service_work=service_work, carry_payload=carry_payload,
                            network_gating=network_gating, transport=transport)
    if service_work == "cpu":
        # Burned service time is real load: past this machine's cores it is the
        # machine, not the modelled hosts, that saturates.
        stations = sum(1 for a in plan["apps"].values() if a["subscribes"])
        demand = target_utilization * stations
        if demand > (os.cpu_count() or 1):
            raise ValueError(f"service_work='cpu' needs ~{demand:.1f} cores at utilisation "
                             f"{target_utilization} ({stations} stations); this machine has "
                             f"{os.cpu_count()}. Lower --target-utilization or use 'sleep'.")
    plan["source_scenario"] = str(Path(scenario))
    return write_testbed(plan, out_dir, duration_s, seed)


def _load(out_dir: Path) -> Dict[str, Any]:
    return json.loads((Path(out_dir) / "deployment.json").read_text())


def _reset_run_dir(out_dir: Path) -> None:
    for sub in ("telemetry", "control"):
        d = Path(out_dir) / sub
        d.mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            if f.is_file():
                f.unlink()


def _start_together(out_dir: Path, hosts: List[str]) -> float:
    """Release every host at one instant, so a run's windows mean the same on any host count."""
    control = out_dir / "control"
    deadline = time.time() + READY_TIMEOUT_S
    while missing := [h for h in hosts if not (control / f"ready-{h}").exists()]:
        if time.time() > deadline:
            raise TimeoutError(f"hosts not ready after {READY_TIMEOUT_S} s: {missing}")
        time.sleep(0.1)
    start = time.time() + DISCOVERY_SETTLE_S
    pending = control / f"{START_FILE}.tmp"
    pending.write_text(json.dumps({"start_unix": start}))
    pending.rename(control / START_FILE)
    return start


def run(out_dir: Path, duration_s: float, faults: Optional[List[FaultSpec]] = None,
        mode: str = "local", seed: int = 0) -> Dict[str, Any]:
    from .agent import run_host
    from .runtime import LocalTransport, TelemetrySink

    out_dir = Path(out_dir)
    plan = _load(out_dir)
    _reset_run_dir(out_dir)
    chaos = plan_actions(faults or [], plan, duration_s, seed=seed, local=(mode == "local"))
    start = time.time()
    record = {"start_unix": start, "duration_s": duration_s, "mode": mode, "seed": seed,
              "transport": plan.get("transport", "dds"),
              "faults": [f.to_dict() for f in faults or []], "unsupported": chaos.unsupported}
    if plan.get("mqtt", {}).get("caveats"):
        record["mqtt_caveats"] = plan["mqtt"]["caveats"]
    (out_dir / "run.json").write_text(json.dumps(record))
    cpu_p95: Optional[Dict[str, Optional[float]]] = None
    if mode == "local":
        sink = TelemetrySink(out_dir / "telemetry" / "all.jsonl")
        th = threading.Thread(target=run_host, args=(plan, "all", LocalTransport(), sink,
                                                     duration_s, out_dir / "control", seed))
        th.start()
        log = execute(chaos, out_dir / "control", start)
        th.join()
    elif mode == "docker":
        from . import study

        compose = ["docker", "compose", "-f", str(out_dir / "docker-compose.yml")]
        subprocess.run(compose + ["up", "--build", "-d"], check=True)
        try:
            with study.CpuSampler(period_s=1.0) as sampler:
                start = _start_together(out_dir, list(plan["hosts"]))
                (out_dir / "run.json").write_text(json.dumps({**record, "start_unix": start}))
                log = execute(chaos, out_dir / "control", start)
                remaining = start + duration_s + 2.0 - time.time()
                if remaining > 0:
                    time.sleep(remaining)
            cpu_p95 = sampler.p95_by_container(start, start + duration_s)
        finally:
            subprocess.run(compose + ["down"])
    else:
        raise ValueError(f"mode must be 'local' or 'docker', got {mode!r}")
    meta = json.loads((out_dir / "run.json").read_text())
    meta["chaos_log"] = log
    if cpu_p95 is not None:
        meta["docker_cpu_p95"] = cpu_p95
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2))
    return meta


def calibrate(out_dir: Path, warmup_s: float = 2.0) -> Dict[str, Any]:
    """Calibrate on the steady state: after warm-up, before the first fault.

    Rates and service times measured across a fault describe the faulted
    system, not the one the simulator should be parameterised with. Trigger
    policies are the exception -- they are identifiable only from input
    outages -- so they are inferred over the whole run.
    """
    out_dir = Path(out_dir)
    trace = load_run(out_dir)
    meta = json.loads((out_dir / "run.json").read_text())
    first = min((f["start_s"] for f in meta["faults"]), default=trace.end_s)
    steady = trace.window(trace.start_s, first)
    profile = TelemetryCalibrator(warmup_s=warmup_s, infer_policies=False).calibrate(
        steady, source=str(out_dir))
    whole = TelemetryCalibrator(warmup_s=warmup_s).calibrate(trace, source=str(out_dir))
    profile.trigger_policy, profile.trigger_evidence = whole.trigger_policy, whole.trigger_evidence
    profile.provenance["policy_window_s"] = [trace.start_s, trace.end_s]
    d = dataclasses.asdict(profile)
    d["edge_failure_correlation"] = {"|".join(k): v for k, v in profile.edge_failure_correlation.items()}
    (Path(out_dir) / "profile.json").write_text(json.dumps(d, indent=2, sort_keys=True))
    return d


def profile_from_json(d: Dict[str, Any]):
    from saag.simulation.models import RuntimeTelemetryProfile

    d = dict(d)
    d["edge_failure_correlation"] = {tuple(k.split("|", 1)): v
                                     for k, v in d.get("edge_failure_correlation", {}).items()}
    return RuntimeTelemetryProfile(**d)


def simulate_like(out_dir: Path, settings: Optional[Dict[str, Any]] = None,
                  calibrated: bool = False) -> TelemetryTrace:
    """Run `MessageFlowSimulator` on the same scenario, faults and duration as the testbed run."""
    from saag.simulation.message_flow_simulator import MessageFlowSimulator

    out_dir = Path(out_dir)
    plan, meta = _load(out_dir), json.loads((out_dir / "run.json").read_text())
    g = load_graph(Path(plan["source_scenario"]))
    profile = None
    if calibrated:
        profile = profile_from_json(json.loads((out_dir / "profile.json").read_text()))
    faults = [FaultSpec.from_dict(f) for f in meta["faults"]] or None
    # replica_aware: the testbed runs an instance of a multi-hosted component on
    # every host, so a host outage moves it rather than killing it.
    behavior = "open_loop" if plan.get("open_loop") else "reactive"
    kw = {"behavior_model": behavior, "deployment_model": "stations",
          "rng_streams": "per_process", "replica_aware": True,
          "target_utilization": plan["target_utilization"],
          "staleness_periods": plan["staleness_periods"],
          "qos_semantics": plan.get("qos_semantics", "engine"), "dds_status": True,
          "liveliness_lease_s": plan.get("liveliness_lease_s", 1.0),
          "network_gating": bool((plan.get("network") or {}).get("gating")), **(settings or {})}
    res = MessageFlowSimulator(g, duration=meta["duration_s"], seed=meta["seed"], faults=faults,
                               record_events=True, telemetry_profile=profile, **kw).run()
    return TelemetryTrace.from_records(res.events, start_s=0.0, end_s=meta["duration_s"])


def _dead_instances(plan: Dict[str, Any], faults: List[Dict[str, Any]]) -> set:
    """Instances that a permanent crash took down: ``"A"``, or ``"A@H"`` for a replica."""
    dead = set()
    for f in faults:
        if f.get("mode") != "crash":
            continue
        target = f["target"]
        if target in plan["hosts"]:
            residents = plan["hosts"][target]
            dead.update(residents["brokers"])
            for a in residents["apps"]:
                replicated = len(plan["apps"][a].get("hosts", [])) > 1
                dead.add(f"{a}@{target}" if replicated else a)
        else:
            dead.add(target)
    return dead


def health(out_dir: Path, warmup_s: float = 2.0, thresholds: Optional[Any] = None) -> Dict[str, Any]:
    """Compute end-of-simulation Tier-2 component health & operational criticality."""
    from saag.validation.health import observed_operational_criticality, summarize_system_health

    out_dir = Path(out_dir)
    plan = _load(out_dir)
    meta = json.loads((out_dir / "run.json").read_text())
    observed = load_run(out_dir)
    faults = meta.get("faults") or []
    first = min((f["start_s"] for f in faults), default=None)
    summary = summarize_system_health(
        observed,
        plan,
        fault_time=first,
        warmup_s=warmup_s,
        faults=faults,
        docker_cpu_p95=meta.get("docker_cpu_p95"),
        thresholds=thresholds,
    )
    if faults:
        op_crit = {}
        for f in faults:
            target = str(f["target"])
            op_crit[target] = observed_operational_criticality(
                observed,
                plan,
                target,
                float(f["start_s"]),
                warmup_s=warmup_s,
                fault_duration_s=f.get("duration_s"),
                health_summary=summary,
            )
        payload: Dict[str, Any] = {
            **summary,
            "operational_criticality": op_crit,
        }
    else:
        payload = summary
    (out_dir / "health_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str)
    )
    return payload


def fidelity(out_dir: Path, calibrated: bool = False, warmup_s: float = 2.0) -> Dict[str, Any]:
    from saag.validation.fidelity import (
        compare_dds_status, compare_fault_response, compare_steady_state, stalled_in_trace)
    from saag.validation.health import (
        compare_health_summaries, observed_operational_criticality, summarize_system_health)

    out_dir = Path(out_dir)
    plan = _load(out_dir)
    meta = json.loads((out_dir / "run.json").read_text())
    observed = load_run(out_dir)
    simulated = simulate_like(out_dir, calibrated=calibrated)
    faults = meta.get("faults") or []
    first = min((f["start_s"] for f in faults), default=meta["duration_s"])
    report = {
        "run": {k: meta[k] for k in ("duration_s", "mode", "seed", "faults", "unsupported")},
        "calibrated": calibrated,
        "steady_state": compare_steady_state(simulated.window(warmup_s, first),
                                             observed.window(warmup_s, first)),
    }
    if faults:
        targets = {f["target"] for f in faults}
        sim_st = stalled_in_trace(simulated, first) - targets
        obs_st = stalled_in_trace(observed, first) - targets
        report["fault_response"] = compare_fault_response({}, {}, sim_st, obs_st)
    report["dds_status"] = compare_dds_status(
        simulated, observed, split_at=first if faults else None,
        dead_instances=_dead_instances(plan, faults))

    obs_health = summarize_system_health(
        observed, plan,
        fault_time=first if faults else None,
        warmup_s=warmup_s,
        faults=faults,
        docker_cpu_p95=meta.get("docker_cpu_p95"),
    )
    sim_health = summarize_system_health(
        simulated, plan,
        fault_time=first if faults else None,
        warmup_s=warmup_s,
        faults=faults,
    )
    report["health_summary"] = {
        "observed": obs_health,
        "simulated": sim_health,
        "comparison": compare_health_summaries(sim_health, obs_health),
    }
    if faults:
        report["operational_criticality"] = {
            "observed": {
                str(f["target"]): observed_operational_criticality(
                    observed, plan, str(f["target"]), float(f["start_s"]),
                    warmup_s=warmup_s, fault_duration_s=f.get("duration_s"),
                    health_summary=obs_health,
                )
                for f in faults
            },
            "simulated": {
                str(f["target"]): observed_operational_criticality(
                    simulated, plan, str(f["target"]), float(f["start_s"]),
                    warmup_s=warmup_s, fault_duration_s=f.get("duration_s"),
                    health_summary=sim_health,
                )
                for f in faults
            },
        }
    name = "fidelity_calibrated.json" if calibrated else "fidelity.json"
    (out_dir / name).write_text(json.dumps(report, indent=2, sort_keys=True, default=str))
    return report
