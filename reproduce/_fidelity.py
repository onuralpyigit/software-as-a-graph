"""
reproduce/_fidelity.py — shared EDT-SoSyM and fidelity study protocol & testbed helpers
=======================================================================================

Shared protocol-freeze guards, scenario path resolution, deployment-plan
perturbation, telemetry trimming/archiving, and queue-flow simulator helpers
used across the EDT-SoSyM and fidelity scripts (`calibration_drift_eval.py`,
`drift_calibrated_eval.py`, `edt_revision_analyses.py`,
`partition_rediscovery_eval.py`, `independent_dds_eval.py`,
`fidelity_study.py`, `fidelity_study_v2.py`, `h2_1_faithful_replication.py`,
`fidelity_controls_and_audits.py`).
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple

from saag.simulation.calibration import TelemetryTrace
from saag.testbed import orchestrate, study

if TYPE_CHECKING:
    from saag.simulation.runtime.faults import FaultSpec

ROOT = Path(__file__).resolve().parents[1]


def resolve_scenario_path(name: str) -> Path:
    """Resolve short scenario name (e.g. 'atm', 'tiny_system', 'realworld_autoware_ros2')."""
    candidates = (
        ROOT / "data" / "scenarios" / f"{name}.json",
        ROOT / "data" / "scenarios" / f"{name}_system.json",
    )
    for p in candidates:
        if p.exists():
            return p
    matches = sorted((ROOT / "data" / "scenarios").glob(f"*{name}*.json"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Scenario not found: {name}")


def require_frozen(prereg_path: Path, allow_unfrozen: bool = False) -> None:
    """Refuse execution unless *prereg_path* carries a ``**Status: FROZEN`` line."""
    if allow_unfrozen:
        return
    if not prereg_path.exists():
        raise SystemExit(f"Protocol file missing: {prereg_path}")
    lines = prereg_path.read_text(encoding="utf-8").splitlines()
    if not any(line.startswith("**Status: FROZEN") for line in lines):
        raise SystemExit(
            f"{prereg_path.name} is not frozen; freeze and commit it before running "
            "(or pass --allow-unfrozen for local dry-runs)."
        )


def git_provenance() -> Dict[str, Any]:
    """Capture current git HEAD commit and dirty flag."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True
        ).strip()
        return {"commit": commit, "dirty": bool(status)}
    except Exception:
        return {"commit": "unknown", "dirty": True}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of *path*."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_telemetry(tb_dir: Path, dest_gz: Path) -> str:
    """Concatenate sorted ``*.jsonl`` telemetry files into *dest_gz* and return SHA-256."""
    dest_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest_gz, "wb") as out:
        for f in sorted((tb_dir / "telemetry").glob("*.jsonl")):
            with open(f, "rb") as fh:
                shutil.copyfileobj(fh, out)
    return sha256_file(dest_gz)


def trim_trace(trace: TelemetryTrace, warmup_s: float) -> TelemetryTrace:
    """Drop telemetry events strictly before *warmup_s*."""
    kept = [e for e in trace.events if e["t"] >= warmup_s]
    return TelemetryTrace(events=kept, start_s=warmup_s, end_s=trace.end_s)


def run_idyn_sim(
    graph: Any,
    plan: Mapping[str, Any],
    duration_s: float,
    seed: int,
    profile: Any = None,
    behavior_model: str = "open_loop",
    faults: Optional[List[FaultSpec]] = None,
) -> TelemetryTrace:
    """Run ``MessageFlowSimulator`` under station/DDS testbed settings and return a trace."""
    from saag.simulation.message_flow_simulator import MessageFlowSimulator

    kw: Dict[str, Any] = {
        "behavior_model": behavior_model,
        "deployment_model": "stations",
        "qos_semantics": "dds",
        "rng_streams": "per_process",
        "replica_aware": True,
        "target_utilization": plan["target_utilization"],
    }
    if profile is not None:
        kw["telemetry_profile"] = profile
    if faults:
        kw["faults"] = faults
    res = MessageFlowSimulator(
        graph, duration=duration_s, seed=seed, record_events=True, **kw
    ).run()
    return TelemetryTrace.from_records(res.events, start_s=0.0, end_s=duration_s)


def perturb_plan(
    plan: Mapping[str, Any], rate_frac: float = 0.4, service_mult: float = 2.0
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return a deterministically perturbed copy of *plan* and shift metadata."""
    out = copy.deepcopy(dict(plan))
    topics = sorted(out["topics"].keys())
    n_shift = max(1, int(round(len(topics) * rate_frac)))
    shifted_topics: Dict[str, float] = {}
    for idx, t in enumerate(topics[:n_shift]):
        mult = 1.50 if idx % 2 == 0 else 0.65
        out["topics"][t]["rate_hz"] = float(out["topics"][t]["rate_hz"]) * mult
        shifted_topics[t] = mult

    for _a, spec in out["apps"].items():
        for t, mult in shifted_topics.items():
            if t in spec.get("per_publisher_rate", {}):
                spec["per_publisher_rate"][t] = float(spec["per_publisher_rate"][t]) * mult

    loads = study.host_loads(plan)
    ranked_hosts = sorted(loads.keys(), key=lambda h: (-loads[h], h))
    shifted_apps: List[str] = []
    target_host = None
    for h in ranked_hosts:
        subs = [a for a in out["hosts"][h]["apps"] if out["apps"][a].get("subscribes")]
        if subs:
            target_host = h
            for a in sorted(subs):
                cur = float(out["apps"][a].get("service_mean_s", 0.0))
                if cur > 0:
                    out["apps"][a]["service_mean_s"] = cur * service_mult
                    shifted_apps.append(a)
            break

    meta = {
        "shifted_topics": shifted_topics,
        "target_host": target_host,
        "shifted_apps": shifted_apps,
        "service_mult": service_mult,
    }
    return out, meta


def measured_run(
    tb_dir: Path,
    duration_s: float,
    warmup_s: float,
    seed: int,
    mode: str,
) -> Dict[str, Any]:
    """Execute one fault-free counterpart run, sampling 1 Hz Docker container CPU."""
    if mode == "local":
        meta = orchestrate.run(tb_dir, duration_s, [], mode="local", seed=seed)
        return {"meta": meta, "cpu_p95": {}, "last_seen": None}
    with study.CpuSampler(period_s=1.0) as cpu:
        meta = orchestrate.run(tb_dir, duration_s, [], mode="docker", seed=seed)
    start_unix = float(meta["start_unix"])
    return {
        "meta": meta,
        "cpu_p95": cpu.p95_by_container(start_unix + warmup_s, start_unix + duration_s),
        "last_seen": cpu.last_seen(),
    }
