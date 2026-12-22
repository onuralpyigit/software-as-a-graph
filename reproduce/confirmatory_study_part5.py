#!/usr/bin/env python3
"""
Final Cross-Middleware Confirmatory Study Runner (C-H1, C-H2, C-H3).

Protocol: docs/research/fidelity/PREREGISTRATION.md (Part V, FROZEN 2026-12-14).

Strict safeguards:
  1. Register first: refuses to run Docker sweeps unless PREREGISTRATION.md
     contains '**Status: FROZEN (2026-12-14)'.
  2. Strict two-phase blinding: zero top-level imports of MessageFlowSimulator,
     TelemetryCalibrator, compare_steady_state, detect_drift, or statistical
     tests. Phase 1 (`sweep`) runs Docker, checks validity, and seals gzip
     archives with SHA-256 digests. Phase 2 (`analyze`) refuses to run until
     manifest.json is sealed and all SHA-256 checksums verify.
  3. True Docker `cpus: 1` enforcement on C-H1: verifies `"cpus": 1` on every
     host service in docker-compose.yml before executing.
  4. Strictly disjoint calibration and evaluation runs with fresh seeds.

Usage:
    python3 reproduce/confirmatory_study_part5.py generate
    python3 reproduce/confirmatory_study_part5.py sweep --study all --mode docker
    python3 reproduce/confirmatory_study_part5.py analyze
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import logging
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reproduce._fidelity import (  # noqa: E402
    archive_telemetry,
    measured_run,
    resolve_scenario_path,
)
from saag.core.graph_io import load_graph  # noqa: E402
from saag.testbed import study  # noqa: E402
from saag.testbed.collect import load_run  # noqa: E402
from saag.testbed.compose import compose_spec, write_testbed  # noqa: E402
from saag.testbed.deployment import build_deployment  # noqa: E402

logging.disable(logging.WARNING)

PREREG_PATH = ROOT / "docs" / "research" / "fidelity" / "PREREGISTRATION.md"
FREEZE_MARKER = "**Status: FROZEN (2026-12-14)"
CONF_DATA_DIR = ROOT / "data" / "scenarios_confirmatory"
DEFAULT_OUT = ROOT / "results" / "confirmatory_study_v1_20261214"
RESULTS_MD = ROOT / "docs" / "research" / "fidelity" / "CONFIRMATORY_RESULTS.md"

CONF_SEED = 20261214
DURATION_S = 35.0
WARMUP_S = 5.0
MAX_ATTEMPTS = 3
SIM_SEEDS: Tuple[int, ...] = study.SIM_SEEDS

# 8 brand-new confirmatory topology specs (strictly separate from data/scenarios/MANIFEST.json)
NEW_TOPOLOGY_SPECS: Dict[str, Dict[str, Any]] = {
    # 4 brokerless DDS topologies
    "conf_dds_robotics": {
        "seed": 9101, "domain": "robotics", "nodes": 6, "apps": 20, "topics": 16,
        "brokers": 0, "libs": 3, "rate_range": (4.0, 20.0),
    },
    "conf_dds_avionics": {
        "seed": 9102, "domain": "avionics", "nodes": 7, "apps": 24, "topics": 18,
        "brokers": 0, "libs": 4, "rate_range": (4.0, 18.0),
    },
    "conf_dds_telemetry": {
        "seed": 9103, "domain": "telemetry", "nodes": 6, "apps": 26, "topics": 20,
        "brokers": 0, "libs": 3, "rate_range": (3.0, 15.0),
    },
    "conf_dds_factory": {
        "seed": 9104, "domain": "factory_control", "nodes": 8, "apps": 30, "topics": 22,
        "brokers": 0, "libs": 4, "rate_range": (3.0, 15.0),
    },
    # 4 brokered MQTT topologies
    "conf_mqtt_building": {
        "seed": 9201, "domain": "smart_building", "nodes": 6, "apps": 20, "topics": 16,
        "brokers": 2, "libs": 3, "rate_range": (3.0, 16.0),
    },
    "conf_mqtt_grid": {
        "seed": 9202, "domain": "smart_grid", "nodes": 7, "apps": 26, "topics": 20,
        "brokers": 3, "libs": 4, "rate_range": (3.0, 14.0),
    },
    "conf_mqtt_warehouse": {
        "seed": 9203, "domain": "warehouse_iot", "nodes": 6, "apps": 24, "topics": 18,
        "brokers": 2, "libs": 3, "rate_range": (3.0, 15.0),
    },
    "conf_mqtt_clinic": {
        "seed": 9204, "domain": "clinical_iot", "nodes": 8, "apps": 32, "topics": 22,
        "brokers": 3, "libs": 4, "rate_range": (2.0, 12.0),
    },
}

CH1_SCENARIOS: Tuple[str, ...] = (
    "conf_dds_robotics",
    "conf_dds_avionics",
    "conf_dds_telemetry",
    "conf_dds_factory",
    "atm_brokerless",
    "realworld_autoware_ros2_brokerless",
    "realworld_edgex_brokerless",
    "realworld_homeassistant_brokerless",
)

CH2_SCENARIOS: Tuple[str, ...] = (
    "conf_mqtt_building",
    "conf_mqtt_grid",
    "conf_mqtt_warehouse",
    "conf_mqtt_clinic",
    "realworld_homeassistant",
    "realworld_edgex",
    "healthcare",
    "integration_hub_migration",
)

CH3_SCENARIOS: Tuple[Tuple[str, str], ...] = (
    # (scenario_name, transport)
    ("conf_dds_robotics", "dds"),
    ("conf_dds_avionics", "dds"),
    ("conf_dds_telemetry", "dds"),
    ("conf_dds_factory", "dds"),
    ("atm_brokerless", "dds"),
    ("realworld_autoware_ros2_brokerless", "dds"),
    ("conf_mqtt_building", "mqtt"),
    ("conf_mqtt_grid", "mqtt"),
    ("conf_mqtt_warehouse", "mqtt"),
    ("conf_mqtt_clinic", "mqtt"),
    ("realworld_homeassistant", "mqtt"),
    ("healthcare", "mqtt"),
)


# ── Protocol Guard & Helpers ─────────────────────────────────────────────────

def require_frozen(prereg_path: Path = PREREG_PATH, allow_unfrozen: bool = False) -> None:
    if allow_unfrozen:
        return
    if not prereg_path.exists() or FREEZE_MARKER not in prereg_path.read_text(encoding="utf-8"):
        sys.exit(
            f"Refusing to run: {prereg_path} must contain '{FREEZE_MARKER}' before execution."
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info() -> Dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=ROOT, text=True
            ).strip()
        )
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": "unknown", "dirty": True}


def _strip_brokers_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(data)
    broker_ids = {b["id"] for b in out.get("brokers", [])}
    out["brokers"] = []
    rels = out.get("relationships") or {}
    rels["routes"] = []
    if "runs_on" in rels:
        rels["runs_on"] = [r for r in rels["runs_on"] if r.get("from") not in broker_ids]
    out["relationships"] = rels
    return out


def _set_node_cpus_dict(data: Dict[str, Any], cpu_cores: int) -> Dict[str, Any]:
    out = copy.deepcopy(data)
    for n in out.get("nodes", []):
        n["cpu_cores"] = int(cpu_cores)
    return out


def generate_confirmatory_topologies(out_dir: Path = CONF_DATA_DIR) -> Dict[str, Any]:
    """Deterministically generate the 8 brand-new confirmatory topologies and validate WF1-WF3."""
    from tools.generation import GenerationService
    from tools.generation.models import GraphConfig

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {"generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "datasets": {}}

    for name, spec in sorted(NEW_TOPOLOGY_SPECS.items()):
        cfg = GraphConfig(
            nodes=spec["nodes"],
            apps=spec["apps"],
            topics=spec["topics"],
            brokers=max(1, spec["brokers"]),  # generator requires >=1; stripped cleanly when 0
            libs=spec["libs"],
            seed=spec["seed"],
            domain=spec["domain"],
            scenario=name,
        )
        raw = GenerationService(seed=spec["seed"], config=cfg).generate()
        # Normalize rates to realistic bounded range so no synthetic topology saturates host GIL.
        rng = random.Random(spec["seed"] + 555)
        lo_hz, hi_hz = spec["rate_range"]
        for t in raw.get("topics", []):
            t["frequency"] = round(rng.uniform(lo_hz, hi_hz), 1)
            if t.get("deadline_ms") is not None:
                t["deadline_ms"] = max(150.0, float(t["deadline_ms"]))
        if spec["brokers"] == 0:
            raw = _strip_brokers_dict(raw)
        raw.setdefault("metadata", {})["name"] = name
        raw["metadata"]["confirmatory"] = True
        raw["metadata"]["brokerless"] = spec["brokers"] == 0

        dst = out_dir / f"{name}.json"
        dst.write_text(json.dumps(raw, indent=2, sort_keys=True), encoding="utf-8")
        # Enforce WF1-WF3 import-time validation immediately
        g = load_graph(dst, validate=True)
        manifest["datasets"][name] = {
            "path": str(dst.relative_to(ROOT)),
            "sha256": _sha256_file(dst),
            "nodes": len(raw.get("nodes", [])),
            "apps": len(raw.get("applications", [])),
            "topics": len(raw.get("topics", [])),
            "brokers": len(raw.get("brokers", [])),
            "graph_edges": g.number_of_edges(),
            "seed": spec["seed"],
        }
        print(
            f"[generate] {name:22s}: hosts={len(raw['nodes']):2d} brokers={len(raw['brokers'])} "
            f"apps={len(raw['applications']):2d} topics={len(raw['topics']):2d} "
            f"edges={g.number_of_edges():3d} WF1-WF3=OK",
            flush=True,
        )

    mpath = out_dir / "MANIFEST.json"
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def resolve_confirmatory_source(scenario: str, work_dir: Path) -> Path:
    """Resolve a confirmatory scenario name to a concrete JSON file (stripping brokers if *_brokerless)."""
    if scenario in NEW_TOPOLOGY_SPECS:
        p = CONF_DATA_DIR / f"{scenario}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing generated confirmatory topology: {p}. Run `generate` first.")
        return p
    if scenario.endswith("_brokerless"):
        base = scenario[: -len("_brokerless")]
        src = resolve_scenario_path(base)
        dst = work_dir / "_sources" / f"{scenario}.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        raw = _strip_brokers_dict(json.loads(src.read_text(encoding="utf-8")))
        raw.setdefault("metadata", {})["name"] = scenario
        dst.write_text(json.dumps(raw, indent=2, sort_keys=True), encoding="utf-8")
        return dst
    return resolve_scenario_path(scenario)


def build_ch1_plan(scenario: str, work_dir: Path) -> Tuple[Path, Dict[str, Any]]:
    """Build a C-H1 brokerless DDS plan with TRUE Docker cpus=1 enforcement on every host."""
    src = resolve_confirmatory_source(scenario, work_dir)
    raw = _set_node_cpus_dict(_strip_brokers_dict(json.loads(src.read_text(encoding="utf-8"))), 1)
    dst_json = work_dir / "_sources" / f"ch1_{scenario}.json"
    dst_json.parent.mkdir(parents=True, exist_ok=True)
    dst_json.write_text(json.dumps(raw, indent=2, sort_keys=True), encoding="utf-8")

    probe = build_deployment(dst_json, open_loop=True, qos_semantics="dds", service_work="cpu", transport="dds")
    stations_per_host = {
        h: sum(
            1 for a in hspec["apps"]
            if probe["apps"][a]["subscribes"] and probe["apps"][a]["hosts"][0] == h
        )
        for h, hspec in probe["hosts"].items()
    }
    max_st = max(stations_per_host.values(), default=1)
    target_u = round(min(0.65, 0.75 / max(1, max_st)), 4)

    plan = build_deployment(
        dst_json,
        target_utilization=target_u,
        open_loop=True,
        qos_semantics="dds",
        service_work="cpu",
        transport="dds",
    )
    plan["source_scenario"] = str(dst_json)
    assert not plan["brokers"], f"C-H1 plan for {scenario} must be brokerless"
    assert plan["service_work"] == "cpu", f"C-H1 plan for {scenario} must use service_work='cpu'"
    assert all(plan["cpus"].get(h) == 1 for h in plan["hosts"]), (
        f"C-H1 plan for {scenario} must cap every host at 1 CPU core, got {plan['cpus']}"
    )
    cspec = compose_spec(plan, DURATION_S)
    assert all(svc.get("cpus") == 1 for svc in cspec["services"].values()), (
        f"C-H1 compose_spec for {scenario} missing cpus=1!"
    )
    return dst_json, plan


def build_ch2_plan(scenario: str, work_dir: Path) -> Tuple[Path, Dict[str, Any]]:
    """Build a C-H2 native Mosquitto MQTT 5.0 plan."""
    src = resolve_confirmatory_source(scenario, work_dir)
    plan = build_deployment(
        src,
        target_utilization=0.65,
        open_loop=True,
        qos_semantics="dds",
        service_work="sleep",
        transport="mqtt",
    )
    plan["source_scenario"] = str(src)
    assert plan.get("transport") == "mqtt" and plan["brokers"]
    return src, plan


def build_ch3_plans(scenario: str, transport: str, work_dir: Path, slowdown_mult: float = 1.50) -> Tuple[Path, Dict[str, Any], Dict[str, Any]]:
    """Build nominal and 1.50x pure application service-slowdown plans (zero rate shift)."""
    src = resolve_confirmatory_source(scenario, work_dir)
    plan_nom = build_deployment(
        src,
        target_utilization=0.65,
        open_loop=True,
        qos_semantics="dds",
        service_work="sleep",
        transport=transport,
    )
    plan_nom["source_scenario"] = str(src)
    plan_slow = copy.deepcopy(plan_nom)
    for app_spec in plan_slow["apps"].values():
        if app_spec.get("service_mean_s"):
            app_spec["service_mean_s"] = float(app_spec["service_mean_s"]) * float(slowdown_mult)
    return src, plan_nom, plan_slow


# ── Schedule Construction ────────────────────────────────────────────────────

def build_schedule(studies: Sequence[str] = ("ch1", "ch2", "ch3")) -> List[Dict[str, Any]]:
    """Build deterministic shuffled job list for the requested confirmatory studies."""
    jobs: List[Dict[str, Any]] = []

    if "ch1" in studies:
        ch1_jobs = []
        for sc in CH1_SCENARIOS:
            for role, rep in (("cal", 0), ("eval", 0), ("eval", 1), ("eval", 2)):
                ch1_jobs.append({
                    "study": "ch1",
                    "scenario": sc,
                    "transport": "dds",
                    "role": role,
                    "rep": rep,
                    "job_id": f"ch1__{sc}__{role}{rep}",
                    "key_seed": study.run_seed(CONF_SEED + 1, "ch1", sc, role, str(rep)),
                })
        rng = random.Random(CONF_SEED + 1)
        rng.shuffle(ch1_jobs)
        jobs.extend(ch1_jobs)

    if "ch2" in studies:
        ch2_jobs = []
        for sc in CH2_SCENARIOS:
            for role, rep in (("cal", 0), ("eval", 0), ("eval", 1), ("eval", 2)):
                ch2_jobs.append({
                    "study": "ch2",
                    "scenario": sc,
                    "transport": "mqtt",
                    "role": role,
                    "rep": rep,
                    "job_id": f"ch2__{sc}__{role}{rep}",
                    "key_seed": study.run_seed(CONF_SEED + 2, "ch2", sc, role, str(rep)),
                })
        rng = random.Random(CONF_SEED + 2)
        rng.shuffle(ch2_jobs)
        jobs.extend(ch2_jobs)

    if "ch3" in studies:
        # Topology order is globally shuffled; each topology's 5 runs execute in one same-session block.
        topo_order = list(CH3_SCENARIOS)
        rng = random.Random(CONF_SEED + 3)
        rng.shuffle(topo_order)
        for sc, tr in topo_order:
            for role, rep in (("nom", 0), ("nom", 1), ("nom", 2), ("nom_eval", 0), ("slow_150", 0)):
                jobs.append({
                    "study": "ch3",
                    "scenario": sc,
                    "transport": tr,
                    "role": role,
                    "rep": rep,
                    "job_id": f"ch3__{sc}__{role}{rep}",
                    "key_seed": study.run_seed(CONF_SEED + 3, "ch3", sc, role, str(rep)),
                })

    for idx, j in enumerate(jobs):
        j["order"] = idx
    return jobs


# ── Phase 1: Blinded Sweep ───────────────────────────────────────────────────

def _append_attempt(out_dir: Path, entry: Dict[str, Any]) -> None:
    with open(out_dir / "attempts.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def _check_validity(
    tb_dir: Path,
    plan: Dict[str, Any],
    rr: Dict[str, Any],
    duration_s: float,
    warmup_s: float,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    reasons: List[str] = []
    meta = rr.get("meta") or {}
    if meta.get("returncode", 0) not in (0, None):
        reasons.append(f"returncode={meta.get('returncode')}")
    run_json = tb_dir / "run.json"
    if not run_json.exists():
        reasons.append("missing run.json")
        return False, reasons, {}

    tr = load_run(tb_dir)
    run_meta = json.loads(run_json.read_text(encoding="utf-8"))
    why = study.run_validity(
        tb_dir,
        plan,
        tr,
        target=None,
        start_unix=float(run_meta["start_unix"]),
        fault_s=None,
        warmup_s=warmup_s,
        last_seen=rr.get("last_seen"),
    )
    if why is not None:
        reasons.append(str(why))

    att = study.attainment(tr, plan, warmup_s, duration_s)
    med_rate_err = att.get("median_rate_error")
    if med_rate_err is None or float(med_rate_err) > 0.10:
        reasons.append(f"median_rate_error={med_rate_err}")

    return (len(reasons) == 0), reasons, {
        "median_rate_error": round(float(med_rate_err), 4) if med_rate_err is not None else None,
        "cpu_p95": rr.get("cpu_p95") or {},
    }


def _prepare_job_testbed(job: Dict[str, Any], work_dir: Path, duration_s: float) -> Tuple[Path, Dict[str, Any]]:
    st = job["study"]
    sc = job["scenario"]
    role = job["role"]
    if st == "ch1":
        _, plan = build_ch1_plan(sc, work_dir)
        tb_dir = work_dir / "tb" / f"ch1_{sc}"
    elif st == "ch2":
        _, plan = build_ch2_plan(sc, work_dir)
        tb_dir = work_dir / "tb" / f"ch2_{sc}"
    elif st == "ch3":
        _, plan_nom, plan_slow = build_ch3_plans(sc, job["transport"], work_dir, slowdown_mult=1.50)
        plan = plan_slow if role == "slow_150" else plan_nom
        tb_dir = work_dir / "tb" / f"ch3_{sc}_{'slow' if role == 'slow_150' else 'nom'}"
    else:
        raise ValueError(f"Unknown study {st!r}")
    if not (tb_dir / "deployment.json").exists():
        write_testbed(plan, tb_dir, duration_s=duration_s, seed=job["key_seed"])
    return tb_dir, plan


def run_sweep(
    out_dir: Path,
    studies: Sequence[str],
    mode: str = "docker",
    duration_s: float = DURATION_S,
    warmup_s: float = WARMUP_S,
    allow_unfrozen: bool = False,
) -> Dict[str, Any]:
    require_frozen(allow_unfrozen=allow_unfrozen)
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        schedule = manifest["schedule"]
    else:
        schedule = build_schedule(studies)
        manifest = {
            "protocol": str(PREREG_PATH.relative_to(ROOT)),
            "freeze_marker": FREEZE_MARKER,
            "git": _git_info(),
            "status": "in_progress",
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "studies": list(studies),
            "mode": mode,
            "duration_s": duration_s,
            "warmup_s": warmup_s,
            "schedule": schedule,
            "completed": {},
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    t_sweep0 = time.time()
    total = len(schedule)
    for job in schedule:
        jid = job["job_id"]
        if jid in manifest["completed"]:
            continue

        tb_dir, plan = _prepare_job_testbed(job, work_dir, duration_s)
        final_rec: Optional[Dict[str, Any]] = None
        for attempt in range(MAX_ATTEMPTS):
            rseed = study.run_seed(job["key_seed"], str(attempt))
            t_run0 = time.time()
            rr = measured_run(tb_dir, duration_s, warmup_s, rseed, mode)
            ok, reasons, diag = _check_validity(tb_dir, plan, rr, duration_s, warmup_s)
            wall = round(time.time() - t_run0, 1)
            peak_cpu = max((v for v in (diag.get("cpu_p95") or {}).values() if v is not None), default=None)
            _append_attempt(out_dir, {
                "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "job_id": jid,
                "attempt": attempt,
                "seed": rseed,
                "valid": ok,
                "reasons": reasons,
                "median_rate_error": diag.get("median_rate_error"),
                "peak_cpu_p95": round(peak_cpu, 1) if peak_cpu is not None else None,
                "wall_s": wall,
            })
            if ok:
                gz_name = f"{jid}_a{attempt}.jsonl.gz"
                gz_path = traces_dir / gz_name
                sha = archive_telemetry(tb_dir, gz_path)
                if gz_path.stat().st_size <= 100:
                    raise RuntimeError(f"Archived telemetry {gz_path} is unexpectedly empty ({gz_path.stat().st_size} B)")
                meta = json.loads((tb_dir / "run.json").read_text(encoding="utf-8"))
                final_rec = {
                    **job,
                    "valid": True,
                    "attempt": attempt,
                    "seed": rseed,
                    "start_unix": float(meta["start_unix"]),
                    "duration_s": duration_s,
                    "warmup_s": warmup_s,
                    "trace_rel": f"traces/{gz_name}",
                    "sha256": sha,
                    "median_rate_error": diag.get("median_rate_error"),
                    "peak_cpu_p95": round(peak_cpu, 1) if peak_cpu is not None else None,
                    "target_utilization": plan["target_utilization"],
                    "source_scenario": plan["source_scenario"],
                }
                break

        if final_rec is None:
            final_rec = {**job, "valid": False, "attempts": MAX_ATTEMPTS}

        manifest["completed"][jid] = final_rec
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        done_n = len(manifest["completed"])
        print(
            f"[sweep {done_n:3d}/{total}] {jid:44s} valid={final_rec['valid']} "
            f"rate_err={final_rec.get('median_rate_error')} cpu={final_rec.get('peak_cpu_p95')}%",
            flush=True,
        )

    if len(manifest["completed"]) == total:
        manifest["status"] = "sealed"
        manifest["sealed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        manifest["sweep_wall_s"] = round(time.time() - t_sweep0, 1)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[sweep] SEALED {total}/{total} jobs in {manifest['sweep_wall_s']}s -> {manifest_path}", flush=True)
    return manifest


# ── Phase 2: Post-Seal Analysis (Lazy Simulator/Stats Imports) ───────────────

def _verify_sealed_manifest(out_dir: Path) -> Dict[str, Any]:
    mpath = out_dir / "manifest.json"
    if not mpath.exists():
        sys.exit(f"BLINDING GUARD: missing {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("status") != "sealed":
        sys.exit(f"BLINDING GUARD: manifest status is {manifest.get('status')!r}, not 'sealed'.")
    for jid, rec in manifest["completed"].items():
        if not rec.get("valid"):
            continue
        tpath = out_dir / rec["trace_rel"]
        if not tpath.exists():
            sys.exit(f"INTEGRITY GUARD: missing trace {tpath} for {jid}")
        actual = _sha256_file(tpath)
        if actual != rec["sha256"]:
            sys.exit(f"INTEGRITY GUARD: SHA-256 mismatch on {tpath} ({actual} != {rec['sha256']})")
    return manifest


def _load_sealed_trace(out_dir: Path, rec: Mapping[str, Any]):
    from reproduce._fidelity import trim_trace

    tr = study.load_archived(out_dir / rec["trace_rel"], rec["start_unix"], rec["duration_s"])
    return trim_trace(tr, rec["warmup_s"])


def _holm_adjust(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = round(running, 6)
    return adj


def analyze_sealed_sweep(out_dir: Path = DEFAULT_OUT) -> Dict[str, Any]:
    """Analyze sealed confirmatory archives (imports simulator & statistics lazily here only)."""
    from scipy.stats import binomtest

    from reproduce._fidelity import trim_trace
    from reproduce._stats import clopper_pearson_ci, exact_wilcoxon, hodges_lehmann_ci
    from saag.simulation.calibration import TelemetryCalibrator
    from saag.simulation.message_flow_simulator import MessageFlowSimulator
    from saag.validation.fidelity import (
        calibrate_baseline_relative_tolerances,
        calibrate_tolerances,
        compare_steady_state,
        detect_baseline_relative_drift,
        detect_drift,
    )

    manifest = _verify_sealed_manifest(out_dir)
    completed = manifest["completed"]
    work_dir = out_dir / "work"
    dur = float(manifest["duration_s"])
    warm = float(manifest["warmup_s"])
    studies = set(manifest.get("studies") or ("ch1", "ch2", "ch3"))

    def _run_sim(graph, plan, arm: str, seed: int, profile=None):
        if arm == "S0":
            kw = {
                "behavior_model": "open_loop",
                "deployment_model": "none",
                "rng_streams": "shared",
                "replica_aware": False,
                "qos_semantics": "engine",
            }
        elif arm == "S1":
            kw = {
                "behavior_model": "open_loop",
                "deployment_model": "none",
                "rng_streams": "per_process",
                "replica_aware": True,
                "qos_semantics": "dds",
                "liveliness_lease_s": 1.0,
            }
        else:  # S2 / S3
            kw = {
                "behavior_model": "open_loop",
                "deployment_model": "stations",
                "rng_streams": "per_process",
                "replica_aware": True,
                "qos_semantics": "dds",
                "liveliness_lease_s": 1.0,
            }
        res = MessageFlowSimulator(
            graph,
            duration=dur,
            seed=seed,
            target_utilization=float(plan["target_utilization"]),
            telemetry_profile=profile,
            record_events=True,
            **kw,
        ).run()
        from saag.simulation.calibration import TelemetryTrace
        return trim_trace(TelemetryTrace.from_records(res.events, start_s=0.0, end_s=dur), warm)

    def _med_err(sim_traces, obs_traces) -> Dict[str, Optional[float]]:
        keys = ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")
        per_obs: Dict[str, List[float]] = {k: [] for k in keys}
        for obs in obs_traces:
            per_seed: Dict[str, List[float]] = {k: [] for k in keys}
            for sim in sim_traces:
                m = compare_steady_state(sim, obs)["metrics"]
                for k in keys:
                    v = m[k]["median_rel_error"]
                    if v is not None:
                        per_seed[k].append(float(v))
            for k in keys:
                if per_seed[k]:
                    per_obs[k].append(statistics.median(per_seed[k]))
        return {k: (round(statistics.median(per_obs[k]), 4) if per_obs[k] else None) for k in keys}

    summary: Dict[str, Any] = {
        "analyzed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "manifest_sealed_utc": manifest.get("sealed_utc"),
        "n_total_jobs": len(manifest["schedule"]),
        "n_valid_jobs": sum(1 for r in completed.values() if r.get("valid")),
    }

    # ── C-H1 Analysis ────────────────────────────────────────────────────────
    if "ch1" in studies:
        ch1_rows: Dict[str, Any] = {}
        d_p50, d_p95, d_cal_p50, d_cal_p95 = [], [], [], []
        for sc in CH1_SCENARIOS:
            cal_rec = completed.get(f"ch1__{sc}__cal0")
            eval_recs = [completed.get(f"ch1__{sc}__eval{r}") for r in range(3)]
            eval_recs = [r for r in eval_recs if r and r.get("valid")]
            if not (cal_rec and cal_rec.get("valid") and eval_recs):
                continue
            src_json, plan = build_ch1_plan(sc, work_dir)
            graph = load_graph(src_json)
            cal_tr = _load_sealed_trace(out_dir, cal_rec)
            eval_trs = [_load_sealed_trace(out_dir, r) for r in eval_recs]
            prof = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(cal_tr, source=f"ch1_{sc}_cal")

            sim_s1 = [_run_sim(graph, plan, "S1", s) for s in SIM_SEEDS]
            sim_s2 = [_run_sim(graph, plan, "S2", s) for s in SIM_SEEDS]
            sim_s3_s1 = [_run_sim(graph, plan, "S1", s, profile=prof) for s in SIM_SEEDS]
            sim_s3_s2 = [_run_sim(graph, plan, "S2", s, profile=prof) for s in SIM_SEEDS]

            e_s1 = _med_err(sim_s1, eval_trs)
            e_s2 = _med_err(sim_s2, eval_trs)
            e_c1 = _med_err(sim_s3_s1, eval_trs)
            e_c2 = _med_err(sim_s3_s2, eval_trs)

            diff50 = round(e_s1["latency_p50"] - e_s2["latency_p50"], 4)
            diff95 = round(e_s1["latency_p95"] - e_s2["latency_p95"], 4)
            cdiff50 = round(e_c1["latency_p50"] - e_c2["latency_p50"], 4)
            cdiff95 = round(e_c1["latency_p95"] - e_c2["latency_p95"], 4)
            d_p50.append(diff50)
            d_p95.append(diff95)
            d_cal_p50.append(cdiff50)
            d_cal_p95.append(cdiff95)

            ch1_rows[sc] = {
                "target_utilization": plan["target_utilization"],
                "peak_cpu_p95": max(r.get("peak_cpu_p95") or 0.0 for r in eval_recs),
                "S1": e_s1,
                "S2": e_s2,
                "S3_S1": e_c1,
                "S3_S2": e_c2,
                "diff_p50_S1_minus_S2": diff50,
                "diff_p95_S1_minus_S2": diff95,
                "diff_cal_p50_S1_minus_S2": cdiff50,
                "diff_cal_p95_S1_minus_S2": cdiff95,
            }

        p_50_one = float(exact_wilcoxon(d_p50, alternative="greater"))
        p_95_two = float(exact_wilcoxon(d_p95, alternative="two-sided"))
        holm_ch1 = _holm_adjust([p_50_one, p_95_two])
        hl_50, (ci_50_lo, ci_50_hi) = hodges_lehmann_ci(d_p50)
        hl_95, (ci_95_lo, ci_95_hi) = hodges_lehmann_ci(d_p95)
        wins_50 = sum(1 for x in d_p50 if x > 0)
        wins_95 = sum(1 for x in d_p95 if x > 0)
        hl_c50, (cc50_lo, cc50_hi) = hodges_lehmann_ci(d_cal_p50)
        hl_c95, (cc95_lo, cc95_hi) = hodges_lehmann_ci(d_cal_p95)

        ch1a_dec = "confirmed" if (holm_ch1[0] < 0.05 and hl_50 > 0 and wins_50 >= 6) else "mixed_or_not_confirmed"
        summary["ch1"] = {
            "n": len(d_p50),
            "ch1a_p50": {
                "wins": wins_50, "n": len(d_p50),
                "med_S1": round(statistics.median(r["S1"]["latency_p50"] for r in ch1_rows.values()), 4),
                "med_S2": round(statistics.median(r["S2"]["latency_p50"] for r in ch1_rows.values()), 4),
                "hl": round(hl_50, 4), "ci95": [round(ci_50_lo, 4), round(ci_50_hi, 4)],
                "p_raw": round(p_50_one, 6), "p_holm": holm_ch1[0], "decision": ch1a_dec,
            },
            "ch1b_p95": {
                "wins": wins_95, "n": len(d_p95),
                "med_S1": round(statistics.median(r["S1"]["latency_p95"] for r in ch1_rows.values()), 4),
                "med_S2": round(statistics.median(r["S2"]["latency_p95"] for r in ch1_rows.values()), 4),
                "hl": round(hl_95, 4), "ci95": [round(ci_95_lo, 4), round(ci_95_hi, 4)],
                "p_raw": round(p_95_two, 6), "p_holm": holm_ch1[1],
            },
            "calibrated_secondary": {
                "p50_wins": sum(1 for x in d_cal_p50 if x > 0),
                "p50_hl": round(hl_c50, 4), "p50_ci95": [round(cc50_lo, 4), round(cc50_hi, 4)],
                "p50_p_one": round(float(exact_wilcoxon(d_cal_p50, alternative="greater")), 6),
                "p95_wins": sum(1 for x in d_cal_p95 if x > 0),
                "p95_hl": round(hl_c95, 4), "p95_ci95": [round(cc95_lo, 4), round(cc95_hi, 4)],
                "p95_p_two": round(float(exact_wilcoxon(d_cal_p95, alternative="two-sided")), 6),
            },
            "per_scenario": ch1_rows,
        }

    # ── C-H2 Analysis ────────────────────────────────────────────────────────
    if "ch2" in studies:
        ch2_rows: Dict[str, Any] = {}
        d_s2_50, d_ab_50, d_s2_95, d_ab_95 = [], [], [], []
        for sc in CH2_SCENARIOS:
            cal_rec = completed.get(f"ch2__{sc}__cal0")
            eval_recs = [completed.get(f"ch2__{sc}__eval{r}") for r in range(3)]
            eval_recs = [r for r in eval_recs if r and r.get("valid")]
            if not (cal_rec and cal_rec.get("valid") and eval_recs):
                continue
            src_json, plan = build_ch2_plan(sc, work_dir)
            graph = load_graph(src_json)
            cal_tr = _load_sealed_trace(out_dir, cal_rec)
            eval_trs = [_load_sealed_trace(out_dir, r) for r in eval_recs]

            prof_abs = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(
                cal_tr, source=f"ch2_{sc}_cal", plan=plan, infer_broker_transit=False
            )
            prof_trn = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(
                cal_tr, source=f"ch2_{sc}_cal", plan=plan, infer_broker_transit=True
            )

            e_s0 = _med_err([_run_sim(graph, plan, "S0", s) for s in SIM_SEEDS], eval_trs)
            e_s2 = _med_err([_run_sim(graph, plan, "S2", s) for s in SIM_SEEDS], eval_trs)
            e_abs = _med_err([_run_sim(graph, plan, "S2", s, profile=prof_abs) for s in SIM_SEEDS], eval_trs)
            e_trn = _med_err([_run_sim(graph, plan, "S2", s, profile=prof_trn) for s in SIM_SEEDS], eval_trs)

            d_s2_50.append(round(e_s2["latency_p50"] - e_trn["latency_p50"], 4))
            d_ab_50.append(round(e_abs["latency_p50"] - e_trn["latency_p50"], 4))
            d_s2_95.append(round(e_s2["latency_p95"] - e_trn["latency_p95"], 4))
            d_ab_95.append(round(e_abs["latency_p95"] - e_trn["latency_p95"], 4))

            ch2_rows[sc] = {
                "peak_cpu_p95": max(r.get("peak_cpu_p95") or 0.0 for r in eval_recs),
                "n_caveats": len(plan["mqtt"]["caveats"]),
                "plan_broker_ms": {b: round(s["service_mean_s"] * 1000.0, 2) for b, s in sorted(plan["brokers"].items())},
                "obs_transit_ms": {b: round(f["observed_transit_mean_s"] * 1000.0, 2) for b, f in sorted(prof_trn.broker_service_time_dist.items())},
                "mm1_svc_ms": {b: round(f["mean_s"] * 1000.0, 2) for b, f in sorted(prof_trn.broker_service_time_dist.items())},
                "S0": e_s0, "S2": e_s2, "S3_abstain": e_abs, "S3_transit": e_trn,
            }

        raw_ps = [
            float(exact_wilcoxon(d_s2_50, alternative="greater")),
            float(exact_wilcoxon(d_ab_50, alternative="greater")),
            float(exact_wilcoxon(d_s2_95, alternative="greater")),
            float(exact_wilcoxon(d_ab_95, alternative="greater")),
        ]
        holm_ch2 = _holm_adjust(raw_ps)
        med_deliv_trn = round(statistics.median(r["S3_transit"]["delivery_rate"] for r in ch2_rows.values()), 4)

        def _pack(diffs, p_raw, p_holm):
            hl, (lo, hi) = hodges_lehmann_ci(diffs)
            wins = sum(1 for x in diffs if x > 0)
            dec = "confirmed" if (p_holm < 0.05 and hl > 0 and med_deliv_trn <= 0.05) else "not_confirmed"
            return {
                "wins": wins, "n": len(diffs),
                "hl": round(hl, 4), "ci95": [round(lo, 4), round(hi, 4)],
                "p_raw": round(p_raw, 6), "p_holm": p_holm, "decision": dec,
            }

        summary["ch2"] = {
            "n": len(ch2_rows),
            "med_delivery_err_S3_transit": med_deliv_trn,
            "medians_p50": {
                arm: round(statistics.median(r[arm]["latency_p50"] for r in ch2_rows.values()), 4)
                for arm in ("S0", "S2", "S3_abstain", "S3_transit")
            },
            "medians_p95": {
                arm: round(statistics.median(r[arm]["latency_p95"] for r in ch2_rows.values()), 4)
                for arm in ("S0", "S2", "S3_abstain", "S3_transit")
            },
            "ch2a_S2_vs_S3trn_p50": _pack(d_s2_50, raw_ps[0], holm_ch2[0]),
            "ch2b_S3abs_vs_S3trn_p50": _pack(d_ab_50, raw_ps[1], holm_ch2[1]),
            "ch2c_S2_vs_S3trn_p95": _pack(d_s2_95, raw_ps[2], holm_ch2[2]),
            "ch2d_S3abs_vs_S3trn_p95": _pack(d_ab_95, raw_ps[3], holm_ch2[3]),
            "per_scenario": ch2_rows,
        }

    # ── C-H3 Analysis ────────────────────────────────────────────────────────
    if "ch3" in studies:
        ch3_rows: Dict[str, Any] = {}
        raw_p50_tols, rel_p50_tols = [], []
        for sc, tr_mode in CH3_SCENARIOS:
            nom_recs = [completed.get(f"ch3__{sc}__nom{r}") for r in range(3)]
            eval_rec = completed.get(f"ch3__{sc}__nom_eval0")
            slow_rec = completed.get(f"ch3__{sc}__slow_1500")
            if not (all(r and r.get("valid") for r in nom_recs) and eval_rec and eval_rec.get("valid") and slow_rec and slow_rec.get("valid")):
                continue
            src_json, plan_nom, _ = build_ch3_plans(sc, tr_mode, work_dir)
            graph = load_graph(src_json)
            sim_nom = _run_sim(graph, plan_nom, "S2", seed=42)

            nom_trs = [_load_sealed_trace(out_dir, r) for r in nom_recs]
            eval_tr = _load_sealed_trace(out_dir, eval_rec)
            slow_tr = _load_sealed_trace(out_dir, slow_rec)

            raw_tol = calibrate_tolerances(sim_nom, nom_trs, margin=1.25, quantile=0.85)
            rel_tol = calibrate_baseline_relative_tolerances(nom_trs, margin=1.25, quantile=0.85)

            d_raw_fp = detect_drift(sim_nom, eval_tr, tolerances=raw_tol)
            d_rel_fp = detect_baseline_relative_drift(nom_trs, eval_tr, tolerances=rel_tol)
            d_raw_tp = detect_drift(sim_nom, slow_tr, tolerances=raw_tol)
            d_rel_tp = detect_baseline_relative_drift(nom_trs, slow_tr, tolerances=rel_tol)

            raw_p50_tols.append(float(raw_tol["latency_p50"]))
            rel_p50_tols.append(float(rel_tol["latency_p50"]))
            ch3_rows[sc] = {
                "transport": tr_mode,
                "raw_p50_tol": round(float(raw_tol["latency_p50"]), 4),
                "raw_p95_tol": round(float(raw_tol["latency_p95"]), 4),
                "rel_p50_tol": round(float(rel_tol["latency_p50"]), 4),
                "rel_p95_tol": round(float(rel_tol["latency_p95"]), 4),
                "raw_nom_fp": bool(d_raw_fp["drifted"]),
                "rel_nom_fp": bool(d_rel_fp["drifted"]),
                "raw_150_any": bool(d_raw_tp["drifted"]),
                "raw_150_lat": bool(d_raw_tp["latency_drifted"]),
                "rel_150_any": bool(d_rel_tp["drifted"]),
                "rel_150_lat": bool(d_rel_tp["latency_drifted"]),
                "rel_150_lat_only": bool(d_rel_tp["latency_drifted"] and not d_rel_tp["delivery_drifted"]),
            }

        n3 = len(ch3_rows)
        rel_fp = sum(1 for r in ch3_rows.values() if r["rel_nom_fp"])
        raw_fp = sum(1 for r in ch3_rows.values() if r["raw_nom_fp"])
        rel_tp_lat = sum(1 for r in ch3_rows.values() if r["rel_150_lat"])
        raw_tp_lat = sum(1 for r in ch3_rows.values() if r["raw_150_lat"])
        rel_tp_only = sum(1 for r in ch3_rows.values() if r["rel_150_lat_only"])
        med_rel_tol = round(statistics.median(rel_p50_tols), 4)
        med_raw_tol = round(statistics.median(raw_p50_tols), 4)
        p_binom = float(binomtest(rel_tp_lat, n3, 0.5, alternative="greater").pvalue) if n3 else 1.0
        tol_diffs = [a - b for a, b in zip(raw_p50_tols, rel_p50_tols)]
        p_tol_w = float(exact_wilcoxon(tol_diffs, alternative="greater")) if tol_diffs else 1.0

        summary["ch3"] = {
            "n": n3,
            "rel_nom_fp": {"k": rel_fp, "n": n3, "cp95": list(clopper_pearson_ci(rel_fp, n3))},
            "raw_nom_fp": {"k": raw_fp, "n": n3, "cp95": list(clopper_pearson_ci(raw_fp, n3))},
            "rel_150_lat_tp": {"k": rel_tp_lat, "n": n3, "cp95": list(clopper_pearson_ci(rel_tp_lat, n3)), "p_binom_gt_0.5": round(p_binom, 6)},
            "rel_150_lat_only_tp": {"k": rel_tp_only, "n": n3},
            "raw_150_lat_tp": {"k": raw_tp_lat, "n": n3, "cp95": list(clopper_pearson_ci(raw_tp_lat, n3))},
            "med_rel_p50_tol": med_rel_tol,
            "med_raw_p50_tol": med_raw_tol,
            "p_tol_narrower_wilcoxon": round(p_tol_w, 6),
            "ch3a_decision": "confirmed" if (rel_fp <= 1 and med_rel_tol <= 0.30) else "not_confirmed",
            "ch3b_decision": "confirmed" if (rel_tp_lat >= 10 and rel_tp_lat >= raw_tp_lat and p_tol_w < 0.01) else "not_confirmed",
            "per_scenario": ch3_rows,
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_results_md(summary, RESULTS_MD)
    print(f"[analyze] Saved {out_dir / 'summary.json'} and {RESULTS_MD}", flush=True)
    return summary


def _write_results_md(summary: Dict[str, Any], path: Path) -> None:
    lines = [
        "# Confirmatory Study Results (C-H1, C-H2, C-H3)",
        "",
        f"- **Protocol:** `docs/research/fidelity/PREREGISTRATION.md` (Part V, FROZEN 2026-12-14)",
        f"- **Sealed:** `{summary.get('manifest_sealed_utc')}` | **Valid jobs:** {summary['n_valid_jobs']}/{summary['n_total_jobs']}",
        "",
    ]
    if "ch1" in summary:
        c1 = summary["ch1"]
        lines += [
            "## C-H1: Brokerless Single-Core CPU-Capped DDS (S1 vs. S2)",
            f"- **C-H1a (p50):** {c1['ch1a_p50']['wins']}/{c1['n']} wins, med `{c1['ch1a_p50']['med_S1']} -> {c1['ch1a_p50']['med_S2']}`, HL `{c1['ch1a_p50']['hl']}` `{c1['ch1a_p50']['ci95']}`, $p_{{\\mathrm{{Holm}}}} = {c1['ch1a_p50']['p_holm']}$ (**{c1['ch1a_p50']['decision']}**)",
            f"- **C-H1b (p95, two-sided):** {c1['ch1b_p95']['wins']}/{c1['n']} wins, med `{c1['ch1b_p95']['med_S1']} -> {c1['ch1b_p95']['med_S2']}`, HL `{c1['ch1b_p95']['hl']}` `{c1['ch1b_p95']['ci95']}`, $p_{{\\mathrm{{Holm}}}} = {c1['ch1b_p95']['p_holm']}$",
            "",
        ]
    if "ch2" in summary:
        c2 = summary["ch2"]
        lines += [
            "## C-H2: Native Mosquitto MQTT 5.0 M/M/1 Transit Calibration",
            f"- Medians p50: `{c2['medians_p50']}` | p95: `{c2['medians_p95']}` | `S3_transit` delivery err: `{c2['med_delivery_err_S3_transit']}`",
            f"- **C-H2a (S2 vs S3_trn p50):** {c2['ch2a_S2_vs_S3trn_p50']['wins']}/{c2['n']}, HL `{c2['ch2a_S2_vs_S3trn_p50']['hl']}`, $p_{{\\mathrm{{Holm}}}} = {c2['ch2a_S2_vs_S3trn_p50']['p_holm']}$ (**{c2['ch2a_S2_vs_S3trn_p50']['decision']}**)",
            f"- **C-H2b (S3_abs vs S3_trn p50):** {c2['ch2b_S3abs_vs_S3trn_p50']['wins']}/{c2['n']}, HL `{c2['ch2b_S3abs_vs_S3trn_p50']['hl']}`, $p_{{\\mathrm{{Holm}}}} = {c2['ch2b_S3abs_vs_S3trn_p50']['p_holm']}$ (**{c2['ch2b_S3abs_vs_S3trn_p50']['decision']}**)",
            f"- **C-H2c (S2 vs S3_trn p95):** {c2['ch2c_S2_vs_S3trn_p95']['wins']}/{c2['n']}, HL `{c2['ch2c_S2_vs_S3trn_p95']['hl']}`, $p_{{\\mathrm{{Holm}}}} = {c2['ch2c_S2_vs_S3trn_p95']['p_holm']}$ (**{c2['ch2c_S2_vs_S3trn_p95']['decision']}**)",
            f"- **C-H2d (S3_abs vs S3_trn p95):** {c2['ch2d_S3abs_vs_S3trn_p95']['wins']}/{c2['n']}, HL `{c2['ch2d_S3abs_vs_S3trn_p95']['hl']}`, $p_{{\\mathrm{{Holm}}}} = {c2['ch2d_S3abs_vs_S3trn_p95']['p_holm']}$ (**{c2['ch2d_S3abs_vs_S3trn_p95']['decision']}**)",
            "",
        ]
    if "ch3" in summary:
        c3 = summary["ch3"]
        lines += [
            "## C-H3: Nominal-Relative Drift Detection (DDS + MQTT)",
            f"- **C-H3a (Same-session FP):** `{c3['rel_nom_fp']['k']}/{c3['n']}` (95% CI `{c3['rel_nom_fp']['cp95']}`), med p50 tol `{c3['med_rel_p50_tol']}` vs. raw `{c3['med_raw_p50_tol']}` (**{c3['ch3a_decision']}**)",
            f"- **C-H3b ($1.50\\times$ latency recall):** `{c3['rel_150_lat_tp']['k']}/{c3['n']}` (95% CI `{c3['rel_150_lat_tp']['cp95']}`, $p_{{\\mathrm{{binom}}}} = {c3['rel_150_lat_tp']['p_binom_gt_0.5']}$) vs. raw `{c3['raw_150_lat_tp']['k']}/{c3['n']}`, tol Wilcoxon $p = {c3['p_tol_narrower_wilcoxon']}$ (**{c3['ch3b_decision']}**)",
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("generate", help="Generate 8 brand-new confirmatory topologies in data/scenarios_confirmatory/")

    sp = sub.add_parser("sweep", help="Phase 1 blinded Docker sweep")
    sp.add_argument("--study", choices=("ch1", "ch2", "ch3", "all"), default="all")
    sp.add_argument("--mode", choices=("docker", "local"), default="docker")
    sp.add_argument("--out", default=str(DEFAULT_OUT))
    sp.add_argument("--duration", type=float, default=DURATION_S)
    sp.add_argument("--warmup", type=float, default=WARMUP_S)
    sp.add_argument("--allow-unfrozen", action="store_true")

    an = sub.add_parser("analyze", help="Phase 2 post-seal analysis")
    an.add_argument("--out", default=str(DEFAULT_OUT))

    args = ap.parse_args()
    if args.cmd == "generate":
        generate_confirmatory_topologies()
    elif args.cmd == "sweep":
        chosen = ("ch1", "ch2", "ch3") if args.study == "all" else (args.study,)
        run_sweep(Path(args.out), chosen, mode=args.mode, duration_s=args.duration,
                  warmup_s=args.warmup, allow_unfrozen=args.allow_unfrozen)
    elif args.cmd == "analyze":
        analyze_sealed_sweep(Path(args.out))


if __name__ == "__main__":
    main()
