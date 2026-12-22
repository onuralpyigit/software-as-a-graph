#!/usr/bin/env python3
"""
Exploratory Follow-Up Cross-Middleware Study Runner (Part VI: H1, H2, H3; 160 runs).

Protocol: docs/research/fidelity/PREREGISTRATION.md (Part VI, FROZEN 2026-12-16).
Note: The primary 124-run Part V confirmatory study reported in the SoSyM manuscript
is reproduced by ``reproduce/confirmatory_study_part5.py`` (outputs archived in
``results/confirmatory_study_v1_20261214/`` and ``CONFIRMATORY_RESULTS.md``).

Strict safeguards:
  1. Register first on a clean git commit: refuses to run Docker sweeps unless
     PREREGISTRATION.md contains '**Status: FROZEN (2026-12-16)' AND the git
     working tree is clean (`dirty == False`).
  2. Strict two-phase blinding: zero top-level imports of MessageFlowSimulator,
     TelemetryCalibrator, compare_steady_state, detect_drift, or statistical
     tests. Phase 1 (`sweep`) runs Docker, checks validity, and seals gzip
     archives with SHA-256 digests. Phase 2 (`analyze`) refuses to run until
     manifest.json is sealed and all SHA-256 checksums verify.
  3. True Docker `cpus: 1` enforcement on H1: verifies `"cpus": 1` on every
     host service in docker-compose.yml before executing.
  4. Strictly disjoint calibration and evaluation runs with fresh seeds
     (`CONF_SEED = 20261216`) and 5-seed simulator medians across H1, H2, H3.

Usage:
    python3 reproduce/confirmatory_study.py generate
    python3 reproduce/confirmatory_study.py sweep --study all --mode docker
    python3 reproduce/confirmatory_study.py analyze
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
FREEZE_MARKER = "**Status: FROZEN (2026-12-16)"
CONF_DATA_DIR = ROOT / "data" / "scenarios_confirmatory"
DEFAULT_OUT = ROOT / "results" / "confirmatory_study"
RESULTS_MD = ROOT / "docs" / "research" / "fidelity" / "CONFIRMATORY_RESULTS_PART6.md"

CONF_SEED = 20261216
DURATION_S = 35.0
WARMUP_S = 5.0
MAX_ATTEMPTS = 3
CH1_HOST_BURN_TARGET = 0.65
CH1_MIN_MED_SVC_S = 0.010  # 10 ms: cleanly above the 0.65-3.36 ms DDS/OS transport floor
CH1_MIN_TOPIC_HZ = 0.5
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

CH3_ROLES: Tuple[Tuple[str, int], ...] = (
    ("nom", 0),
    ("nom", 1),
    ("nom", 2),
    ("nom_eval", 0),
    ("nom_eval", 1),
    ("slow_150_host", 0),
    ("slow_150_global", 0),
    ("slow_125_global", 0),
)


# ── Protocol Guard & Helpers ─────────────────────────────────────────────────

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


def require_frozen(
    prereg_path: Path = PREREG_PATH,
    allow_unfrozen: bool = False,
    require_clean_git: bool = True,
) -> None:
    if allow_unfrozen:
        return
    if not prereg_path.exists() or FREEZE_MARKER not in prereg_path.read_text(encoding="utf-8"):
        sys.exit(
            f"Refusing to run: {prereg_path} must contain '{FREEZE_MARKER}' before execution."
        )
    if require_clean_git:
        gi = _git_info()
        if gi.get("dirty", True):
            sys.exit(
                "Refusing to run: git working tree is dirty. Commit the frozen protocol and "
                "runner cleanly before executing Phase 1 sweep (or pass --allow-unfrozen for smoke tests)."
            )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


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
    """Build an H1 brokerless DDS plan with TRUE Docker cpus=1, non-saturating
    busiest-host burn (0.65), and uniform rate scaling keeping median service >= 10 ms."""
    src = resolve_confirmatory_source(scenario, work_dir)
    raw = _set_node_cpus_dict(_strip_brokers_dict(json.loads(src.read_text(encoding="utf-8"))), 1)
    probe_json = work_dir / "_sources" / f"ch1_{scenario}_probe.json"
    probe_json.parent.mkdir(parents=True, exist_ok=True)
    probe_json.write_text(json.dumps(raw, indent=2, sort_keys=True), encoding="utf-8")

    probe = build_deployment(probe_json, open_loop=True, qos_semantics="dds", service_work="cpu", transport="dds")
    stations_per_host = {
        h: sum(
            1 for a in hspec["apps"]
            if probe["apps"][a]["subscribes"] and probe["apps"][a]["hosts"][0] == h
        )
        for h, hspec in probe["hosts"].items()
    }
    max_st = max(stations_per_host.values(), default=1)
    target_u = round(min(0.65, CH1_HOST_BURN_TARGET / max(1, max_st)), 4)

    plan0 = build_deployment(
        probe_json,
        target_utilization=target_u,
        open_loop=True,
        qos_semantics="dds",
        service_work="cpu",
        transport="dds",
    )
    svcs0 = [float(a["service_mean_s"]) for a in plan0["apps"].values() if a.get("service_mean_s")]
    med0 = statistics.median(svcs0) if svcs0 else CH1_MIN_MED_SVC_S
    kappa = min(1.0, round(med0 / CH1_MIN_MED_SVC_S, 4)) if med0 < CH1_MIN_MED_SVC_S else 1.0

    scaled = copy.deepcopy(raw)
    if kappa < 1.0:
        for t in scaled.get("topics", []):
            if t.get("frequency") is not None:
                t["frequency"] = round(max(CH1_MIN_TOPIC_HZ, float(t["frequency"]) * kappa), 3)
            if t.get("deadline_ms") is not None:
                t["deadline_ms"] = round(float(t["deadline_ms"]) / kappa, 1)
    scaled.setdefault("metadata", {})["ch1_kappa"] = kappa

    dst_json = work_dir / "_sources" / f"ch1_{scenario}.json"
    dst_json.write_text(json.dumps(scaled, indent=2, sort_keys=True), encoding="utf-8")

    plan = build_deployment(
        dst_json,
        target_utilization=target_u,
        open_loop=True,
        qos_semantics="dds",
        service_work="cpu",
        transport="dds",
    )
    plan["source_scenario"] = str(dst_json)
    plan["ch1_kappa"] = kappa
    assert not plan["brokers"], f"H1 plan for {scenario} must be brokerless"
    assert plan["service_work"] == "cpu", f"H1 plan for {scenario} must use service_work='cpu'"
    assert all(plan["cpus"].get(h) == 1 for h in plan["hosts"]), (
        f"H1 plan for {scenario} must cap every host at 1 CPU core, got {plan['cpus']}"
    )
    cspec = compose_spec(plan, DURATION_S)
    assert all(svc.get("cpus") == 1 for svc in cspec["services"].values()), (
        f"H1 compose_spec for {scenario} missing cpus=1!"
    )
    return dst_json, plan


def build_ch2_plan(scenario: str, work_dir: Path) -> Tuple[Path, Dict[str, Any]]:
    """Build an H2 native Mosquitto MQTT 5.0 plan."""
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


def identify_busiest_host(plan: Mapping[str, Any]) -> Tuple[str, List[str]]:
    """Deterministically select the busiest host by active subscribed-topic count,
    tie-broken by active subscriber-app count then host ID."""
    host_apps: Dict[str, List[str]] = {}
    host_topics: Dict[str, set] = {}
    for h, hs in plan["hosts"].items():
        apps = sorted(
            a for a in hs["apps"]
            if plan["apps"][a]["subscribes"] and plan["apps"][a]["hosts"][0] == h
        )
        host_apps[h] = apps
        host_topics[h] = {t for a in apps for t in plan["apps"][a]["subscribes"]}
    busiest = max(host_topics, key=lambda h: (len(host_topics[h]), len(host_apps[h]), h))
    return busiest, host_apps[busiest]


def build_ch3_plans(
    scenario: str,
    transport: str,
    work_dir: Path,
) -> Tuple[Path, Dict[str, Any], Dict[str, Dict[str, Any]], str]:
    """Build nominal and three pure service-slowdown plans (zero rate shift):
      - slow_150_host:   1.50x slowdown on active subscriber apps of the single busiest host
      - slow_150_global: 1.50x slowdown on every application station
      - slow_125_global: 1.25x slowdown on every application station
    """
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
    busiest_host, busiest_apps = identify_busiest_host(plan_nom)
    busiest_set = set(busiest_apps)

    def _scale(mult: float, apps_subset: Optional[set] = None) -> Dict[str, Any]:
        p = copy.deepcopy(plan_nom)
        for app_id, app_spec in p["apps"].items():
            if apps_subset is not None and app_id not in apps_subset:
                continue
            if app_spec.get("service_mean_s"):
                app_spec["service_mean_s"] = float(app_spec["service_mean_s"]) * float(mult)
        return p

    slow_plans = {
        "slow_150_host": _scale(1.50, busiest_set),
        "slow_150_global": _scale(1.50, None),
        "slow_125_global": _scale(1.25, None),
    }
    return src, plan_nom, slow_plans, busiest_host


# ── Schedule Construction ────────────────────────────────────────────────────

def build_schedule(studies: Sequence[str] = ("ch1", "ch2", "ch3")) -> List[Dict[str, Any]]:
    """Build deterministic shuffled job list for the requested confirmatory studies (160 jobs total)."""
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
        # Topology order is globally shuffled; each topology's 8 runs execute contiguously in one session.
        topo_order = list(CH3_SCENARIOS)
        rng = random.Random(CONF_SEED + 3)
        rng.shuffle(topo_order)
        for sc, tr in topo_order:
            for role, rep in CH3_ROLES:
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
        _, plan_nom, slow_plans, _ = build_ch3_plans(sc, job["transport"], work_dir)
        if role in slow_plans:
            plan = slow_plans[role]
            suffix = role
        else:
            plan = plan_nom
            suffix = "nom"
        tb_dir = work_dir / "tb" / f"ch3_{sc}_{suffix}"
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
    require_frozen(allow_unfrozen=allow_unfrozen, require_clean_git=(mode == "docker"))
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
                    "ch1_kappa": plan.get("ch1_kappa"),
                    "source_scenario": plan["source_scenario"],
                }
                break

        if final_rec is None:
            final_rec = {**job, "valid": False, "attempts": MAX_ATTEMPTS}

        manifest["completed"][jid] = final_rec
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        done_n = len(manifest["completed"])
        print(
            f"[sweep {done_n:3d}/{total}] {jid:48s} valid={final_rec['valid']} "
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


def analyze_sealed_sweep(out_dir: Path = DEFAULT_OUT, write_md: bool = True) -> Dict[str, Any]:
    """Analyze sealed confirmatory archives (imports simulator & statistics lazily here only)."""
    from scipy.stats import binomtest

    from reproduce._fidelity import trim_trace
    from reproduce._stats import clopper_pearson_ci, exact_wilcoxon, hodges_lehmann_ci
    from saag.simulation.calibration import TelemetryCalibrator, TelemetryTrace
    from saag.simulation.message_flow_simulator import MessageFlowSimulator
    from saag.validation.fidelity import (
        calibrate_baseline_relative_tolerances,
        calibrate_tolerances,
        compare_steady_state,
        detect_baseline_relative_drift,
        detect_drift,
        summarize,
    )

    manifest = _verify_sealed_manifest(out_dir)
    completed = manifest["completed"]
    work_dir = out_dir / "work"
    dur = float(manifest["duration_s"])
    warm = float(manifest["warmup_s"])
    studies = set(manifest.get("studies") or ("ch1", "ch2", "ch3"))

    def _run_sim(graph, plan, arm: str, seed: int, profile=None, host_cpu_scheduling: str = "fifo"):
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
                "host_cpu_scheduling": host_cpu_scheduling,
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

    def _med_signed_ratio(sim_traces, obs_traces) -> Dict[str, Optional[float]]:
        """Median sim/obs ratio for p50 and p95 latencies (reveals over- vs. under-prediction)."""
        sim_sums = [summarize(tr) for tr in sim_traces]
        obs_sums = [summarize(tr) for tr in obs_traces]
        out: Dict[str, Optional[float]] = {}
        for k in ("latency_p50", "latency_p95"):
            per_obs: List[float] = []
            for o in obs_sums:
                per_seed: List[float] = []
                for s in sim_sums:
                    ratios = [
                        s[k][t] / o[k][t]
                        for t in (set(s[k]) & set(o[k]))
                        if o[k][t] is not None and s[k][t] is not None and o[k][t] > 0
                    ]
                    if ratios:
                        per_seed.append(statistics.median(ratios))
                if per_seed:
                    per_obs.append(statistics.median(per_seed))
            out[k] = round(statistics.median(per_obs), 3) if per_obs else None
        return out

    def _pack_paired(diffs: Sequence[float], alternative: str, p_holm: Optional[float] = None) -> Dict[str, Any]:
        p_raw = float(exact_wilcoxon(diffs, alternative=alternative))
        hl, (lo, hi) = hodges_lehmann_ci(diffs)
        wins = sum(1 for x in diffs if x > 0)
        rec = {
            "wins": wins,
            "n": len(diffs),
            "hl": round(hl, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "p_raw": round(p_raw, 6),
        }
        if p_holm is not None:
            rec["p_holm"] = p_holm
        return rec

    summary: Dict[str, Any] = {
        "analyzed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "manifest_sealed_utc": manifest.get("sealed_utc"),
        "git": manifest.get("git"),
        "n_total_jobs": len(manifest["schedule"]),
        "n_valid_jobs": sum(1 for r in completed.values() if r.get("valid")),
    }

    # ── H1 Analysis (Single-Core CPU-Capped Brokerless DDS) ──────────────────
    if "ch1" in studies:
        ch1_rows: Dict[str, Any] = {}
        arms_h1 = ("S1", "S2_FIFO", "S2_PS", "S3_S1", "S3_S2_FIFO", "S3_S2_PS")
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

            prof_wall = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(
                cal_tr, source=f"ch1_{sc}_cal_wall", use_cpu_service_time=False
            )
            prof_cpu = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(
                cal_tr, source=f"ch1_{sc}_cal_cpu", use_cpu_service_time=True
            )

            sim_by_arm = {
                "S1": [_run_sim(graph, plan, "S1", s) for s in SIM_SEEDS],
                "S2_FIFO": [_run_sim(graph, plan, "S2", s, host_cpu_scheduling="fifo") for s in SIM_SEEDS],
                "S2_PS": [_run_sim(graph, plan, "S2", s, host_cpu_scheduling="ps") for s in SIM_SEEDS],
                "S3_S1": [_run_sim(graph, plan, "S1", s, profile=prof_wall) for s in SIM_SEEDS],
                "S3_S2_FIFO": [_run_sim(graph, plan, "S2", s, profile=prof_cpu, host_cpu_scheduling="fifo") for s in SIM_SEEDS],
                "S3_S2_PS": [_run_sim(graph, plan, "S2", s, profile=prof_cpu, host_cpu_scheduling="ps") for s in SIM_SEEDS],
            }

            row: Dict[str, Any] = {
                "target_utilization": plan["target_utilization"],
                "ch1_kappa": plan.get("ch1_kappa"),
                "peak_cpu_p95": max(r.get("peak_cpu_p95") or 0.0 for r in eval_recs),
            }
            for arm in arms_h1:
                row[arm] = _med_err(sim_by_arm[arm], eval_trs)
                row[f"{arm}_ratio"] = _med_signed_ratio(sim_by_arm[arm], eval_trs)
            ch1_rows[sc] = row

        ordered_h1 = list(ch1_rows.values())
        d_s1_fifo_50 = [round(r["S1"]["latency_p50"] - r["S2_FIFO"]["latency_p50"], 4) for r in ordered_h1]
        d_s1_fifo_95 = [round(r["S1"]["latency_p95"] - r["S2_FIFO"]["latency_p95"], 4) for r in ordered_h1]
        d_fifo_ps_50 = [round(r["S2_FIFO"]["latency_p50"] - r["S2_PS"]["latency_p50"], 4) for r in ordered_h1]
        d_fifo_ps_95 = [round(r["S2_FIFO"]["latency_p95"] - r["S2_PS"]["latency_p95"], 4) for r in ordered_h1]
        d_s1_ps_50 = [round(r["S1"]["latency_p50"] - r["S2_PS"]["latency_p50"], 4) for r in ordered_h1]
        d_s1_ps_95 = [round(r["S1"]["latency_p95"] - r["S2_PS"]["latency_p95"], 4) for r in ordered_h1]
        d_s1_s3s1_50 = [round(r["S1"]["latency_p50"] - r["S3_S1"]["latency_p50"], 4) for r in ordered_h1]
        d_s1_s3s1_95 = [round(r["S1"]["latency_p95"] - r["S3_S1"]["latency_p95"], 4) for r in ordered_h1]
        d_s3s1_s3ps_50 = [round(r["S3_S1"]["latency_p50"] - r["S3_S2_PS"]["latency_p50"], 4) for r in ordered_h1]
        d_s3s1_s3ps_95 = [round(r["S3_S1"]["latency_p95"] - r["S3_S2_PS"]["latency_p95"], 4) for r in ordered_h1]
        d_s3fifo_s3ps_50 = [round(r["S3_S2_FIFO"]["latency_p50"] - r["S3_S2_PS"]["latency_p50"], 4) for r in ordered_h1]
        d_s3fifo_s3ps_95 = [round(r["S3_S2_FIFO"]["latency_p95"] - r["S3_S2_PS"]["latency_p95"], 4) for r in ordered_h1]

        p_h1_raw = [
            float(exact_wilcoxon(d_s1_fifo_50, alternative="two-sided")),
            float(exact_wilcoxon(d_s1_fifo_95, alternative="two-sided")),
            float(exact_wilcoxon(d_fifo_ps_50, alternative="greater")),
            float(exact_wilcoxon(d_fifo_ps_95, alternative="greater")),
        ]
        p_h1_holm = _holm_adjust(p_h1_raw)

        summary["ch1"] = {
            "n": len(ch1_rows),
            "medians_p50": {arm: round(statistics.median(r[arm]["latency_p50"] for r in ordered_h1), 4) for arm in arms_h1},
            "medians_p95": {arm: round(statistics.median(r[arm]["latency_p95"] for r in ordered_h1), 4) for arm in arms_h1},
            "medians_ratio_p50": {arm: round(statistics.median(r[f"{arm}_ratio"]["latency_p50"] for r in ordered_h1), 3) for arm in arms_h1},
            "medians_ratio_p95": {arm: round(statistics.median(r[f"{arm}_ratio"]["latency_p95"] for r in ordered_h1), 3) for arm in arms_h1},
            "h1a_S1_vs_S2FIFO_p50": _pack_paired(d_s1_fifo_50, "two-sided", p_h1_holm[0]),
            "h1b_S1_vs_S2FIFO_p95": _pack_paired(d_s1_fifo_95, "two-sided", p_h1_holm[1]),
            "h1c_S2PS_lt_S2FIFO_p50": _pack_paired(d_fifo_ps_50, "greater", p_h1_holm[2]),
            "h1d_S2PS_lt_S2FIFO_p95": _pack_paired(d_fifo_ps_95, "greater", p_h1_holm[3]),
            "secondary": {
                "S1_vs_S2PS_p50": _pack_paired(d_s1_ps_50, "two-sided"),
                "S1_vs_S2PS_p95": _pack_paired(d_s1_ps_95, "two-sided"),
                "S1_vs_S3S1_p50": _pack_paired(d_s1_s3s1_50, "two-sided"),
                "S1_vs_S3S1_p95": _pack_paired(d_s1_s3s1_95, "two-sided"),
                "S3S1_vs_S3S2PS_p50": _pack_paired(d_s3s1_s3ps_50, "two-sided"),
                "S3S1_vs_S3S2PS_p95": _pack_paired(d_s3s1_s3ps_95, "two-sided"),
                "S3S2PS_lt_S3S2FIFO_p50": _pack_paired(d_s3fifo_s3ps_50, "greater"),
                "S3S2PS_lt_S3S2FIFO_p95": _pack_paired(d_s3fifo_s3ps_95, "greater"),
            },
            "per_scenario": ch1_rows,
        }

    # ── H2 Analysis (Native Mosquitto MQTT 5.0: Stratum A Nominal & Stratum B Misspecified) ─
    if "ch2" in studies:
        arms_h2 = ("S0", "S2", "S3_abstain", "S3_transit", "S3_delay")
        ch2_strata: Dict[str, Dict[str, Any]] = {"nominal": {}, "misspecified": {}}

        for idx, sc in enumerate(CH2_SCENARIOS):
            cal_rec = completed.get(f"ch2__{sc}__cal0")
            eval_recs = [completed.get(f"ch2__{sc}__eval{r}") for r in range(3)]
            eval_recs = [r for r in eval_recs if r and r.get("valid")]
            if not (cal_rec and cal_rec.get("valid") and eval_recs):
                continue
            src_json, plan = build_ch2_plan(sc, work_dir)
            graph_nom = load_graph(src_json)
            cal_tr = _load_sealed_trace(out_dir, cal_rec)
            eval_trs = [_load_sealed_trace(out_dir, r) for r in eval_recs]

            prof_abs = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(
                cal_tr, source=f"ch2_{sc}_cal", plan=plan, infer_broker_transit=False
            )
            prof_trn = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(
                cal_tr, source=f"ch2_{sc}_cal", plan=plan, infer_broker_transit=True, broker_transit_mode="mm1"
            )
            prof_dly = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(
                cal_tr, source=f"ch2_{sc}_cal", plan=plan, infer_broker_transit=True, broker_transit_mode="delay"
            )

            # Controlled strictly-stable misspecified broker model:
            # even indices -> overloaded slow prior (rho=0.88, ~4x sojourn, mult=0.88/0.65),
            # odd indices  -> under-estimated fast prior (0.20x service time, rho=0.13).
            mis_mult = (0.88 / 0.65) if (idx % 2 == 0) else 0.20
            graph_mis = copy.deepcopy(graph_nom)
            for b, bspec in sorted(plan["brokers"].items()):
                if b in graph_mis:
                    mis_svc_s = max(1e-5, float(bspec["service_mean_s"]) * mis_mult)
                    graph_mis.nodes[b]["capacity_msgs_s"] = 1.0 / mis_svc_s

            for stratum_name, g_use in (("nominal", graph_nom), ("misspecified", graph_mis)):
                sim_by_arm = {
                    "S0": [_run_sim(g_use, plan, "S0", s) for s in SIM_SEEDS],
                    "S2": [_run_sim(g_use, plan, "S2", s) for s in SIM_SEEDS],
                    "S3_abstain": [_run_sim(g_use, plan, "S2", s, profile=prof_abs) for s in SIM_SEEDS],
                    "S3_transit": [_run_sim(g_use, plan, "S2", s, profile=prof_trn) for s in SIM_SEEDS],
                    "S3_delay": [_run_sim(g_use, plan, "S2", s, profile=prof_dly) for s in SIM_SEEDS],
                }
                row = {
                    "peak_cpu_p95": max(r.get("peak_cpu_p95") or 0.0 for r in eval_recs),
                    "n_caveats": len(plan["mqtt"]["caveats"]),
                    "broker_prior_mult": 1.0 if stratum_name == "nominal" else mis_mult,
                    "plan_broker_ms": {
                        b: round(s["service_mean_s"] * 1000.0 * (1.0 if stratum_name == "nominal" else mis_mult), 2)
                        for b, s in sorted(plan["brokers"].items())
                    },
                    "obs_transit_mean_ms": {
                        b: round(f["observed_transit_mean_s"] * 1000.0, 2)
                        for b, f in sorted(prof_trn.broker_service_time_dist.items())
                    },
                    "obs_transit_med_ms": {
                        b: round(f["observed_transit_median_s"] * 1000.0, 2)
                        for b, f in sorted(prof_dly.broker_service_time_dist.items())
                    },
                    "mm1_svc_ms": {
                        b: round(f["mean_s"] * 1000.0, 2)
                        for b, f in sorted(prof_trn.broker_service_time_dist.items())
                    },
                }
                for arm in arms_h2:
                    row[arm] = _med_err(sim_by_arm[arm], eval_trs)
                    row[f"{arm}_ratio"] = _med_signed_ratio(sim_by_arm[arm], eval_trs)
                ch2_strata[stratum_name][sc] = row

        def _summarize_h2_stratum(rows_map: Mapping[str, Any]) -> Dict[str, Any]:
            rows = list(rows_map.values())
            med_deliv_trn = round(statistics.median(r["S3_transit"]["delivery_rate"] for r in rows), 4)
            med_deliv_dly = round(statistics.median(r["S3_delay"]["delivery_rate"] for r in rows), 4)

            def _family(target_arm: str, deliv_err: float) -> Dict[str, Any]:
                diffs = [
                    [round(r["S2"]["latency_p50"] - r[target_arm]["latency_p50"], 4) for r in rows],
                    [round(r["S3_abstain"]["latency_p50"] - r[target_arm]["latency_p50"], 4) for r in rows],
                    [round(r["S2"]["latency_p95"] - r[target_arm]["latency_p95"], 4) for r in rows],
                    [round(r["S3_abstain"]["latency_p95"] - r[target_arm]["latency_p95"], 4) for r in rows],
                ]
                raw_ps = [float(exact_wilcoxon(d, alternative="greater")) for d in diffs]
                holm_ps = _holm_adjust(raw_ps)
                names = ("vs_S2_p50", "vs_S3abs_p50", "vs_S2_p95", "vs_S3abs_p95")
                out_f: Dict[str, Any] = {}
                for name, d, ph in zip(names, diffs, holm_ps):
                    rec = _pack_paired(d, "greater", ph)
                    rec["decision"] = "confirmed" if (ph < 0.05 and rec["hl"] > 0 and deliv_err <= 0.05) else "not_confirmed"
                    out_f[name] = rec
                return out_f

            d_trn_vs_dly_50 = [round(r["S3_transit"]["latency_p50"] - r["S3_delay"]["latency_p50"], 4) for r in rows]
            d_trn_vs_dly_95 = [round(r["S3_transit"]["latency_p95"] - r["S3_delay"]["latency_p95"], 4) for r in rows]
            return {
                "n": len(rows),
                "med_delivery_err_S3_transit": med_deliv_trn,
                "med_delivery_err_S3_delay": med_deliv_dly,
                "medians_p50": {arm: round(statistics.median(r[arm]["latency_p50"] for r in rows), 4) for arm in arms_h2},
                "medians_p95": {arm: round(statistics.median(r[arm]["latency_p95"] for r in rows), 4) for arm in arms_h2},
                "medians_ratio_p50": {arm: round(statistics.median(r[f"{arm}_ratio"]["latency_p50"] for r in rows), 3) for arm in arms_h2},
                "medians_ratio_p95": {arm: round(statistics.median(r[f"{arm}_ratio"]["latency_p95"] for r in rows), 3) for arm in arms_h2},
                "S3_transit_family": _family("S3_transit", med_deliv_trn),
                "S3_delay_family": _family("S3_delay", med_deliv_dly),
                "S3_delay_vs_S3_transit": {
                    "p50": _pack_paired(d_trn_vs_dly_50, "two-sided"),
                    "p95": _pack_paired(d_trn_vs_dly_95, "two-sided"),
                },
                "per_scenario": dict(rows_map),
            }

        summary["ch2"] = {
            "stratum_a_nominal": _summarize_h2_stratum(ch2_strata["nominal"]),
            "stratum_b_misspecified": _summarize_h2_stratum(ch2_strata["misspecified"]),
        }

    # ── H3 Analysis (Cross-Middleware Nominal-Relative Drift: 5-Seed Raw Comparator) ─
    if "ch3" in studies:
        ch3_rows: Dict[str, Any] = {}
        raw_p50_tols, rel_p50_tols = [], []
        for sc, tr_mode in CH3_SCENARIOS:
            nom_recs = [completed.get(f"ch3__{sc}__nom{r}") for r in range(3)]
            eval_recs = [completed.get(f"ch3__{sc}__nom_eval{r}") for r in range(2)]
            slow_h_rec = completed.get(f"ch3__{sc}__slow_150_host0")
            slow_g_rec = completed.get(f"ch3__{sc}__slow_150_global0")
            slow_125_rec = completed.get(f"ch3__{sc}__slow_125_global0")
            needed = [*nom_recs, *eval_recs, slow_h_rec, slow_g_rec, slow_125_rec]
            if not all(r and r.get("valid") for r in needed):
                continue

            src_json, plan_nom, _, busiest_host = build_ch3_plans(sc, tr_mode, work_dir)
            graph = load_graph(src_json)
            sim_noms = [_run_sim(graph, plan_nom, "S2", s) for s in SIM_SEEDS]

            nom_trs = [_load_sealed_trace(out_dir, r) for r in nom_recs]
            eval_trs = [_load_sealed_trace(out_dir, r) for r in eval_recs]
            slow_h_tr = _load_sealed_trace(out_dir, slow_h_rec)
            slow_g_tr = _load_sealed_trace(out_dir, slow_g_rec)
            slow_125_tr = _load_sealed_trace(out_dir, slow_125_rec)

            raw_tol = calibrate_tolerances(sim_noms, nom_trs, margin=1.25, quantile=0.85)
            rel_tol = calibrate_baseline_relative_tolerances(nom_trs, margin=1.25, quantile=0.85)

            raw_fps = [bool(detect_drift(sim_noms, etr, tolerances=raw_tol)["drifted"]) for etr in eval_trs]
            rel_fps = [bool(detect_baseline_relative_drift(nom_trs, etr, tolerances=rel_tol)["drifted"]) for etr in eval_trs]

            d_raw_h = detect_drift(sim_noms, slow_h_tr, tolerances=raw_tol)
            d_rel_h = detect_baseline_relative_drift(nom_trs, slow_h_tr, tolerances=rel_tol)
            d_raw_g = detect_drift(sim_noms, slow_g_tr, tolerances=raw_tol)
            d_rel_g = detect_baseline_relative_drift(nom_trs, slow_g_tr, tolerances=rel_tol)
            d_raw_125 = detect_drift(sim_noms, slow_125_tr, tolerances=raw_tol)
            d_rel_125 = detect_baseline_relative_drift(nom_trs, slow_125_tr, tolerances=rel_tol)

            raw_p50_tols.append(float(raw_tol["latency_p50"]))
            rel_p50_tols.append(float(rel_tol["latency_p50"]))
            ch3_rows[sc] = {
                "transport": tr_mode,
                "busiest_host": busiest_host,
                "raw_p50_tol": round(float(raw_tol["latency_p50"]), 4),
                "raw_p95_tol": round(float(raw_tol["latency_p95"]), 4),
                "rel_p50_tol": round(float(rel_tol["latency_p50"]), 4),
                "rel_p95_tol": round(float(rel_tol["latency_p95"]), 4),
                "raw_nom_fps": raw_fps,
                "rel_nom_fps": rel_fps,
                "raw_nom_fp_any": any(raw_fps),
                "rel_nom_fp_any": any(rel_fps),
                "raw_150_host_lat": bool(d_raw_h["latency_drifted"]),
                "rel_150_host_lat": bool(d_rel_h["latency_drifted"]),
                "rel_150_host_lat_only": bool(d_rel_h["latency_drifted"] and not d_rel_h["delivery_drifted"]),
                "raw_150_global_lat": bool(d_raw_g["latency_drifted"]),
                "rel_150_global_lat": bool(d_rel_g["latency_drifted"]),
                "rel_150_global_lat_only": bool(d_rel_g["latency_drifted"] and not d_rel_g["delivery_drifted"]),
                "raw_125_global_lat": bool(d_raw_125["latency_drifted"]),
                "rel_125_global_lat": bool(d_rel_125["latency_drifted"]),
                "rel_125_global_lat_only": bool(d_rel_125["latency_drifted"] and not d_rel_125["delivery_drifted"]),
            }

        n3 = len(ch3_rows)
        n_fp_runs = sum(len(r["rel_nom_fps"]) for r in ch3_rows.values())
        rel_fp_sc = sum(1 for r in ch3_rows.values() if r["rel_nom_fp_any"])
        raw_fp_sc = sum(1 for r in ch3_rows.values() if r["raw_nom_fp_any"])
        rel_fp_runs = sum(sum(1 for x in r["rel_nom_fps"] if x) for r in ch3_rows.values())
        raw_fp_runs = sum(sum(1 for x in r["raw_nom_fps"] if x) for r in ch3_rows.values())

        def _regime_stats(rel_key: str, raw_key: str, only_key: str) -> Dict[str, Any]:
            rel_k = sum(1 for r in ch3_rows.values() if r[rel_key])
            raw_k = sum(1 for r in ch3_rows.values() if r[raw_key])
            only_k = sum(1 for r in ch3_rows.values() if r[only_key])
            rel_only_wins = sum(1 for r in ch3_rows.values() if r[rel_key] and not r[raw_key])
            raw_only_wins = sum(1 for r in ch3_rows.values() if r[raw_key] and not r[rel_key])
            disc = rel_only_wins + raw_only_wins
            p_mcnemar_one = float(binomtest(rel_only_wins, disc, 0.5, alternative="greater").pvalue) if disc > 0 else 1.0
            p_binom = float(binomtest(rel_k, n3, 0.5, alternative="greater").pvalue) if n3 else 1.0
            return {
                "rel_k": rel_k,
                "raw_k": raw_k,
                "rel_lat_only_k": only_k,
                "n": n3,
                "rel_cp95": list(clopper_pearson_ci(rel_k, n3)),
                "raw_cp95": list(clopper_pearson_ci(raw_k, n3)),
                "p_binom_gt_0.5": round(p_binom, 6),
                "discordant_rel_only": rel_only_wins,
                "discordant_raw_only": raw_only_wins,
                "p_mcnemar_one_sided": round(p_mcnemar_one, 6),
            }

        st_host = _regime_stats("rel_150_host_lat", "raw_150_host_lat", "rel_150_host_lat_only")
        st_glob = _regime_stats("rel_150_global_lat", "raw_150_global_lat", "rel_150_global_lat_only")
        st_125 = _regime_stats("rel_125_global_lat", "raw_125_global_lat", "rel_125_global_lat_only")

        med_rel_tol = round(statistics.median(rel_p50_tols), 4)
        med_raw_tol = round(statistics.median(raw_p50_tols), 4)
        tol_diffs = [a - b for a, b in zip(raw_p50_tols, rel_p50_tols)]
        p_tol_w = float(exact_wilcoxon(tol_diffs, alternative="greater")) if tol_diffs else 1.0

        h3a_ok = (rel_fp_sc <= 1 and rel_fp_runs <= 1 and med_rel_tol <= 0.30)
        h3b_ok = (
            st_glob["rel_k"] >= 10
            and p_tol_w < 0.01
            and st_glob["rel_k"] >= st_glob["raw_k"]
            and st_host["rel_k"] >= st_host["raw_k"]
            and st_125["rel_k"] >= st_125["raw_k"]
        )
        summary["ch3"] = {
            "n": n3,
            "n_fp_runs": n_fp_runs,
            "rel_nom_fp_scenario": {"k": rel_fp_sc, "n": n3, "cp95": list(clopper_pearson_ci(rel_fp_sc, n3))},
            "raw_nom_fp_scenario": {"k": raw_fp_sc, "n": n3, "cp95": list(clopper_pearson_ci(raw_fp_sc, n3))},
            "rel_nom_fp_run": {"k": rel_fp_runs, "n": n_fp_runs, "cp95": list(clopper_pearson_ci(rel_fp_runs, n_fp_runs))},
            "raw_nom_fp_run": {"k": raw_fp_runs, "n": n_fp_runs, "cp95": list(clopper_pearson_ci(raw_fp_runs, n_fp_runs))},
            "slow_150_host": st_host,
            "slow_150_global": st_glob,
            "slow_125_global": st_125,
            "med_rel_p50_tol": med_rel_tol,
            "med_raw_p50_tol": med_raw_tol,
            "p_tol_narrower_wilcoxon": round(p_tol_w, 6),
            "h3a_decision": "confirmed" if h3a_ok else "not_confirmed",
            "h3b_decision": "confirmed" if h3b_ok else "not_confirmed",
            "per_scenario": ch3_rows,
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if write_md:
        _write_results_md(summary, RESULTS_MD)
    print(f"[analyze] Saved {out_dir / 'summary.json'}" + (f" and {RESULTS_MD}" if write_md else ""), flush=True)
    return summary


def _write_results_md(summary: Dict[str, Any], path: Path) -> None:
    lines = [
        "# Confirmatory Study Results (H1, H2, H3 — Part VI)",
        "",
        f"- **Protocol:** `docs/research/fidelity/PREREGISTRATION.md` (Part VI, FROZEN 2026-12-16)",
        f"- **Git:** `{(summary.get('git') or {}).get('commit', 'unknown')}` (dirty=`{(summary.get('git') or {}).get('dirty')}`)",
        f"- **Sealed:** `{summary.get('manifest_sealed_utc')}` | **Valid jobs:** {summary['n_valid_jobs']}/{summary['n_total_jobs']}",
        "",
    ]
    if "ch1" in summary:
        c1 = summary["ch1"]
        lines += [
            "## H1: Brokerless Single-Core CPU-Capped DDS (n=8, 32 runs)",
            f"- Medians p50: `{c1['medians_p50']}` | ratios: `{c1['medians_ratio_p50']}`",
            f"- Medians p95: `{c1['medians_p95']}` | ratios: `{c1['medians_ratio_p95']}`",
            f"- **H1a (S1 vs S2_FIFO p50, 2-sided):** {c1['h1a_S1_vs_S2FIFO_p50']['wins']}/{c1['n']}, HL `{c1['h1a_S1_vs_S2FIFO_p50']['hl']}` `{c1['h1a_S1_vs_S2FIFO_p50']['ci95']}`, $p_{{\\mathrm{{Holm}}}}={c1['h1a_S1_vs_S2FIFO_p50']['p_holm']}$",
            f"- **H1b (S1 vs S2_FIFO p95, 2-sided):** {c1['h1b_S1_vs_S2FIFO_p95']['wins']}/{c1['n']}, HL `{c1['h1b_S1_vs_S2FIFO_p95']['hl']}` `{c1['h1b_S1_vs_S2FIFO_p95']['ci95']}`, $p_{{\\mathrm{{Holm}}}}={c1['h1b_S1_vs_S2FIFO_p95']['p_holm']}$",
            f"- **H1c (S2_PS < S2_FIFO p50, 1-sided):** {c1['h1c_S2PS_lt_S2FIFO_p50']['wins']}/{c1['n']}, HL `{c1['h1c_S2PS_lt_S2FIFO_p50']['hl']}` `{c1['h1c_S2PS_lt_S2FIFO_p50']['ci95']}`, $p_{{\\mathrm{{Holm}}}}={c1['h1c_S2PS_lt_S2FIFO_p50']['p_holm']}$",
            f"- **H1d (S2_PS < S2_FIFO p95, 1-sided):** {c1['h1d_S2PS_lt_S2FIFO_p95']['wins']}/{c1['n']}, HL `{c1['h1d_S2PS_lt_S2FIFO_p95']['hl']}` `{c1['h1d_S2PS_lt_S2FIFO_p95']['ci95']}`, $p_{{\\mathrm{{Holm}}}}={c1['h1d_S2PS_lt_S2FIFO_p95']['p_holm']}$",
            "",
        ]
    if "ch2" in summary:
        lines.append("## H2: Native Mosquitto MQTT 5.0 Black-Box Broker Calibration (n=8, 32 runs)")
        for label, key in (("Stratum A — Nominal Plans", "stratum_a_nominal"), ("Stratum B — Controlled Misspecified Plans (rho=0.88 / 0.20x)", "stratum_b_misspecified")):
            st = summary["ch2"][key]
            lines += [
                f"### {label}",
                f"- Medians p50: `{st['medians_p50']}` | ratios: `{st['medians_ratio_p50']}`",
                f"- Medians p95: `{st['medians_p95']}` | ratios: `{st['medians_ratio_p95']}`",
                f"- Delivery err: `S3_transit={st['med_delivery_err_S3_transit']}`, `S3_delay={st['med_delivery_err_S3_delay']}`",
            ]
            for fam_name in ("S3_transit_family", "S3_delay_family"):
                fam = st[fam_name]
                lines.append(
                    f"- **{fam_name}:** "
                    + "; ".join(f"{k}: {v['wins']}/{v['n']} HL={v['hl']} p_Holm={v['p_holm']} ({v['decision']})" for k, v in fam.items())
                )
            lines.append("")
    if "ch3" in summary:
        c3 = summary["ch3"]
        lines += [
            "## H3: Cross-Middleware Nominal-Relative Drift Detection (n=12: 6 DDS + 6 MQTT, 96 runs)",
            f"- **H3a (Same-session FP):** scenario `{c3['rel_nom_fp_scenario']['k']}/{c3['n']}` (`{c3['rel_nom_fp_scenario']['cp95']}`), run `{c3['rel_nom_fp_run']['k']}/{c3['n_fp_runs']}` (`{c3['rel_nom_fp_run']['cp95']}`), med p50 tol `{c3['med_rel_p50_tol']}` vs. 5-seed raw `{c3['med_raw_p50_tol']}` (Wilcoxon $p={c3['p_tol_narrower_wilcoxon']}$) (**{c3['h3a_decision']}**)",
            f"- **H3b (`slow_150_global`):** rel `{c3['slow_150_global']['rel_k']}/{c3['n']}` ($p_{{\\mathrm{{binom}}}}={c3['slow_150_global']['p_binom_gt_0.5']}$) vs. raw `{c3['slow_150_global']['raw_k']}/{c3['n']}` (**{c3['h3b_decision']}**)",
            f"- **Localized `slow_150_host`:** rel `{c3['slow_150_host']['rel_k']}/{c3['n']}` vs. raw `{c3['slow_150_host']['raw_k']}/{c3['n']}` (McNemar 1-sided $p={c3['slow_150_host']['p_mcnemar_one_sided']}$)",
            f"- **Moderate `slow_125_global`:** rel `{c3['slow_125_global']['rel_k']}/{c3['n']}` vs. raw `{c3['slow_125_global']['raw_k']}/{c3['n']}` (McNemar 1-sided $p={c3['slow_125_global']['p_mcnemar_one_sided']}$)",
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
    an.add_argument("--no-write-md", action="store_true")

    args = ap.parse_args()
    if args.cmd == "generate":
        generate_confirmatory_topologies()
    elif args.cmd == "sweep":
        chosen = ("ch1", "ch2", "ch3") if args.study == "all" else (args.study,)
        run_sweep(Path(args.out), chosen, mode=args.mode, duration_s=args.duration,
                  warmup_s=args.warmup, allow_unfrozen=args.allow_unfrozen)
    elif args.cmd == "analyze":
        analyze_sealed_sweep(Path(args.out), write_md=not args.no_write_md)


if __name__ == "__main__":
    main()
