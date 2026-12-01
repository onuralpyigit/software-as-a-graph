#!/usr/bin/env python3
"""
Faithful blinded replication runner for Study 2 H2.1 (steady-state p50 & p95 latency, S0 vs. S2).

Protocol: docs/research/fidelity/PREREGISTRATION_H2_1.md

Enforces all five registered safeguards:
  1. Register first: refuses to run unless PREREGISTRATION_H2_1.md has '**Status: FROZEN'.
  2. Seeded random run order: globally shuffles all 13 x 3 = 39 (scenario, rep) jobs once.
  3. Validity checks with up to 2 reruns (Study 1 §10 + Amendment 1 via study.run_validity
     and CpuSampler container liveness), plus peak CPU p95 logging.
  4. Strict two-phase blinding:
       - `sweep` executes Docker runs, validity checks, and gzip trace archiving ONLY;
         zero simulator, fidelity-comparison, or statistical modules are imported.
       - `analyze` refuses to run unless manifest.json is sealed (39/39 jobs finalized)
         and all archived trace SHA-256 digests verify.
  5. Full trace archiving: every valid run's telemetry is gzip-compressed alongside
     attempt-level validity logs and SHA-256 digests.

Usage:
    python3 reproduce/h2_1_faithful_replication.py sweep --mode docker
    python3 reproduce/h2_1_faithful_replication.py analyze
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import random
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# IMPORTANT (Blinding): Module-level imports MUST NOT include simulators,
# compare_steady_state, or statistical tests. Those are imported strictly inside
# cmd_analyze() after verifying manifest sealing.
from saag.simulation.calibration import TelemetryTrace  # noqa: E402
from saag.testbed import orchestrate, study  # noqa: E402
from saag.testbed.collect import load_run  # noqa: E402
from saag.testbed.compose import write_testbed  # noqa: E402
from saag.testbed.deployment import build_deployment  # noqa: E402

logging.disable(logging.WARNING)

PREREG_PATH = ROOT / "docs" / "research" / "fidelity" / "PREREGISTRATION_H2_1.md"
RESULTS_MD_PATH = ROOT / "docs" / "research" / "fidelity" / "RESULTS_H2_1.md"
OUT_DIR = ROOT / "results" / "h2_1_faithful_replication"

H21_SEED = 20261201
DURATION_S = 60.0
WARMUP_S = 5.0
REPS = 3
MAX_ATTEMPTS = 3

# Exact 13 full-rate (kappa = 1) scenarios from Study 2
H21_SCENARIOS: Tuple[str, ...] = (
    "iot_smart_city",
    "healthcare",
    "hub_and_spoke",
    "microservices",
    "telecom_ran",
    "realtime_gaming",
    "logistics_fleet",
    "atm",
    "industrial_scada",
    "realworld_autoware_ros2",
    "realworld_edgex",
    "realworld_homeassistant",
    "realworld_trainticket",
)


def resolve_scenario_path(name: str) -> Path:
    """Resolve short scenario name under data/scenarios/."""
    candidates = (
        ROOT / "data" / "scenarios" / f"{name}.json",
        ROOT / "data" / "scenarios" / f"{name}_system.json",
    )
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Scenario not found: {name} (checked {candidates})")


def require_frozen(prereg_path: Path = PREREG_PATH, allow_unfrozen: bool = False) -> None:
    """Refuse execution unless the protocol file carries '**Status: FROZEN'."""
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


def build_schedule(
    scenarios: Sequence[str] = H21_SCENARIOS,
    reps: int = REPS,
    seed: int = H21_SEED,
) -> List[Dict[str, Any]]:
    """Build a single globally shuffled deterministic schedule of all (scenario, rep) jobs."""
    jobs: List[Tuple[str, int]] = [
        (sc, r) for sc in sorted(scenarios) for r in range(reps)
    ]
    rng = random.Random(seed)
    rng.shuffle(jobs)
    schedule: List[Dict[str, Any]] = []
    for order_idx, (sc, r) in enumerate(jobs):
        key_seed = study.run_seed(seed, sc, "fault_free", str(r))
        schedule.append(
            {
                "order": order_idx,
                "job_id": f"{sc}__rep{r}",
                "scenario": sc,
                "rep": r,
                "key_seed": key_seed,
            }
        )
    return schedule


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_telemetry(tb_dir: Path, dest_gz: Path) -> str:
    """Concatenate sorted *.jsonl telemetry files into one gzipped archive and return SHA-256."""
    dest_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest_gz, "wb") as out:
        for f in sorted((tb_dir / "telemetry").glob("*.jsonl")):
            with open(f, "rb") as fh:
                shutil.copyfileobj(fh, out)
    return sha256_file(dest_gz)


def trim_trace(trace: TelemetryTrace, warmup_s: float) -> TelemetryTrace:
    """Drop events strictly before warmup_s, keeping absolute run-relative timestamps."""
    kept = [e for e in trace.events if e["t"] >= warmup_s]
    return TelemetryTrace(
        start_s=warmup_s,
        end_s=trace.end_s,
        events=kept,
    )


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


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def execute_job(
    job: Mapping[str, Any],
    tb_dir: Path,
    plan: Mapping[str, Any],
    out_dir: Path,
    *,
    mode: str,
    duration_s: float,
    warmup_s: float,
    max_attempts: int = MAX_ATTEMPTS,
    runner=measured_run,
) -> Dict[str, Any]:
    """Execute one scheduled job with Study 1 §10 + Amendment 1 validity checks and up to 2 reruns."""
    scenario = str(job["scenario"])
    rep = int(job["rep"])
    key_seed = int(job["key_seed"])
    attempts_log = out_dir / "attempts.jsonl"
    failures: List[Dict[str, Any]] = []

    for attempt in range(max_attempts):
        attempt_seed = study.run_seed(key_seed, str(attempt))
        t0 = time.time()
        ts_utc = datetime.now(timezone.utc).isoformat()
        why: Optional[str] = None
        run_res: Optional[Dict[str, Any]] = None
        trace: Optional[TelemetryTrace] = None
        att: Optional[Dict[str, Any]] = None

        try:
            run_res = runner(tb_dir, duration_s, warmup_s, attempt_seed, mode)
            meta = run_res["meta"]
            if meta.get("returncode", 0) != 0:
                why = f"non-zero returncode: {meta.get('returncode')}"
            else:
                trace = load_run(tb_dir)
                why = study.run_validity(
                    tb_dir,
                    plan,
                    trace,
                    target=None,
                    start_unix=float(meta["start_unix"]),
                    fault_s=None,
                    warmup_s=warmup_s,
                    last_seen=run_res.get("last_seen"),
                )
                att = study.attainment(trace, plan, warmup_s, duration_s)
        except Exception as exc:  # noqa: BLE001
            why = repr(exc)

        wall_s = round(time.time() - t0, 2)
        cpu_p95 = run_res.get("cpu_p95", {}) if run_res else {}
        peak_cpu = max((v for v in cpu_p95.values() if v is not None), default=None)

        attempt_rec: Dict[str, Any] = {
            "timestamp_utc": ts_utc,
            "order": job["order"],
            "job_id": job["job_id"],
            "scenario": scenario,
            "rep": rep,
            "attempt": attempt,
            "seed": attempt_seed,
            "wall_s": wall_s,
            "valid": why is None,
            "failure_reason": why,
            "median_rate_error": att["median_rate_error"] if att else None,
            "peak_cpu_p95": peak_cpu,
        }
        _append_jsonl(attempts_log, attempt_rec)

        if why is None and run_res is not None and trace is not None and att is not None:
            trace_rel = f"traces/{scenario}_rep{rep}_a{attempt}.jsonl.gz"
            trace_path = out_dir / trace_rel
            digest = archive_telemetry(tb_dir, trace_path)
            return {
                "order": job["order"],
                "job_id": job["job_id"],
                "scenario": scenario,
                "rep": rep,
                "valid": True,
                "attempt_succeeded": attempt,
                "seed": attempt_seed,
                "start_unix": float(run_res["meta"]["start_unix"]),
                "duration_s": duration_s,
                "warmup_s": warmup_s,
                "wall_s": wall_s,
                "trace_rel": trace_rel,
                "trace_sha256": digest,
                "attainment": {
                    "median_rate_error": att["median_rate_error"],
                    "max_rate_error": att["max_rate_error"],
                    "delivered_per_s": att["delivered_per_s"],
                    "declared_deliveries_per_s": att["declared_deliveries_per_s"],
                },
                "cpu_p95": cpu_p95,
                "peak_cpu_p95": peak_cpu,
                "failures": failures,
                "completed_utc": ts_utc,
            }

        failures.append({"attempt": attempt, "seed": attempt_seed, "reason": why})

    return {
        "order": job["order"],
        "job_id": job["job_id"],
        "scenario": scenario,
        "rep": rep,
        "valid": False,
        "attempt_succeeded": None,
        "seed": None,
        "failures": failures,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }


def cmd_sweep(args: argparse.Namespace) -> None:
    """Phase 1 (Blinded): run Docker sweeps in seeded random order, check validity, archive."""
    require_frozen(prereg_path=args.prereg, allow_unfrozen=args.allow_unfrozen)
    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"

    scenarios = tuple(s.strip() for s in args.scenarios.split(",") if s.strip())

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "sealed":
            print(f"[sealed] {manifest_path} is already sealed ({len(manifest['completed'])}/{len(manifest['schedule'])}).")
            return
    else:
        schedule = build_schedule(scenarios=scenarios, reps=args.reps, seed=args.seed)
        manifest = {
            "protocol": str(args.prereg.relative_to(ROOT)) if args.prereg.is_relative_to(ROOT) else str(args.prereg),
            "git": git_provenance(),
            "status": "in_progress",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "sealed_utc": None,
            "mode": args.mode,
            "seed": args.seed,
            "duration_s": args.duration,
            "warmup_s": args.warmup,
            "reps": args.reps,
            "max_attempts": MAX_ATTEMPTS,
            "scenarios": list(scenarios),
            "schedule": schedule,
            "completed": {},
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Pre-build deployment plans and testbed directories once per scenario (fault-free)
    plans: Dict[str, Dict[str, Any]] = {}
    tb_dirs: Dict[str, Path] = {}
    for sc in sorted(set(j["scenario"] for j in manifest["schedule"])):
        src = resolve_scenario_path(sc)
        plan = build_deployment(src, open_loop=True, qos_semantics="dds")
        plan["source_scenario"] = str(src)
        tb_dir = write_testbed(
            plan,
            out_dir / "work" / f"tb_{sc}",
            args.duration,
            seed=args.seed,
        )
        plans[sc] = plan
        tb_dirs[sc] = tb_dir

    total = len(manifest["schedule"])
    t_sweep_start = time.time()
    for job in manifest["schedule"]:
        jid = job["job_id"]
        if jid in manifest["completed"]:
            continue
        sc = job["scenario"]
        res = execute_job(
            job,
            tb_dirs[sc],
            plans[sc],
            out_dir,
            mode=args.mode,
            duration_s=args.duration,
            warmup_s=args.warmup,
        )
        manifest["completed"][jid] = res
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        done_n = len(manifest["completed"])
        status_tok = "VALID" if res["valid"] else "FAILED"
        rate_err = res.get("attainment", {}).get("median_rate_error") if res["valid"] else None
        rate_str = f"{rate_err:.4f}" if rate_err is not None else "n/a"
        cpu_str = f"{res.get('peak_cpu_p95'):.1f}%" if res.get("peak_cpu_p95") is not None else "n/a"
        print(
            f"[{done_n:02d}/{total:02d}] {jid} -> {status_tok} "
            f"(attempt={res.get('attempt_succeeded')}, reruns={len(res['failures'])}, "
            f"rate_err={rate_str}, peak_cpu_p95={cpu_str}, wall={res.get('wall_s', 0)}s)",
            flush=True,
        )

    if len(manifest["completed"]) == total:
        manifest["status"] = "sealed"
        manifest["sealed_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["total_sweep_wall_s"] = round(
            sum(float(r.get("wall_s", 0.0)) for r in manifest["completed"].values()), 2
        )
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"[SEALED] {total}/{total} jobs finalized in {manifest['total_sweep_wall_s']}s "
            f"(this session: {round(time.time() - t_sweep_start, 1)}s). "
            "Ready for Phase 2 (`analyze`).",
            flush=True,
        )


def _classify_h21(
    diffs: Sequence[float],
    *,
    alpha: float = 0.05,
    delta: float = 0.05,
) -> Dict[str, Any]:
    """Run the pre-registered H2.1 statistical suite (reusing Study 2 primitives)."""
    from reproduce.fidelity_significance_v2 import (
        exact_wilcoxon,
        hodges_lehmann_ci,
        rank_biserial,
        tost_wilcoxon,
    )

    xs = [float(x) for x in diffs]
    hl, ci = hodges_lehmann_ci(xs, alpha=alpha)
    p_sup = exact_wilcoxon(xs, alternative="greater")
    p_tost = tost_wilcoxon(xs, delta=delta)
    p_two = exact_wilcoxon(xs, alternative="two-sided")
    wins = sum(1 for x in xs if x > 0.0)
    if p_sup < alpha:
        outcome = "Better"
    elif p_tost < alpha:
        outcome = "Equivalent"
    elif hl < 0 and ci[1] < 0 and p_two < alpha:
        outcome = "Worse"
    else:
        outcome = "Inconclusive"
    return {
        "n": len(xs),
        "wins": wins,
        "delta": delta,
        "alpha": alpha,
        "hl": hl,
        "hl_ci": [ci[0], ci[1]],
        "rank_biserial": rank_biserial(xs),
        "p_superiority": p_sup,
        "p_tost": p_tost,
        "p_two_sided": p_two,
        "outcome": outcome,
    }


def analyze_sealed_sweep(
    out_dir: Path,
    *,
    sim_seeds: Sequence[int] = study.SIM_SEEDS,
) -> Dict[str, Any]:
    """Phase 2 (Unblinded): verify sealed manifest & SHA-256 digests, simulate S0/S2, score."""
    from saag.core.graph_io import load_graph
    from saag.validation.fidelity import compare_steady_state

    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Manifest not found: {manifest_path}. Run `sweep` first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Blinding guard: refuse analysis unless the entire sweep is sealed
    schedule = manifest.get("schedule", [])
    completed = manifest.get("completed", {})
    if manifest.get("status") != "sealed" or len(completed) != len(schedule):
        raise SystemExit(
            f"BLINDING GUARD: manifest status={manifest.get('status')!r}, "
            f"completed={len(completed)}/{len(schedule)}. "
            "Analysis cannot run until the full sweep is sealed."
        )

    duration_s = float(manifest["duration_s"])
    warmup_s = float(manifest["warmup_s"])

    # Verify archived trace integrity before simulating
    by_scenario: Dict[str, List[Dict[str, Any]]] = {}
    for job in schedule:
        rec = completed[job["job_id"]]
        if rec.get("valid"):
            trace_path = out_dir / rec["trace_rel"]
            if not trace_path.exists():
                raise SystemExit(f"Missing archived trace: {trace_path}")
            actual_sha = sha256_file(trace_path)
            if actual_sha != rec["trace_sha256"]:
                raise SystemExit(
                    f"SHA-256 mismatch for {trace_path}: expected {rec['trace_sha256']}, got {actual_sha}"
                )
        by_scenario.setdefault(job["scenario"], []).append(rec)

    scenario_results: Dict[str, Dict[str, Any]] = {}
    for sc in manifest["scenarios"]:
        recs = sorted(by_scenario.get(sc, []), key=lambda r: int(r["rep"]))
        valid_recs = [r for r in recs if r.get("valid")]
        if not valid_recs:
            scenario_results[sc] = {"scenario": sc, "valid_reps": 0, "excluded": True}
            continue

        src = resolve_scenario_path(sc)
        graph = load_graph(src)
        plan = build_deployment(src, open_loop=True, qos_semantics="dds")

        # Simulate S0 and S2 for all SIM_SEEDS
        sim_s0: Dict[int, TelemetryTrace] = {}
        sim_s2: Dict[int, TelemetryTrace] = {}
        for s_seed in sim_seeds:
            sim_s0[s_seed] = trim_trace(
                study.simulate_fault_free(graph, plan, "S0", duration_s, seed=s_seed),
                warmup_s,
            )
            sim_s2[s_seed] = trim_trace(
                study.simulate_fault_free(graph, plan, "S2", duration_s, seed=s_seed),
                warmup_s,
            )

        rep_rows: List[Dict[str, Any]] = []
        s0_p50_rep, s2_p50_rep = [], []
        s0_p95_rep, s2_p95_rep = [], []
        s0_p50_s42_rep, s2_p50_s42_rep = [], []
        s0_p95_s42_rep, s2_p95_s42_rep = [], []

        for r in valid_recs:
            obs = trim_trace(
                study.load_archived(
                    out_dir / r["trace_rel"],
                    start_s=float(r["start_unix"]),
                    end_s=duration_s,
                ),
                warmup_s,
            )
            e0_p50_seeds, e2_p50_seeds = [], []
            e0_p95_seeds, e2_p95_seeds = [], []
            for s_seed in sim_seeds:
                c0 = compare_steady_state(sim_s0[s_seed], obs)
                c2 = compare_steady_state(sim_s2[s_seed], obs)
                v0_50 = c0["metrics"]["latency_p50"]["median_rel_error"]
                v2_50 = c2["metrics"]["latency_p50"]["median_rel_error"]
                v0_95 = c0["metrics"]["latency_p95"]["median_rel_error"]
                v2_95 = c2["metrics"]["latency_p95"]["median_rel_error"]
                if v0_50 is not None:
                    e0_p50_seeds.append(float(v0_50))
                if v2_50 is not None:
                    e2_p50_seeds.append(float(v2_50))
                if v0_95 is not None:
                    e0_p95_seeds.append(float(v0_95))
                if v2_95 is not None:
                    e2_p95_seeds.append(float(v2_95))
                if s_seed == 42:
                    if v0_50 is not None:
                        s0_p50_s42_rep.append(float(v0_50))
                    if v2_50 is not None:
                        s2_p50_s42_rep.append(float(v2_50))
                    if v0_95 is not None:
                        s0_p95_s42_rep.append(float(v0_95))
                    if v2_95 is not None:
                        s2_p95_s42_rep.append(float(v2_95))

            m0_50 = statistics.median(e0_p50_seeds) if e0_p50_seeds else None
            m2_50 = statistics.median(e2_p50_seeds) if e2_p50_seeds else None
            m0_95 = statistics.median(e0_p95_seeds) if e0_p95_seeds else None
            m2_95 = statistics.median(e2_p95_seeds) if e2_p95_seeds else None
            if m0_50 is not None:
                s0_p50_rep.append(m0_50)
            if m2_50 is not None:
                s2_p50_rep.append(m2_50)
            if m0_95 is not None:
                s0_p95_rep.append(m0_95)
            if m2_95 is not None:
                s2_p95_rep.append(m2_95)
            rep_rows.append(
                {
                    "rep": r["rep"],
                    "order": r["order"],
                    "reruns": len(r["failures"]),
                    "rate_error": r["attainment"]["median_rate_error"],
                    "peak_cpu_p95": r["peak_cpu_p95"],
                    "s0_p50": m0_50,
                    "s2_p50": m2_50,
                    "s0_p95": m0_95,
                    "s2_p95": m2_95,
                }
            )

        peak_cpus = [r["peak_cpu_p95"] for r in valid_recs if r.get("peak_cpu_p95") is not None]
        rate_errs = [
            r["attainment"]["median_rate_error"]
            for r in valid_recs
            if r.get("attainment", {}).get("median_rate_error") is not None
        ]
        s0_p50_med = statistics.median(s0_p50_rep) if s0_p50_rep else None
        s2_p50_med = statistics.median(s2_p50_rep) if s2_p50_rep else None
        s0_p95_med = statistics.median(s0_p95_rep) if s0_p95_rep else None
        s2_p95_med = statistics.median(s2_p95_rep) if s2_p95_rep else None

        scenario_results[sc] = {
            "scenario": sc,
            "excluded": False,
            "valid_reps": len(valid_recs),
            "total_reruns": sum(len(r["failures"]) for r in recs),
            "median_rate_error": statistics.median(rate_errs) if rate_errs else None,
            "max_peak_cpu_p95": max(peak_cpus) if peak_cpus else None,
            "latency_p50_err_S0": s0_p50_med,
            "latency_p50_err_S2": s2_p50_med,
            "diff_p50_S0_minus_S2": (
                (s0_p50_med - s2_p50_med) if (s0_p50_med is not None and s2_p50_med is not None) else None
            ),
            "latency_p95_err_S0": s0_p95_med,
            "latency_p95_err_S2": s2_p95_med,
            "seed42_latency_p50_err_S0": statistics.median(s0_p50_s42_rep) if s0_p50_s42_rep else None,
            "seed42_latency_p50_err_S2": statistics.median(s2_p50_s42_rep) if s2_p50_s42_rep else None,
            "seed42_latency_p95_err_S0": statistics.median(s0_p95_s42_rep) if s0_p95_s42_rep else None,
            "seed42_latency_p95_err_S2": statistics.median(s2_p95_s42_rep) if s2_p95_s42_rep else None,
            "reps": rep_rows,
        }

    # Aggregate statistics across included scenarios
    included = [
        v for v in scenario_results.values()
        if not v.get("excluded")
        and v.get("latency_p50_err_S0") is not None
        and v.get("latency_p50_err_S2") is not None
    ]
    d_primary = [v["latency_p50_err_S0"] - v["latency_p50_err_S2"] for v in included]
    primary_stats = _classify_h21(d_primary)
    primary_stats["median_S0_p50"] = statistics.median([v["latency_p50_err_S0"] for v in included])
    primary_stats["median_S2_p50"] = statistics.median([v["latency_p50_err_S2"] for v in included])
    primary_stats["S0_within_25pct"] = sum(1 for v in included if v["latency_p50_err_S0"] <= 0.25)
    primary_stats["S2_within_25pct"] = sum(1 for v in included if v["latency_p50_err_S2"] <= 0.25)

    # Seed=42 descriptive sensitivity check
    d_s42 = [
        v["seed42_latency_p50_err_S0"] - v["seed42_latency_p50_err_S2"]
        for v in included
        if v.get("seed42_latency_p50_err_S0") is not None
        and v.get("seed42_latency_p50_err_S2") is not None
    ]
    seed42_stats = _classify_h21(d_s42) if d_s42 else {}
    if d_s42:
        seed42_stats["median_S0_p50"] = statistics.median(
            [v["seed42_latency_p50_err_S0"] for v in included if v.get("seed42_latency_p50_err_S0") is not None]
        )
        seed42_stats["median_S2_p50"] = statistics.median(
            [v["seed42_latency_p50_err_S2"] for v in included if v.get("seed42_latency_p50_err_S2") is not None]
        )
        seed42_stats["S2_within_25pct"] = sum(
            1 for v in included if v.get("seed42_latency_p50_err_S2") is not None and v["seed42_latency_p50_err_S2"] <= 0.25
        )

    # Descriptive p95 latency attainment (S0 vs S2 — closes Study 2's 3rd skipped analysis)
    p95_inc = [
        v for v in included
        if v.get("latency_p95_err_S0") is not None and v.get("latency_p95_err_S2") is not None
    ]
    d_p95 = [v["latency_p95_err_S0"] - v["latency_p95_err_S2"] for v in p95_inc]
    p95_desc = {
        "n": len(p95_inc),
        "median_S0_p95": statistics.median([v["latency_p95_err_S0"] for v in p95_inc]) if p95_inc else None,
        "median_S2_p95": statistics.median([v["latency_p95_err_S2"] for v in p95_inc]) if p95_inc else None,
        "S0_within_35pct": sum(1 for v in p95_inc if v["latency_p95_err_S0"] <= 0.35),
        "S2_within_35pct": sum(1 for v in p95_inc if v["latency_p95_err_S2"] <= 0.35),
        "S2_wins_p95": sum(1 for x in d_p95 if x > 0.0),
    }

    # Validity / rerun audit
    all_completed = list(completed.values())
    total_reruns = sum(len(r.get("failures", [])) for r in all_completed)
    valid_jobs = sum(1 for r in all_completed if r.get("valid"))
    failed_jobs = sum(1 for r in all_completed if not r.get("valid"))
    failure_reasons: List[Dict[str, Any]] = []
    for r in all_completed:
        for f in r.get("failures", []):
            failure_reasons.append(
                {
                    "job_id": r["job_id"],
                    "attempt": f["attempt"],
                    "reason": f["reason"],
                }
            )

    analysis = {
        "protocol": manifest["protocol"],
        "freeze_git": manifest["git"],
        "analyzed_utc": datetime.now(timezone.utc).isoformat(),
        "sweep_created_utc": manifest["created_utc"],
        "sweep_sealed_utc": manifest["sealed_utc"],
        "total_sweep_wall_s": manifest.get("total_sweep_wall_s"),
        "sim_seeds": list(sim_seeds),
        "audit": {
            "scheduled_jobs": len(schedule),
            "valid_jobs": valid_jobs,
            "failed_jobs": failed_jobs,
            "total_reruns": total_reruns,
            "total_docker_attempts": len(schedule) + total_reruns,
            "failure_log": failure_reasons,
        },
        "H2_1_rep_primary": primary_stats,
        "H2_1_rep_seed42_sensitivity": seed42_stats,
        "descriptive_p95": p95_desc,
        "scenarios": scenario_results,
    }
    return analysis


def render_results_md(analysis: Mapping[str, Any]) -> str:
    """Render a clean human-readable RESULTS_H2_1.md report from analysis.json."""
    prim = analysis["H2_1_rep_primary"]
    s42 = analysis.get("H2_1_rep_seed42_sensitivity", {})
    p95 = analysis["descriptive_p95"]
    aud = analysis["audit"]
    lines = [
        "# Faithful Replication Results: H2.1 Steady-State Latency (`[S2-rep]`)",
        "",
        f"- **Protocol:** `{analysis['protocol']}` (freeze commit `{analysis['freeze_git']['commit'][:8]}`, dirty={analysis['freeze_git']['dirty']})",
        f"- **Sweep window (UTC):** `{analysis['sweep_created_utc']}` → `{analysis['sweep_sealed_utc']}` (total run time: {analysis.get('total_sweep_wall_s', 0):.1f} s)",
        f"- **Audit:** {aud['valid_jobs']}/{aud['scheduled_jobs']} valid jobs, {aud['total_reruns']} reruns ({aud['total_docker_attempts']} total Docker attempts), {aud['failed_jobs']} excluded jobs.",
        f"- **Simulator seeds (primary):** `{analysis['sim_seeds']}`",
        "",
        "## Primary Outcome (`H2.1-rep`, 5-seed median)",
        "",
        f"- **Decision:** **{prim['outcome']}**",
        f"- **Wins (S2 < S0):** {prim['wins']}/{prim['n']}",
        f"- **Median p50 relative error:** S0 = {prim['median_S0_p50']:.4f} → S2 = {prim['median_S2_p50']:.4f}",
        f"- **Hodges–Lehmann shift (S0 − S2):** {prim['hl']:+.4f} (95% CI [{prim['hl_ci'][0]:+.4f}, {prim['hl_ci'][1]:+.4f}])",
        f"- **Rank-biserial r:** {prim['rank_biserial']:+.4f}",
        f"- **Exact Wilcoxon:** one-sided $p_{{\\text{{sup}}}} = {prim['p_superiority']:.6g}$, TOST $p_{{\\text{{tost}}}} = {prim['p_tost']:.6g}$ ($\\delta = {prim['delta']}$), two-sided $p = {prim['p_two_sided']:.6g}$",
        f"- **25% p50 tolerance attainment:** S0 = {prim['S0_within_25pct']}/{prim['n']}, S2 = {prim['S2_within_25pct']}/{prim['n']}",
        "",
        "## Descriptive Analyses",
        "",
        f"- **p95 latency error (35% tolerance attainment):** S0 median = {p95['median_S0_p95']:.4f} ({p95['S0_within_35pct']}/{p95['n']} within 35%), S2 median = {p95['median_S2_p95']:.4f} ({p95['S2_within_35pct']}/{p95['n']} within 35%); S2 < S0 on {p95['S2_wins_p95']}/{p95['n']}.",
    ]
    if s42:
        lines.append(
            f"- **Single-seed (`seed=42`) sensitivity:** Decision = **{s42['outcome']}**, "
            f"wins = {s42['wins']}/{s42['n']}, median S0 = {s42['median_S0_p50']:.4f} → S2 = {s42['median_S2_p50']:.4f}, "
            f"HL = {s42['hl']:+.4f} [{s42['hl_ci'][0]:+.4f}, {s42['hl_ci'][1]:+.4f}], "
            f"S2 within 25% = {s42['S2_within_25pct']}/{s42['n']}."
        )
    lines.extend(
        [
            "",
            "## Per-Scenario Results",
            "",
            "| Scenario | Valid reps | Reruns | Med rate err | Peak CPU p95 (%) | S0 p50 | S2 p50 | S0 − S2 | S0 p95 | S2 p95 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sc, row in analysis["scenarios"].items():
        if row.get("excluded"):
            lines.append(f"| `{sc}` | 0 | — | — | — | — | — | — | — | — |")
            continue
        cpu_s = f"{row['max_peak_cpu_p95']:.1f}" if row.get("max_peak_cpu_p95") is not None else "n/a"
        rate_s = f"{row['median_rate_error']:.4f}" if row.get("median_rate_error") is not None else "n/a"
        lines.append(
            f"| `{sc}` | {row['valid_reps']} | {row['total_reruns']} | {rate_s} | {cpu_s} | "
            f"{row['latency_p50_err_S0']:.4f} | {row['latency_p50_err_S2']:.4f} | "
            f"{row['diff_p50_S0_minus_S2']:+.4f} | "
            f"{row['latency_p95_err_S0']:.4f} | {row['latency_p95_err_S2']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def cmd_analyze(args: argparse.Namespace) -> None:
    """Phase 2 (Unblinded): run analysis only after sealed sweep."""
    analysis = analyze_sealed_sweep(args.output)
    out_json = args.output / "analysis.json"
    out_json.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    md = render_results_md(analysis)
    if args.results_md:
        args.results_md.parent.mkdir(parents=True, exist_ok=True)
        args.results_md.write_text(md, encoding="utf-8")
    print(json.dumps(
        {
            "audit": analysis["audit"],
            "H2_1_rep_primary": analysis["H2_1_rep_primary"],
            "H2_1_rep_seed42_sensitivity": analysis["H2_1_rep_seed42_sensitivity"],
            "descriptive_p95": analysis["descriptive_p95"],
        },
        indent=2,
    ))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_s = sub.add_parser("sweep", help="Phase 1 (blinded): run Docker sweeps, check validity, archive.")
    sp_s.add_argument("--mode", choices=("docker", "local"), default="docker")
    sp_s.add_argument("--scenarios", default=",".join(H21_SCENARIOS))
    sp_s.add_argument("--duration", type=float, default=DURATION_S)
    sp_s.add_argument("--warmup", type=float, default=WARMUP_S)
    sp_s.add_argument("--reps", type=int, default=REPS)
    sp_s.add_argument("--seed", type=int, default=H21_SEED)
    sp_s.add_argument("--output", type=Path, default=OUT_DIR)
    sp_s.add_argument("--prereg", type=Path, default=PREREG_PATH)
    sp_s.add_argument("--allow-unfrozen", action="store_true")

    sp_a = sub.add_parser("analyze", help="Phase 2: run S0/S2 simulations & statistics on sealed sweep.")
    sp_a.add_argument("--output", type=Path, default=OUT_DIR)
    sp_a.add_argument("--results-md", type=Path, default=RESULTS_MD_PATH)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "sweep":
        cmd_sweep(args)
    elif args.cmd == "analyze":
        cmd_analyze(args)


if __name__ == "__main__":
    main()
