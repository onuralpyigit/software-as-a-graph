#!/usr/bin/env python3
"""
Faithful blinded replication runner for Study 2 H2.3 (perturbed-counterpart S2M calibration, S2 vs. S3).

Protocol: docs/research/fidelity/PREREGISTRATION_H2_3.md

Enforces all five registered safeguards:
  1. Register first: refuses to run unless PREREGISTRATION_H2_3.md has '**Status: FROZEN'.
  2. Seeded random run order: globally shuffles all 14 x 2 = 28 (scenario, role) jobs once.
  3. Validity checks with up to 2 reruns (Study 1 §10 + Amendment 1 against the perturbed plan).
  4. Strict two-phase blinding:
       - `sweep` has ZERO top-level simulator, calibrator, fidelity, or statistical imports.
       - `analyze` refuses to run unless manifest.json is sealed (28/28 jobs finalized)
         and all archived trace SHA-256 digests verify.
  5. Full gzip trace archiving with SHA-256 digests and attempt audit logs.

Usage:
    python3 reproduce/h2_3_faithful_replication.py sweep --mode docker
    python3 reproduce/h2_3_faithful_replication.py analyze
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# IMPORTANT (Blinding): No simulator, calibrator, compare_steady_state, or stats imports at top level.
from reproduce._fidelity import (  # noqa: E402
    archive_telemetry,
    git_provenance,
    measured_run,
    perturb_plan,
    require_frozen as _require_frozen,
    resolve_scenario_path,
    sha256_file,
    trim_trace,
)
from saag.simulation.calibration import TelemetryTrace  # noqa: E402
from saag.testbed import study  # noqa: E402
from saag.testbed.collect import load_run  # noqa: E402
from saag.testbed.compose import write_testbed  # noqa: E402
from saag.testbed.deployment import build_deployment  # noqa: E402

logging.disable(logging.WARNING)

PREREG_PATH = ROOT / "docs" / "research" / "fidelity" / "PREREGISTRATION_H2_3.md"
RESULTS_MD_PATH = ROOT / "docs" / "research" / "fidelity" / "RESULTS_H2_3.md"
OUT_DIR = ROOT / "results" / "h2_3_faithful_replication"

H23_SEED = 20261208
DURATION_S = 60.0
WARMUP_S = 5.0
MAX_ATTEMPTS = 3

H23_SCENARIOS: Dict[str, float] = {
    "iot_smart_city": 1.0,
    "healthcare": 1.0,
    "hub_and_spoke": 1.0,
    "microservices": 1.0,
    "telecom_ran": 1.0,
    "realtime_gaming": 1.0,
    "logistics_fleet": 1.0,
    "atm": 1.0,
    "industrial_scada": 1.0,
    "realworld_autoware_ros2": 1.0,
    "realworld_edgex": 1.0,
    "realworld_homeassistant": 1.0,
    "realworld_trainticket": 1.0,
    "realworld_cloud_microservices": 0.744,
}


def build_schedule(scenarios: Sequence[str] = tuple(H23_SCENARIOS.keys()), seed: int = H23_SEED) -> List[Dict[str, Any]]:
    jobs: List[Tuple[str, str]] = [(sc, role) for sc in sorted(scenarios) for role in ("cal", "eval")]
    rng = random.Random(seed)
    rng.shuffle(jobs)
    schedule: List[Dict[str, Any]] = []
    for order_idx, (sc, role) in enumerate(jobs):
        key_seed = study.run_seed(seed, sc, "h23_perturbed", role)
        schedule.append({
            "order": order_idx,
            "job_id": f"{sc}__{role}",
            "scenario": sc,
            "role": role,
            "kappa": H23_SCENARIOS.get(sc, 1.0),
            "key_seed": key_seed,
        })
    return schedule


def _scenario_source(sc: str, kappa: float, scaled_dir: Path) -> Path:
    src = resolve_scenario_path(sc)
    if kappa < 1.0:
        return study.write_scaled(src, kappa, scaled_dir / f"{sc}_k{kappa:.3f}.json")
    return src


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def execute_job(
    job: Mapping[str, Any],
    tb_dir: Path,
    plan_pert: Mapping[str, Any],
    out_dir: Path,
    *,
    mode: str,
    duration_s: float,
    warmup_s: float,
    max_attempts: int = MAX_ATTEMPTS,
) -> Dict[str, Any]:
    scenario = str(job["scenario"])
    role = str(job["role"])
    key_seed = int(job["key_seed"])
    attempts_log = out_dir / "attempts.jsonl"
    failures: List[Dict[str, Any]] = []
    standby = study.standby_only_hosts(plan_pert)

    for attempt in range(max_attempts):
        attempt_seed = study.run_seed(key_seed, str(attempt))
        t0 = time.time()
        ts_utc = datetime.now(timezone.utc).isoformat()
        why: Optional[str] = None
        run_res: Optional[Dict[str, Any]] = None
        att: Optional[Dict[str, Any]] = None
        try:
            run_res = measured_run(tb_dir, duration_s, warmup_s, attempt_seed, mode)
            meta = run_res["meta"]
            if meta.get("returncode", 0) != 0:
                why = f"non-zero returncode: {meta.get('returncode')}"
            else:
                trace = load_run(tb_dir)
                why = study.run_validity(
                    tb_dir,
                    plan_pert,
                    trace,
                    target=None,
                    start_unix=float(meta["start_unix"]),
                    fault_s=None,
                    warmup_s=warmup_s,
                    last_seen=run_res.get("last_seen"),
                )
                att = study.attainment(trace, plan_pert, warmup_s, duration_s)
        except Exception as exc:
            why = f"exception: {exc}"

        wall = round(time.time() - t0, 2)
        cpu_p95 = run_res.get("cpu_p95", {}) if run_res else {}
        pk_cpu = max((v for v in cpu_p95.values() if v is not None), default=None)
        _append_jsonl(attempts_log, {
            "ts_utc": ts_utc,
            "job_id": job["job_id"],
            "order": job["order"],
            "scenario": scenario,
            "role": role,
            "attempt": attempt,
            "seed": attempt_seed,
            "valid": why is None,
            "reason": why,
            "wall_s": wall,
            "peak_cpu_p95": pk_cpu,
            "median_rate_error": att.get("median_rate_error") if att else None,
        })

        if why is None and run_res is not None and att is not None:
            trace_rel = f"traces/{scenario}_{role}_a{attempt}.jsonl.gz"
            sha = archive_telemetry(tb_dir, out_dir / trace_rel)
            return {
                "job_id": job["job_id"],
                "order": job["order"],
                "scenario": scenario,
                "role": role,
                "kappa": job["kappa"],
                "valid": True,
                "attempt": attempt,
                "seed": attempt_seed,
                "wall_s": wall,
                "start_unix": float(run_res["meta"]["start_unix"]),
                "duration_s": duration_s,
                "peak_cpu_p95": pk_cpu,
                "cpu_p95": run_res.get("cpu_p95", {}),
                "attainment": att,
                "trace_rel": trace_rel,
                "trace_sha256": sha,
                "failures": failures,
            }
        failures.append({"attempt": attempt, "seed": attempt_seed, "reason": why})

    return {
        "job_id": job["job_id"],
        "order": job["order"],
        "scenario": scenario,
        "role": role,
        "kappa": job["kappa"],
        "valid": False,
        "attempt": max_attempts - 1,
        "failures": failures,
    }


def cmd_sweep(args: argparse.Namespace) -> None:
    _require_frozen(PREREG_PATH, allow_unfrozen=args.allow_unfrozen)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "sealed":
            print("Manifest is already sealed (28/28). Nothing to sweep.", flush=True)
            return
    else:
        schedule = build_schedule(seed=H23_SEED)
        manifest = {
            "protocol": str(PREREG_PATH.relative_to(ROOT)),
            "git": git_provenance(),
            "status": "in_progress",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "sealed_utc": None,
            "mode": args.mode,
            "seed": H23_SEED,
            "duration_s": args.duration,
            "warmup_s": args.warmup,
            "max_attempts": MAX_ATTEMPTS,
            "scenarios": list(H23_SCENARIOS.keys()),
            "schedule": schedule,
            "completed": {},
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Prepare perturbed testbeds deterministically once per scenario
    scaled_dir = out_dir / "scaled_scenarios"
    tb_dirs: Dict[str, Tuple[Path, Dict[str, Any]]] = {}
    for sc, kappa in H23_SCENARIOS.items():
        src = _scenario_source(sc, kappa, scaled_dir)
        plan_nom = build_deployment(src, open_loop=True, qos_semantics="dds")
        plan_pert, _ = perturb_plan(plan_nom)
        tb_dir = write_testbed(plan_pert, out_dir / "work" / sc, args.duration, seed=study.run_seed(H23_SEED, sc, "build"))
        tb_dirs[sc] = (tb_dir, plan_pert)

    t0 = time.time()
    schedule = manifest["schedule"]
    completed = manifest["completed"]
    for job in schedule:
        jid = job["job_id"]
        if jid in completed:
            continue
        tb_dir, plan_pert = tb_dirs[job["scenario"]]
        rec = execute_job(
            job, tb_dir, plan_pert, out_dir,
            mode=args.mode, duration_s=args.duration, warmup_s=args.warmup,
        )
        completed[jid] = rec
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"[H2.3-rep {len(completed)}/{len(schedule)}] {jid:38s} "
            f"valid={rec['valid']} reruns={len(rec['failures'])} "
            f"mre={rec.get('attainment', {}).get('median_rate_error')} cpu={rec.get('peak_cpu_p95')}",
            flush=True,
        )

    if len(completed) == len(schedule):
        manifest["status"] = "sealed"
        manifest["sealed_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["total_sweep_wall_s"] = round(time.time() - t0, 2)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"SEALED H2.3-rep manifest ({len(completed)}/{len(schedule)} jobs).", flush=True)


def cmd_analyze(args: argparse.Namespace) -> None:
    from reproduce._stats import exact_wilcoxon, hodges_lehmann_ci, rank_biserial
    from saag.core.graph_io import load_graph
    from saag.simulation.calibration import TelemetryCalibrator
    from saag.validation.fidelity import compare_steady_state

    out_dir = Path(args.output)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    schedule = manifest.get("schedule", [])
    completed = manifest.get("completed", {})
    if manifest.get("status") != "sealed" or len(completed) != len(schedule):
        raise SystemExit(
            f"BLINDING GUARD: status={manifest.get('status')!r}, completed={len(completed)}/{len(schedule)}."
        )

    # Verify all SHA-256 digests
    by_sc: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for job in schedule:
        rec = completed[job["job_id"]]
        if rec.get("valid"):
            tp = out_dir / rec["trace_rel"]
            if sha256_file(tp) != rec["trace_sha256"]:
                raise SystemExit(f"SHA-256 mismatch for {tp}")
        by_sc.setdefault(job["scenario"], {})[job["role"]] = rec

    duration_s = float(manifest["duration_s"])
    warmup_s = float(manifest["warmup_s"])
    sim_seeds = study.SIM_SEEDS
    scaled_dir = out_dir / "scaled_scenarios"

    sc_rows: Dict[str, Dict[str, Any]] = {}
    for sc in manifest["scenarios"]:
        kappa = H23_SCENARIOS[sc]
        r_cal = by_sc[sc].get("cal")
        r_eval = by_sc[sc].get("eval")
        if not (r_cal and r_eval and r_cal.get("valid") and r_eval.get("valid")):
            sc_rows[sc] = {"scenario": sc, "kappa": kappa, "excluded": True}
            continue

        src = _scenario_source(sc, kappa, scaled_dir)
        graph = load_graph(src)
        plan_nom = build_deployment(src, open_loop=True, qos_semantics="dds")

        obs_cal = trim_trace(
            study.load_archived(out_dir / r_cal["trace_rel"], start_s=float(r_cal["start_unix"]), end_s=duration_s),
            warmup_s,
        )
        obs_eval = trim_trace(
            study.load_archived(out_dir / r_eval["trace_rel"], start_s=float(r_eval["start_unix"]), end_s=duration_s),
            warmup_s,
        )
        prof_s3 = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(obs_cal, source=f"h23_rep_{sc}")

        s2_deliv, s3_deliv = [], []
        s2_p50, s3_p50, s2_p95, s3_p95, s2_rate, s3_rate = [], [], [], [], [], []
        s42_s2 = s42_s3 = None
        for s_seed in sim_seeds:
            sim2 = trim_trace(study.simulate_fault_free(graph, plan_nom, "S2", duration_s, seed=s_seed), warmup_s)
            sim3 = trim_trace(study.simulate_fault_free(graph, plan_nom, "S3", duration_s, seed=s_seed, profile=prof_s3), warmup_s)
            m2 = compare_steady_state(sim2, obs_eval)["metrics"]
            m3 = compare_steady_state(sim3, obs_eval)["metrics"]
            d2 = float(m2["delivery_rate"]["median_rel_error"])
            d3 = float(m3["delivery_rate"]["median_rel_error"])
            s2_deliv.append(d2)
            s3_deliv.append(d3)
            if s_seed == 42:
                s42_s2, s42_s3 = d2, d3
            if m2["latency_p50"]["median_rel_error"] is not None:
                s2_p50.append(float(m2["latency_p50"]["median_rel_error"]))
            if m3["latency_p50"]["median_rel_error"] is not None:
                s3_p50.append(float(m3["latency_p50"]["median_rel_error"]))
            if m2["latency_p95"]["median_rel_error"] is not None:
                s2_p95.append(float(m2["latency_p95"]["median_rel_error"]))
            if m3["latency_p95"]["median_rel_error"] is not None:
                s3_p95.append(float(m3["latency_p95"]["median_rel_error"]))
            if m2["topic_rate"]["median_rel_error"] is not None:
                s2_rate.append(float(m2["topic_rate"]["median_rel_error"]))
            if m3["topic_rate"]["median_rel_error"] is not None:
                s3_rate.append(float(m3["topic_rate"]["median_rel_error"]))

        med_s2 = statistics.median(s2_deliv)
        med_s3 = statistics.median(s3_deliv)
        sc_rows[sc] = {
            "scenario": sc,
            "kappa": kappa,
            "excluded": False,
            "cal_reruns": len(r_cal["failures"]),
            "eval_reruns": len(r_eval["failures"]),
            "max_peak_cpu_p95": max(x for x in (r_cal.get("peak_cpu_p95"), r_eval.get("peak_cpu_p95")) if x is not None),
            "delivery_err_S2": round(med_s2, 4),
            "delivery_err_S3": round(med_s3, 4),
            "diff_S2_minus_S3": round(med_s2 - med_s3, 4),
            "seed42_delivery_err_S2": round(s42_s2, 4) if s42_s2 is not None else None,
            "seed42_delivery_err_S3": round(s42_s3, 4) if s42_s3 is not None else None,
            "topic_rate_err_S2": round(statistics.median(s2_rate), 4) if s2_rate else None,
            "topic_rate_err_S3": round(statistics.median(s3_rate), 4) if s3_rate else None,
            "p50_err_S2": round(statistics.median(s2_p50), 4) if s2_p50 else None,
            "p50_err_S3": round(statistics.median(s3_p50), 4) if s3_p50 else None,
            "p95_err_S2": round(statistics.median(s2_p95), 4) if s2_p95 else None,
            "p95_err_S3": round(statistics.median(s3_p95), 4) if s3_p95 else None,
        }
        print(
            f"[H2.3-rep analyze] {sc:28s} deliv: S2={med_s2:.4f} -> S3={med_s3:.4f} "
            f"(diff={med_s2 - med_s3:+.4f})",
            flush=True,
        )

    inc = [v for v in sc_rows.values() if not v.get("excluded")]
    diffs = [v["delivery_err_S2"] - v["delivery_err_S3"] for v in inc]
    hl, ci = hodges_lehmann_ci(diffs)
    p_two = exact_wilcoxon(diffs, alternative="two-sided")
    p_one = exact_wilcoxon(diffs, alternative="greater")
    wins = sum(1 for d in diffs if d > 0.0)

    d42 = [v["seed42_delivery_err_S2"] - v["seed42_delivery_err_S3"] for v in inc]
    hl42, ci42 = hodges_lehmann_ci(d42)

    analysis = {
        "protocol": manifest["protocol"],
        "freeze_git": manifest["git"],
        "analyzed_utc": datetime.now(timezone.utc).isoformat(),
        "sweep_wall_s": manifest.get("total_sweep_wall_s"),
        "sim_seeds": list(sim_seeds),
        "audit": {
            "scheduled_jobs": len(schedule),
            "valid_jobs": sum(1 for r in completed.values() if r.get("valid")),
            "total_reruns": sum(len(r.get("failures", [])) for r in completed.values()),
        },
        "primary_H23_rep": {
            "n": len(inc),
            "wins": wins,
            "median_S2_delivery_err": round(statistics.median(v["delivery_err_S2"] for v in inc), 4),
            "median_S3_delivery_err": round(statistics.median(v["delivery_err_S3"] for v in inc), 4),
            "hl": round(hl, 4),
            "hl_ci": [round(ci[0], 4), round(ci[1], 4)],
            "rank_biserial": round(rank_biserial(diffs), 4),
            "p_two_sided": round(p_two, 6),
            "p_one_sided": round(p_one, 6),
            "median_S2_p50_err": round(statistics.median(v["p50_err_S2"] for v in inc if v["p50_err_S2"] is not None), 4),
            "median_S3_p50_err": round(statistics.median(v["p50_err_S3"] for v in inc if v["p50_err_S3"] is not None), 4),
        },
        "seed42_sensitivity": {
            "wins": sum(1 for d in d42 if d > 0.0),
            "hl": round(hl42, 4),
            "hl_ci": [round(ci42[0], 4), round(ci42[1], 4)],
        },
        "scenarios": sc_rows,
    }
    (out_dir / "analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    # Write clean RESULTS_H2_3.md
    lines = [
        "# Faithful Replication Results: H2.3 Perturbed-Counterpart S2M Calibration (`[S2-rep]`)",
        "",
        f"- **Protocol:** `{manifest['protocol']}`",
        f"- **Audit:** {analysis['audit']['valid_jobs']}/{analysis['audit']['scheduled_jobs']} valid jobs, {analysis['audit']['total_reruns']} reruns.",
        f"- **Primary (5-seed median, n={len(inc)}):** wins = {wins}/{len(inc)}, median delivery error S2 = `{analysis['primary_H23_rep']['median_S2_delivery_err']:.4f}` -> S3 = `{analysis['primary_H23_rep']['median_S3_delivery_err']:.4f}`, HL = `{hl:+.4f}` (`[{ci[0]:+.4f}, {ci[1]:+.4f}]`), two-sided exact Wilcoxon $p = {p_two:.6g}$.",
        "",
        "| Scenario | $\\kappa$ | Deliv Err S2 | Deliv Err S3 | S2 − S3 | p50 Err S2 → S3 | Max CPU p95 (%) |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for sc in manifest["scenarios"]:
        v = sc_rows[sc]
        if v.get("excluded"):
            lines.append(f"| `{sc}` | {v['kappa']:.2f} | excluded | — | — | — | — |")
        else:
            lines.append(
                f"| `{sc}` | {v['kappa']:.2f} | {v['delivery_err_S2']:.4f} | {v['delivery_err_S3']:.4f} | "
                f"{v['diff_S2_minus_S3']:+.4f} | `{v['p50_err_S2']:.4f} → {v['p50_err_S3']:.4f}` | {v['max_peak_cpu_p95']:.1f} |"
            )
    RESULTS_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(analysis["primary_H23_rep"], indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("sweep")
    ps.add_argument("--mode", choices=("docker", "local"), default="docker")
    ps.add_argument("--duration", type=float, default=DURATION_S)
    ps.add_argument("--warmup", type=float, default=WARMUP_S)
    ps.add_argument("--output", type=Path, default=OUT_DIR)
    ps.add_argument("--allow-unfrozen", action="store_true")
    pa = sub.add_parser("analyze")
    pa.add_argument("--output", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    if args.cmd == "sweep":
        cmd_sweep(args)
    else:
        cmd_analyze(args)


if __name__ == "__main__":
    main()
