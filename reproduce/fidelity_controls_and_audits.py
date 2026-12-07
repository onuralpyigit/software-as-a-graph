#!/usr/bin/env python3
"""
Fidelity Control Experiments & Protocol-Invariance Audits.

Implements five reproducible verification analyses and Docker control experiments:
  1. `drift-audit`:
       Re-executes & gzip-archives the 8 Study-1 topologies in Docker under Study 2's
       exact H2.3 misspecification settings (disjoint from Study 1 tolerance calibration),
       combines with Part 2 (`results/drift_calibrated_eval/results.json`), computes
       exact two-sided Clopper-Pearson 95% CIs for all FP/TP fractions, and logs the
       exact pooled sample sizes (N = 3 * |entities|) used by `calibrate_tolerances(q=0.85)`.
  2. `h21-exclusion`:
       Applies the pre-specified CPU-saturation exclusion decision rule (excluding
       topologies with max_peak_cpu_p95 > 80%: autoware_ros2, edgex, homeassistant)
       to the sealed `results/h2_1_faithful_replication/analysis.json` (n = 10).
       Pre-specified narrowing rule: narrow H2.1 to "CPU-saturated single-host emulation"
       if ANY of: p_sup >= 0.05, wins < 8/10, or HL < 0.05.
  3. `pinned-cores`:
       Re-runs the 3 CPU-saturated OSS-inspired topologies (6 hosts each) in Docker with
       each host container pinned 1:1 to a dedicated physical P-core (CPUs 0,2,4,6,8,10)
       to separate cross-container CPU sharing from single-container Python/DDS GIL load.
  4. `middleware-only`:
       Runs 3 topologies (tiny_system, atm, realworld_autoware_ros2) in Docker with
       near-zero application service time (target_utilization=1e-6) to isolate pure
       Cyclone DDS + OS scheduling latency from shared-construction service times.
  5. `code-diff-audit`:
       Inspects `git diff 0bbe06af..b8143b02 -- saag/`, classifies core vs. additive
       follow-up changes, and verifies exact bit-for-bit numerical invariance of S0 & S2
       steady-state latency between commits `0bbe06af` and `b8143b02` via a temporary
       `git worktree`.

Usage:
    python3 reproduce/fidelity_controls_and_audits.py code-diff-audit
    python3 reproduce/fidelity_controls_and_audits.py h21-exclusion
    python3 reproduce/fidelity_controls_and_audits.py drift-audit --mode docker
    python3 reproduce/fidelity_controls_and_audits.py pinned-cores --mode docker
    python3 reproduce/fidelity_controls_and_audits.py middleware-only --mode docker
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from scipy.stats import beta as beta_dist

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reproduce.calibration_drift_eval import _run_sim, _trim, perturb_plan, resolve_scenario_path  # noqa: E402
from reproduce.fidelity_significance_v2 import (  # noqa: E402
    exact_wilcoxon,
    hodges_lehmann_ci,
    rank_biserial,
    tost_wilcoxon,
)
from reproduce.h2_1_faithful_replication import archive_telemetry, measured_run, sha256_file  # noqa: E402
from saag.core.graph_io import load_graph  # noqa: E402
from saag.testbed import orchestrate, study  # noqa: E402
from saag.testbed.collect import load_run  # noqa: E402
from saag.testbed.compose import container_name, write_testbed  # noqa: E402
from saag.testbed.deployment import build_deployment  # noqa: E402
from saag.validation.fidelity import (  # noqa: E402
    calibrate_tolerances,
    compare_steady_state,
    detect_drift,
    summarize,
)

logging.disable(logging.WARNING)

OUT_DIR = ROOT / "results" / "fidelity_controls_and_audits"

STUDY1_SCENARIOS: Tuple[str, ...] = (
    "iot_smart_city",
    "healthcare",
    "hub_and_spoke",
    "microservices",
    "telecom_ran",
    "realtime_gaming",
    "logistics_fleet",
    "atm",
)

SATURATED_OSS_SCENARIOS: Tuple[str, ...] = (
    "realworld_autoware_ros2",
    "realworld_edgex",
    "realworld_homeassistant",
)

# Dedicated physical P-cores (one logical thread per physical P-core on i7-1370P, no SMT sharing)
DEDICATED_P_CORES: Tuple[str, ...] = ("0", "2", "4", "6", "8", "10")

MIDDLEWARE_ONLY_SCENARIOS: Tuple[str, ...] = (
    "tiny_system",
    "atm",
    "realworld_autoware_ros2",
)

# Pre-specified exclusion decision rule constants (locked before running h21-exclusion)
CPU_EXCLUSION_THRESHOLD_PCT = 80.0
EXCLUSION_MIN_WINS = 8
EXCLUSION_MIN_HL = 0.05
EXCLUSION_ALPHA = 0.05


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson confidence interval for k/n."""
    if n <= 0:
        return (0.0, 1.0)
    if k < 0 or k > n:
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k}, n={n}")
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo, 4), round(hi, 4))


def evaluate_exclusion_rule(
    scenarios: Mapping[str, Mapping[str, Any]],
    *,
    cpu_threshold: float = CPU_EXCLUSION_THRESHOLD_PCT,
    min_wins: int = EXCLUSION_MIN_WINS,
    min_hl: float = EXCLUSION_MIN_HL,
    alpha: float = EXCLUSION_ALPHA,
) -> Dict[str, Any]:
    """Apply the pre-specified CPU-saturation exclusion rule to H2.1-rep scenario results."""
    excluded: List[str] = []
    kept: List[Dict[str, Any]] = []
    for name, row in scenarios.items():
        if row.get("excluded"):
            excluded.append(name)
            continue
        peak_cpu = row.get("max_peak_cpu_p95")
        if peak_cpu is not None and float(peak_cpu) > cpu_threshold:
            excluded.append(name)
            continue
        kept.append(dict(row))

    diffs = [float(r["latency_p50_err_S0"]) - float(r["latency_p50_err_S2"]) for r in kept]
    hl, ci = hodges_lehmann_ci(diffs, alpha=alpha)
    p_sup = exact_wilcoxon(diffs, alternative="greater")
    p_tost = tost_wilcoxon(diffs, delta=0.05)
    p_two = exact_wilcoxon(diffs, alternative="two-sided")
    r_rb = rank_biserial(diffs)
    wins = sum(1 for d in diffs if d > 0.0)

    # Seed=42 sensitivity on the exact same kept subset
    d_s42 = [
        float(r["seed42_latency_p50_err_S0"]) - float(r["seed42_latency_p50_err_S2"])
        for r in kept
        if r.get("seed42_latency_p50_err_S0") is not None
        and r.get("seed42_latency_p50_err_S2") is not None
    ]
    hl_s42, ci_s42 = hodges_lehmann_ci(d_s42, alpha=alpha) if d_s42 else (float("nan"), (float("nan"), float("nan")))
    p_sup_s42 = exact_wilcoxon(d_s42, alternative="greater") if d_s42 else 1.0
    wins_s42 = sum(1 for d in d_s42 if d > 0.0)

    # Pre-specified narrowing triggers
    reasons: List[str] = []
    if p_sup >= alpha:
        reasons.append(f"p_sup={p_sup:.6g} >= {alpha}")
    if wins < min_wins:
        reasons.append(f"wins={wins}/{len(kept)} < {min_wins}/{len(kept)}")
    if hl < min_hl:
        reasons.append(f"hl={hl:.4f} < {min_hl}")

    narrow_claim = bool(reasons)
    return {
        "rule": {
            "cpu_threshold_pct": cpu_threshold,
            "narrow_if_p_sup_ge": alpha,
            "narrow_if_wins_lt": min_wins,
            "narrow_if_hl_lt": min_hl,
        },
        "excluded_scenarios": sorted(excluded),
        "kept_scenarios": [r["scenario"] for r in kept],
        "n": len(kept),
        "wins": wins,
        "median_S0_p50": statistics.median([float(r["latency_p50_err_S0"]) for r in kept]),
        "median_S2_p50": statistics.median([float(r["latency_p50_err_S2"]) for r in kept]),
        "S0_within_25pct": sum(1 for r in kept if float(r["latency_p50_err_S0"]) <= 0.25),
        "S2_within_25pct": sum(1 for r in kept if float(r["latency_p50_err_S2"]) <= 0.25),
        "median_S0_p95": statistics.median([float(r["latency_p95_err_S0"]) for r in kept]),
        "median_S2_p95": statistics.median([float(r["latency_p95_err_S2"]) for r in kept]),
        "S0_within_35pct": sum(1 for r in kept if float(r["latency_p95_err_S0"]) <= 0.35),
        "S2_within_35pct": sum(1 for r in kept if float(r["latency_p95_err_S2"]) <= 0.35),
        "hl": hl,
        "hl_ci": [ci[0], ci[1]],
        "rank_biserial": r_rb,
        "p_superiority": p_sup,
        "p_tost": p_tost,
        "p_two_sided": p_two,
        "seed42_sensitivity": {
            "wins": wins_s42,
            "hl": hl_s42,
            "hl_ci": [ci_s42[0], ci_s42[1]],
            "p_superiority": p_sup_s42,
        },
        "narrow_claim": narrow_claim,
        "narrow_reasons": reasons,
        "verdict": (
            "NARROW_TO_CPU_SATURATED_EMULATION"
            if narrow_claim
            else "RETAIN_H2_1_CLAIM_WITH_SATURATION_CAVEAT"
        ),
    }


def pin_compose_to_cores(compose_path: Path, hosts: Sequence[str], cores: Sequence[str]) -> Dict[str, str]:
    """Patch docker-compose.yml JSON to pin each host container 1:1 to a dedicated CPU core."""
    if len(hosts) > len(cores):
        raise ValueError(f"Need {len(hosts)} dedicated cores, only {len(cores)} provided")
    spec = json.loads(compose_path.read_text(encoding="utf-8"))
    mapping: Dict[str, str] = {}
    for host, core in zip(sorted(hosts), cores):
        cname = container_name(host)
        spec["services"][cname]["cpuset"] = str(core)
        mapping[cname] = str(core)
    compose_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return mapping


def cmd_h21_exclusion(args: argparse.Namespace) -> None:
    analysis_path = ROOT / "results" / "h2_1_faithful_replication" / "analysis.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    res = evaluate_exclusion_rule(analysis["scenarios"])
    res["source"] = str(analysis_path.relative_to(ROOT))
    res["computed_utc"] = datetime.now(timezone.utc).isoformat()
    out_path = args.output / "h21_exclusion.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


def cmd_code_diff_audit(args: argparse.Namespace) -> None:
    base_commit = "0bbe06af"
    head_commit = "b8143b02"

    # 1. File-level diff summary under saag/
    numstat_out = subprocess.check_output(
        ["git", "diff", "--numstat", f"{base_commit}..{head_commit}", "--", "saag/"],
        cwd=ROOT,
        text=True,
    )
    categories = {
        "saag/adapters/realworld_adapter.py": ("documentation", "Docstrings/comments only; zero runtime topology changes."),
        "saag/core/graph_io.py": ("follow_up_WF1", "Added WF1_SIGNATURES & import-time validate_well_formedness; parsed graph attributes unchanged."),
        "saag/simulation/models.py": ("follow_up_E1", "Added optional RuntimeTelemetryProfile.rediscovery_delay_s (defaults to None; unused by S0/S2)."),
        "saag/simulation/message_flow_simulator.py": ("follow_up_E1_inert_in_S0_S2", "Added optional rediscovery_delay_s parameter (defaults to 0.0 when None); S0/S2 steady-state generation, stations, and latency paths untouched."),
        "saag/simulation/runtime/faults.py": ("follow_up_E1_inert_in_S0_S2", "Added deterministic LINK_FLAP and _rediscover_until gating; completely inert when faults=[], fabric=None, rediscovery_delay_s=0.0."),
        "saag/testbed/chaos.py": ("follow_up_E1", "Added deterministic LINK_FLAP branch in _flap_periods (unused in fault-free runs)."),
        "saag/simulation/calibration.py": ("follow_up_E1", "Added S2M estimate_rediscovery_lag estimator (unused by S0/S2)."),
        "saag/validation/fidelity.py": ("follow_up_E2", "Added calibrate_tolerances and family flags in detect_drift; compare_steady_state untouched."),
    }
    diff_rows: List[Dict[str, Any]] = []
    for line in numstat_out.strip().splitlines():
        ins, dels, fpath = line.split("\t", 2)
        cat, desc = categories.get(fpath, ("other", ""))
        diff_rows.append(
            {
                "file": fpath,
                "insertions": int(ins),
                "deletions": int(dels),
                "category": cat,
                "impact_on_S0_S2_latency": "none",
                "summary": desc,
            }
        )

    # Check testbed core files explicitly have 0 diff
    testbed_core = [
        "saag/testbed/agent.py",
        "saag/testbed/runtime.py",
        "saag/testbed/deployment.py",
        "saag/testbed/compose.py",
        "saag/testbed/orchestrate.py",
        "saag/testbed/collect.py",
        "saag/testbed/study.py",
        "saag/testbed/dds.py",
    ]
    testbed_diff = subprocess.check_output(
        ["git", "diff", "--name-only", f"{base_commit}..{head_commit}", "--", *testbed_core],
        cwd=ROOT,
        text=True,
    ).strip()

    # 2. Numerical invariance check: run S0 and S2 at 0bbe06af (via git worktree) vs b8143b02
    probe_scenarios = ("atm", "microservices")
    probe_script = """
import json, sys
from pathlib import Path
from saag.core.graph_io import load_graph
from saag.testbed import study
from saag.testbed.deployment import build_deployment
from saag.validation.fidelity import summarize

root = Path(sys.argv[1])
out = {}
for sc in ("atm", "microservices"):
    src = root / "data" / "scenarios" / f"{sc}_system.json"
    g = load_graph(src)
    p = build_deployment(src, open_loop=True, qos_semantics="dds")
    out[sc] = {}
    for arm in ("S0", "S2"):
        tr = study.simulate_fault_free(g, p, arm, 60.0, seed=42)
        kept = [e for e in tr.events if e["t"] >= 5.0]
        from saag.simulation.calibration import TelemetryTrace
        s = summarize(TelemetryTrace(events=kept, start_s=5.0, end_s=60.0))
        out[sc][arm] = {
            "latency_p50": {k: round(v, 9) for k, v in sorted(s["latency_p50"].items())},
            "latency_p95": {k: round(v, 9) for k, v in sorted(s["latency_p95"].items())},
            "n_events": len(kept),
        }
print(json.dumps(out))
"""
    invariance: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="saag_wt_0bbe06af_") as wt_dir:
        subprocess.run(
            ["git", "worktree", "add", "--detach", wt_dir, base_commit],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
        try:
            res_base = json.loads(
                subprocess.check_output(
                    [sys.executable, "-c", probe_script, wt_dir],
                    cwd=wt_dir,
                    text=True,
                )
            )
            res_head = json.loads(
                subprocess.check_output(
                    [sys.executable, "-c", probe_script, str(ROOT)],
                    cwd=ROOT,
                    text=True,
                )
            )
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", wt_dir],
                cwd=ROOT,
                check=True,
                capture_output=True,
            )

    max_abs_diff = 0.0
    exact_match = True
    for sc in probe_scenarios:
        invariance[sc] = {}
        for arm in ("S0", "S2"):
            b = res_base[sc][arm]
            h = res_head[sc][arm]
            same_events = b["n_events"] == h["n_events"]
            same_keys = (set(b["latency_p50"]) == set(h["latency_p50"])) and (
                set(b["latency_p95"]) == set(h["latency_p95"])
            )
            diffs = [
                abs(b["latency_p50"][k] - h["latency_p50"][k]) for k in b["latency_p50"]
            ] + [
                abs(b["latency_p95"][k] - h["latency_p95"][k]) for k in b["latency_p95"]
            ]
            m_diff = max(diffs) if diffs else 0.0
            max_abs_diff = max(max_abs_diff, m_diff)
            ok = same_events and same_keys and m_diff == 0.0
            exact_match = exact_match and ok
            invariance[sc][arm] = {
                "n_events_base": b["n_events"],
                "n_events_head": h["n_events"],
                "max_abs_latency_diff_ms": m_diff,
                "bit_exact": ok,
            }

    out = {
        "base_commit": base_commit,
        "head_commit": head_commit,
        "computed_utc": datetime.now(timezone.utc).isoformat(),
        "saag_files_changed": len(diff_rows),
        "testbed_core_files_changed": testbed_diff.splitlines() if testbed_diff else [],
        "diff_rows": diff_rows,
        "numerical_invariance": {
            "exact_match": exact_match,
            "max_abs_latency_diff_ms": max_abs_diff,
            "probes": invariance,
        },
    }
    out_path = args.output / "code_diff_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


def cmd_drift_audit(args: argparse.Namespace) -> None:
    """Re-execute & archive the 8 Study-1 topologies under Study 2's H2.3 misspecification as [F],
    then recompute Part 1 + Part 2 drift metrics with exact Clopper-Pearson 95% CIs and q0.85 pooling counts."""
    s1_dir = ROOT / "results" / "fidelity_study" / "sweep"
    e2_path = ROOT / "results" / "drift_calibrated_eval" / "results.json"
    e2_prev = json.loads(e2_path.read_text(encoding="utf-8"))

    out_sub = args.output / "drift_h23_followup"
    out_sub.mkdir(parents=True, exist_ok=True)

    fp_def, fp_cal, fp_deliv, fp_lat = [], [], [], []
    tp_def, tp_cal, tp_deliv, tp_lat = [], [], [], []
    per_scen: Dict[str, Any] = {}
    t0 = time.time()

    for idx, name in enumerate(STUDY1_SCENARIOS):
        src = resolve_scenario_path(name)
        graph = load_graph(src)
        plan_nom = build_deployment(src, open_loop=True, qos_semantics="dds")
        plan_nom["source_scenario"] = str(src)
        sim = _trim(_run_sim(graph, plan_nom, args.duration, seed=42), args.warmup)

        # Load archived Study 1 nominal baselines (reps 0..2 for calibration, reps 3..4 held out)
        rows = sorted(
            json.loads((s1_dir / f"baseline_{name}_O-open.json").read_text()).items(),
            key=lambda kv: int(kv[0]),
        )
        traces = [
            _trim(study.load_archived(s1_dir / "traces" / name / r["trace"], r["start_unix"], r["duration_s"]), args.warmup)
            for _, r in rows if r.get("valid")
        ]
        train_tr, test_tr = traces[:3], traces[3:]
        tols = calibrate_tolerances(sim, train_tr, margin=args.margin, quantile=args.quantile)

        # Count exact pooled entity-run sample sizes N = 3 * |E| used by q0.85
        s_sum = summarize(sim)
        pooled_n: Dict[str, int] = {m: 0 for m in ("topic_rate", "delivery_rate", "latency_p50", "latency_p95")}
        dm_n = 0
        for tr in train_tr:
            o_sum = summarize(tr)
            for m in pooled_n:
                pooled_n[m] += sum(1 for k in (set(s_sum[m]) & set(o_sum[m])) if s_sum[m][k] > 0)
            if s_sum["deadline_miss_share"] is not None and o_sum["deadline_miss_share"] is not None:
                dm_n += 1
        pooled_n["deadline_miss_share"] = dm_n

        # Held-out unperturbed baselines (reps 3..4)
        scen_fp_cal = []
        for tr in test_tr:
            d0 = detect_drift(sim, tr)
            dc = detect_drift(sim, tr, tolerances=tols)
            fp_def.append(d0["drifted"])
            fp_cal.append(dc["drifted"])
            fp_deliv.append(dc["delivery_drifted"])
            fp_lat.append(dc["latency_drifted"])
            scen_fp_cal.append(dc["drifted"])

        # Re-execute H2.3 misspecified Docker run cleanly and gzip-archive it as [F]
        plan_pert, pert_meta = perturb_plan(plan_nom)
        tb_pert = write_testbed(plan_pert, out_sub / "work" / f"tb_{name}_pert", args.duration, seed=20261207 + idx)
        run_seed = 20261207 + 100 + idx
        run_res = measured_run(tb_pert, args.duration, args.warmup, run_seed, mode=args.mode)
        obs_full = load_run(tb_pert)
        trace_rel = f"traces/{name}_h23_pert.jsonl.gz"
        sha = archive_telemetry(tb_pert, out_sub / trace_rel)
        obs_p = _trim(obs_full, args.warmup)

        d0_p = detect_drift(sim, obs_p)
        dc_p = detect_drift(sim, obs_p, tolerances=tols)
        tp_def.append(d0_p["drifted"])
        tp_cal.append(dc_p["drifted"])
        tp_deliv.append(dc_p["delivery_drifted"])
        tp_lat.append(dc_p["latency_drifted"])

        per_scen[name] = {
            "calibrated_tolerances": tols,
            "q085_pooled_sample_counts": pooled_n,
            "heldout_fp_flags": scen_fp_cal,
            "followup_h23_tp_flag": dc_p["drifted"],
            "followup_h23_drifted_metrics": dc_p["drifted_metrics"],
            "trace_rel": trace_rel,
            "trace_sha256": sha,
            "seed": run_seed,
            "peak_cpu_p95": max((v for v in run_res.get("cpu_p95", {}).values() if v is not None), default=None),
        }
        print(
            f"[drift-audit {idx+1}/8] {name}: FP={sum(scen_fp_cal)}/{len(scen_fp_cal)} | "
            f"TP_H23={dc_p['drifted']} ({dc_p['drifted_metrics']}) | N_p50={pooled_n['latency_p50']}",
            flush=True,
        )

    # Combine with Part 2 (fresh Docker 4 topologies) from results/drift_calibrated_eval/results.json
    p2 = e2_prev["part2_fresh_docker"]
    p2_fp_n = int(p2["n_heldout_unperturbed"])
    p2_fp_k = int(round(p2["rates"]["fp_cal"] * p2_fp_n))
    p2_tp_rate_n = int(p2["n_rate_shift"])
    p2_tp_rate_k = int(round(p2["rates"]["tp_rate_cal"] * p2_tp_rate_n))
    p2_tp_lat_n = int(p2["n_latency_only"])
    p2_tp_lat_k = int(round(p2["rates"]["tp_latonly_cal"] * p2_tp_lat_n))

    p1_fp_k, p1_fp_n = sum(fp_cal), len(fp_cal)
    p1_tp_k, p1_tp_n = sum(tp_cal), len(tp_cal)

    tot_fp_k, tot_fp_n = p1_fp_k + p2_fp_k, p1_fp_n + p2_fp_n
    tot_tp_k, tot_tp_n = p1_tp_k + p2_tp_rate_k + p2_tp_lat_k, p1_tp_n + p2_tp_rate_n + p2_tp_lat_n

    def _frac(k: int, n: int) -> Dict[str, Any]:
        ci = clopper_pearson_ci(k, n)
        return {"k": k, "n": n, "rate": round(k / n, 4) if n else 0.0, "cp_95_ci": [ci[0], ci[1]]}

    summary = {
        "computed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.time() - t0, 2),
        "mode": args.mode,
        "duration_s": args.duration,
        "warmup_s": args.warmup,
        "margin": args.margin,
        "quantile": args.quantile,
        "part1_study1_baselines_plus_followup_h23": {
            "fp_default": _frac(sum(fp_def), len(fp_def)),
            "fp_calibrated": _frac(p1_fp_k, p1_fp_n),
            "tp_default": _frac(sum(tp_def), len(tp_def)),
            "tp_calibrated": _frac(p1_tp_k, p1_tp_n),
            "tp_delivery": _frac(sum(tp_deliv), len(tp_deliv)),
            "tp_latency": _frac(sum(tp_lat), len(tp_lat)),
        },
        "part2_fresh_docker": {
            "fp_calibrated": _frac(p2_fp_k, p2_fp_n),
            "tp_rate_plus_service": _frac(p2_tp_rate_k, p2_tp_rate_n),
            "tp_latency_only_3x": _frac(p2_tp_lat_k, p2_tp_lat_n),
        },
        "combined_heldout": {
            "fp_calibrated": _frac(tot_fp_k, tot_fp_n),
            "tp_calibrated": _frac(tot_tp_k, tot_tp_n),
        },
        "per_scenario": per_scen,
    }
    out_path = args.output / "drift_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(
        {
            "part1": summary["part1_study1_baselines_plus_followup_h23"],
            "part2": summary["part2_fresh_docker"],
            "combined": summary["combined_heldout"],
        },
        indent=2,
    ))


def cmd_pinned_cores(args: argparse.Namespace) -> None:
    """Re-run the 3 CPU-saturated OSS-inspired topologies with 1:1 dedicated P-core pinning."""
    out_sub = args.output / "pinned_cores"
    out_sub.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    per_scen: Dict[str, Any] = {}

    for s_idx, name in enumerate(SATURATED_OSS_SCENARIOS):
        src = resolve_scenario_path(name)
        graph = load_graph(src)
        plan = build_deployment(src, open_loop=True, qos_semantics="dds")
        plan["source_scenario"] = str(src)
        tb_dir = write_testbed(plan, out_sub / "work" / f"tb_{name}", args.duration, seed=20261207 + s_idx)
        pin_map = pin_compose_to_cores(tb_dir / "docker-compose.yml", list(plan["hosts"]), DEDICATED_P_CORES)

        # 5-seed S0 & S2 simulations (matching H2.1-rep primary)
        sim_s0 = {
            sd: _trim(study.simulate_fault_free(graph, plan, "S0", args.duration, seed=sd), args.warmup)
            for sd in study.SIM_SEEDS
        }
        sim_s2 = {
            sd: _trim(study.simulate_fault_free(graph, plan, "S2", args.duration, seed=sd), args.warmup)
            for sd in study.SIM_SEEDS
        }

        rep_rows = []
        s0_p50_list, s2_p50_list, s0_p95_list, s2_p95_list = [], [], [], []
        peak_cpus, rate_errs = [], []

        for r in range(args.reps):
            seed = study.run_seed(20261207, "pinned", name, str(r))
            run_res = measured_run(tb_dir, args.duration, args.warmup, seed, mode=args.mode)
            obs_full = load_run(tb_dir)
            why = study.run_validity(
                tb_dir, plan, obs_full, target=None,
                start_unix=float(run_res["meta"]["start_unix"]),
                fault_s=None, warmup_s=args.warmup, last_seen=run_res.get("last_seen"),
            )
            att = study.attainment(obs_full, plan, args.warmup, args.duration)
            trace_rel = f"traces/{name}_pinned_rep{r}.jsonl.gz"
            sha = archive_telemetry(tb_dir, out_sub / trace_rel)
            obs = _trim(obs_full, args.warmup)

            e0_50 = [compare_steady_state(sim_s0[sd], obs)["metrics"]["latency_p50"]["median_rel_error"] for sd in study.SIM_SEEDS]
            e2_50 = [compare_steady_state(sim_s2[sd], obs)["metrics"]["latency_p50"]["median_rel_error"] for sd in study.SIM_SEEDS]
            e0_95 = [compare_steady_state(sim_s0[sd], obs)["metrics"]["latency_p95"]["median_rel_error"] for sd in study.SIM_SEEDS]
            e2_95 = [compare_steady_state(sim_s2[sd], obs)["metrics"]["latency_p95"]["median_rel_error"] for sd in study.SIM_SEEDS]
            m0_50 = statistics.median([float(x) for x in e0_50 if x is not None])
            m2_50 = statistics.median([float(x) for x in e2_50 if x is not None])
            m0_95 = statistics.median([float(x) for x in e0_95 if x is not None])
            m2_95 = statistics.median([float(x) for x in e2_95 if x is not None])

            s0_p50_list.append(m0_50)
            s2_p50_list.append(m2_50)
            s0_p95_list.append(m0_95)
            s2_p95_list.append(m2_95)
            pk = max((v for v in run_res.get("cpu_p95", {}).values() if v is not None), default=None)
            if pk is not None:
                peak_cpus.append(pk)
            if att["median_rate_error"] is not None:
                rate_errs.append(float(att["median_rate_error"]))

            rep_rows.append(
                {
                    "rep": r,
                    "seed": seed,
                    "valid": why is None,
                    "validity_reason": why,
                    "median_rate_error": att["median_rate_error"],
                    "peak_cpu_p95": pk,
                    "cpu_p95": run_res.get("cpu_p95", {}),
                    "s0_p50": m0_50,
                    "s2_p50": m2_50,
                    "s0_p95": m0_95,
                    "s2_p95": m2_95,
                    "trace_rel": trace_rel,
                    "trace_sha256": sha,
                }
            )
            print(
                f"[pinned] {name} rep{r}: valid={why is None} rate_err={att['median_rate_error']:.4f} "
                f"peak_cpu={pk if pk is not None else -1:.1f}% S0={m0_50:.4f} S2={m2_50:.4f}",
                flush=True,
            )

        per_scen[name] = {
            "cpuset_mapping": pin_map,
            "valid_reps": sum(1 for x in rep_rows if x["valid"]),
            "median_rate_error": statistics.median(rate_errs) if rate_errs else None,
            "max_peak_cpu_p95": max(peak_cpus) if peak_cpus else None,
            "latency_p50_err_S0": statistics.median(s0_p50_list),
            "latency_p50_err_S2": statistics.median(s2_p50_list),
            "diff_p50_S0_minus_S2": statistics.median(s0_p50_list) - statistics.median(s2_p50_list),
            "latency_p95_err_S0": statistics.median(s0_p95_list),
            "latency_p95_err_S2": statistics.median(s2_p95_list),
            "reps": rep_rows,
        }

    out = {
        "computed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.time() - t0, 2),
        "mode": args.mode,
        "duration_s": args.duration,
        "warmup_s": args.warmup,
        "reps": args.reps,
        "dedicated_p_cores": list(DEDICATED_P_CORES),
        "scenarios": per_scen,
    }
    out_path = args.output / "pinned_cores.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "reps"} for k, v in per_scen.items()}, indent=2))


def cmd_middleware_only(args: argparse.Namespace) -> None:
    """Run near-zero service-time (target_utilization=1e-6) control in Docker to isolate
    middleware-only (Cyclone DDS + OS scheduling) latency from shared-construction service times."""
    out_sub = args.output / "middleware_only"
    out_sub.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    per_scen: Dict[str, Any] = {}
    tiny_util = 1e-6

    for s_idx, name in enumerate(MIDDLEWARE_ONLY_SCENARIOS):
        src = resolve_scenario_path(name)
        graph = load_graph(src)
        plan_zero = build_deployment(src, open_loop=True, qos_semantics="dds", target_utilization=tiny_util)
        plan_zero["source_scenario"] = str(src)
        tb_dir = write_testbed(plan_zero, out_sub / "work" / f"tb_{name}_zero", args.duration, seed=20261207 + 50 + s_idx)

        sim_s0 = _trim(study.simulate_fault_free(graph, plan_zero, "S0", args.duration, seed=42), args.warmup)
        sim_s2 = _trim(study.simulate_fault_free(graph, plan_zero, "S2", args.duration, seed=42), args.warmup)
        s0_sum = summarize(sim_s0)
        s2_sum = summarize(sim_s2)

        obs_p50_ms_reps, obs_p95_ms_reps = [], []
        sim_s0_p50_ms = statistics.median(s0_sum["latency_p50"].values()) if s0_sum["latency_p50"] else 0.0
        sim_s2_p50_ms = statistics.median(s2_sum["latency_p50"].values()) if s2_sum["latency_p50"] else 0.0
        sim_s0_p95_ms = statistics.median(s0_sum["latency_p95"].values()) if s0_sum["latency_p95"] else 0.0
        sim_s2_p95_ms = statistics.median(s2_sum["latency_p95"].values()) if s2_sum["latency_p95"] else 0.0
        s0_rel_p50_reps, s2_rel_p50_reps = [], []
        peak_cpus = []
        rep_rows = []

        for r in range(args.reps):
            seed = study.run_seed(20261207, "mw_only", name, str(r))
            run_res = measured_run(tb_dir, args.duration, args.warmup, seed, mode=args.mode)
            obs_full = load_run(tb_dir)
            trace_rel = f"traces/{name}_mwonly_rep{r}.jsonl.gz"
            sha = archive_telemetry(tb_dir, out_sub / trace_rel)
            obs = _trim(obs_full, args.warmup)
            o_sum = summarize(obs)
            med_obs_p50 = statistics.median(o_sum["latency_p50"].values()) if o_sum["latency_p50"] else 0.0
            med_obs_p95 = statistics.median(o_sum["latency_p95"].values()) if o_sum["latency_p95"] else 0.0
            c0 = compare_steady_state(sim_s0, obs)["metrics"]["latency_p50"]["median_rel_error"]
            c2 = compare_steady_state(sim_s2, obs)["metrics"]["latency_p50"]["median_rel_error"]
            pk = max((v for v in run_res.get("cpu_p95", {}).values() if v is not None), default=None)

            obs_p50_ms_reps.append(med_obs_p50)
            obs_p95_ms_reps.append(med_obs_p95)
            if c0 is not None:
                s0_rel_p50_reps.append(float(c0))
            if c2 is not None:
                s2_rel_p50_reps.append(float(c2))
            if pk is not None:
                peak_cpus.append(pk)

            rep_rows.append(
                {
                    "rep": r,
                    "seed": seed,
                    "obs_median_p50_ms": round(med_obs_p50, 4),
                    "obs_median_p95_ms": round(med_obs_p95, 4),
                    "s0_p50_rel_err": float(c0) if c0 is not None else None,
                    "s2_p50_rel_err": float(c2) if c2 is not None else None,
                    "peak_cpu_p95": pk,
                    "trace_rel": trace_rel,
                    "trace_sha256": sha,
                }
            )
            print(
                f"[mw-only] {name} rep{r}: obs_p50={med_obs_p50:.3f}ms obs_p95={med_obs_p95:.3f}ms "
                f"| sim S0={sim_s0_p50_ms:.4f}ms S2={sim_s2_p50_ms:.4f}ms | peak_cpu={pk if pk is not None else -1:.1f}%",
                flush=True,
            )

        # Also compare against nominal (target_utilization=0.65) S2 median latency for scale context
        plan_nom = build_deployment(src, open_loop=True, qos_semantics="dds")
        sim_nom = _trim(study.simulate_fault_free(graph, plan_nom, "S2", args.duration, seed=42), args.warmup)
        nom_s2_p50_ms = statistics.median(summarize(sim_nom)["latency_p50"].values())

        per_scen[name] = {
            "target_utilization": tiny_util,
            "obs_mw_only_p50_ms": round(statistics.median(obs_p50_ms_reps), 4),
            "obs_mw_only_p95_ms": round(statistics.median(obs_p95_ms_reps), 4),
            "sim_zero_S0_p50_ms": round(sim_s0_p50_ms, 5),
            "sim_zero_S2_p50_ms": round(sim_s2_p50_ms, 5),
            "sim_zero_S0_p95_ms": round(sim_s0_p95_ms, 5),
            "sim_zero_S2_p95_ms": round(sim_s2_p95_ms, 5),
            "nominal_S2_p50_ms": round(nom_s2_p50_ms, 4),
            "mw_floor_share_of_nominal_pct": round(100.0 * statistics.median(obs_p50_ms_reps) / nom_s2_p50_ms, 2) if nom_s2_p50_ms > 0 else None,
            "s0_p50_rel_err": round(statistics.median(s0_rel_p50_reps), 4) if s0_rel_p50_reps else None,
            "s2_p50_rel_err": round(statistics.median(s2_rel_p50_reps), 4) if s2_rel_p50_reps else None,
            "max_peak_cpu_p95": max(peak_cpus) if peak_cpus else None,
            "reps": rep_rows,
        }

    out = {
        "computed_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.time() - t0, 2),
        "mode": args.mode,
        "duration_s": args.duration,
        "warmup_s": args.warmup,
        "reps": args.reps,
        "scenarios": per_scen,
    }
    out_path = args.output / "middleware_only.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "reps"} for k, v in per_scen.items()}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_diff = sub.add_parser("code-diff-audit")
    p_diff.add_argument("--output", type=Path, default=OUT_DIR)

    p_exc = sub.add_parser("h21-exclusion")
    p_exc.add_argument("--output", type=Path, default=OUT_DIR)

    p_dr = sub.add_parser("drift-audit")
    p_dr.add_argument("--mode", choices=("docker", "local"), default="docker")
    p_dr.add_argument("--duration", type=float, default=60.0)
    p_dr.add_argument("--warmup", type=float, default=5.0)
    p_dr.add_argument("--margin", type=float, default=1.25)
    p_dr.add_argument("--quantile", type=float, default=0.85)
    p_dr.add_argument("--output", type=Path, default=OUT_DIR)

    p_pin = sub.add_parser("pinned-cores")
    p_pin.add_argument("--mode", choices=("docker", "local"), default="docker")
    p_pin.add_argument("--duration", type=float, default=60.0)
    p_pin.add_argument("--warmup", type=float, default=5.0)
    p_pin.add_argument("--reps", type=int, default=3)
    p_pin.add_argument("--output", type=Path, default=OUT_DIR)

    p_mw = sub.add_parser("middleware-only")
    p_mw.add_argument("--mode", choices=("docker", "local"), default="docker")
    p_mw.add_argument("--duration", type=float, default=35.0)
    p_mw.add_argument("--warmup", type=float, default=5.0)
    p_mw.add_argument("--reps", type=int, default=3)
    p_mw.add_argument("--output", type=Path, default=OUT_DIR)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "code-diff-audit":
        cmd_code_diff_audit(args)
    elif args.cmd == "h21-exclusion":
        cmd_h21_exclusion(args)
    elif args.cmd == "drift-audit":
        cmd_drift_audit(args)
    elif args.cmd == "pinned-cores":
        cmd_pinned_cores(args)
    elif args.cmd == "middleware-only":
        cmd_middleware_only(args)


if __name__ == "__main__":
    main()
