#!/usr/bin/env python3
"""One budgeted session of the fidelity sweep (PREREGISTRATION.md, frozen 2026-11-16, 9f84aad9).

``fidelity_study.py sweep`` runs the whole study (about 62 machine-hours) in one
go. This script runs the same per-scenario steps (``baselines`` and
``sweep_one``, in both conditions, in the runner's seeded target order) for the
next unfinished scenarios of the frozen population, and stops at the end of
``--scenarios`` scenarios or when ``--hours`` is spent, whichever comes first.

- The budget is checked before each run starts, so no run is cut short.
- Completed runs are skipped on resume (same keys as the runner), so sessions
  and ``fidelity_study.py sweep`` can be mixed.
- A finished scenario is marked in ``sweep/done/<name>`` and gets a validity-only
  report in ``sweep/reports/<name>.md`` (blinding ``i_obs`` and ``stalled`` per §10);
  every session appends its outcome to ``sweep/sessions.jsonl``.
- Only the nine scenarios of §8 "Inclusion" are run, whatever ``capacity.json``
  says, and each must still be included there at κ = 1.

    PYTHONPATH=. python reproduce/fidelity_sweep_session.py --hours 6 --scenarios 1
    PYTHONPATH=. python reproduce/fidelity_sweep_session.py --report-only
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import reproduce.fidelity_study as fs  # noqa: E402

# PREREGISTRATION.md §8 "Inclusion", in capacity.json order, less §12 Amendment 2.
FROZEN = [
    n
    for n in [
        "iot_smart_city",
        "healthcare",
        "hub_and_spoke",
        "microservices",
        "telecom_ran",
        "industrial_scada",
        "realtime_gaming",
        "logistics_fleet",
        "atm",
    ]
    if n not in fs.EXCLUDED
]

BLINDED = {"i_obs", "stalled"}


class BudgetSpent(Exception):
    pass


def done_marker(name: str) -> Path:
    return fs.OUT / "sweep" / "done" / name


def _blinded_records(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    return [
        {k: v for k, v in r.items() if k not in BLINDED}
        for r in json.loads(path.read_text()).values()
    ]


def _peak_cpu(r: Dict) -> Optional[float]:
    vals = [v for v in (r.get("cpu_p95") or {}).values() if v is not None]
    return max(vals) if vals else None


def progress_report(name: str, sweep: Path) -> str:
    """Blinded §10 validity report for one finished scenario."""
    t = fs.targets_for(name)
    targets = t["publishers"] + t["sinks"] + t["brokers"] + t["hosts"]
    lines = [
        f"## {name}",
        "",
        f"Targets: {len(targets)} ({len(t['publishers'])} publishers, {len(t['sinks'])} sinks, "
        f"{len(t['brokers'])} brokers, {len(t['hosts'])} hosts); "
        f"expected fault runs per condition: {len(targets) * fs.REPS}.",
        "",
        "| Condition | Baselines valid | Fault runs | Valid | Reruns | Lost targets | "
        "Pre-fault rate error, median / max | Peak CPU p95 | s per run |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    lost_any, reasons = set(), []
    for cond in fs.CONDITIONS:
        base = _blinded_records(sweep / f"baseline_{name}_{cond}.json")
        runs = _blinded_records(sweep / f"iobs_{name}_{cond}.json")
        valid = [r for r in runs if r["valid"]]
        reasons += [f["reason"] for r in runs + base for f in r["failures"]]
        reps = dict.fromkeys(targets, 0)
        for r in valid:
            reps[r["target"]] += 1
        lost = {x for x, n in reps.items() if n < fs.REPS}
        lost_any |= lost
        errs = [
            e
            for r in valid
            if (e := (r.get("pre_fault") or {}).get("median_rate_error")) is not None
        ]
        cpus = [c for c in map(_peak_cpu, valid + base) if c is not None]
        starts = sorted(r["start_unix"] for r in valid)
        pace = (
            statistics.median(b - a for a, b in zip(starts, starts[1:]))
            if len(starts) > 1
            else None
        )
        err_s = f"{statistics.median(errs):.3f} / {max(errs):.3f}" if errs else "n/a"
        cpu_s = f"{max(cpus):.1f}%" if cpus else "n/a"
        pace_s = f"{pace:.0f}" if pace else "n/a"
        lines.append(
            f"| {cond} | {sum(r['valid'] for r in base)}/{len(base)} | {len(runs)} | {len(valid)} | "
            f"{sum(len(r['failures']) for r in runs + base)} | {len(lost)} | {err_s} | {cpu_s} | {pace_s} |"
        )
    pubs_left = len(set(t["publishers"]) - lost_any)
    lost_share = len(lost_any) / len(targets)
    verdict = (
        "LOST: exclude and report"
        if lost_share > 0.10 or pubs_left < 10
        else "retained"
    )
    lines += [
        "",
        f"Lost targets (either condition; dropped from all arms): {len(lost_any)} of {len(targets)} "
        f"({lost_share:.0%}). Publishers left: {pubs_left}. **§10 verdict: {verdict}.**",
    ]
    if reasons:
        lines += ["", "Rerun reasons: " + "; ".join(sorted(set(reasons)))]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hours", type=float, default=6.0, help="time budget for this session")
    p.add_argument("--scenarios", type=int, default=1, help="scenarios to finish in this session")
    p.add_argument(
        "--defer",
        action="append",
        default=[],
        choices=FROZEN,
        help="run this scenario after all the others (repeatable)",
    )
    p.add_argument(
        "--report-only",
        action="store_true",
        help="print blinded §10 validity reports for finished scenarios and exit",
    )
    a = p.parse_args()

    if a.report_only:
        sweep = fs.OUT / "sweep"
        names = sorted(x.name for x in (sweep / "done").glob("*"))
        print("\n".join(progress_report(n, sweep) for n in names))
        return

    deadline = time.time() + a.hours * 3600
    attempt = fs.attempt_run

    def budgeted_attempt(*args, **kw):
        if time.time() >= deadline:
            raise BudgetSpent()
        return attempt(*args, **kw)

    fs.attempt_run = budgeted_attempt
    fs.require_frozen()
    inc = fs.included()
    if set(inc) != set(FROZEN):
        raise SystemExit("capacity.json no longer matches the frozen §8 table")
    for n in FROZEN:
        if not inc.get(n, {}).get("included") or inc[n]["kappa"] != 1.0:
            raise SystemExit(f"{n}: capacity.json no longer matches the frozen §8 table")

    log = fs.OUT / "sweep" / "sessions.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    start, finished, outcome = time.time(), [], "scenario limit reached"
    try:
        queue = [n for n in FROZEN if n not in a.defer] + [n for n in FROZEN if n in a.defer]
        for name in [n for n in queue if not done_marker(n).exists()][: a.scenarios]:
            t = fs.targets_for(name)
            order = t["publishers"] + t["sinks"] + t["brokers"] + t["hosts"]
            random.Random(fs.study.run_seed(fs.STUDY_SEED, name, "order")).shuffle(order)
            for cond in fs.CONDITIONS:
                root = fs.OUT / "sweep" / "traces" / name
                fs.baselines(name, cond, 1.0, "sweep", root)
                fs.sweep_one(name, cond, 1.0, "sweep", order, fs.REPS, root)
            done_marker(name).parent.mkdir(parents=True, exist_ok=True)
            done_marker(name).write_text(time.strftime("%F %T\n"))
            finished.append(name)
            reports = fs.OUT / "sweep" / "reports"
            reports.mkdir(exist_ok=True)
            (reports / f"{name}.md").write_text(progress_report(name, fs.OUT / "sweep"))
        if all(done_marker(n).exists() for n in FROZEN):
            outcome = "all scenarios finished"
            (fs.OUT / "sweep" / "COMPLETE").write_text("all runs finished\n")
    except BudgetSpent:
        outcome = "budget reached"
    except BaseException as exc:
        outcome = f"stopped: {exc!r}"
        raise
    finally:
        with log.open("a") as f:
            f.write(
                json.dumps(
                    {
                        "start_unix": start,
                        "end_unix": time.time(),
                        "hours": a.hours,
                        "scenarios": a.scenarios,
                        "finished": finished,
                        "outcome": outcome,
                    }
                )
                + "\n"
            )
        print("SESSION", outcome, finished, flush=True)


if __name__ == "__main__":
    main()
