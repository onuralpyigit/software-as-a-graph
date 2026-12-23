#!/usr/bin/env python3
"""
Closed-form baselines for the Mosquitto, standalone and Study 2 crashes (EDT-SoSyM, Tables S11b, S26, S30).

Post-hoc and exploratory. Reads the saved observations and simulator results; no Docker.

    python reproduce/crash_baselines.py

Two baselines, both computed from the deployment plan alone:

  R_infra            Eq. (3) of the paper (``edt_revision_analyses.r_infra``). Ignores trigger policies.
  R_infra + policies R_infra after applying the declared trigger policies: a reactive component falls
                     silent if any (all_of) or all (any_of) of its input topics are dead, repeated until
                     nothing changes. Topics silenced only by such a cascade have no expected
                     deliveries, as in Eq. (2), which keeps demand only for failed publishers.
                     Defined after the results were known.

Study 2 did not save the observed impact of each target, so R_infra can only be bounded there
(``rho_lower_bound``), from the stored correlations of S2 with the observations and with R_infra.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reproduce.edt_revision_analyses import STUDY1_SCENARIOS, jaccard, r_infra  # noqa: E402
from saag.testbed import study  # noqa: E402
from saag.testbed.deployment import build_deployment  # noqa: E402

RESULTS = ROOT / "results"
MOSQUITTO = {
    "realworld_homeassistant": "data/scenarios/realworld_homeassistant.json",
    "realworld_edgex": "data/scenarios/realworld_edgex.json",
    "healthcare": "data/scenarios/healthcare_system.json",
}
# application: (results folder, transport)
STANDALONE = {
    "independent_dds_pipeline": ("independent_dds_eval", "dds"),
    "independent_dds_mesh": ("independent_dds_mesh_eval", "dds"),
    "independent_mqtt_iot": ("independent_mqtt_iot_eval", "mqtt"),
}


def r_infra_policies(plan: Mapping[str, Any], target: str) -> Dict[str, Any]:
    """R_infra after closing the crash over the declared trigger policies."""
    failed = set(study._failed_with(plan, target))
    apps, topics, subs = plan["apps"], plan["topics"], study.subscribers_of(plan)

    def unrouted(t: str) -> bool:
        routers = topics[t].get("routers") or []
        return bool(routers) and all(r in failed for r in routers)

    silent: Set[str] = set()
    while True:
        dead = {t for t, spec in topics.items()
                if unrouted(t) or (spec["publishers"] and set(spec["publishers"]) <= failed | silent)}
        new = {a for a, spec in apps.items() if a not in failed | silent and spec["publishes"]
               and ((spec["policy"] == "all_of" and dead & set(spec["inputs"]))
                    or (spec["policy"] == "any_of" and spec["inputs"] and set(spec["inputs"]) <= dead))}
        if not new:
            break
        silent |= new

    lost = total = 0.0
    for t, spec in topics.items():
        pubs = [p for p in spec["publishers"] if p not in silent]
        demand = spec["rate_hz"] * len([s for s in subs[t] if s not in failed])
        if spec["publishers"]:
            demand *= len(pubs) / len(spec["publishers"])
        total += demand
        if unrouted(t):
            lost += demand
        elif pubs:
            lost += demand * sum(p in failed for p in pubs) / len(pubs)
    stalled = {a for a in failed | silent if apps.get(a, {}).get("publishes")} - {target}
    return {"impact": lost / total if total else 0.0, "stalled": stalled}


def rho_lower_bound(a: float, b: float) -> float:
    """Smallest corr(x, z) possible given corr(x, y) = a and corr(y, z) = b.

    Follows from the correlation matrix being positive semi-definite. It holds for Spearman's rho,
    which is Pearson's correlation of the ranks.
    """
    return a * b - math.sqrt(max(0.0, 1 - a * a) * max(0.0, 1 - b * b))


def study2_bounds() -> Dict[str, Any]:
    observed = json.loads((RESULTS / "fidelity_study_v2" / "summary.json").read_text())["scenarios"]
    saved = json.loads((RESULTS / "edt_revision" / "analyses.json").read_text())["a1_study2_sim"]
    per: Dict[str, Any] = {}
    for name, ref in sorted(saved.items()):
        a, b = observed[name]["infra_rho_S2"], ref["rho_S2_vs_R_infra"]
        if observed[name]["infra_n_targets"] != ref["n_targets"]:
            raise ValueError(f"{name}: target counts differ between the two result files")
        per[name] = {"n_targets": ref["n_targets"], "in_study1": name in STUDY1_SCENARIOS,
                     "rho_S2_obs": round(a, 4), "rho_S2_r_infra": round(b, 4),
                     # rounded down, so that it stays a lower bound
                     "rho_r_infra_obs_lower_bound": math.floor(rho_lower_bound(a, b) * 1e4) / 1e4}
    keys = ("rho_S2_obs", "rho_S2_r_infra", "rho_r_infra_obs_lower_bound")
    return {"per_scenario": per, "summary": {
        "n_scenarios": len(per), "n_targets": sum(r["n_targets"] for r in per.values()),
        "n_targets_in_study1": sum(r["n_targets"] for r in per.values() if r["in_study1"]),
        **{f"median_{k}": round(statistics.median(r[k] for r in per.values()), 4) for k in keys},
        **{f"min_{k}": min(r[k] for r in per.values()) for k in keys}}}


def _row(obs: Mapping[str, Any], preds: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    stalled = set(obs["obs_stalled"])
    return {"obs_impact": obs["obs_impact"], "obs_stalled": sorted(stalled),
            **{k: {"impact": round(p["impact"], 4),
                   "abs_err": round(abs(p["impact"] - obs["obs_impact"]), 4),
                   "stalled": sorted(p["stalled"]),
                   "stall_jaccard": round(jaccard(set(p["stalled"]), stalled), 4)}
               for k, p in preds.items()}}


def _summary(rows: List[Dict[str, Any]], arms: List[str]) -> Dict[str, Any]:
    return {"n": len(rows), "n_without_observed_stall": sum(not r["obs_stalled"] for r in rows),
            **{a: {"median_abs_err": round(statistics.median(r[a]["abs_err"] for r in rows), 4),
                   "max_abs_err": max(r[a]["abs_err"] for r in rows),
                   "exact_stall_sets": sum(r[a]["stall_jaccard"] == 1.0 for r in rows)}
               for a in arms}}


def analyse() -> Dict[str, Any]:
    out: Dict[str, Any] = {"_note": "Post-hoc, exploratory. r_infra_policies was defined after the results were known."}

    saved = json.loads((RESULTS / "mqtt_backend_eval" / "results.json").read_text())["scenarios"]
    per: Dict[str, Any] = {}
    for name, src in MOSQUITTO.items():
        plan = build_deployment(ROOT / src, open_loop=True)
        per[name] = {t: _row(c, {"simulator": {"impact": c["sim_impact"], "stalled": c["sim_stalled"]},
                                 "r_infra": r_infra(plan, t)})
                     for t, c in saved[name]["crashes"].items()}
    out["mosquitto"] = {"per_target": per, "summary": _summary(
        [r for rows in per.values() for r in rows.values()], ["simulator", "r_infra"])}

    per = {}
    for app, (folder, transport) in STANDALONE.items():
        plan = build_deployment(ROOT / "examples" / app / "architecture.json",
                                open_loop=False, qos_semantics="dds", transport=transport)
        res = json.loads((RESULTS / folder / "results.json").read_text())
        crashes = res["crashes"] if "crashes" in res else res["host_crashes"]["per_target"]
        per[app] = {t: _row(c, {"simulator": {"impact": c["sim_impact"], "stalled": c["sim_stalled"]},
                                "r_infra": r_infra(plan, t),
                                "r_infra_policies": r_infra_policies(plan, t)})
                    for t, c in crashes.items()}
    out["standalone"] = {"per_target": per, "summary": _summary(
        [r for rows in per.values() for r in rows.values()], ["simulator", "r_infra", "r_infra_policies"])}
    out["study2"] = study2_bounds()
    return out


def main() -> None:
    res = analyse()
    dest = RESULTS / "crash_baselines" / "results.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=2) + "\n")
    for k in ("mosquitto", "standalone", "study2"):
        print(k, json.dumps(res[k]["summary"], indent=2))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
