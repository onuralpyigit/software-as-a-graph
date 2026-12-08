#!/usr/bin/env python3
"""
reproduce/training_free_suite.py — Amendment 7: training-free baselines and QoS controls
=======================================================================================

Everything registered in PREREGISTRATION.md Amendment 7, computed without PyTorch
and without Neo4j:

* ``gate``        — rebuild I*(v) and Topo-QoS from the committed scenarios and check
                    them against the published per-fold values (Supplementary S22).
* ``baselines``   — Reach, Reach-QoS, CDI, InDeg against Topo-QoS (LOSO folds and the
                    five system models), full and active strata, plus the
                    inert-vs-active rule.
* ``controls``    — Topo-Mult (constant topic weight) and Topo-QoS-Perm (QoS profiles
                    permuted across topics; labels untouched).
* ``oracle``      — I*(v) relabelled over propagation threshold x depth-damping step.
* ``descriptives``— size, zero share, projection density and tie fraction per graph.
* ``make-variant``— regenerate the twelve folds with ``qos_affinity=False``.
* ``qos-indep``   — Topo / Topo-QoS on that QoS-independent corpus.
* ``cost``        — wall-clock cost of the projection and each ranker.
* ``substrate``   — what the published ``Topo`` column measured, beside unweighted
                    and QoS-weighted betweenness on the projection.
* ``derivation``  — Amendment 10: InDeg / Reach against raw-multigraph counts
                    (Degree-raw, Pubs-raw) and Rule-1-only reach (Reach-R1).

Labels are cached under output/tf_labels/ keyed by scenario and oracle setting.
The script re-executes itself with PYTHONHASHSEED=0: the CDI sample breaks
degree ties in set-iteration order, which otherwise varies between processes.
Every artifact is written to results/ with a provenance stamp.

Usage:
    PYTHONPATH=. python reproduce/training_free_suite.py gate
    PYTHONPATH=. python reproduce/training_free_suite.py all
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np
from scipy.stats import spearmanr

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reproduce._corpus import (  # noqa: E402
    DATA_BENCHMARKS,
    FOLDS,
    PUBLISHED_GAT_QOS_CPU,
    PUBLISHED_GBM_FEAT,
    PUBLISHED_HGT_QOS_CPU,
    PUBLISHED_HYBRID_GAT_CPU,
    PUBLISHED_HYBRID_HGT_CPU,
    PUBLISHED_TOPO,
    PUBLISHED_TOPO_QOS,
    RESULTS_DIR as RESULTS,
    SCENARIOS_DIR,
    SEEDS,
    SYSTEMS,
    cdi,
    degree_raw,
    flow_projection as _flow,
    indeg,
    labels_for,
    pubs_raw,
    reach,
    reach_qos,
    reach_r1,
    score_application_ranking as score,
    subscriber_count_raw,
    topo_qos,
    topo_unweighted,
)
from reproduce._provenance import write_stamped_json  # noqa: E402
from reproduce._stats import (  # noqa: E402
    holm_map as holm,
    mean_ci,
    mean_opt as _mean,
    paired_summary as paired,
)
from saag.core.graph_io import build_graph_from_json  # noqa: E402


def _topology(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _with_topic_weight(topology: Dict[str, Any], c: float) -> Dict[str, Any]:
    t = copy.deepcopy(topology)
    for topic in t.get("topics", []):
        topic["weight"] = c
    return t


def _with_permuted_qos(topology: Dict[str, Any], seed: int) -> Dict[str, Any]:
    t = copy.deepcopy(topology)
    topics = t.get("topics", [])
    qos = [tp.get("qos") for tp in topics]
    random.Random(seed).shuffle(qos)
    for tp, q in zip(topics, qos):
        tp["qos"] = q
    return t


def _write(name: str, payload: Dict[str, Any], **config: Any) -> Path:
    mirrors = (DATA_BENCHMARKS,) if name == "tf_baselines.json" else ()
    path = write_stamped_json(
        RESULTS / name,
        payload,
        mirror_dirs=mirrors,
        script="reproduce/training_free_suite.py",
        **config,
    )
    if mirrors:
        print(f"wrote {DATA_BENCHMARKS / name}")
    print(f"wrote {path}")
    return path


# ── subcommands ───────────────────────────────────────────────────────────────

def cmd_gate(_: argparse.Namespace) -> int:
    rows, worst = {}, 0.0
    for sid, name in FOLDS.items():
        path = SCENARIOS_DIR / f"{sid}.json"
        topo = _topology(path)
        lab = labels_for(path)
        graph = build_graph_from_json(topo)
        flow = _flow(topo)
        r = score(topo_qos(flow), lab["impact"], graph)["rho"]
        diff = abs(r - PUBLISHED_TOPO_QOS[name])
        worst = max(worst, diff)
        # Label test-retest: pairwise Spearman across seeds on Applications.
        apps = sorted(n for n, d in graph.nodes(data=True)
                      if d.get("type") == "Application" and n in lab["per_seed"])
        per = [[lab["per_seed"][n][str(s)] for n in apps] for s in SEEDS]
        rr = [spearmanr(per[i], per[j]).correlation
              for i in range(len(SEEDS)) for j in range(i + 1, len(SEEDS))]
        rr = [x for x in rr if not math.isnan(x)]
        rows[name] = {"rebuilt": r, "published": PUBLISHED_TOPO_QOS[name], "abs_diff": diff,
                      "test_retest_min": float(min(rr)) if rr else None,
                      "test_retest_median": float(np.median(rr)) if rr else None}
        print(f"{name:30s} rebuilt={r:.3f} published={PUBLISHED_TOPO_QOS[name]:.3f} "
              f"retest_min={rows[name]['test_retest_min']:.3f}")
    mean = _mean([v["rebuilt"] for v in rows.values()])
    passed = worst < 0.0005
    print(f"mean rebuilt Topo-QoS = {mean:.3f}; max |diff| = {worst:.4f}; gate "
          f"{'PASSED' if passed else 'FAILED'}")
    _write("tf_reproduction_gate.json",
           {"per_fold": rows, "mean_rebuilt": mean, "max_abs_diff": worst, "passed": passed},
           experiment="gate")
    return 0 if passed else 1


PREDICTORS = {
    "Topo-QoS": topo_qos,
    "Topo (projection)": topo_unweighted,
    "Reach": reach,
    "Reach-QoS": reach_qos,
    "CDI": cdi,
    "InDeg": indeg,
}
NEW_RANKERS = ["Reach", "Reach-QoS", "CDI", "InDeg"]


def _eval_set(ids: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for sid, name in ids.items():
        path = SCENARIOS_DIR / f"{sid}.json"
        topo = _topology(path)
        lab = labels_for(path)["impact"]
        graph = build_graph_from_json(topo)
        flow = _flow(topo)
        row: Dict[str, Any] = {}
        for pname, fn in PREDICTORS.items():
            row[pname] = score(fn(flow), lab, graph)
        # Inert-vs-active rule: predict active iff the component has a dependent.
        rch = reach(flow)
        apps = [n for n, d in graph.nodes(data=True)
                if d.get("type") == "Application" and n in lab]
        y = np.array([lab[n] > 0 for n in apps])
        yhat = np.array([rch.get(n, 0.0) > 0 for n in apps])
        tp = int(np.sum(y & yhat)); fp = int(np.sum(~y & yhat))
        fn_ = int(np.sum(y & ~yhat)); tn = int(np.sum(~y & ~yhat))
        tpr = tp / (tp + fn_) if tp + fn_ else 0.0
        tnr = tn / (tn + fp) if tn + fp else 0.0
        row["inert_rule"] = {
            "accuracy": (tp + tn) / max(1, len(apps)),
            "balanced_accuracy": (tpr + tnr) / 2,
            "f1_active": (2 * tp / (2 * tp + fp + fn_)) if tp else 0.0,
            "tp": tp, "fp": fp, "fn": fn_, "tn": tn,
        }
        out[name] = row
        print(f"{name:32s} " + " ".join(f"{p}={row[p]['rho']:.3f}" for p in PREDICTORS
                                          if row[p]['rho'] is not None))
    return out


def cmd_baselines(_: argparse.Namespace) -> int:
    loso = _eval_set(FOLDS)
    systems = _eval_set(SYSTEMS)
    names = list(FOLDS.values())

    def col(p: str, key: str = "rho", src=loso) -> List[Optional[float]]:
        return [src[n][p][key] for n in src]

    summary = {
        p: {
            "loso_mean_rho": _mean(col(p)),
            "loso_mean_rho_active": _mean(col(p, "rho_active")),
            "loso_mean_overlap": _mean(col(p, "overlap_at_k")),
            "systems_mean_rho": _mean(col(p, src=systems)),
            "systems_mean_rho_active": _mean(col(p, "rho_active", systems)),
            "systems_mean_overlap": _mean(col(p, "overlap_at_k", systems)),
            "systems_mean_pr_auc": _mean(col(p, "pr_auc", systems)),
            "loso_rho_ci95": mean_ci(col(p)),
            "systems_rho_ci95": mean_ci(col(p, src=systems)),
        }
        for p in PREDICTORS
    }
    tq = [loso[n]["Topo-QoS"]["rho"] for n in names]
    contrasts = {p: paired([loso[n][p]["rho"] for n in names], tq) for p in NEW_RANKERS}
    ph = holm({p: c["p"] for p, c in contrasts.items()})
    for p in contrasts:
        contrasts[p]["p_holm"] = ph[p]
    # Descriptive: the unweighted projection betweenness is outside the registered
    # family (Amendment 7 names four rankers), so it carries no Holm value.
    contrasts["Topo (projection)"] = paired(
        [loso[n]["Topo (projection)"]["rho"] for n in names], tq)
    vs_learned = {
        p: {
            "vs_HGT-QoS_cpu": paired([loso[n][p]["rho"] for n in names],
                                     [PUBLISHED_HGT_QOS_CPU[n] for n in names]),
            "vs_GAT-QoS_cpu": paired([loso[n][p]["rho"] for n in names],
                                     [PUBLISHED_GAT_QOS_CPU[n] for n in names]),
            "vs_Hybrid-HGT_cpu": paired([loso[n][p]["rho"] for n in names],
                                        [PUBLISHED_HYBRID_HGT_CPU[n] for n in names]),
            "vs_Hybrid-GAT_cpu": paired([loso[n][p]["rho"] for n in names],
                                        [PUBLISHED_HYBRID_GAT_CPU[n] for n in names]),
            "vs_GBM-Feat": paired([loso[n][p]["rho"] for n in names],
                                  [PUBLISHED_GBM_FEAT[n] for n in names]),
        }
        for p in NEW_RANKERS + ["Topo (projection)"]
    }
    best = max(NEW_RANKERS, key=lambda p: summary[p]["loso_mean_rho"] or -1)
    r1 = (summary[best]["loso_mean_rho"] or -1) >= 0.622
    inert = {
        "loso_mean_accuracy": _mean([loso[n]["inert_rule"]["accuracy"] for n in names]),
        "loso_mean_balanced_accuracy": _mean(
            [loso[n]["inert_rule"]["balanced_accuracy"] for n in names]),
        "loso_mean_f1_active": _mean([loso[n]["inert_rule"]["f1_active"] for n in names]),
        "systems_mean_balanced_accuracy": _mean(
            [systems[n]["inert_rule"]["balanced_accuracy"] for n in systems]),
    }
    for p, s in summary.items():
        print(f"{p:18s} LOSO {s['loso_mean_rho']:.3f} (active {s['loso_mean_rho_active']:.3f}) "
              f"| systems {s['systems_mean_rho']:.3f}")
    for p, c in contrasts.items():
        print(f"{p:10s} vs Topo-QoS {c['delta']:+.3f} {c['ci95']} {c['won']}/12 "
              f"p={c['p']:.4f} holm={c.get('p_holm', float('nan')):.4f}")
    print(f"best new ranker {best}; R1 {'TRIGGERED' if r1 else 'not triggered'}")
    print("inert rule:", inert)
    _write("tf_baselines.json", {
        "per_fold": loso, "per_system": systems, "summary": summary,
        "contrasts_vs_topo_qos": contrasts, "vs_published_learned": vs_learned,
        "inert_rule": inert, "decision_R1": {"best": best, "triggered": r1},
    }, experiment="baselines")
    return 0


def cmd_controls(_: argparse.Namespace) -> int:
    per_fold: Dict[str, Any] = {}
    for sid, name in FOLDS.items():
        path = SCENARIOS_DIR / f"{sid}.json"
        topo = _topology(path)
        lab = labels_for(path)["impact"]
        graph = build_graph_from_json(topo)
        mult = score(topo_qos(_flow(_with_topic_weight(topo, 0.5))), lab, graph)["rho"]
        perms = [score(topo_qos(_flow(_with_permuted_qos(topo, s))), lab, graph)["rho"]
                 for s in range(20)]
        per_fold[name] = {
            "Topo-QoS": score(topo_qos(_flow(topo)), lab, graph)["rho"],
            "Topo-Mult": mult,
            "Topo-QoS-Perm_mean": float(np.mean(perms)),
            "Topo-QoS-Perm_sd": float(np.std(perms)),
            "Topo (published)": PUBLISHED_TOPO[name],
        }
        print(f"{name:30s} " + " ".join(f"{k}={v:.3f}" for k, v in per_fold[name].items()))
    names = list(FOLDS.values())
    gain = 0.553 - 0.349
    summ = {}
    for arm in ("Topo-QoS", "Topo-Mult", "Topo-QoS-Perm_mean"):
        m = _mean([per_fold[n][arm] for n in names])
        summ[arm] = {"mean_rho": m, "retained_gain": (m - 0.349) / gain}
    tq = [per_fold[n]["Topo-QoS"] for n in names]
    contr = {
        "Topo-QoS vs Topo-Mult": paired(tq, [per_fold[n]["Topo-Mult"] for n in names]),
        "Topo-QoS vs Topo-QoS-Perm": paired(tq, [per_fold[n]["Topo-QoS-Perm_mean"] for n in names]),
        "Topo-Mult vs Topo (published)": paired([per_fold[n]["Topo-Mult"] for n in names],
                                                [PUBLISHED_TOPO[n] for n in names]),
    }
    r2 = any(summ[a]["retained_gain"] >= 0.5 for a in ("Topo-Mult", "Topo-QoS-Perm_mean"))
    print(json.dumps(summ, indent=1)); print(json.dumps(contr, indent=1))
    print(f"R2 {'TRIGGERED' if r2 else 'not triggered'}")
    _write("qos_attribution_controls.json", {
        "per_fold": per_fold, "summary": summ, "contrasts": contr,
        "decision_R2": {"triggered": r2},
    }, experiment="controls", constant_topic_weight=0.5, permutations=20)
    return 0


def cmd_oracle(_: argparse.Namespace) -> int:
    grid = [(th, ds) for th in (0.1, 0.2, 0.3) for ds in (0.10, 0.15, 0.20)]
    per_setting: Dict[str, Any] = {}
    for th, ds in grid:
        key = f"theta={th:.1f},step={ds:.2f}"
        agree, rhos = [], []
        for sid, name in FOLDS.items():
            path = SCENARIOS_DIR / f"{sid}.json"
            topo = _topology(path)
            graph = build_graph_from_json(topo)
            base = labels_for(path)["impact"]
            lab = labels_for(path, theta=th, damp_step=ds)["impact"]
            apps = sorted(n for n, d in graph.nodes(data=True)
                          if d.get("type") == "Application" and n in lab)
            a = spearmanr([base[n] for n in apps], [lab[n] for n in apps]).correlation
            agree.append(float(a))
            rhos.append(score(topo_qos(_flow(topo)), lab, graph)["rho"])
        per_setting[key] = {"label_agreement_mean": float(np.nanmean(agree)),
                            "label_agreement_min": float(np.nanmin(agree)),
                            "topo_qos_mean_rho": _mean(rhos)}
        print(key, per_setting[key])
    _write("oracle_param_sensitivity.json", {"per_setting": per_setting},
           experiment="oracle", grid=[list(g) for g in grid])
    return 0


def cmd_descriptives(_: argparse.Namespace) -> int:
    out: Dict[str, Any] = {}
    for group, ids in (("loso", FOLDS), ("systems", SYSTEMS)):
        rows = {}
        for sid, name in ids.items():
            path = SCENARIOS_DIR / f"{sid}.json"
            topo = _topology(path)
            lab = labels_for(path)["impact"]
            graph = build_graph_from_json(topo)
            flow = _flow(topo)
            apps = [n for n, d in graph.nodes(data=True)
                    if d.get("type") == "Application" and n in lab]
            vals = [lab[n] for n in apps]
            n = len(apps)
            fa = flow.subgraph(apps)
            rows[name] = {
                "n_apps": n,
                "zero_share": sum(v == 0 for v in vals) / max(1, n),
                "tie_fraction": 1 - len(set(vals)) / max(1, n),
                "projection_density": nx.density(fa) if n > 1 else 0.0,
            }
        out[group] = rows
        out[group + "_mean"] = {k: _mean([r[k] for r in rows.values()])
                                for k in ("n_apps", "zero_share", "tie_fraction",
                                          "projection_density")}
        print(group, out[group + "_mean"])
    _write("system_model_descriptives.json", out, experiment="descriptives")
    return 0


def cmd_qos_indep(args: argparse.Namespace) -> int:
    vdir = Path(args.variant_dir)
    rows: Dict[str, Any] = {}
    for sid, name in FOLDS.items():
        path = vdir / f"{sid}.json"
        if not path.exists():
            print(f"missing variant {path}")
            continue
        topo = _topology(path)
        lab = labels_for(path, cache=False)["impact"]
        graph = build_graph_from_json(topo)
        flow = _flow(topo)
        rows[name] = {"Topo (projection)": score(topo_unweighted(flow), lab, graph)["rho"],
                      "Topo-QoS": score(topo_qos(flow), lab, graph)["rho"]}
        # Same arms on the committed corpus, same unweighted-projection Topo, so the
        # gain is compared like for like.
        otopo = _topology(SCENARIOS_DIR / f"{sid}.json")
        olab = labels_for(SCENARIOS_DIR / f"{sid}.json")["impact"]
        og = build_graph_from_json(otopo)
        of = _flow(otopo)
        rows[name]["orig Topo (projection)"] = score(topo_unweighted(of), olab, og)["rho"]
        rows[name]["orig Topo-QoS"] = score(topo_qos(of), olab, og)["rho"]
        print(name, rows[name])
    names = list(rows)
    summ = {k: _mean([rows[n][k] for n in names]) for k in
            ("Topo (projection)", "Topo-QoS", "orig Topo (projection)", "orig Topo-QoS")}
    summ["gain_variant"] = summ["Topo-QoS"] - summ["Topo (projection)"]
    summ["gain_original"] = summ["orig Topo-QoS"] - summ["orig Topo (projection)"]
    summ["gain_variant_vs_published"] = summ["gain_variant"] / 0.204
    contr = {"variant gain": paired([rows[n]["Topo-QoS"] for n in names],
                                    [rows[n]["Topo (projection)"] for n in names])}
    r2p = summ["gain_variant"] < 0.5 * 0.204
    print(json.dumps(summ, indent=1), contr, f"R2' {'TRIGGERED' if r2p else 'not triggered'}")
    _write("qos_indep_corpus.json", {"per_fold": rows, "summary": summ, "contrasts": contr,
                                      "decision_R2prime": {"triggered": r2p}},
           experiment="qos-indep", variant_dir=str(vdir))
    return 0


def cmd_make_variant(args: argparse.Namespace) -> int:
    """Regenerate the twelve fold scenarios with ``qos_affinity=False``."""
    from tools.generation import GenerationService, load_config

    manifest = json.loads((SCENARIOS_DIR / "MANIFEST.json").read_text())["datasets"]
    vdir = Path(args.variant_dir)
    vdir.mkdir(parents=True, exist_ok=True)
    for sid in FOLDS:
        config = load_config(SCENARIOS_DIR / manifest[sid]["config"])
        config.qos_affinity = False
        data = GenerationService(config=config).generate()
        (vdir / f"{sid}.json").write_text(json.dumps(data, indent=2))
        print(f"wrote {vdir / (sid + '.json')}")
    return 0


def cmd_substrate(_: argparse.Namespace) -> int:
    """What the published ``Topo`` column measured.

    The LOSO ``topo_baseline`` read betweenness from the analysis stage's cached
    app-layer metrics, not from the projection ``Topo-QoS`` uses. Rebuild that
    betweenness in memory (``MemoryRepository``; Neo4j is not available here, and
    the two repositories differ slightly on Rule-1 weights, see CLAUDE.md) and set
    it beside unweighted and QoS-weighted betweenness on the projection.
    """
    from reproduce.ahp_sensitivity import full_pipeline_structural

    rows: Dict[str, Any] = {}
    for sid, name in FOLDS.items():
        path = SCENARIOS_DIR / f"{sid}.json"
        topo = _topology(path)
        lab = labels_for(path)["impact"]
        graph = build_graph_from_json(topo)
        st = full_pipeline_structural(topo, layer="app")
        comps = st.components if hasattr(st, "components") else st
        app_layer = {str(n): float(getattr(m, "betweenness", 0.0) or 0.0)
                     for n, m in comps.items()}
        flow = _flow(topo)
        rows[name] = {
            "published Topo": PUBLISHED_TOPO[name],
            "app-layer BT (memory rebuild)": score(app_layer, lab, graph)["rho"],
            "projection BT, unweighted": score(topo_unweighted(flow), lab, graph)["rho"],
            "projection BT, QoS-weighted (Topo-QoS)": score(topo_qos(flow), lab, graph)["rho"],
        }
        print(name, {k: round(v, 3) for k, v in rows[name].items()})
    names = list(FOLDS.values())
    summ = {k: _mean([rows[n][k] for n in names]) for k in rows[names[0]]}
    contr = {"projection unweighted vs QoS-weighted": paired(
        [rows[n]["projection BT, unweighted"] for n in names],
        [rows[n]["projection BT, QoS-weighted (Topo-QoS)"] for n in names])}
    print(json.dumps(summ, indent=1), contr)
    _write("topo_substrate_check.json", {"per_fold": rows, "summary": summ,
                                         "contrasts": contr}, experiment="substrate")
    return 0


def cmd_cost(_: argparse.Namespace) -> int:
    """Wall-clock cost of the projection and each ranker, median of 5, per fold."""
    import time

    rows: Dict[str, Any] = {}
    for sid, name in FOLDS.items():
        topo = _topology(SCENARIOS_DIR / f"{sid}.json")
        t: Dict[str, List[float]] = {k: [] for k in ("projection", "InDeg", "Reach",
                                                     "Reach-QoS", "Topo-QoS")}
        for _ in range(5):
            t0 = time.perf_counter(); flow = _flow(topo); t1 = time.perf_counter()
            indeg(flow); t2 = time.perf_counter()
            reach(flow); t3 = time.perf_counter()
            reach_qos(flow); t4 = time.perf_counter()
            topo_qos(flow); t5 = time.perf_counter()
            for k, v in (("projection", t1 - t0), ("InDeg", t2 - t1), ("Reach", t3 - t2),
                         ("Reach-QoS", t4 - t3), ("Topo-QoS", t5 - t4)):
                t[k].append(v)
        rows[name] = {"n_projection_nodes": flow.number_of_nodes(),
                      "n_projection_edges": flow.number_of_edges(),
                      **{k: float(np.median(v)) for k, v in t.items()}}
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in rows[name].items()})
    worst = {k: max(r[k] for r in rows.values())
             for k in ("projection", "InDeg", "Reach", "Reach-QoS", "Topo-QoS")}
    print("max over folds:", worst)
    _write("dependency_count_cost.json", {"per_fold": rows, "max_seconds": worst},
           experiment="cost", repeats=5)
    return 0


# ── Amendment 10: value of the dependency derivation ───────────────────────────

def _derivation_set(ids: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for sid, name in ids.items():
        path = SCENARIOS_DIR / f"{sid}.json"
        topo = _topology(path)
        lab = labels_for(path)["impact"]
        graph = build_graph_from_json(topo)
        flow = _flow(topo)
        ind = indeg(flow)
        sub = subscriber_count_raw(topo)
        apps = [n for n, d in graph.nodes(data=True) if d.get("type") == "Application"]
        row: Dict[str, Any] = {
            "InDeg": score(ind, lab, graph),
            "Reach": score(reach(flow), lab, graph),
            "Reach-R1": score(reach_r1(flow), lab, graph),
            "Degree-raw": score(degree_raw(topo), lab, graph),
            # Zero-filled: pubs_raw emits publishers only, and the metric code scores
            # only emitted nodes, so non-publishers would otherwise drop out.
            "Pubs-raw": score({**{a: 0.0 for a in apps}, **pubs_raw(topo)}, lab, graph),
            # The registered identity: InDeg of an Application is its raw 2-hop
            # subscriber count, so this must be 0 on every graph.
            "identity_max_abs_diff": max(
                (abs(ind.get(a, 0.0) - sub.get(a, 0.0)) for a in apps), default=0.0),
        }
        out[name] = row
        print(f"{name:32s} " + " ".join(f"{k}={row[k]['rho']:.3f}" for k in
                                         ("InDeg", "Degree-raw", "Pubs-raw", "Reach", "Reach-R1"))
              + f"  identity={row['identity_max_abs_diff']:.0f}")
    return out


def cmd_derivation(_: argparse.Namespace) -> int:
    loso = _derivation_set(FOLDS)
    systems = _derivation_set(SYSTEMS)
    names = list(FOLDS.values())
    arms = ("InDeg", "Reach", "Reach-R1", "Degree-raw", "Pubs-raw")

    def col(a: str, src=loso, key: str = "rho") -> List[Optional[float]]:
        return [src[n][a][key] for n in src]

    tf_path = DATA_BENCHMARKS / "tf_baselines.json"
    if not tf_path.exists():
        tf_path = RESULTS / "tf_baselines.json"
    tf = json.loads(tf_path.read_text())
    check = {a: max(abs(loso[n][a]["rho"] - tf["per_fold"][n][a]["rho"]) for n in names)
             for a in ("InDeg", "Reach")}
    identity = max(r["identity_max_abs_diff"] for r in (*loso.values(), *systems.values()))
    contrasts = {
        "InDeg vs Degree-raw": paired(col("InDeg"), col("Degree-raw")),
        "InDeg vs Pubs-raw": paired(col("InDeg"), col("Pubs-raw")),
        "Reach vs Reach-R1": paired(col("Reach"), col("Reach-R1")),
    }
    for k, ph in holm({k: c["p"] for k, c in contrasts.items()}).items():
        contrasts[k]["p_holm"] = ph

    def wins(k: str) -> bool:
        return contrasts[k]["delta"] > 0 and contrasts[k]["p_holm"] < 0.05

    summary = {a: {"loso_mean_rho": _mean(col(a)), "loso_mean_rho_active": _mean(col(a, key="rho_active")),
                   "systems_mean_rho": _mean(col(a, systems)),
                   "systems_mean_rho_active": _mean(col(a, systems, "rho_active")),
                   "loso_rho_ci95": mean_ci(col(a))}
               for a in arms}
    decisions = {
        "E1": {"triggered": wins("InDeg vs Degree-raw") and wins("InDeg vs Pubs-raw")},
        "E2": {"triggered": wins("Reach vs Reach-R1")},
    }
    for a, s in summary.items():
        print(f"{a:12s} LOSO {s['loso_mean_rho']:.3f} | systems {s['systems_mean_rho']:.3f}")
    for k, c in contrasts.items():
        print(f"{k:22s} {c['delta']:+.3f} {c['ci95']} {c['won']}/12 p={c['p']:.4f} holm={c['p_holm']:.4f}")
    print("identity max |InDeg - raw 2-hop subscribers|:", identity, "| check vs tf_baselines:", check)
    print("decisions:", decisions)
    _write("derivation_ablation.json", {
        "per_fold": loso, "per_system": systems, "summary": summary,
        "contrasts": contrasts, "decisions": decisions,
        "checks": {"indeg_equals_raw_subscriber_count_max_abs_diff": identity,
                   "counts_vs_tf_baselines_max_abs_diff": check},
    }, experiment="derivation")
    return 0


def main() -> int:
    # CDI's BFS sample is the top-degree nodes of a set, so equal-degree ties are
    # ordered by string hashing, which Python salts per process. Pin the salt so
    # the CDI arm (and anything else iterating a set of node ids) is deterministic.
    if os.environ.get("PYTHONHASHSEED") != "0":
        env = {**os.environ, "PYTHONHASHSEED": "0"}
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("command", choices=["gate", "baselines", "controls", "oracle",
                                        "descriptives", "qos-indep", "make-variant", "substrate",
                                        "cost", "derivation", "all"])
    ap.add_argument("--variant-dir", default="output/variants/qos_indep")
    args = ap.parse_args()
    cmds = {"gate": cmd_gate, "baselines": cmd_baselines, "controls": cmd_controls,
            "oracle": cmd_oracle, "descriptives": cmd_descriptives, "qos-indep": cmd_qos_indep,
            "make-variant": cmd_make_variant, "substrate": cmd_substrate, "cost": cmd_cost,
            "derivation": cmd_derivation}
    if args.command == "all":
        rc = cmd_gate(args)
        if rc:
            return rc
        for c in ("baselines", "controls", "oracle", "descriptives"):
            cmds[c](args)
        return 0
    return cmds[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
