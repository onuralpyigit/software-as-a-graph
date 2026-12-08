"""
saag/evaluation/priors.py — closed-form structural baselines, priors, and rate expansions
=========================================================================================

Canonical implementations of the closed-form structural baselines (`Topo`,
`Topo-QoS`), rank-normalised hybrid priors (`topo_qos_prior`,
`topo_qos_ap_prior`, `indeg_prior`, `rate_idyn_prior`), and rate-weighted
first-order expansions (`closed_forms`, `rate_edge_shares`, `rate_inputs`)
consumed by ``cli/loso_evaluate.py``, ``cli/kfold_evaluate.py``, and
``reproduce/``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from scipy.stats import rankdata

from saag.evaluation.harness_data import (
    LOSO_CACHE_DIR,
    SCENARIOS_DIR,
    find_cache_dir,
    load_scenario_data,
)
from saag.prediction.structural_predictor import (
    TopoPredictor,
    TopoQoSPredictor,
    derive_flow_projection,
    qos_weighted_betweenness,
)

CLOSED_FORMS = ("Analytic-I*", "Rate-I_dyn", "RatePayload-I_dyn", "PubRate")


def _rel_edges(topo: Dict[str, Any], kind: str) -> List[Tuple[str, str]]:
    return [
        (str(r.get("from") or r.get("source")), str(r.get("to") or r.get("target")))
        for r in topo.get("relationships", {}).get(kind, [])
    ]


def _app_ids(topo: Dict[str, Any]) -> List[str]:
    return [str(a["id"]) for a in topo.get("applications", [])]


def closed_forms(topo: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Eq. 6 (`Analytic-I*`), Eq. 7 (`Rate-I_dyn`), payload-weighted, and bare `PubRate`."""
    pubs: Dict[str, set] = {}
    subs: Dict[str, set] = {}
    for a, t in _rel_edges(topo, "publishes_to"):
        pubs.setdefault(t, set()).add(a)
    for a, t in _rel_edges(topo, "subscribes_to"):
        subs.setdefault(t, set()).add(a)
    topics = {str(t["id"]): t for t in topo.get("topics", [])}
    out: Dict[str, Dict[str, float]] = {k: {} for k in CLOSED_FORMS}
    for a in _app_ids(topo):
        v = dict.fromkeys(CLOSED_FORMS, 0.0)
        for t, p in pubs.items():
            if a not in p:
                continue
            r = float(topics.get(t, {}).get("frequency", 0.0) or 0.0)
            b = float(topics.get(t, {}).get("size", 0.0) or 0.0)
            base = len(subs.get(t, ())) / len(p)
            v["Analytic-I*"] += base
            v["Rate-I_dyn"] += r * base
            v["RatePayload-I_dyn"] += r * b * base
            v["PubRate"] += r
        for k, x in v.items():
            out[k][a] = x
    return out


def rate_edge_shares(topo: Dict[str, Any]) -> Dict[Tuple[str, str], float]:
    """Each Rule-1 edge's share of Eq. 7 (Amendment 19)."""
    pubs: Dict[str, set] = {}
    subs: Dict[str, set] = {}
    for a, t in _rel_edges(topo, "publishes_to"):
        pubs.setdefault(t, set()).add(a)
    for a, t in _rel_edges(topo, "subscribes_to"):
        subs.setdefault(t, set()).add(a)
    topics = {str(t["id"]): t for t in topo.get("topics", [])}
    out: Dict[Tuple[str, str], float] = {}
    for t, p in pubs.items():
        r = float(topics.get(t, {}).get("frequency", 0.0) or 0.0)
        for v in p:
            for u in subs.get(t, ()):
                if u != v:
                    out[(u, v)] = out.get((u, v), 0.0) + r / len(p)
    return out


def rank_normalise(raw: Dict[str, float]) -> Dict[str, float]:
    """Average ranks for ties, scaled by (n - 1) to [0, 1]; one node gets 0.5."""
    if not raw:
        return {}
    ids = sorted(raw)
    if len(ids) == 1:
        return {ids[0]: 0.5}
    ranks = rankdata([raw[i] for i in ids], method="average")
    return {i: float((r - 1.0) / (len(ids) - 1.0)) for i, r in zip(ids, ranks)}


def compute_topo_baseline_scores(
    nx_graph,
    structural_dict: Dict,
    use_qos: bool = False,
) -> Optional[Dict[str, float]]:
    """Return ``{node_id: 0.6*BT + 0.4*AP}`` prediction dict."""
    if nx_graph is None or (hasattr(nx_graph, "number_of_nodes") and nx_graph.number_of_nodes() == 0):
        return None
    predictor = TopoQoSPredictor() if use_qos else TopoPredictor()
    pred = predictor.predict(nx_graph, structural_dict)
    return pred if pred else None


def with_ap(struct: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Copy of ``struct`` whose articulation term reads the computed ``ap_c_score``."""
    return {
        nid: {**m, "articulation_point": float(m.get("ap_c_score", 0.0))}
        for nid, m in struct.items()
    }


def _resolve_topology_dict(
    scenario: str,
    cache_dir: Optional[Path] = None,
    default_cache_root: Path = LOSO_CACHE_DIR,
    scenarios_dir: Path = SCENARIOS_DIR,
) -> Dict[str, Any]:
    resolved_cache = Path(cache_dir) if cache_dir is not None else find_cache_dir(scenario, default_cache_root)
    cache_topo = resolved_cache / "topology.json"
    path = cache_topo if cache_topo.exists() else scenarios_dir / f"{scenario}.json"
    return json.loads(path.read_text())


def topo_qos_prior(
    scenario: str,
    cache_dir: Optional[Path] = None,
    default_cache_root: Path = LOSO_CACHE_DIR,
) -> Dict[str, float]:
    """SaG-Hybrid prior: the published Topo-QoS score, rank-normalised to [0, 1]."""
    graph, struct, _sim, _rm, _gt = load_scenario_data(
        scenario, substrate="projection", cache_dir=cache_dir, default_cache_root=default_cache_root
    )
    return rank_normalise(compute_topo_baseline_scores(graph, struct, use_qos=True) or {})


def topo_qos_ap_prior(
    scenario: str,
    cache_dir: Optional[Path] = None,
    default_cache_root: Path = LOSO_CACHE_DIR,
) -> Dict[str, float]:
    """Amendment 16 prior: Topo-QoS with its articulation term restored, rank-normalised."""
    graph, struct, _sim, _rm, _gt = load_scenario_data(
        scenario, substrate="projection", cache_dir=cache_dir, default_cache_root=default_cache_root
    )
    return rank_normalise(compute_topo_baseline_scores(graph, with_ap(struct), use_qos=True) or {})


def rate_idyn_prior(
    scenario: str,
    cache_dir: Optional[Path] = None,
    default_cache_root: Path = LOSO_CACHE_DIR,
) -> Dict[str, float]:
    """Amendment 17 prior: rate-weighted first-order expansion of I_dyn (Eq. 7), rank-normalised."""
    topo = _resolve_topology_dict(scenario, cache_dir=cache_dir, default_cache_root=default_cache_root)
    return rank_normalise(closed_forms(topo)["Rate-I_dyn"])


def rate_inputs(
    scenario: str,
    cache_dir: Optional[Path] = None,
    default_cache_root: Path = LOSO_CACHE_DIR,
) -> Tuple[Dict[str, float], Dict[Tuple[str, str], float]]:
    """Amendment 19 rate inputs: ``(pub_rate, rate_share)``."""
    topo = _resolve_topology_dict(scenario, cache_dir=cache_dir, default_cache_root=default_cache_root)
    shares = rate_edge_shares(topo)
    top = max(shares.values(), default=0.0)
    scaled = {e: (s / top if top > 0 else 0.0) for e, s in shares.items()}
    return rank_normalise(closed_forms(topo)["PubRate"]), scaled


def indeg_prior(
    scenario: str,
    cache_dir: Optional[Path] = None,
    default_cache_root: Path = LOSO_CACHE_DIR,
) -> Dict[str, float]:
    """Hybrid-GAT-P prior (Amendment 9): direct-dependent count, rank-normalised."""
    topo = _resolve_topology_dict(scenario, cache_dir=cache_dir, default_cache_root=default_cache_root)
    flow = derive_flow_projection(topo)
    return rank_normalise({str(v): float(d) for v, d in flow.in_degree()})


__all__ = [
    "CLOSED_FORMS",
    "closed_forms",
    "rate_edge_shares",
    "rank_normalise",
    "compute_topo_baseline_scores",
    "qos_weighted_betweenness",
    "with_ap",
    "topo_qos_prior",
    "topo_qos_ap_prior",
    "rate_idyn_prior",
    "rate_inputs",
    "indeg_prior",
]
