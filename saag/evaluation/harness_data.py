"""
saag/evaluation/harness_data.py — shared corpus, cache, and QoS-masking primitives
===================================================================================

Canonical data-loading, ID-remapping, cache-freshness, and QoS-masking helpers
shared by ``cli/loso_evaluate.py``, ``cli/kfold_evaluate.py``, and the harnesses
under ``reproduce/``. Keeping them in ``saag.evaluation`` avoids upward imports
from CLI entrypoints into ``reproduce/`` (which is not shipped in the Python
distribution) while guaranteeing one shared feature/label preparation contract.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from saag.prediction.structural_predictor import derive_depends_on_edges

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_MANIFEST = _REPO_ROOT / "data" / "scenarios" / "MANIFEST.json"

ALL_SCENARIOS = [
    "av_system",
    "iot_smart_city_system",
    "financial_trading_system",
    "healthcare_system",
    "hub_and_spoke_system",
    "microservices_system",
    "enterprise_system",
]

SCENARIOS_DIR = Path("data/scenarios")
LOSO_CACHE_DIR = Path("output/loso_cache")

#: Fraction of non-zero composite labels below which a simulation cache is
#: considered too sparse to train on.
SPARSE_THRESHOLD = 0.20

_QOS_STRUCTURAL_KEYS = (
    "w", "w_in", "w_out", "qspof", "qos_aggregate",
    "qos_weight", "qos_weight_in", "qos_weight_out",
)
_QOS_EDGE_PROFILE_KEYS = (
    "reliability", "durability", "priority",
    "deadline_ns", "max_blocking_ms", "qos_heterogeneity_flag",
    "qos_profile",
)
_QOS_KEY_ALIASES = {
    "qos_weight_in": ("w_in",),
    "qos_weight_out": ("w_out",),
    "qos_weight": ("w",),
}


def corpus_digest(manifest_path: Optional[Path] = None) -> Optional[str]:
    """Return a single content SHA-256 over the committed scenario manifest."""
    target = manifest_path or _MANIFEST
    try:
        datasets = json.loads(target.read_text())["datasets"]
    except (OSError, ValueError, KeyError):
        return None
    digests = sorted(
        f"{name}:{meta['sha256']}"
        for name, meta in datasets.items()
        if isinstance(meta, dict) and "sha256" in meta
    )
    if not digests:
        return None
    return hashlib.sha256("\n".join(digests).encode("utf-8")).hexdigest()


def find_cache_dir(scenario: str, default_root: Path = LOSO_CACHE_DIR) -> Path:
    """Return the best-matching LOSO cache directory for *scenario*."""
    candidate_roots = [
        default_root,
        Path("output/loso_cache"),
        Path("loso_cache"),
        Path("/content/SoftwareAsAGraph/output/loso_cache"),
        Path("/content/SoftwareAsAGraph/loso_cache"),
        Path("/content/loso_cache"),
        Path("/content/output/loso_cache"),
        Path("../output/loso_cache"),
    ]
    env_cache = os.environ.get("LOSO_CACHE_DIR")
    if env_cache:
        candidate_roots.insert(0, Path(env_cache))

    for root in candidate_roots:
        exact = root / scenario
        if exact.exists():
            return exact
        if root.exists():
            for d in root.iterdir():
                if d.is_dir() and scenario in d.name:
                    logger.debug("Fuzzy cache match: %s → %s", scenario, d)
                    return d
    return default_root / scenario


def assert_cache_matches_dataset(scenario: str, cached: Dict, dataset_path: Path) -> None:
    """Fail when a LOSO cache topology no longer matches its committed dataset.

    Set ``SAAG_ALLOW_STALE_CACHE=1`` to downgrade to a warning; results produced
    that way are not reproducible from ``data/scenarios`` and must not be published.
    """
    if not dataset_path.exists():
        return

    def _sha(d: Dict) -> str:
        return hashlib.sha256(
            json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    committed = json.loads(dataset_path.read_text())
    if _sha(cached) == _sha(committed):
        return

    msg = (
        f"LOSO cache for '{scenario}' does not match {dataset_path}. The cache was built "
        f"from a different topology, so any metric computed here describes a graph that no "
        f"longer exists in the repository. Rebuild it:\n"
        f"    rm -rf output/loso_cache/{scenario} && "
        f"bash scripts/populate_loso_cache.sh {scenario}"
    )
    if os.environ.get("SAAG_ALLOW_STALE_CACHE") == "1":
        logger.warning("STALE CACHE (allowed via SAAG_ALLOW_STALE_CACHE): %s", msg)
        return
    raise ValueError(msg)


def remap_node_ids(d: Dict, graph_nodes: set) -> Dict:
    """Re-map dictionary keys to match the exact format used by *graph_nodes*."""
    if not d or not graph_nodes:
        return d

    graph_index: Dict[Tuple[str, int], str] = {}
    for nid in graph_nodes:
        m = re.match(r"^([A-Za-z]+)(\d+)$", nid)
        if m:
            graph_index[(m.group(1).upper(), int(m.group(2)))] = nid

    if not graph_index:
        return d

    remapped: Dict[str, Any] = {}
    for k, v in d.items():
        m = re.match(r"^([A-Za-z]+)(\d+)$", str(k))
        if m:
            key = (m.group(1).upper(), int(m.group(2)))
            remapped[graph_index.get(key, k)] = v
        else:
            remapped[k] = v

    before = sum(1 for k in d if k in graph_nodes)
    after = sum(1 for k in remapped if k in graph_nodes)
    logger.debug("remap_node_ids: coverage %d→%d / %d graph nodes", before, after, len(graph_nodes))
    return remapped if after >= before else d


def is_sparse(d: Dict, threshold: float = SPARSE_THRESHOLD) -> bool:
    """Return True when fewer than *threshold* fraction of entries have composite > 0."""
    if not d:
        return True
    nonzero = sum(1 for v in d.values() if isinstance(v, dict) and v.get("composite", 0.0) > 1e-6)
    return nonzero / len(d) < threshold


def _clamp(v: float) -> float:
    return max(0.0, min(1.0, v))


def rm_to_sim_format(rm_dict: Dict) -> Dict:
    """Convert RM quality scores to the simulation_dict format expected by networkx_to_hetero_data."""
    result: Dict[str, Dict] = {}
    for nid, v in rm_dict.items():
        if not isinstance(v, dict):
            continue
        result[str(nid)] = {
            "composite": _clamp(float(v.get("overall", v.get("composite", 0.0)))),
            "reliability": _clamp(float(v.get("reliability", 0.0))),
            "maintainability": _clamp(float(v.get("maintainability", 0.0))),
        }
    return result


def parse_structural_metrics(raw: Dict) -> Dict:
    """Parse structural_metrics.json → {node_id: {betweenness, in_degree, ...}}."""
    comps = raw.get("structural_analysis", {}).get("components", [])
    result: Dict[str, Dict] = {}
    if isinstance(comps, list):
        for entry in comps:
            nid = str(entry.get("id", ""))
            metrics = entry.get("metrics", {})
            if nid:
                result[nid] = {
                    "betweenness": float(metrics.get("betweenness", metrics.get("betweenness_centrality", 0.0))),
                    "in_degree": float(metrics.get("in_degree", metrics.get("degree", 0.0))),
                    "articulation_point": float(metrics.get("ap_c_score", 0.0)),
                    "out_degree": float(metrics.get("out_degree", 0.0)),
                    "degree": float(metrics.get("degree", 0.0)),
                }
    elif isinstance(comps, dict):
        for nid, metrics in comps.items():
            result[str(nid)] = {
                "betweenness": float(metrics.get("betweenness", metrics.get("betweenness_centrality", 0.0))),
                "in_degree": float(metrics.get("in_degree", metrics.get("degree", 0.0))),
                "articulation_point": float(metrics.get("ap_c_score", 0.0)),
                "out_degree": float(metrics.get("out_degree", 0.0)),
                "degree": float(metrics.get("degree", 0.0)),
            }
    return result


def parse_failure_impact(raw: Dict) -> Dict:
    """Normalise failure_impact.json → {node_id: {composite: float, ...}}."""
    if "records" in raw:
        records = raw["records"]
        result: Dict[str, Dict] = {}
        if isinstance(records, dict):
            for nid, rec in records.items():
                if not isinstance(rec, dict):
                    continue
                result[str(nid)] = {
                    "composite": float(rec.get("impact_score", 0.0)),
                    "reliability": float(rec.get("total_impacted_subscribers", 0.0)),
                    "cascade_depth": float(rec.get("cascade_depth", 0.0)),
                }
        elif isinstance(records, list):
            for rec in records:
                if not isinstance(rec, dict):
                    continue
                nid = rec.get("node_id") or rec.get("id")
                if nid is None:
                    continue
                result[str(nid)] = {
                    "composite": float(rec.get("impact_score", 0.0)),
                    "reliability": float(rec.get("total_impacted_subscribers", 0.0)),
                    "cascade_depth": float(rec.get("cascade_depth", 0.0)),
                }
        return result
    skip = {
        "schema_version", "graph_id", "total_nodes_injected",
        "total_application_nodes", "total_broker_nodes",
        "total_subscribers", "seeds_used", "top_k_by_impact", "records",
    }
    return {k: v for k, v in raw.items() if k not in skip and isinstance(v, dict)}


def parse_quality_scores(raw: Dict) -> Dict:
    """Normalise quality_scores.json → {node_id: {overall, reliability, ...}}."""
    if "layers" in raw:
        for layer_val in raw["layers"].values():
            if not isinstance(layer_val, dict):
                continue
            rm = layer_val.get("rm")
            if isinstance(rm, dict):
                return {str(k): v for k, v in rm.items() if isinstance(v, dict)}
        return {}
    return {str(k): v for k, v in raw.items() if isinstance(v, dict)}


def load_cache_dicts(
    cache_dir: Path,
    graph_nodes: set,
    allow_rm_substitution: bool = False,
) -> Tuple[Dict, Dict, Dict, str]:
    """Load and remap structural / simulation / RM dicts from *cache_dir*."""
    structural_dict: Dict = {}
    simulation_dict: Dict = {}
    rm_dict: Dict = {}

    sm_path = cache_dir / "structural_metrics.json"
    fi_path = cache_dir / "failure_impact.json"
    qi_path = cache_dir / "quality_scores.json"

    if sm_path.exists():
        structural_dict = parse_structural_metrics(json.loads(sm_path.read_text()))
    if fi_path.exists():
        simulation_dict = parse_failure_impact(json.loads(fi_path.read_text()))
    if qi_path.exists():
        rm_dict = parse_quality_scores(json.loads(qi_path.read_text()))

    structural_dict = remap_node_ids(structural_dict, graph_nodes)
    simulation_dict = remap_node_ids(simulation_dict, graph_nodes)
    rm_dict = remap_node_ids(rm_dict, graph_nodes)

    gt_source = "Sim"
    if is_sparse(simulation_dict) and rm_dict:
        if not allow_rm_substitution:
            raise ValueError(
                f"Simulation labels in {cache_dir} are sparse "
                f"(<{int(SPARSE_THRESHOLD * 100)}% non-zero composite). Refusing to substitute "
                "RM quality scores: RM is computed from the same structural metrics used as "
                "GNN input features, so substituting it makes the labels a function of the "
                "features and invalidates every correlation metric. Regenerate the cache with a "
                "labeler that covers these nodes, or pass allow_rm_substitution=True to "
                "acknowledge the leakage — results will be tagged 'RM-sub', never 'Sim'."
            )
        logger.warning(
            "LEAKAGE: substituting RM quality for sparse simulation labels in %s. "
            "Correlation metrics from this run are not valid evidence of predictive power.",
            cache_dir,
        )
        simulation_dict = rm_to_sim_format(rm_dict)
        gt_source = "RM-sub"

    return structural_dict, simulation_dict, rm_dict, gt_source


def saag_structural_features(topology: Dict) -> Dict:
    """Compute structural features on the DEPENDS_ON subgraph for Application + Library nodes."""
    import networkx as nx

    deps = derive_depends_on_edges(topology)
    if not deps:
        return {}

    g = nx.DiGraph()
    app_ids = {a["id"] for a in topology.get("applications", [])}
    lib_ids = {lb["id"] for lb in topology.get("libraries", [])}
    allowed = app_ids | lib_ids

    for nid in allowed:
        g.add_node(nid)
    for e in deps:
        src, dst = str(e["source"]), str(e["target"])
        if src in allowed and dst in allowed:
            g.add_edge(src, dst, weight=float(e.get("weight", 1.0)))

    if g.number_of_nodes() == 0:
        return {}

    g_und = g.to_undirected()

    def _safe_pr(graph, alpha=0.85):
        try:
            return nx.pagerank(graph, alpha=alpha, max_iter=500)
        except Exception:
            return dict.fromkeys(graph.nodes(), 1.0 / max(graph.number_of_nodes(), 1))

    pr = _safe_pr(g)
    rpr = _safe_pr(g.reverse())
    bt = nx.betweenness_centrality(g, normalized=True)
    cl = nx.closeness_centrality(g)
    in_deg = dict(nx.in_degree_centrality(g))
    out_deg = dict(nx.out_degree_centrality(g))

    bridges = set(nx.bridges(g_und))
    bridge_ratio: Dict[str, float] = {}
    for node in g.nodes():
        incident = {frozenset(e) for e in g_und.edges(node)}
        if incident:
            br_count = sum(
                1 for e in incident if tuple(e) in bridges or tuple(reversed(list(e))) in bridges
            )
            bridge_ratio[node] = br_count / len(incident)
        else:
            bridge_ratio[node] = 0.0

    ap_set = set(nx.articulation_points(g_und))
    max_in = max((d for _, d in g.in_degree()), default=1)
    max_out = max((d for _, d in g.out_degree()), default=1)

    out: Dict = {}
    for node in g.nodes():
        nid = str(node)
        in_d_raw = g.in_degree(node)
        out_d_raw = g.out_degree(node)
        ap_score = 1.0 if node in ap_set else 0.0
        out[nid] = {
            "pagerank": float(pr.get(node, 0.0)),
            "reverse_pagerank": float(rpr.get(node, 0.0)),
            "betweenness_centrality": float(bt.get(node, 0.0)),
            "closeness_centrality": float(cl.get(node, 0.0)),
            "eigenvector_centrality": 0.0,
            "in_degree_centrality": float(in_deg.get(node, 0.0)),
            "out_degree_centrality": float(out_deg.get(node, 0.0)),
            "clustering_coefficient": float(nx.clustering(g_und, node)),
            "ap_c_score": ap_score,
            "ap_c_directed": ap_score,
            "cdi": 0.0,
            "mpci": 0.0,
            "path_complexity": in_d_raw / max(max_in, 1),
            "fan_out_criticality": out_d_raw / max(max_out, 1),
            "bridge_ratio": float(bridge_ratio.get(node, 0.0)),
            "qos_weight": 1.0,
            "qos_weight_in": float(in_d_raw) / max(max_in, 1),
            "qos_weight_out": float(out_d_raw) / max(max_out, 1),
            "loc_norm": 0.0,
            "complexity_norm": 0.0,
            "instability_code": 0.0,
            "lcom_norm": 0.0,
            "code_quality_penalty": 0.0,
        }
    return out


def compute_rm_from_structural(
    topology: Dict, structural_features: Dict, analyzer: Any = None
) -> Dict:
    """Compute RM quality scores from DEPENDS_ON structural features."""
    from saag.analysis.analyzer import QualityAnalyzer
    from saag.analysis.models import StructuralAnalysisResult
    from saag.core.layers import AnalysisLayer
    from saag.core.metrics import GraphSummary, StructuralMetrics

    if not structural_features:
        return {}

    app_ids = {a["id"] for a in topology.get("applications", [])}
    lib_ids = {lb["id"] for lb in topology.get("libraries", [])}
    allowed = app_ids | lib_ids

    components: Dict = {}
    for nid, feats in structural_features.items():
        if nid not in allowed:
            continue
        comp_type = "Application" if nid in app_ids else "Library"
        components[nid] = StructuralMetrics(
            id=nid,
            name=nid,
            type=comp_type,
            pagerank=float(feats.get("pagerank", 0.0)),
            reverse_pagerank=float(feats.get("reverse_pagerank", 0.0)),
            betweenness=float(feats.get("betweenness_centrality", 0.0)),
            closeness=float(feats.get("closeness_centrality", 0.0)),
            eigenvector=float(feats.get("pagerank", 0.0)),
            in_degree=float(feats.get("in_degree_centrality", 0.0)),
            out_degree=float(feats.get("out_degree_centrality", 0.0)),
            clustering_coefficient=float(feats.get("clustering_coefficient", 0.0)),
            bridge_ratio=float(feats.get("bridge_ratio", 0.0)),
            ap_c_directed=float(feats.get("ap_c_directed", feats.get("ap_c_score", 0.0))),
            is_articulation_point=feats.get("ap_c_score", 0.0) > 0.5,
            cdi=float(feats.get("cdi", 0.0)),
            mpci=float(feats.get("mpci", 0.0)),
            path_complexity=float(feats.get("path_complexity", 0.0)),
            fan_out_criticality=float(feats.get("fan_out_criticality", 0.0)),
            weight=float(feats.get("qos_weight", 1.0)),
            dependency_weight_in=float(feats.get("qos_weight_in", 0.0)),
            dependency_weight_out=float(feats.get("qos_weight_out", 0.0)),
        )

    if not components:
        return {}

    struct_result = StructuralAnalysisResult(
        layer=AnalysisLayer.APP,
        components=components,
        edges={},
        graph_summary=GraphSummary(layer="app", nodes=len(components)),
    )

    qa = analyzer or QualityAnalyzer()
    quality_result = qa.analyze(struct_result)

    return {
        comp.id: {
            "composite": float(comp.scores.overall),
            "reliability": float(comp.scores.reliability),
            "maintainability": float(comp.scores.maintainability),
            "fault_tolerance": float(comp.scores.fault_tolerance),
            "availability": float(comp.scores.availability),
        }
        for comp in quality_result.components
    }


def compute_nx_structural_features(nx_graph) -> Dict:
    """Compute basic NetworkX centrality features for all graph nodes."""
    import networkx as nx

    n = nx_graph.number_of_nodes()
    if n == 0:
        return {}

    undirected = nx_graph.to_undirected()
    try:
        pr = nx.pagerank(nx_graph, alpha=0.85, max_iter=200)
    except Exception:
        pr = {node: 1.0 / n for node in nx_graph.nodes()}
    try:
        rpr = nx.pagerank(nx_graph.reverse(), alpha=0.85, max_iter=200)
    except Exception:
        rpr = {node: 1.0 / n for node in nx_graph.nodes()}
    try:
        bt = nx.betweenness_centrality(nx_graph, normalized=True)
    except Exception:
        bt = dict.fromkeys(nx_graph.nodes(), 0.0)
    try:
        cl = nx.closeness_centrality(nx_graph)
    except Exception:
        cl = dict.fromkeys(nx_graph.nodes(), 0.0)

    in_deg = dict(nx.in_degree_centrality(nx_graph))
    out_deg = dict(nx.out_degree_centrality(nx_graph))
    try:
        cc = nx.clustering(undirected)
    except Exception:
        cc = dict.fromkeys(nx_graph.nodes(), 0.0)

    return {
        str(node): {
            "pagerank": float(pr.get(node, 0.0)),
            "reverse_pagerank": float(rpr.get(node, 0.0)),
            "betweenness_centrality": float(bt.get(node, 0.0)),
            "closeness_centrality": float(cl.get(node, 0.0)),
            "in_degree_centrality": float(in_deg.get(node, 0.0)),
            "out_degree_centrality": float(out_deg.get(node, 0.0)),
            "clustering_coefficient": float(cc.get(node, 0.0)),
        }
        for node in nx_graph.nodes()
    }


def merge_structural_dicts(nx_features: Dict, cached: Dict) -> Dict:
    """Merge cached structural metrics (priority) with NX-derived features."""
    merged: Dict = {}
    for nid, nx_vals in nx_features.items():
        entry = dict(nx_vals)
        entry.update(cached.get(nid, {}))
        merged[nid] = entry
    for nid, cached_vals in cached.items():
        if nid not in merged:
            merged[nid] = cached_vals
    return merged


def load_scenario_data(
    scenario: str,
    substrate: str = "projection",
    cache_dir: Optional[Path] = None,
    default_cache_root: Path = LOSO_CACHE_DIR,
    scenarios_dir: Path = SCENARIOS_DIR,
    allow_rm_substitution: bool = False,
) -> Tuple[Any, Dict, Dict, Dict, str]:
    """Load graph + structural/simulation/RM data for *scenario*."""
    import networkx as nx
    from saag.core.graph_io import build_graph_from_json
    from saag.prediction.label_artifacts import check_topology

    resolved_cache = Path(cache_dir) if cache_dir is not None else find_cache_dir(scenario, default_cache_root)
    cache_topo_path = resolved_cache / "topology.json" if resolved_cache.exists() else None
    scenario_path = scenarios_dir / f"{scenario}.json"

    if cache_topo_path and cache_topo_path.exists():
        topology = json.loads(cache_topo_path.read_text())
        assert_cache_matches_dataset(scenario, topology, scenario_path)
    elif scenario_path.exists():
        topology = json.loads(scenario_path.read_text())
    else:
        raise FileNotFoundError(f"No topology found for scenario '{scenario}'")

    nx_graph = build_graph_from_json(topology)

    if resolved_cache and resolved_cache.exists():
        fi_path = resolved_cache / "failure_impact.json"
        if fi_path.exists():
            check_topology(json.loads(fi_path.read_text()), nx_graph)
        graph_nodes = {str(n) for n in nx_graph.nodes()}
        structural_dict, simulation_dict, rm_dict, gt_source = load_cache_dicts(
            resolved_cache, graph_nodes, allow_rm_substitution=allow_rm_substitution
        )
    else:
        raise FileNotFoundError(
            f"No LOSO cache found for '{scenario}' at {resolved_cache}. "
            "Please ensure the cache is extracted into 'output/loso_cache' or specify '--cache-dir <path>'."
        )

    saag_features = saag_structural_features(topology)
    if saag_features:
        structural_dict = merge_structural_dicts(saag_features, structural_dict)
        if substrate == "projection":
            deps = derive_depends_on_edges(topology)
            app_ids = {a["id"] for a in topology.get("applications", [])}
            lib_ids = {lb["id"] for lb in topology.get("libraries", [])}
            allowed = app_ids | lib_ids
            dep_graph = nx.DiGraph()
            for nid in app_ids:
                dep_graph.add_node(nid, type="Application")
            for nid in lib_ids:
                dep_graph.add_node(nid, type="Library")
            for e in deps:
                src, dst = str(e["source"]), str(e["target"])
                if src in allowed and dst in allowed:
                    dep_graph.add_edge(
                        src,
                        dst,
                        weight=float(e.get("weight", 1.0)),
                        qos_weight=float(e.get("qos_weight", 1.0)),
                        type="DEPENDS_ON",
                        dependency_type=e.get("type", "app_to_app"),
                        qos_profile=e.get("qos_profile", {}),
                    )
            if dep_graph.number_of_nodes() > 0:
                nx_graph = dep_graph
    else:
        nx_features = compute_nx_structural_features(nx_graph)
        structural_dict = merge_structural_dicts(nx_features, structural_dict)

    return nx_graph, structural_dict, simulation_dict, rm_dict, gt_source


def mask_qos_in_structural(structural_dict: Dict, keep: Sequence[str] = ()) -> Dict:
    """Return a copy of *structural_dict* with QoS-derived keys zeroed."""
    if not structural_dict:
        return structural_dict
    kept = set(keep)
    for k in keep:
        kept.update(_QOS_KEY_ALIASES.get(k, ()))
    masked: Dict[str, Dict] = {}
    for nid, m in structural_dict.items():
        if not isinstance(m, dict):
            masked[nid] = m
            continue
        cleaned = dict(m)
        for k in _QOS_STRUCTURAL_KEYS:
            if k in cleaned and k not in kept:
                cleaned[k] = 0.0
        masked[nid] = cleaned
    return masked


def mask_qos_in_graph(nx_graph):
    """Return a copy of *nx_graph* with all QoS signals replaced by neutral values."""
    import networkx as nx

    masked = nx.DiGraph()
    masked.add_nodes_from(nx_graph.nodes(data=True))
    for u, v, data in nx_graph.edges(data=True):
        new_data = dict(data)
        if "weight" in new_data:
            new_data["weight"] = 1.0
        if "qos_weight" in new_data:
            new_data["qos_weight"] = 1.0
        for k in _QOS_EDGE_PROFILE_KEYS:
            if k in new_data:
                new_data[k] = 0.0
        masked.add_edge(u, v, **new_data)
    return masked
