"""
reproduce/_corpus.py — shared corpus constants, topology loaders, rankers, and oracle caches
============================================================================================

Shared domain layer for ``reproduce/`` scripts so experiment harnesses do not
import private helpers across one another (`ahp_sensitivity.py`,
`training_free_suite.py`, `referee_round7.py`, `referee_round8.py`,
`independent_oracle_evaluation.py`).
"""
from __future__ import annotations

import heapq
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import networkx as nx
import numpy as np
from scipy.stats import spearmanr

from reproduce._stats import clean_float
from saag.analysis.structural_analyzer import StructuralAnalyzer
from saag.core.graph_io import build_graph_from_json, load_graph
from saag.evaluation.harness_data import ALL_SCENARIOS, find_cache_dir
from saag.evaluation.metrics import compute_inductive_metrics
from saag.prediction.structural_predictor import (
    TopoPredictor,
    TopoQoSPredictor,
    derive_flow_projection,
)
from saag.simulation.fault_injector import FaultInjector

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_DIR = ROOT / "data" / "scenarios"
DATA_BENCHMARKS = ROOT / "data" / "benchmarks"
RESULTS_DIR = ROOT / "results"
LABEL_CACHE = ROOT / "output" / "tf_labels"

IDYN_N30 = RESULTS_DIR / "idyn_scenario_cache_jss12.json"
IDYN_FULL = DATA_BENCHMARKS / "idyn_full_labels_jss12.json"
ICOMP_CACHE = DATA_BENCHMARKS / "icomp_failure_simulator_cache_jss12.json"
ICOMP_SYSTEMS_CACHE = RESULTS_DIR / "icomp_systems_labels_cache.json"

SEEDS = [42, 123, 456, 789, 2024]
NODE_TYPES = ["Application", "Broker", "Library"]

FOLDS: Dict[str, str] = {
    "atm_system": "ATM",
    "av_system": "AV System",
    "enterprise_system": "Enterprise",
    "financial_trading_system": "Financial Trading",
    "healthcare_system": "Healthcare",
    "hub_and_spoke_system": "Enterprise Integration (ESB)",
    "industrial_scada_system": "Industrial SCADA",
    "iot_smart_city_system": "IoT Smart City",
    "logistics_fleet_system": "Logistics Fleet",
    "microservices_system": "Microservices",
    "realtime_gaming_system": "Real-Time Gaming",
    "telecom_ran_system": "Telecom RAN",
}

SYSTEMS: Dict[str, str] = {
    "realworld_autoware_ros2": "Autoware.universe (ROS 2)",
    "realworld_edgex": "EdgeX Foundry",
    "realworld_homeassistant": "Home Assistant",
    "realworld_cloud_microservices": "Online Boutique (pub-sub model)",
    "realworld_trainticket": "Train-Ticket",
}

PUBLISHED_TOPO = {
    "ATM": 0.256, "AV System": 0.468, "Enterprise": 0.431, "Financial Trading": 0.237,
    "Healthcare": 0.077, "Enterprise Integration (ESB)": 0.112, "Industrial SCADA": 0.608,
    "IoT Smart City": 0.251, "Logistics Fleet": 0.576, "Microservices": 0.229,
    "Real-Time Gaming": 0.377, "Telecom RAN": 0.562,
}
PUBLISHED_TOPO_QOS = {
    "ATM": 0.311, "AV System": 0.753, "Enterprise": 0.795, "Financial Trading": 0.586,
    "Healthcare": 0.369, "Enterprise Integration (ESB)": 0.430, "Industrial SCADA": 0.650,
    "IoT Smart City": 0.351, "Logistics Fleet": 0.741, "Microservices": 0.265,
    "Real-Time Gaming": 0.810, "Telecom RAN": 0.576,
}
PUBLISHED_HGT_QOS_CPU = {
    "ATM": 0.523, "AV System": 0.704, "Enterprise": 0.426, "Financial Trading": 0.695,
    "Healthcare": 0.730, "Enterprise Integration (ESB)": 0.548, "Industrial SCADA": 0.684,
    "IoT Smart City": 0.688, "Logistics Fleet": 0.771, "Microservices": 0.475,
    "Real-Time Gaming": 0.789, "Telecom RAN": 0.427,
}
PUBLISHED_HYBRID_HGT_CPU = {
    "ATM": 0.429, "AV System": 0.782, "Enterprise": 0.735, "Financial Trading": 0.754,
    "Healthcare": 0.625, "Enterprise Integration (ESB)": 0.564, "Industrial SCADA": 0.758,
    "IoT Smart City": 0.590, "Logistics Fleet": 0.792, "Microservices": 0.366,
    "Real-Time Gaming": 0.837, "Telecom RAN": 0.648,
}
PUBLISHED_HYBRID_GAT_CPU = {
    "ATM": 0.447, "AV System": 0.793, "Enterprise": 0.768, "Financial Trading": 0.797,
    "Healthcare": 0.686, "Enterprise Integration (ESB)": 0.568, "Industrial SCADA": 0.768,
    "IoT Smart City": 0.654, "Logistics Fleet": 0.806, "Microservices": 0.429,
    "Real-Time Gaming": 0.825, "Telecom RAN": 0.656,
}
PUBLISHED_GAT_QOS_CPU = {
    "ATM": 0.506, "AV System": 0.732, "Enterprise": 0.407, "Financial Trading": 0.713,
    "Healthcare": 0.798, "Enterprise Integration (ESB)": 0.630, "Industrial SCADA": 0.721,
    "IoT Smart City": 0.720, "Logistics Fleet": 0.654, "Microservices": 0.479,
    "Real-Time Gaming": 0.685, "Telecom RAN": 0.574,
}
PUBLISHED_GBM_FEAT = {
    "ATM": 0.304, "AV System": 0.748, "Enterprise": 0.533, "Financial Trading": 0.762,
    "Healthcare": 0.781, "Enterprise Integration (ESB)": 0.539, "Industrial SCADA": 0.856,
    "IoT Smart City": 0.721, "Logistics Fleet": 0.622, "Microservices": 0.427,
    "Real-Time Gaming": 0.710, "Telecom RAN": 0.703,
}

LEARNED = {
    "HGT-QoS": ("output/loso_cpu_hybrid/hgl_qos", 0.622),
    "GAT-QoS": ("output/loso_cpu_hybrid_gat/gl_full_qos16_cap", 0.635),
    "Hybrid-HGT": ("output/loso_cpu_hybrid/hgl_qos_prior", 0.657),
    "Hybrid-GAT": ("output/loso_cpu_hybrid_gat/gl_qos16_prior", 0.683),
    "GAT-P-QoS": ("output/loso_cpu_dependency_graph/gl_proj_qos16_cap", 0.748),
    "HGT-P-QoS": ("output/loso_cpu_dependency_graph/hgl_proj_qos", 0.514),
    "GAT-P+InDeg": ("output/loso_cpu_dependency_graph/gl_proj_qos16_indeg_prior", 0.758),
}

PER_SEED = {
    "HGT-QoS": ("loso_hybrid_cpu.json", "hgl_qos"),
    "Hybrid-HGT": ("loso_hybrid_cpu.json", "hgl_qos_prior"),
    "GAT-QoS": ("loso_hybrid_gat_cpu.json", "gl_full_qos16_cap"),
    "Hybrid-GAT": ("loso_hybrid_gat_cpu.json", "gl_qos16_prior"),
    "GAT-P-QoS": ("loso_dependency_graph_cpu.json", "gl_proj_qos16_cap"),
    "HGT-P-QoS": ("loso_dependency_graph_cpu.json", "hgl_proj_qos"),
    "GAT-P+InDeg": ("loso_dependency_graph_cpu.json", "gl_proj_qos16_indeg_prior"),
    "Topo-QoS": ("loso_hybrid_cpu.json", "topo_qos"),
    "HGT": ("loso_rq2_matched.json", "hgl"),
    "GAT": ("loso_rq2_matched.json", "gl_full_cap"),
}


def find_default_loso_path(results_dir: Path = RESULTS_DIR) -> Path:
    """Locate the highest-versioned ``loso_all_variants*.json`` under *results_dir*."""
    candidates = [
        results_dir / "loso_all_variants_v5.json",
        results_dir / "loso_all_variants_v4.json",
        results_dir / "loso_all_variants_v3.json",
        results_dir / "loso_all_variants_v2.json",
        results_dir / "loso_all_variants.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    found = sorted(results_dir.glob("loso_all_variants*.json"), reverse=True)
    if found:
        return found[0]
    return results_dir / "loso_all_variants_v5.json"


# ── Analyzer-backed full-pipeline topology scoring ───────────────────────────

_STRUCTURAL_CACHE: Dict[Any, Any] = {}


def load_topology(scenario: str) -> Dict[str, Any]:
    """Load cache topology.json if present, else ``data/scenarios/<scenario>.json``."""
    cache_topo = find_cache_dir(scenario) / "topology.json"
    path = cache_topo if cache_topo.exists() else Path("data/scenarios") / f"{scenario}.json"
    return json.loads(path.read_text())


def read_scenario_topology(scenario_id: str) -> Dict[str, Any]:
    """Read ``data/scenarios/<scenario_id>.json`` directly."""
    return json.loads((SCENARIOS_DIR / f"{scenario_id}.json").read_text())


def full_pipeline_structural(topology: Dict[str, Any], layer: str = "system"):
    """Memoised ``StructuralAnalysisResult`` over the full typed graph."""
    from saag.core import models as _models

    key = (
        id(topology),
        layer,
        _models.TOPIC_QOS_WEIGHT_BETA,
        _models.TOPIC_SIZE_WEIGHT_ALPHA,
        _models.TOPIC_FREQ_WEIGHT_PSI,
    )
    if key not in _STRUCTURAL_CACHE:
        from saag.analysis.service import AnalysisService
        from saag.infrastructure.memory_repo import MemoryRepository

        repo = MemoryRepository()
        repo.save_graph(topology, clear=True)
        _STRUCTURAL_CACHE[key] = AnalysisService(repo).analyze_layer(layer).structural
    return _STRUCTURAL_CACHE[key]


def score_with_analyzer(
    topology: Dict[str, Any], analyzer: Any, layer: str = "system"
) -> Dict[str, float]:
    """Composite Q(v) for every component, scored by *analyzer* over the full graph."""
    result = analyzer.analyze(full_pipeline_structural(topology, layer))
    return {
        str(getattr(c, "id", getattr(c, "component_id", ""))): float(c.scores.overall)
        for c in result.components
    }


def score_components_ahp(
    topology: Dict[str, Any], lam: float, layer: str = "system"
) -> Dict[str, float]:
    """Composite Q(v) for every component under AHP shrinkage factor *lam*."""
    from saag.analysis.analyzer import QualityAnalyzer

    return score_with_analyzer(
        topology, QualityAnalyzer(use_ahp=True, ahp_shrinkage=lam), layer
    )


# ── Cached I* labels and closed-form graph rankers ───────────────────────────

def labels_for(
    path: Path, theta: float = 0.2, damp_step: float = 0.15, cache: bool = True
) -> Dict[str, Any]:
    """I*(v) with published settings unless overridden; cached under output/tf_labels/."""
    key = f"{path.stem}__th{theta:.2f}_ds{damp_step:.2f}.json"
    cpath = LABEL_CACHE / key
    if cache and cpath.exists():
        return json.loads(cpath.read_text())
    injector = FaultInjector(
        graph=load_graph(path),
        seeds=SEEDS,
        cascade_depth_limit=0,
        propagation_threshold=theta,
        qos_factor_mode="ladder",
        depth_damp_step=damp_step,
    )
    result = injector.run(node_types=NODE_TYPES)
    out = {
        "impact": {nid: float(r.impact_score) for nid, r in result.records.items()},
        "per_seed": {
            nid: {str(s): float(v) for s, v in r.seed_impact_scores.items()}
            for nid, r in result.records.items()
        },
    }
    if cache:
        LABEL_CACHE.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps(out))
    return out


def flow_projection(topology: Dict[str, Any]) -> nx.DiGraph:
    return derive_flow_projection(topology)


def topo_qos(flow: nx.DiGraph) -> Dict[str, float]:
    return TopoQoSPredictor().predict(flow, {})


def topo_unweighted(flow: nx.DiGraph) -> Dict[str, float]:
    return TopoPredictor().predict(flow, {})


def reach(flow: nx.DiGraph) -> Dict[str, float]:
    n = max(1, flow.number_of_nodes() - 1)
    return {str(v): len(nx.ancestors(flow, v)) / n for v in flow.nodes}


def reach_qos(flow: nx.DiGraph) -> Dict[str, float]:
    """Sum over transitive dependents u of best-path product of qos_weight u→v."""
    rev = flow.reverse(copy=False)
    out: Dict[str, float] = {}
    for v in flow.nodes:
        best = {v: 1.0}
        heap = [(-1.0, v)]
        while heap:
            negp, x = heapq.heappop(heap)
            p = -negp
            if p < best.get(x, 0.0):
                continue
            for y in rev.successors(x):
                w = float(flow[y][x].get("qos_weight", 1.0))
                q = p * max(min(w, 1.0), 1e-6)
                if q > best.get(y, 0.0):
                    best[y] = q
                    heapq.heappush(heap, (-q, y))
        out[str(v)] = float(sum(p for u, p in best.items() if u != v))
    return out


def cdi(flow: nx.DiGraph) -> Dict[str, float]:
    scores = StructuralAnalyzer._compute_continuous_ap_scores(flow)
    return {str(n): float(s.get("cdi", 0.0)) for n, s in scores.items()}


def indeg(flow: nx.DiGraph) -> Dict[str, float]:
    return {str(v): float(d) for v, d in flow.in_degree()}


def degree_raw(topology: Dict[str, Any]) -> Dict[str, float]:
    g = build_graph_from_json(topology)
    return {str(v): float(g.degree(v)) for v in g.nodes}


def pubs_raw(topology: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for r in topology.get("relationships", {}).get("publishes_to", []):
        src = r.get("source") or r.get("application_id") or r.get("from")
        if src:
            out[str(src)] = out.get(str(src), 0.0) + 1.0
    return out


def reach_r1(flow: nx.DiGraph) -> Dict[str, float]:
    r1 = nx.DiGraph()
    r1.add_nodes_from(flow.nodes)
    r1.add_edges_from(
        (u, v)
        for u, v, d in flow.edges(data=True)
        if d.get("dependency_type", "app_to_app") == "app_to_app"
    )
    return reach(r1)


def subscriber_count_raw(topology: Dict[str, Any]) -> Dict[str, float]:
    rels = topology.get("relationships", {})
    subs: Dict[str, set] = {}
    for r in rels.get("subscribes_to", []):
        src = r.get("source") or r.get("application_id") or r.get("from")
        dst = r.get("target") or r.get("topic_id") or r.get("to")
        if src and dst:
            subs.setdefault(str(dst), set()).add(str(src))
    reached: Dict[str, set] = {}
    for r in rels.get("publishes_to", []):
        src = r.get("source") or r.get("application_id") or r.get("from")
        dst = r.get("target") or r.get("topic_id") or r.get("to")
        if src and dst:
            reached.setdefault(str(src), set()).update(subs.get(str(dst), set()) - {str(src)})
    return {v: float(len(u)) for v, u in reached.items()}


def pagerank_raw(topology: Dict[str, Any], reverse: bool = False) -> Dict[str, float]:
    g = nx.DiGraph(build_graph_from_json(topology))
    if reverse:
        g = g.reverse(copy=False)
    return {str(k): float(v) for k, v in nx.pagerank(g, alpha=0.85, weight=None).items()}


def compute_analytic_first_order(topo: Dict[str, Any]) -> Dict[str, float]:
    """Publisher-share-weighted subscriber count: sum_{t in pub(v)} |sub(t)| / |pub(t)|."""
    topic_pubs: Dict[str, set] = {}
    topic_subs: Dict[str, set] = {}
    for r in topo.get("relationships", {}).get("publishes_to", []):
        p, t = str(r.get("from") or r.get("source")), str(r.get("to") or r.get("target"))
        topic_pubs.setdefault(t, set()).add(p)
    for r in topo.get("relationships", {}).get("subscribes_to", []):
        s, t = str(r.get("from") or r.get("source")), str(r.get("to") or r.get("target"))
        topic_subs.setdefault(t, set()).add(s)

    apps = [str(a["id"]) for a in topo.get("applications", [])]
    pred: Dict[str, float] = {}
    for a in apps:
        val = 0.0
        for t, pubs in topic_pubs.items():
            if a in pubs:
                val += len(topic_subs.get(t, set())) / len(pubs)
        pred[a] = val
    return pred


def raw_rankers(topology: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Zero-filled raw & projected training-free rankers across all Applications."""
    flow = flow_projection(topology)
    apps = [str(a["id"]) for a in topology.get("applications", [])]
    raw_map = {
        "InDeg": indeg(flow),
        "Raw2Hop": subscriber_count_raw(topology),
        "Degree-raw": degree_raw(topology),
        "Pubs-raw": pubs_raw(topology),
        "Reach-R1": reach_r1(flow),
        "PR-raw": pagerank_raw(topology),
        "RevPR-raw": pagerank_raw(topology, reverse=True),
        "Topo-QoS": topo_qos(flow),
        "Reach": reach(flow),
        "Analytic-I*": compute_analytic_first_order(topology),
    }
    return {name: {**{a: 0.0 for a in apps}, **scores} for name, scores in raw_map.items()}


def score_application_ranking(
    pred: Dict[str, float], impact: Dict[str, float], graph: nx.DiGraph
) -> Dict[str, Any]:
    """Evaluate *pred* against *impact* on the Application population + active stratum."""
    full = compute_inductive_metrics(pred, impact, graph, population="application")
    apps = [
        n
        for n, d in graph.nodes(data=True)
        if d.get("type") == "Application" and n in impact and n in pred
    ]
    active = [n for n in apps if impact[n] > 0]
    rho_active = None
    if len(active) >= 3:
        a = [pred[n] for n in active]
        b = [impact[n] for n in active]
        if len(set(a)) > 1 and len(set(b)) > 1:
            rho_active = float(spearmanr(a, b).correlation)
    return {
        "rho": clean_float(full.get("spearman_rho")),
        "rho_active": rho_active,
        "overlap_at_k": clean_float(full.get("overlap_at_k")),
        "pr_auc": clean_float(full.get("pr_auc")),
        "n_apps": len(apps),
        "n_active": len(active),
    }


# ── Multi-oracle & saved-prediction loaders ──────────────────────────────────

def graph_apps(graph: nx.Graph) -> List[str]:
    return [str(n) for n, d in graph.nodes(data=True) if d.get("type") == "Application"]


def load_oracles(names: Sequence[str]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Load I*, I_dyn (n=30 sample), and I_comp labels keyed by scenario id."""
    idyn = json.loads(IDYN_N30.read_text())
    icomp = dict(json.loads(ICOMP_CACHE.read_text()))
    if ICOMP_SYSTEMS_CACHE.exists():
        icomp.update(json.loads(ICOMP_SYSTEMS_CACHE.read_text())["labels"])
    return {
        "i_star": {n: labels_for(SCENARIOS_DIR / f"{n}.json")["impact"] for n in names},
        "i_dyn": {n: idyn[n] for n in names if n in idyn},
        "i_comp": {n: icomp[n] for n in names if n in icomp},
    }


def load_idyn_full() -> Dict[str, Dict[str, float]]:
    """Load Amendment 11's exhaustive 5-seed mean I_dyn labels."""
    data = json.loads(IDYN_FULL.read_text())
    return {
        sid: {str(k): float(v) for k, v in lab["mean"].items()}
        for sid, lab in data["labels"].items()
    }


def learned_preds(rel_dir: str) -> Dict[str, Dict[str, float]]:
    """Load seed-averaged inductive_predictions.json from ``ROOT / rel_dir``."""
    raw = json.loads((ROOT / rel_dir / "inductive_predictions.json").read_text())
    return {
        sid: {str(nid): float(v["overall"] if isinstance(v, dict) else v) for nid, v in preds.items()}
        for sid, preds in raw.items()
    }


def per_seed_preds(rel_dir: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Load ``{fold: {seed: {node: overall}}}`` from a sweep's per-seed workspace logs."""
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for fold in sorted((ROOT / rel_dir / "workspace").glob("fold_*")):
        sid = fold.name[len("fold_"):]
        for p in sorted(fold.glob("seed_*/seed_result.json")):
            fs = json.loads(p.read_text())["metrics"]["_full_scores"]
            out.setdefault(sid, {})[p.parent.name] = {
                str(k): float(v["overall"]) for k, v in fs.items()
            }
    return out


def per_seed_rho(artifact: str, variant: str) -> Dict[str, List[float]]:
    """Load ``{fold: [rho per seed, in seed order]}`` from a LOSO sweep artifact."""
    path = RESULTS_DIR / artifact
    if not path.exists():
        path = DATA_BENCHMARKS / artifact
    d = json.loads(path.read_text())["per_variant_results"][variant]
    return {
        f["holdout_id"]: [
            float(s["spearman_rho"])
            for s in sorted(f["seed_metrics"], key=lambda s: s["seed"])
        ]
        for f in d["folds"]
    }


def seed_mean(per_seed: Mapping[str, Sequence[float]]) -> Dict[str, float]:
    return {f: float(np.mean(v)) for f, v in per_seed.items()}
