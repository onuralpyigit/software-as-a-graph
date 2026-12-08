#!/usr/bin/env python3
"""
reproduce/main_table.py — Block C: Main Results Table Harness
======================================================================

Orchestrates the 7×6×5 evaluation matrix behind Table 3 of the paper
(docs/research/jss/draft.md Section 8.1):
  7 scenarios × 6 variants × 5 seeds = 210 evaluation cells
  (140 GNN training runs + 70 closed-form structural baseline computations),
  matching the paper's "210 evaluation cells: 140 trained GNN models and 70
  structural-baseline computations" exactly (see ALL_SCENARIOS / ALL_VARIANTS below).

  Factorial design (2×3: architecture × qos), display names (see
  saag/evaluation/variant_registry.py) with this file's ALL_VARIANTS identifiers
  in parentheses:
    Structural baselines : Topo (topo_baseline) | Topo-QoS (topo_qos)
    Homogeneous (GAT)    : GAT  (gl)            | GAT-QoS  (gl_qos)
    Heterogeneous (HGT)  : HGT  (hgl)           | HGT-QoS  (hgl_qos)

  Note the substrate: this harness runs gl/gl_qos on the DEPENDS_ON projection,
  so they are reported as GAT/GAT-QoS. cli/loso_evaluate.py and
  cli/kfold_evaluate.py run the same two ids on the native graph, where the
  registry reports them as GAT-N/GAT-N-QoS.

For each cell, emits:
  - Spearman ρ (composite), per-node-type ρ, F1, RMSE, NDCG@10
  - Paired Wilcoxon signed-rank p-value (hgl_qos vs each baseline)
  - Bootstrap 95% CI (B=2000)

Output: results/main_table.json + results/main_table.tex (via render_table.py)

Usage
-----
  # Full matrix (≈ 140 GNN training runs, 30-60 min on CPU)
  python reproduce/main_table.py

  # Quick smoke test: 1 scenario, 2 seeds
  python reproduce/main_table.py --scenarios av_system --seeds 42 123

  # Resume from partial results (skips completed cells)
  python reproduce/main_table.py --resume
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Add project root to sys.path for direct execution
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reproduce._provenance import stamp
from saag.evaluation import variant_registry as _registry

logger = logging.getLogger(__name__)

# ── Capability detection ─────────────────────────────────────────────────────
# GNNService.train() accepts a native `qos_enabled` flag so HGT masks edge_attr
# QoS dimensions inside HeteroData; when unavailable, we mask the upstream graph
# and structural metrics before calling train().
try:
    import inspect as _inspect
    from saag.prediction.gnn_service import GNNService as _GNNService_probe
    _NATIVE_QOS_FLAG_AVAILABLE = "qos_enabled" in _inspect.signature(
        _GNNService_probe.train
    ).parameters
    del _GNNService_probe, _inspect
except Exception:
    _NATIVE_QOS_FLAG_AVAILABLE = False

# ── Defaults ──────────────────────────────────────────────────────────────────

ALL_SCENARIOS = [
    "av_system",
    "iot_smart_city_system",
    "financial_trading_system",
    "healthcare_system",
    "hub_and_spoke_system",
    "microservices_system",
    "enterprise_system",
]

ALL_VARIANTS = [
    "topo_baseline",        # Topo: structural baseline (unweighted projection)
    "topo_qos",             # Topo-QoS: structural baseline (QoS-weighted projection)
    "gl",                   # GAT: Homogeneous GAT (unweighted projection)
    "gl_qos",               # GAT-QoS: Homogeneous GAT (QoS-weighted projection)
    "hgl",                  # HGT: Heterogeneous Graph Transformer (unweighted native)
    "hgl_qos",              # HGT-QoS: Heterogeneous Graph Transformer (QoS-embedded native)
]

#: RQ2 substrate-confound control (§7.2/§6.2.substrate): the same homogeneous
#: GAT architecture as GAT/GAT-QoS (build_baseline("homo_unweighted"/"homo_scalar")),
#: but fed the native multigraph (substrate="native", same graph HGT/HGT-QoS see)
#: instead of the Application-Library DEPENDS_ON projection. Node type reaches
#: this model only through its per-type input embedding (input_proj), never
#: through relation-specific message-passing weights — HGTConv's per-relation
#: parameters are what GAT-N still lacks relative to HGT. Isolates "visibility
#: into the full multigraph" from "typed message passing" for the in-distribution
#: table. Not part of ALL_VARIANTS: this is a standalone control, not a seventh
#: column in the canonical 210-cell (7x6x5) matrix.
#: The RQ2 confound controls added after the Section 7.2 audit extend the same
#: idea to the three factors the substrate control does not hold constant:
#: parameter budget, edge-channel width, and message-passing directionality.
#: Their widths come from saag/evaluation/variant_registry.py, not from
#: --hidden, because a matched parameter count is the point of those arms.
CONTROL_VARIANTS = [
    "gl_full",              # GAT-N: Homogeneous GAT (unweighted, native substrate)
    "gl_full_qos",          # GAT-N-QoS: Homogeneous GAT (QoS-weighted, native substrate)
    "gl_full_cap",          # GAT-N-C: capacity-matched GAT-N (h=296)
    "gl_full_qos_cap",      # GAT-N-QoS-C: capacity-matched GAT-N-QoS (h=296)
    "gl_full_qos16_cap",    # GAT-N-QoS16-C: capacity-matched, full 16-D edge channel
    "hgl_qos_uni",          # HGT-QoS-U: HGT-QoS without the reverse pass
    "gl_full_qos16_nfmask", # GAT-QoS-nf: LOSO/zero-shot only; this harness reports it as unknown_variant
    # Amendment 14 controls, LOSO/zero-shot only (reported as unknown_variant here)
    "gl_full_qos16_cap_nodeg",  # GAT-QoS-deg: in-degree and w_in zeroed
    "gl_full_cap_win",          # GAT+w_in: QoS off, w_in kept
    "hgl_win",                  # HGT+w_in: QoS off, w_in kept
    # Amendment 16 control, LOSO/zero-shot only
    "gl_full_qos16_cap_rev",    # GAT-QoS-R: GAT-QoS with every edge also passed in reverse
    "gl_full_qos16_cap_rev_min",  # GAT-QoS-R-min: oracle-aligned features zeroed (Amendment 17)
    "gl_full_qos16_cap_min",      # GAT-QoS-min: oracle-aligned features zeroed (Amendment 17)
    # Amendment 19 controls, LOSO/zero-shot only
    "gin_full_qos16_rev",         # GIN-QoS-R: sum aggregation, every edge also reversed
    "gin_full_qos16_rev_min",     # GIN-QoS-R-min: oracle-aligned features zeroed
    "gin_full_qos16_rev_const",   # GIN-QoS-R-const: every node feature zeroed
    "gl_full_qos16_cap_rev_tie",  # GAT-QoS-R-tie: tie-aware listwise loss
]

DEFAULT_SEEDS = [42, 123, 456, 789, 2024]

#: Fraction of non-zero composite labels below which a simulation cache is
#: considered too sparse to train on. Shared by _is_sparse and the leakage
#: guard in _load_cache_dicts so the check and its error message agree.
_SPARSE_THRESHOLD = 0.20

#: Opt-in to the RM label substitution in _load_cache_dicts. Off by default
#: because the substitution is a label-leakage path; set by --allow-rm-substitution.
ALLOW_RM_SUBSTITUTION = False

RESULTS_DIR = Path("results")
SCENARIOS_DIR = Path("data/scenarios")
LOSO_CACHE_DIR = Path("output/loso_cache")


# ── Per-cell training ─────────────────────────────────────────────────────────

from saag.evaluation import harness_data as _hd
from saag.evaluation import priors as _priors
from saag.prediction.structural_predictor import (
    TopoPredictor,
    TopoQoSPredictor,
    derive_depends_on_edges as _derive_depends_on_edges,
    qos_weighted_betweenness as _qos_weighted_betweenness,
)


def _find_cache_dir(scenario: str) -> Path:
    """Return the best-matching LOSO cache directory for *scenario*."""
    return _hd.find_cache_dir(scenario, default_root=LOSO_CACHE_DIR)


def _safe_rho(rho: Any) -> float:
    """Return *rho* as float, or 0.0 when it is None or NaN."""
    import math
    try:
        v = float(rho)
        return 0.0 if math.isnan(v) else v
    except (TypeError, ValueError):
        return 0.0


def _load_cache_dicts(
    cache_dir: Path,
    graph_nodes: set,
    allow_rm_substitution: Optional[bool] = None,
) -> Tuple[Dict, Dict, Dict, str]:
    """Load and remap structural / simulation / RM dicts from *cache_dir*."""
    allow = ALLOW_RM_SUBSTITUTION if allow_rm_substitution is None else allow_rm_substitution
    return _hd.load_cache_dicts(cache_dir, graph_nodes, allow_rm_substitution=allow)


_saag_structural_features = _hd.saag_structural_features
_compute_rm_from_structural = _hd.compute_rm_from_structural
_compute_nx_structural_features = _hd.compute_nx_structural_features
_merge_structural_dicts = _hd.merge_structural_dicts
_assert_cache_matches_dataset = _hd.assert_cache_matches_dataset
_remap_node_ids = _hd.remap_node_ids
_is_sparse = _hd.is_sparse
_rm_to_sim_format = _hd.rm_to_sim_format
_parse_structural_metrics = _hd.parse_structural_metrics
_parse_failure_impact = _hd.parse_failure_impact
_parse_quality_scores = _hd.parse_quality_scores
_mask_qos_in_structural = _hd.mask_qos_in_structural
_mask_qos_in_structural_metrics = _hd.mask_qos_in_structural
_mask_qos_in_graph = _hd.mask_qos_in_graph
_compute_topo_baseline_scores = _priors.compute_topo_baseline_scores
with_ap = _priors.with_ap
_rank_normalise = _priors.rank_normalise


def _load_scenario_data(
    scenario: str, substrate: str = "projection", cache_dir: Optional[Path] = None
) -> Tuple[Any, Dict, Dict, Dict, str]:
    """Load graph + structural/simulation/RM data for *scenario*."""
    return _hd.load_scenario_data(
        scenario,
        substrate=substrate,
        cache_dir=cache_dir,
        default_cache_root=LOSO_CACHE_DIR,
        scenarios_dir=SCENARIOS_DIR,
        allow_rm_substitution=ALLOW_RM_SUBSTITUTION,
    )


def topo_qos_prior(scenario: str, cache_dir: Optional[Path] = None) -> Dict[str, float]:
    return _priors.topo_qos_prior(scenario, cache_dir=cache_dir, default_cache_root=LOSO_CACHE_DIR)


def topo_qos_ap_prior(scenario: str, cache_dir: Optional[Path] = None) -> Dict[str, float]:
    return _priors.topo_qos_ap_prior(scenario, cache_dir=cache_dir, default_cache_root=LOSO_CACHE_DIR)


def rate_idyn_prior(scenario: str, cache_dir: Optional[Path] = None) -> Dict[str, float]:
    return _priors.rate_idyn_prior(scenario, cache_dir=cache_dir, default_cache_root=LOSO_CACHE_DIR)


def rate_inputs(
    scenario: str, cache_dir: Optional[Path] = None,
) -> Tuple[Dict[str, float], Dict[Tuple[str, str], float]]:
    return _priors.rate_inputs(scenario, cache_dir=cache_dir, default_cache_root=LOSO_CACHE_DIR)


def indeg_prior(scenario: str, cache_dir: Optional[Path] = None) -> Dict[str, float]:
    return _priors.indeg_prior(scenario, cache_dir=cache_dir, default_cache_root=LOSO_CACHE_DIR)


def _get_per_type_rho(keys, y_pred, y_true, nx_graph):
    """Deprecated. Superseded by ``saag.evaluation.metrics``' stratified ρ.

    Retained only so any out-of-tree caller keeps importing. It reported ``0.0``
    for constant and unlabelled strata, which is what filled Table 5 with zeros
    for Topic/Node/Library; the shared implementation reports those as
    ``"undefined"`` instead.
    """
    import warnings
    warnings.warn(
        "_get_per_type_rho is superseded by saag.evaluation.metrics; "
        "it conflates 'undefined' with 0.0",
        DeprecationWarning, stacklevel=2,
    )
    from saag.evaluation.metrics import _per_type_rho
    pred = {k: float(y_pred[i, 0]) for i, k in enumerate(keys)}
    true = {k: float(y_true[i, 0]) for i, k in enumerate(keys)}
    return _per_type_rho(keys, pred, true, nx_graph)


def _predict_all_nodes(model, data, conv, device) -> Dict[str, float]:
    """Full-graph forward pass → ``{node_id: composite_score}``.

    Scoring the *whole* node population is what makes a learned variant
    comparable to the training-free structural baselines, which have always been
    scored on every node. ``trainer.evaluate`` instead scores the 20% test split
    via ``get_inductive_subgraph``; comparing that against a full-population
    baseline compares two different samples, not two estimators.
    """
    import torch

    model.eval()
    data_dev = data.to(device)
    with torch.no_grad():
        x_dict = {nt: data_dev[nt].x for nt in data_dev.node_types if hasattr(data_dev[nt], "x")}
        ei_dict = {rel: data_dev[rel].edge_index for rel in data_dev.edge_types}
        ea_dict = {rel: data_dev[rel].edge_attr for rel in data_dev.edge_types
                   if hasattr(data_dev[rel], "edge_attr")}
        if getattr(model, "predict_edges", False):
            preds, _ = model(x_dict, ei_dict, ea_dict)
        else:
            preds = model(x_dict, ei_dict, ea_dict)

    scores: Dict[str, float] = {}
    for node_type, tensor in preds.items():
        names = (conv.node_id_map or {}).get(node_type)
        if not names:
            continue
        arr = tensor.detach().cpu().numpy()
        for i, name in enumerate(names):
            if i < arr.shape[0]:
                scores[str(name)] = float(arr[i, 0])
    return scores


def _score_cell(
    scenario: str,
    variant: str,
    seed: int,
    pred_scores: Dict[str, float],
    simulation_dict: Dict[str, Dict],
    nx_graph,
    gt_source: str,
    use_qos: bool,
    runtime_s: float,
    eval_population: str,
    eval_keys: Optional[List[str]] = None,
    label_stability: Optional[Dict[str, Any]] = None,
    test_split_ids: Optional[Iterable[str]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Score one cell through the single shared metric contract.

    Every variant — structural baseline or GNN — reaches the reported numbers
    through this function on an identical ``eval_keys`` set, so a Table 3 row is
    a comparison of estimators rather than of evaluation conventions.

    Two columns are emitted and both are kept:

    ``spearman_rho`` / the top-level metrics are the **held-out** figures, over
    ``eval_keys ∩ test_split_ids``. This is the headline number because a
    full-population score flatters a trained model — it includes the nodes it
    was fitted on — while leaving the training-free baselines unchanged, which
    is the same category of unfair comparison this refactor exists to remove.

    ``full_population`` carries the transductive figures over all of
    ``eval_keys``. For the untrained baselines the two are the same measurement
    on different sample sizes; for the GNNs the gap is the fitting advantage.
    """
    from saag.evaluation.metrics import compute_inductive_metrics

    true_impact = {k: float(v.get("composite", 0.0)) for k, v in simulation_dict.items()}

    # A pinned key set is only meaningful if this variant actually scored every
    # node in it. A variant whose substrate omits a node type cannot be compared
    # on a population that includes it; surface that instead of quietly
    # shrinking the sample back to a per-variant subset.
    if eval_keys is not None:
        missing = sorted(set(eval_keys) - set(pred_scores))
        if missing:
            return {
                "scenario": scenario, "variant": variant, "seed": seed,
                "error": "incomplete_coverage",
                "eval_population": eval_population,
                "n_missing": len(missing),
                "missing_sample": missing[:5],
            }

    full = compute_inductive_metrics(
        pred_scores, true_impact, nx_graph,
        population=eval_population,
        eval_keys=eval_keys,
        label_stability=label_stability,
    )

    held_out = sorted(set(map(str, test_split_ids or ())) & set(eval_keys or ()))
    if len(held_out) >= 3:
        metrics = compute_inductive_metrics(
            pred_scores, true_impact, nx_graph,
            population=eval_population, eval_keys=held_out,
            label_stability=label_stability,
        )
        scored_on = "held_out"
    else:
        # Too small a held-out sample for a meaningful rank correlation; fall
        # back to the full population and say so rather than emit a figure whose
        # basis differs silently from its neighbours in the table.
        metrics = full
        scored_on = "full_population"

    cell: Dict[str, Any] = {
        "scenario": scenario,
        "variant": variant,
        "seed": seed,
        "scored_on": scored_on,
        "spearman_rho": _round(metrics.get("spearman_rho")),
        "f1_score": _round(metrics.get("f1_at_k")),
        "precision": _round(metrics.get("precision_at_k")),
        "recall": _round(metrics.get("recall_at_k")),
        "overlap_at_k": _round(metrics.get("overlap_at_k")),
        "precision_at_tau": _round(metrics.get("precision_at_tau")),
        "recall_at_tau": _round(metrics.get("recall_at_tau")),
        "f1_at_tau": _round(metrics.get("f1_at_tau")),
        # Same relative cut on both vectors — the only P/R pair whose divergence
        # is attributable to the ranking rather than to the two set sizes.
        "precision_at_threshold": _round(metrics.get("precision_at_threshold")),
        "recall_at_threshold": _round(metrics.get("recall_at_threshold")),
        "f1_at_threshold": _round(metrics.get("f1_at_threshold")),
        "f1_max": _round(metrics.get("f1_max")),
        "f1_all_positive": _round(metrics.get("f1_all_positive")),
        "n_pred_critical": metrics.get("n_pred_critical"),
        "pr_auc": _round(metrics.get("pr_auc")),
        "n_true_critical": metrics.get("n_true_critical"),
        "rmse": _round(metrics.get("rmse")),
        "mae": _round(metrics.get("mae")),
        "rmse_scaled": _round(metrics.get("rmse_scaled")),
        "mae_scaled": _round(metrics.get("mae_scaled")),
        "label_scale_max": _round(metrics.get("label_scale_max")),
        "ndcg_10": _round(metrics.get("ndcg_10")),
        "per_node_type": metrics.get("per_type_rho", {}),
        # Stratified figures the metric contract already computes. Kept because
        # every pooled number above is a candidate for Simpson's paradox and the
        # strata are the only way to see it: rho_positive is the same
        # correlation restricted to components whose failure reaches anyone
        # (I*(v) is heavily zero-inflated, so the pooled rho partly rewards
        # separating inert from active rather than ordering the active ones),
        # and per_qos_tier_rho is the same split along the QoS axis the
        # QoS-weighted variants are argued on.
        "spearman_rho_positive": _round(metrics.get("spearman_rho_positive")),
        "n_positive": metrics.get("n_positive"),
        "per_qos_tier_rho": metrics.get("per_qos_tier_rho", {}),
        # The (prediction, label) pairs behind every figure in this cell, so a
        # stratification nobody thought of at run time can be checked against a
        # published table without re-training 360 models. Held-out set only;
        # a few hundred KB across the matrix.
        "eval_points": [
            {
                "id": nid,
                "type": (nx_graph.nodes[nid].get("type") if nid in nx_graph else None),
                # Six digits, not the table's four: these are re-ranked
                # downstream and 4 dp invents ties in the long near-zero tail.
                "pred": _round(float(pred_scores[nid]), 6),
                "true": _round(float(true_impact[nid]), 6),
            }
            for nid in (held_out if scored_on == "held_out" else sorted(eval_keys or ()))
        ],
        "eval_population": eval_population,
        "n_predicted": metrics.get("n_predicted"),
        "n_labeled": metrics.get("n_labeled"),
        "n_evaluated": metrics.get("n_evaluated"),
        "label_stability": metrics.get("label_stability", {}),
        "runtime_s": round(runtime_s, 2),
        "gt_source": gt_source,
        "gt_engine": "FaultInjector",
        "qos_enabled": use_qos,
    }

    cell["full_population"] = {
        "spearman_rho": _round(full.get("spearman_rho")),
        "overlap_at_k": _round(full.get("overlap_at_k")),
        "pr_auc": _round(full.get("pr_auc")),
        "ndcg_10": _round(full.get("ndcg_10")),
        "per_node_type": full.get("per_type_rho", {}),
        "n_evaluated": full.get("n_evaluated"),
    }

    if extra:
        cell.update(extra)
    return cell


def _round(value, ndigits: int = 4):
    """Round, preserving ``None``/``"undefined"``/NaN rather than coercing to 0.0."""
    import math
    if value is None or isinstance(value, str):
        return value
    try:
        if math.isnan(float(value)):
            return None
    except (TypeError, ValueError):
        return value
    return round(float(value), ndigits)


_EVAL_KEY_CACHE: Dict[Tuple[str, str], List[str]] = {}


def resolve_cell_eval_keys(scenario: str, eval_population: str) -> List[str]:
    """The node ids every variant of *scenario* is scored on.

    Derived from the **native** graph and the simulation labels only — never
    from a variant's substrate or its predictions — so `topo_qos` and `hgl_qos`
    are guaranteed to be measured on the same sample. Without this, the
    projection-substrate variants (App+Lib) and the native-substrate variants
    (all five types) silently scored different populations, which is what made
    the published Table 3 a comparison of conventions rather than of models.
    """
    from saag.evaluation.metrics import resolve_eval_keys

    cache_key = (scenario, eval_population)
    if cache_key in _EVAL_KEY_CACHE:
        return _EVAL_KEY_CACHE[cache_key]

    nx_graph, _, simulation_dict, _, _ = _load_scenario_data(scenario, substrate="native")
    true_impact = {k: float(v.get("composite", 0.0)) for k, v in simulation_dict.items()}
    # Every labelled node is a legitimate prediction target; the population
    # filter (not the label value) decides membership.
    keys = resolve_eval_keys(true_impact, true_impact, nx_graph, eval_population)
    _EVAL_KEY_CACHE[cache_key] = keys
    return keys


def resolve_cell_split(
    scenario: str,
    eval_population: str,
    seed: int,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> Dict[str, List[str]]:
    """One train/val/test partition of the evaluation population, shared by all variants.

    Pinned by node id and derived only from ``(scenario, eval_population, seed)``,
    so every trained variant in a cell learns from the same nodes and is scored
    on the same held-out nodes. The untrained structural baselines are scored on
    that same test set, which is what finally makes the Table 3 row a comparison
    of estimators on one sample.
    """
    import numpy as np

    keys = list(resolve_cell_eval_keys(scenario, eval_population))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))
    n_train = int(round(len(keys) * train_ratio))
    n_val = int(round(len(keys) * val_ratio))
    shuffled = [keys[i] for i in order]
    return {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train:n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val:]),
    }


def _load_label_stability(scenario: str) -> Dict[str, Any]:
    """Read the labeler's self-agreement block, so ρ can be read against its ceiling."""
    cache_dir = _find_cache_dir(scenario)
    for name in ("failure_impact.json", "impact_scores.json"):
        path = cache_dir / name
        if path.exists():
            try:
                raw = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(raw, dict) and raw.get("label_stability"):
                return raw["label_stability"]
    return {}


def _train_cell(
    scenario: str,
    variant: str,
    seed: int,
    hidden: int = 64,
    num_heads: int = 4,
    num_layers: int = 3,
    dropout: float = 0.2,
    num_epochs: int = 200,
    patience: int = 30,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    auto_layers: bool = True,
    eval_population: str = "application",
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """Train one cell of the 7×6×5 matrix and return metrics dict.

    Every branch produces a ``{node_id: composite_score}`` dict over the full
    node population and hands it to :func:`_score_cell`; no branch computes its
    own metrics. That is what keeps the six variants like-for-like.
    """
    import torch
    import numpy as np
    from saag.prediction.data_preparation import (
        apply_external_splits, networkx_to_hetero_data, create_node_splits,
    )
    from saag.prediction.trainer import GNNTrainer, evaluate

    torch.manual_seed(seed)
    np.random.seed(seed)

    # Decouple substrate per variant. gl_full/gl_full_qos are the RQ2 control:
    # same architecture as gl/gl_qos, native substrate like hgl/hgl_qos.
    substrate = "native" if variant in (
        "hgl", "hgl_qos", "hgl_qos_uni",
        "gl_full", "gl_full_qos", "gl_full_cap", "gl_full_qos_cap", "gl_full_qos16_cap",
    ) else "projection"
    nx_graph, structural_dict, simulation_dict, rm_dict, gt_source = _load_scenario_data(scenario, substrate=substrate)

    if nx_graph.number_of_nodes() == 0:
        return {"error": "empty_graph"}

    n_nodes = nx_graph.number_of_nodes()
    if auto_layers:
        effective_layers = 1 if n_nodes <= 200 else (2 if n_nodes <= 500 else num_layers)
        if effective_layers != num_layers:
            logging.getLogger(__name__).info(
                "[auto-layers] %s: n_nodes=%d -> downgrading layers %d -> %d "
                "(disable with --no-auto-layers)",
                scenario, n_nodes, num_layers, effective_layers,
            )
    else:
        effective_layers = num_layers
    start = time.time()

    eval_keys = resolve_cell_eval_keys(scenario, eval_population)
    splits = resolve_cell_split(scenario, eval_population, seed, train_ratio, val_ratio)
    label_stability = _load_label_stability(scenario)
    score_common = dict(
        scenario=scenario, variant=variant, seed=seed,
        simulation_dict=simulation_dict, nx_graph=nx_graph,
        gt_source=gt_source, eval_population=eval_population,
        eval_keys=eval_keys, label_stability=label_stability,
        test_split_ids=splits["test"],
    )

    if variant in ("topo_baseline", "topo_qos"):
        use_qos = (variant == "topo_qos")
        struct_pred = _compute_topo_baseline_scores(
            nx_graph, structural_dict, use_qos=use_qos
        )
        if struct_pred is None:
            return {"scenario": scenario, "variant": variant, "seed": seed,
                    "error": "no_structural_signal"}

        return _score_cell(
            pred_scores={str(k): float(v) for k, v in struct_pred.items()},
            use_qos=use_qos,
            runtime_s=time.time() - start,
            extra={"trained": False},
            **score_common,
        )

    elif variant == "rasse_2025":
        # Full IEEE RASSE 2025 approach (RM scores)
        return _score_cell(
            pred_scores={str(k): float(v.get("overall", 0.0)) for k, v in rm_dict.items()},
            use_qos=False,
            runtime_s=time.time() - start,
            extra={"trained": False},
            **score_common,
        )

    elif variant in ("gl", "gl_qos", "gl_full", "gl_full_qos", "gl_full_cap", "gl_full_qos_cap", "gl_full_qos16_cap"):
        from saag.prediction.models.baselines import build_baseline
        start = time.time()

        # gl/gl_full are homogeneous unweighted; gl_qos/gl_full_qos are homogeneous
        # QoS-weighted. The "_full" pair differs only in substrate (native, set
        # above), not in architecture -- see CONTROL_VARIANTS docstring.
        use_qos = _registry.edge_dim(variant) is not None
        if use_qos:
            train_graph = nx_graph
            train_sm    = structural_dict
        else:
            train_graph = _mask_qos_in_graph(nx_graph)
            train_sm    = _mask_qos_in_structural(structural_dict)

        conv = networkx_to_hetero_data(train_graph, train_sm, simulation_dict, rm_dict, qos_enabled=use_qos)
        data = conv.hetero_data
        # Pinned split: identical train/test nodes for every variant in this cell.
        apply_external_splits(data, conv, splits)
        # NOTE: intentionally pinned to 1e-3 (not args.lr) — this value produced the
        # currently-published Table 3/4 numbers for the GAT/GAT-QoS baselines. Do not
        # make this configurable without a documented rerun of those tables.
        effective_lr = 1e-3
        effective_patience = max(patience, 60)
        target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Registry-resolved; identity for every variant the manuscript reports.
        edge_dim = _registry.edge_dim(variant)
        baseline_name = "homo_unweighted" if edge_dim is None else "homo_scalar"
        model = build_baseline(baseline_name, edge_dim=edge_dim,
                               hidden_channels=_registry.hidden_for(variant, hidden),
                               num_heads=num_heads,
                               num_layers=effective_layers, dropout=dropout)
        model.to(target_device)
        ckpt_dir = f"output/gnn_checkpoints/{scenario}_{variant}_s{seed}"
        trainer = GNNTrainer(model=model, checkpoint_dir=ckpt_dir, lr=effective_lr,
                             num_epochs=num_epochs, patience=effective_patience)
        trainer.train(data)

        pred_scores = _predict_all_nodes(model, data, conv, target_device)
        return _score_cell(
            pred_scores=pred_scores,
            use_qos=use_qos,
            runtime_s=time.time() - start,
            extra={"trained": True},
            **score_common,
        )

    elif variant in ("hgl", "hgl_qos", "hgl_qos_uni"):
        # hgl (HGT): HGT with QoS dimensions masked (unweighted native).
        # hgl_qos (HGT-QoS): full QoS-aware HGT (QoS native).
        from saag.prediction.gnn_service import GNNService

        use_qos = variant in ("hgl_qos", "hgl_qos_uni")

        if use_qos:
            train_graph = nx_graph
            train_sm    = structural_dict
        else:
            train_graph = _mask_qos_in_graph(nx_graph)
            train_sm    = _mask_qos_in_structural(structural_dict)

        start = time.time()
        target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        svc = GNNService(
            hidden_channels=hidden,
            num_heads=num_heads,
            num_layers=effective_layers,
            dropout=dropout,
            predict_edges=False,
            device=target_device,
            checkpoint_dir=f"output/gnn_checkpoints/{scenario}_{variant}_s{seed}",
            use_bidirectional=_registry.bidirectional_for(variant),
        )

        train_kwargs: Dict[str, Any] = dict(
            graph=train_graph,
            structural_metrics=train_sm,
            simulation_results=simulation_dict,
            rm_scores=rm_dict,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            num_epochs=num_epochs,
            # NOTE: intentionally pinned to 1e-3 — this value produced the currently-
            # published Table 3/4 numbers for HGT/HGT-QoS. Do not make this configurable
            # without a documented rerun of those tables.
            lr=1e-3,
            patience=patience,
            seeds=[seed],
            mode="gnn",
            qos_enabled=use_qos,
            node_splits=splits,
        )

        result = svc.train(**train_kwargs)

        # GNNService already runs a full-graph forward pass and keys the output
        # by node name, so no separate inference step is needed here.
        pred_scores = {
            str(name): float(score.composite_score)
            for name, score in (result.node_scores or {}).items()
        }
        if not pred_scores:
            return {"scenario": scenario, "variant": variant, "seed": seed,
                    "error": "no_predictions"}

        return _score_cell(
            pred_scores=pred_scores,
            use_qos=use_qos,
            runtime_s=time.time() - start,
            extra={"trained": True},
            **score_common,
        )

    else:
        return {"scenario": scenario, "variant": variant, "seed": seed,
                "error": f"unknown_variant:{variant}"}


# ── Statistics helpers ─────────────────────────────────────────────────────────

def _bootstrap_ci(values: List[float], stat_fn=None, B: int = 2000, alpha: float = 0.05):
    """Bootstrap confidence interval for stat_fn(values). Default: mean."""
    import numpy as np
    if not values:
        return float("nan"), float("nan")
    stat_fn = stat_fn or np.mean
    arr = np.array(values)
    boot = np.array([stat_fn(np.random.choice(arr, len(arr), replace=True)) for _ in range(B)])
    lo = np.percentile(boot, 100 * alpha / 2)
    hi = np.percentile(boot, 100 * (1 - alpha / 2))
    return float(lo), float(hi)


def _wilcoxon_p(a: List[float], b: List[float]) -> float:
    """Two-sided Wilcoxon signed-rank test p-value."""
    from scipy.stats import wilcoxon
    import numpy as np
    if len(a) < 2 or len(a) != len(b):
        return float("nan")
    try:
        _, p = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        return float(p)
    except Exception:
        return float("nan")


def _aggregate_cells(cells: List[Dict]) -> Dict:
    """Aggregate seed-level cells into mean ± CI and Wilcoxon p-values."""
    import numpy as np

    by_sv: Dict[Tuple[str, str], List[Dict]] = {}
    for c in cells:
        if "error" in c:
            continue
        k = (c["scenario"], c["variant"])
        by_sv.setdefault(k, []).append(c)

    def _defined(cs_, key):
        """Values that are actually numbers. ``None`` means the statistic was
        undefined for that seed; averaging it in as 0.0 would invent evidence."""
        out = []
        for c in cs_:
            v = c.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not np.isnan(v):
                out.append(float(v))
        return out

    aggregate = {}
    for (sc, var), cs in by_sv.items():
        rhos = _defined(cs, "spearman_rho")
        f1s = _defined(cs, "f1_score")
        precs = _defined(cs, "precision")
        recs = _defined(cs, "recall")
        accs = _defined(cs, "accuracy")
        rmses = _defined(cs, "rmse")
        maes = _defined(cs, "mae")
        ndcgs = _defined(cs, "ndcg_10")
        pr_aucs = _defined(cs, "pr_auc")
        f1_taus = _defined(cs, "f1_at_tau")
        prec_thrs = _defined(cs, "precision_at_threshold")
        rec_thrs = _defined(cs, "recall_at_threshold")
        f1_thrs = _defined(cs, "f1_at_threshold")
        f1_maxes = _defined(cs, "f1_max")
        f1_trivials = _defined(cs, "f1_all_positive")

        mean_r = float(np.mean(rhos)) if rhos else float("nan")
        lo, hi = _bootstrap_ci(rhos)
        gt_source = cs[0].get("gt_source", "Sim") if cs else "Sim"

        # Per-node-type: average only the seeds where the stratum was defined,
        # and keep the undefined count so a mostly-undefined stratum is visible
        # rather than being represented by whichever seed happened to work.
        pnt_aggr: Dict[str, List[float]] = {}
        pnt_undef: Dict[str, int] = {}
        pnt_n: Dict[str, int] = {}
        for c in cs:
            for nt, val in (c.get("per_node_type") or {}).items():
                rho_v = val.get("rho") if isinstance(val, dict) else val
                pnt_n[nt] = (val or {}).get("n", 0) if isinstance(val, dict) else 0
                if isinstance(rho_v, (int, float)) and not np.isnan(rho_v):
                    pnt_aggr.setdefault(nt, []).append(float(rho_v))
                else:
                    pnt_undef[nt] = pnt_undef.get(nt, 0) + 1

        mean_pnt: Dict[str, Any] = {}
        for nt in sorted(set(pnt_aggr) | set(pnt_undef)):
            vals = pnt_aggr.get(nt, [])
            mean_pnt[nt] = {
                "rho": round(float(np.mean(vals)), 4) if vals else "undefined",
                "n_nodes": pnt_n.get(nt, 0),
                "n_seeds_defined": len(vals),
                "n_seeds_undefined": pnt_undef.get(nt, 0),
            }

        # Calibration policy: propagate the mode across seeds.
        # Mixed policies inside one (scenario, variant) group is a bug.
        from collections import Counter as _Counter
        cal_labels = [c.get("calibration", "rank_matched") for c in cs]
        cal_uniq = set(cal_labels)
        if len(cal_uniq) > 1:
            logger.warning("Mixed calibration policies in %s|%s: %s", sc, var, cal_uniq)
        cal_mode = _Counter(cal_labels).most_common(1)[0][0]

        def _m(vals):
            return round(float(np.mean(vals)), 4) if vals else None

        full_rhos = [
            c["full_population"]["spearman_rho"]
            for c in cs
            if isinstance(c.get("full_population", {}).get("spearman_rho"), (int, float))
        ]
        stability = next((c.get("label_stability") for c in cs if c.get("label_stability")), {})

        aggregate[(sc, var)] = {
            "mean_rho":       _m(rhos),
            "mean_f1":        _m(f1s),
            "mean_precision": _m(precs),
            "mean_recall":    _m(recs),
            "mean_accuracy":  _m(accs),
            "mean_rmse":      _m(rmses),
            "mean_mae":       _m(maes),
            "mean_ndcg_10":   _m(ndcgs),
            "mean_pr_auc":    _m(pr_aucs),
            # mean_f1 above is overlap@K (precision == recall == f1 by
            # construction); these are the identification metrics that can
            # actually separate the two.
            "mean_f1_at_tau":            _m(f1_taus),
            "mean_precision_at_threshold": _m(prec_thrs),
            "mean_recall_at_threshold":  _m(rec_thrs),
            "mean_f1_at_threshold":      _m(f1_thrs),
            "mean_f1_max":               _m(f1_maxes),
            "mean_f1_all_positive":      _m(f1_trivials),
            "ci_lo":          round(lo, 4) if not np.isnan(lo) else None,
            "ci_hi":          round(hi, 4) if not np.isnan(hi) else None,
            "gt_source":      gt_source,
            "gt_engine":      cs[0].get("gt_engine", "FaultInjector") if cs else "FaultInjector",
            "eval_population": cs[0].get("eval_population") if cs else None,
            # Size of the oracle's critical set. Fixed by the labels, so it is
            # the same for every variant, but F1 is unreadable without it: a
            # #crit far from K is what caps precision_at_tau/recall_at_tau.
            "n_true_critical": cs[0].get("n_true_critical") if cs else None,
            "scored_on":      cs[0].get("scored_on") if cs else None,
            "n_evaluated":    cs[0].get("n_evaluated") if cs else None,
            "per_node_type":  mean_pnt,
            # Transductive reference: the same predictor over every node in the
            # population, including the ones a trained variant was fitted on.
            "mean_rho_full_population": _m(full_rhos),
            # Ceiling no method can exceed — the labeler's agreement with itself.
            "label_stability": stability,
            "n_seeds":        len(cs),
            "n_seeds_defined_rho": len(rhos),
            "rhos":           rhos,
            "calibration":    cal_mode,
            "n_needs_recalibration": sum(1 for c in cs if c.get("needs_recalibration")),
        }

    # Per-scenario Wilcoxon p-values (hgl_qos vs each baseline)
    scenarios = sorted({sc for sc, _ in aggregate})
    for sc in scenarios:
        ref_cells = [(sc, "hgl_qos")]
        ref_rhos = aggregate.get(ref_cells[0], {}).get("rhos", [])
        for var in ALL_VARIANTS:
            if var == "hgl_qos":
                continue
            base_rhos = aggregate.get((sc, var), {}).get("rhos", [])
            p = _wilcoxon_p(ref_rhos, base_rhos)
            if (sc, var) in aggregate:
                aggregate[(sc, var)]["wilcoxon_p_vs_hetero"] = round(p, 4)

    # ── Factorial contrasts (2×3: architecture × qos) ─────────────────────────
    # For each scenario, compute the QoS contribution Δρ_QoS holding
    # architecture fixed, and the heterogeneity contribution Δρ_Hetero
    # holding QoS fixed.  Paired Wilcoxon p over the 5 seeds.

    QOS_PAIRS = [
        ("structural", "topo_baseline", "topo_qos"),
        ("homo",       "gl",            "gl_qos"),
        ("hetero",     "hgl",           "hgl_qos"),
    ]
    HETERO_PAIRS = [
        ("qos_off", "gl",      "hgl"),
        ("qos_on",  "gl_qos",  "hgl_qos"),
    ]

    contrasts: Dict[str, Dict] = {}
    for sc in scenarios:
        sc_block: Dict[str, Dict] = {}

        # Δρ_QoS at each architecture level
        for arch, off_var, on_var in QOS_PAIRS:
            r_off = aggregate.get((sc, off_var), {}).get("rhos", [])
            r_on  = aggregate.get((sc, on_var),  {}).get("rhos", [])
            if r_off and r_on and len(r_off) == len(r_on):
                d_mean = float(np.mean(r_on) - np.mean(r_off))
                d_lo, d_hi = _bootstrap_ci(
                    [a - b for a, b in zip(r_on, r_off)]
                )
                sc_block[f"delta_qos_{arch}"] = {
                    "mean_delta": round(d_mean, 4),
                    "ci_lo": round(d_lo, 4),
                    "ci_hi": round(d_hi, 4),
                    "wilcoxon_p": round(_wilcoxon_p(r_on, r_off), 4),
                }

        # Δρ_Hetero at each QoS level
        for qstate, homo_var, het_var in HETERO_PAIRS:
            r_h = aggregate.get((sc, homo_var), {}).get("rhos", [])
            r_t = aggregate.get((sc, het_var),  {}).get("rhos", [])
            if r_h and r_t and len(r_h) == len(r_t):
                d_mean = float(np.mean(r_t) - np.mean(r_h))
                d_lo, d_hi = _bootstrap_ci(
                    [a - b for a, b in zip(r_t, r_h)]
                )
                sc_block[f"delta_hetero_{qstate}"] = {
                    "mean_delta": round(d_mean, 4),
                    "ci_lo": round(d_lo, 4),
                    "ci_hi": round(d_hi, 4),
                    "wilcoxon_p": round(_wilcoxon_p(r_t, r_h), 4),
                }

        # Interaction effect: (Δρ_QoS | hetero) − (Δρ_QoS | homo)
        r_hgl   = aggregate.get((sc, "hgl"),     {}).get("rhos", [])
        r_qhgl  = aggregate.get((sc, "hgl_qos"), {}).get("rhos", [])
        r_homou = aggregate.get((sc, "gl"),      {}).get("rhos", [])
        r_homos = aggregate.get((sc, "gl_qos"),  {}).get("rhos", [])
        if all([r_hgl, r_qhgl, r_homou, r_homos]) and len({len(r_hgl), len(r_qhgl),
                                                            len(r_homou), len(r_homos)}) == 1:
            hetero_gain = [a - b for a, b in zip(r_qhgl, r_hgl)]
            homo_gain   = [a - b for a, b in zip(r_homos, r_homou)]
            interaction = [h - m for h, m in zip(hetero_gain, homo_gain)]
            i_lo, i_hi = _bootstrap_ci(interaction)
            sc_block["interaction_qos_x_hetero"] = {
                "mean": round(float(np.mean(interaction)), 4),
                "ci_lo": round(i_lo, 4),
                "ci_hi": round(i_hi, 4),
                "wilcoxon_p": round(_wilcoxon_p(hetero_gain, homo_gain), 4),
            }

        if sc_block:
            contrasts[sc] = sc_block

    # Attach contrasts under a top-level string key so JSON serialization works.
    # The renderer skips keys starting with "_" when enumerating scenarios.
    aggregate["_factorial_contrasts"] = contrasts

    return aggregate


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Software-as-a-Graph / JSS main table evaluation harness (Block C).")
    p.add_argument("--scenarios", nargs="+", default=None,
                   help=f"Scenarios to run (default: all {len(ALL_SCENARIOS)})")
    p.add_argument("--variants", nargs="+", default=None, choices=ALL_VARIANTS + CONTROL_VARIANTS,
                   help="Variants to include (default: all 6; add gl_full/gl_full_qos "
                        "for the RQ2 substrate-confound control)")
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help=f"Seeds to use (default: {DEFAULT_SEEDS})")
    p.add_argument("--epochs", type=int, default=200, help="Training epochs per run (default: 200)")
    p.add_argument("--patience", type=int, default=30, help="Early stopping patience (default: 30)")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument(
        "--auto-layers", dest="auto_layers", action="store_true", default=True,
        help="Auto-downgrade --layers for small/medium scenarios (n_nodes<=200 -> 1 layer, "
             "<=500 -> 2 layers) to reduce overfitting risk. Default: on.",
    )
    p.add_argument(
        "--no-auto-layers", dest="auto_layers", action="store_false",
        help="Disable the layer-count auto-downgrade; always use --layers as given.",
    )
    p.add_argument(
        "--eval-population", default="application",
        choices=["application", "app_lib", "labeled"],
        help="Node population every variant is scored on. 'application' (default) matches "
             "the thesis claim and is the only population every variant can cover; "
             "'app_lib' adds Libraries; 'labeled' uses every labelled node and will mark "
             "projection-substrate variants as incomplete_coverage. Recorded in the output.",
    )
    p.add_argument("--output", type=Path, default=RESULTS_DIR / "main_table.json")
    p.add_argument("--resume", action="store_true",
                   help="Skip cells already present in the output file")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the planned matrix without training")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                   help="Device for model training and inference (default: auto -> cuda if available else cpu)")
    p.add_argument("--cache-dir", type=Path, default=None,
                   help="Path to LOSO cache directory (default: output/loso_cache)")
    p.add_argument("--allow-rm-substitution", action="store_true",
                   help="Permit substituting RM quality scores for sparse simulation labels. "
                        "This is a label-leakage path (RM derives from the same structural "
                        "metrics used as GNN input features); affected cells are tagged "
                        "'RM-sub' and their correlation metrics are not valid evidence.")
    return p.parse_args()


def main():
    global ALLOW_RM_SUBSTITUTION, LOSO_CACHE_DIR
    import torch
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)

    if args.cache_dir:
        LOSO_CACHE_DIR = args.cache_dir

    ALLOW_RM_SUBSTITUTION = args.allow_rm_substitution

    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
        dev_desc = f"cuda ({torch.cuda.get_device_name(0)})"
    else:
        device = torch.device("cpu")
        dev_desc = "cpu"

    scenarios = args.scenarios or ALL_SCENARIOS
    variants = args.variants or ALL_VARIANTS
    seeds = args.seeds or DEFAULT_SEEDS

    total = len(scenarios) * len(variants) * len(seeds)
    print("\n  Software-as-a-Graph (JSS) Main Table Harness")
    print(f"  Scenarios : {scenarios}")
    print(f"  Variants  : {variants}")
    print(f"  Seeds     : {seeds}")
    print(f"  Device    : {dev_desc}")
    print(f"  Total runs: {total}")
    print()

    if args.dry_run:
        for sc in scenarios:
            for v in variants:
                for s in seeds:
                    print(f"  [DRY-RUN] {sc} × {v} × seed={s}")
        return

    # Load existing results for --resume.
    # Cells flagged with `needs_recalibration: true` in legacy artifacts must be
    # re-run, so they are stripped from existing_cells and excluded from done_keys.
    meta_passthrough: Dict[str, Any] = {}
    existing_cells: List[Dict] = []
    if args.resume and args.output.exists():
        data = json.loads(args.output.read_text())
        for k, v in data.items():
            if k not in ("cells", "aggregate", "config"):
                meta_passthrough[k] = v

        raw_cells = data.get("cells", [])

        n_flagged = sum(1 for c in raw_cells if c.get("needs_recalibration"))
        existing_cells = [
            c for c in raw_cells 
            if not c.get("needs_recalibration")
            and "error" not in c
            and c.get("spearman_rho") is not None
            and c.get("rho") != "undefined"
            and c.get("n_nodes", 1) > 0
        ]
        for c in existing_cells:
            c.pop("top_5_overlap", None)
            c.pop("top_10_overlap", None)

        done_keys = {
            (c["scenario"], c["variant"], c["seed"])
            for c in existing_cells
            if "error" not in c and c.get("rho") not in (None, "undefined") and c.get("n_nodes", 1) > 0
        }

        msg = f"  Resuming: {len(done_keys)} cells already completed"
        if n_flagged:
            msg += f"; {n_flagged} flagged for recalibration will be re-run"
        msg += "."
        print(msg)
    else:
        done_keys = set()

    cells: List[Dict] = list(existing_cells)
    n_done = len(done_keys)
    n_fail = 0

    args.output.parent.mkdir(parents=True, exist_ok=True)

    for sc in scenarios:
        for v in variants:
            for s in seeds:
                key = (sc, v, s)
                if key in done_keys:
                    continue

                label = f"[{n_done+1}/{total}] {sc} × {v} × seed={s}"
                print(f"  {label} ...", end="", flush=True)

                try:
                    cell = _train_cell(
                        scenario=sc, variant=v, seed=s,
                        hidden=args.hidden, num_heads=args.heads,
                        num_layers=args.layers, num_epochs=args.epochs,
                        patience=args.patience, auto_layers=args.auto_layers,
                        eval_population=args.eval_population,
                        device=device,
                    )
                except Exception as exc:
                    cell = {"scenario": sc, "variant": v, "seed": s, "error": str(exc)}
                    n_fail += 1
                    print(f" ERROR: {exc}")
                else:
                    if "error" in cell:
                        print(f" SKIP ({cell['error']})")
                        n_fail += 1
                    else:
                        rho = cell.get("spearman_rho")
                        rt  = cell.get("runtime_s", 0)
                        n_ev = cell.get("n_evaluated", "?")
                        rho_s = f"{rho:.4f}" if isinstance(rho, (int, float)) else "undefined"
                        print(f" rho={rho_s}  n={n_ev}  ({rt}s)")

                cells.append(cell)
                n_done += 1

                # Save incrementally
                args.output.write_text(json.dumps({"cells": cells}, indent=2))

    # Aggregate
    aggregate = _aggregate_cells(cells)
    agg_serializable = {}
    for k, v in aggregate.items():
        if isinstance(k, tuple):
            agg_serializable[f"{k[0]}|{k[1]}"] = v
        else:
            agg_serializable[k] = v  # passthrough for meta keys like _factorial_contrasts

    output = {
        "cells": cells,
        "aggregate": agg_serializable,
        "config": {
            "scenarios": sorted(list({c["scenario"] for c in cells if "scenario" in c})),
            "variants": sorted(list({c["variant"] for c in cells if "variant" in c})),
            "seeds": sorted(list({c["seed"] for c in cells if "seed" in c})),
            "epochs": args.epochs, "hidden": args.hidden,
            # `hidden` above is the harness default; the RQ2 capacity controls
            # override it per variant, so the flat field alone is a lie the
            # moment one of them runs.
            "hidden_by_variant": {
                v: _registry.hidden_for(v, args.hidden)
                for v in sorted({c["variant"] for c in cells if "variant" in c})
                if v in _registry.VARIANTS
            },
            # Rows computed on different devices are not comparable, and
            # nothing else on disk distinguishes a CPU run from a CUDA one.
            "device": str(getattr(args, "device", "") or "auto"),
            # Recorded so any table rendered from this file can state which node
            # population produced it — the single most important caveat when
            # comparing a training-free baseline against a learned model.
            "eval_population": args.eval_population,
            "gt_engine": "FaultInjector",
            "metric_contract": "saag.evaluation.metrics.compute_inductive_metrics",
        },
    }
    output["provenance"] = stamp(**output["config"])
    output.update(meta_passthrough)
    args.output.write_text(json.dumps(output, indent=2))

    print(f"\n  Completed: {n_done} runs, {n_fail} failures.")
    print(f"  Results saved to: {args.output}")

    if n_fail == 0:
        print("\n  ✓ All cells complete. Run reproduce/render_table.py to generate LaTeX.")
    else:
        print(f"\n  ⚠  {n_fail} cells failed. Check logs for details.")


if __name__ == "__main__":
    main()
