"""Shared evaluation contract for every predictor variant.

Every reported number in the paper — Table 3 (in-distribution), Table 4 (LOSO /
k-fold) and Table 5 (per-node-type) — must come from one implementation applied
to one declared node population. This package owns that implementation so
``reproduce/main_table.py``, ``cli/loso_evaluate.py`` and ``cli/kfold_evaluate.py``
cannot drift apart. It likewise owns the *names* those variants are reported
under (``variant_registry``), for the same reason.
"""

from saag.evaluation.harness_data import (
    ALL_SCENARIOS,
    corpus_digest,
    load_scenario_data,
    mask_qos_in_graph,
    mask_qos_in_structural,
)
from saag.evaluation.metrics import (
    EVAL_POPULATIONS,
    UNDEFINED,
    compute_inductive_metrics,
    resolve_eval_keys,
)
from saag.evaluation.priors import (
    closed_forms,
    compute_topo_baseline_scores,
    indeg_prior,
    rate_edge_shares,
    rate_idyn_prior,
    rate_inputs,
    topo_qos_ap_prior,
    topo_qos_prior,
    with_ap,
)
from saag.evaluation.variant_registry import (
    FAMILY_LABELS,
    FAMILY_ORDER,
    VARIANTS,
    Variant,
    label,
    order,
    resolve,
)

__all__ = [
    "ALL_SCENARIOS",
    "corpus_digest",
    "load_scenario_data",
    "mask_qos_in_graph",
    "mask_qos_in_structural",
    "EVAL_POPULATIONS",
    "UNDEFINED",
    "compute_inductive_metrics",
    "resolve_eval_keys",
    "closed_forms",
    "compute_topo_baseline_scores",
    "indeg_prior",
    "rate_edge_shares",
    "rate_idyn_prior",
    "rate_inputs",
    "topo_qos_ap_prior",
    "topo_qos_prior",
    "with_ap",
    "FAMILY_LABELS",
    "FAMILY_ORDER",
    "VARIANTS",
    "Variant",
    "label",
    "order",
    "resolve",
]
