#!/usr/bin/env python3
"""
cli/kfold_evaluate.py — Per-Domain Repeated Stratified K-Fold Evaluation
==========================================================================

Replaces cross-scenario Leave-One-Scenario-Out (see cli/loso_evaluate.py) as
the primary validation protocol. Each of the 11 domain scenarios
(data/scenarios/*.yaml — autonomous vehicle, IoT, HFT, healthcare,
hub-and-spoke SPOF, microservices, enterprise, tiny/xlarge stress, ATM,
broker redundancy) represents a genuinely distinct domain with its own
topology and QoS dynamics. Rather than testing zero-shot transfer across
unrelated domains (LOSO's claim), this protocol validates how well the model
fits *each domain's own* dynamics: for every scenario, independently run
repeated stratified k-fold over that scenario's own labelled nodes. No
scenario ever contributes training data to another scenario's evaluation.

────────────────────────────────────────────────────────────────────────────
Protocol
────────────────────────────────────────────────────────────────────────────
For each scenario s (independently, no cross-scenario data):
    For each seed r ∈ {42, 123, 456, 789, 2024}    (repeats)
        For each fold f ∈ {0 .. k-1}:
            create_kfold_masks(data_s, k, fold_idx=f, seed=1000+f)  # fixed
                                                                     # per fold
            train on data_s.train_mask / val_mask (transductive, single graph)
            evaluate on data_s.test_mask nodes only
            Compute ρ, F1@K, NDCG@10, RMSE, MAE — overall and per-node-type

Reports: per-(scenario, fold) mean ± std across repeats, then per-scenario
mean ± std across folds, then cross-scenario summary.

────────────────────────────────────────────────────────────────────────────
Cache layout — identical to cli/loso_evaluate.py, reused as-is
────────────────────────────────────────────────────────────────────────────
    output/loso_cache/<scenario_id>/
        topology.json              (input — same JSON as cli/import_graph.py)
        structural_metrics.json    (output of cli/analyze_graph.py)
        quality_scores.json        (output of cli/predict_graph.py --mode rm)
        failure_impact.json        (output of cli/simulate_graph.py fault-inject)

See cli/loso_evaluate.py's module docstring for the cache-population loop
(scripts/populate_loso_cache.sh automates it).

────────────────────────────────────────────────────────────────────────────
Usage
────────────────────────────────────────────────────────────────────────────
    PYTHONPATH=. python cli/kfold_evaluate.py \
        --cache-dir output/loso_cache \
        --output-dir output/kfold \
        --layer app --k 5

    # Skip xlarge scenarios for fast iteration
    PYTHONPATH=. python cli/kfold_evaluate.py --skip scenario_07,scenario_09
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import networkx as nx
import numpy as np

from saag.evaluation.metrics import aggregate_per_type
import torch

# ── SaG SDK imports ──────────────────────────────────────────────────────────
from saag.prediction.gnn_service import GNNService
from saag.evaluation import variant_registry as _registry
from saag.prediction.data_preparation import (
    networkx_to_hetero_data,
    create_kfold_masks,
)
from saag.evaluation.fingerprint import fit_fingerprint

# Reuse LOSO's cache-loading, bundle dataclass and metric computation unchanged.
from cli.loso_evaluate import (
    ScenarioBundle,
    discover_scenarios,
    compute_inductive_metrics,
    SeedFailed,
    SweepAborted,
    _FailFast,
    _resolve_device,
)

logger = logging.getLogger("kfold_evaluate")


# ──────────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class FoldResult:
    """Result of one (scenario, fold) pair, aggregated across repeat seeds."""
    scenario_id: str
    fold_idx: int
    n_test: int
    seed_metrics: List[Dict[str, Any]] = field(default_factory=list)
    mean_metrics: Dict[str, float] = field(default_factory=dict)
    std_metrics: Dict[str, float] = field(default_factory=dict)
    per_type_rho: Dict[str, Dict[str, float]] = field(default_factory=dict)


@dataclass
class ScenarioResult:
    """Aggregate k-fold results for a single scenario (domain)."""
    scenario_id: str
    fold_results: List[FoldResult] = field(default_factory=list)
    mean_metrics: Dict[str, float] = field(default_factory=dict)
    std_metrics: Dict[str, float] = field(default_factory=dict)
    per_type_rho: Dict[str, Dict[str, float]] = field(default_factory=dict)


@dataclass
class KFoldReport:
    """Aggregate k-fold results across all scenarios."""
    scenario_results: List[ScenarioResult] = field(default_factory=list)
    overall_mean_rho: float = 0.0
    overall_std_rho: float = 0.0
    overall_mean_f1: float = 0.0
    overall_mean_precision: float = 0.0
    overall_mean_recall: float = 0.0
    overall_mean_ndcg: float = 0.0
    n_scenarios: int = 0
    k_folds: int = 0
    n_seeds_per_fold: int = 0


# ──────────────────────────────────────────────────────────────────────────────
# Single-scenario k-fold execution
# ──────────────────────────────────────────────────────────────────────────────

#: Dispatch membership, mirroring cli/loso_evaluate.py. See that module's
#: comment for why the final branch is not a bare ``else`` and why
#: ``topology_rm`` sits with the HGT ids.
_STRUCTURAL_VARIANTS = ("topo_baseline", "topo_qos")
_HOMOGENEOUS_VARIANTS = (
    "gl", "gl_qos", "gl_full_cap", "gl_full_qos_cap", "gl_full_qos16_cap",
)
_HGT_VARIANTS = ("hgl", "hgl_qos", "hgl_qos_uni", "topology_rm")
KNOWN_VARIANTS = _STRUCTURAL_VARIANTS + _HOMOGENEOUS_VARIANTS + _HGT_VARIANTS


def _test_node_ids(data, node_id_map: Dict[str, List[str]]) -> set:
    """Node ids whose test_mask is True across all node stores."""
    ids = set()
    for nt in data.node_types:
        store = data[nt]
        if not hasattr(store, "test_mask"):
            continue
        mask = store.test_mask.detach().cpu().numpy()
        for local_idx, nid in enumerate(node_id_map.get(nt, [])):
            if local_idx < len(mask) and mask[local_idx]:
                ids.add(nid)
    return ids


def _seed_cfg(**kwargs) -> Dict[str, Any]:
    expected = {
        "variant", "layer", "epochs", "lr", "hidden", "heads", "layers",
        "dropout", "mode", "weight_decay", "warmup_T0", "multitask_weight",
        "rm_consistency_weight", "ranking_weight", "pairwise_ranking_weight",
        "rank_normalize_features", "rank_normalize_labels", "qos_injection",
        "eval_population",
    }
    missing = expected - set(kwargs.keys())
    if missing:
        raise TypeError(f"_seed_cfg missing keys: {missing}")
    return {k: kwargs[k] for k in expected}


def _seed_fingerprint(
    scenario_id: str,
    k: int,
    fold_idx: int,
    seed: int,
    cfg: Dict[str, Any],
    target_device: torch.device,
    cache_dir: Optional[Path],
) -> str:
    return fit_fingerprint(
        {
            **cfg,
            "scenario_id": scenario_id,
            "k": k,
            "fold_idx": fold_idx,
            "seed": seed,
            "device": target_device.type,
        },
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )


def _replicate_structural(done: Dict[str, Any], seed: int) -> Dict[str, Any]:
    m = {k: (dict(v) if isinstance(v, dict) else v) for k, v in done.items()}
    if "_full_scores" in done and isinstance(done["_full_scores"], dict):
        m["_full_scores"] = {k: dict(v) if isinstance(v, dict) else v for k, v in done["_full_scores"].items()}
    m["seed"] = seed
    return m


def _run_seed(
    bundle: ScenarioBundle,
    k: int,
    fold_idx: int,
    seed: int,
    cfg: Dict[str, Any],
    target_device: torch.device,
    fold_dir: Path,
) -> Dict[str, Any]:
    variant = cfg["variant"]
    layer = cfg["layer"]
    epochs = cfg["epochs"]
    lr = cfg["lr"]
    hidden = cfg["hidden"]
    heads = cfg["heads"]
    layers = cfg["layers"]
    dropout = cfg["dropout"]
    mode = cfg["mode"]
    weight_decay = cfg["weight_decay"]
    warmup_T0 = cfg["warmup_T0"]
    multitask_weight = cfg["multitask_weight"]
    rm_consistency_weight = cfg["rm_consistency_weight"]
    ranking_weight = cfg["ranking_weight"]
    pairwise_ranking_weight = cfg["pairwise_ranking_weight"]
    rank_normalize_features = cfg["rank_normalize_features"]
    rank_normalize_labels = cfg["rank_normalize_labels"]
    qos_injection = cfg["qos_injection"]
    eval_population = cfg["eval_population"]

    use_qos = _registry.VARIANTS[variant].qos != "none"
    if not use_qos and variant != "topology_rm":
        from saag.evaluation.harness_data import mask_qos_in_graph, mask_qos_in_structural
        train_graph = mask_qos_in_graph(bundle.graph)
        train_sm = mask_qos_in_structural(bundle.structural)
    else:
        train_graph = bundle.graph
        train_sm = bundle.structural

    true_impact = {nid: float(d.get("composite", 0.0)) for nid, d in bundle.simulation.items()}
    split_seed = 1000 + fold_idx

    torch.manual_seed(seed)
    np.random.seed(seed)
    ckpt_dir = fold_dir / f"seed_{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    try:
        if variant in _STRUCTURAL_VARIANTS:
            from saag.evaluation.harness_data import load_scenario_data
            from saag.evaluation.priors import compute_topo_baseline_scores
            try:
                proj_graph, proj_struct, _s, _r, _g = load_scenario_data(
                    bundle.scenario_id, substrate="projection"
                )
            except Exception as exc:      # noqa: BLE001
                logger.warning("%s: projection unavailable (%s); using native graph",
                               variant, exc)
                proj_graph, proj_struct = train_graph, train_sm

            struct_pred = compute_topo_baseline_scores(
                proj_graph, proj_struct, use_qos=use_qos
            ) or {}

            _conv = networkx_to_hetero_data(
                train_graph, train_sm, bundle.simulation, bundle.rm,
                qos_enabled=use_qos, rank_normalize_features=rank_normalize_features,
            )
            create_kfold_masks(_conv.hetero_data, k=k, fold_idx=fold_idx, seed=split_seed)
            _test_ids = _test_node_ids(_conv.hetero_data, _conv.node_id_map)
            pred_scores = {
                str(nid): float(v) for nid, v in struct_pred.items()
                if nid in _test_ids
            }

        elif variant in _HOMOGENEOUS_VARIANTS:
            from saag.prediction.models.baselines import build_baseline
            from saag.prediction.trainer import GNNTrainer

            conv = networkx_to_hetero_data(
                train_graph, train_sm, bundle.simulation, bundle.rm, qos_enabled=use_qos,
                rank_normalize_features=rank_normalize_features,
            )
            data = conv.hetero_data
            create_kfold_masks(data, k=k, fold_idx=fold_idx, seed=split_seed)

            edge_dim = _registry.edge_dim(variant, "kfold")
            baseline_name = "homo_unweighted" if edge_dim is None else "homo_scalar"
            model = build_baseline(
                baseline_name,
                hidden_channels=_registry.hidden_for(variant, hidden, "kfold"),
                num_heads=heads,
                num_layers=layers, dropout=dropout, edge_dim=edge_dim,
            )
            model.to(target_device)
            trainer = GNNTrainer(
                model=model, checkpoint_dir=str(ckpt_dir),
                lr=lr, num_epochs=epochs, patience=min(60, epochs),
                weight_decay=weight_decay, warmup_T0=warmup_T0,
                multitask_weight=multitask_weight,
                rm_consistency_weight=rm_consistency_weight,
                ranking_weight=ranking_weight,
                pairwise_ranking_weight=pairwise_ranking_weight,
            )
            trainer.train(data)

            test_ids = _test_node_ids(data, conv.node_id_map)
            model.eval()
            data_dev = data.to(target_device)
            with torch.no_grad():
                x = {nt: data_dev[nt].x for nt in data_dev.node_types if hasattr(data_dev[nt], "x")}
                ei = {r: data_dev[r].edge_index for r in data_dev.edge_types}
                ea = {r: data_dev[r].edge_attr for r in data_dev.edge_types if hasattr(data_dev[r], "edge_attr")}
                out = model(x, ei, ea)
            pred_scores = {}
            for nt, preds in out.items():
                node_list = conv.node_id_map.get(nt, [])
                for local_idx, nid in enumerate(node_list):
                    if nid in test_ids and local_idx < preds.shape[0]:
                        pred_scores[nid] = float(preds[local_idx, 0])

        elif variant in _HGT_VARIANTS:
            import saag.prediction.gnn_service as gnn_service_mod

            effective_mode = "rm" if variant == "topology_rm" else mode
            effective_epochs = 1 if variant == "topology_rm" else epochs

            def _fold_split(hd, train_ratio=0.6, val_ratio=0.2, seed=None):
                create_kfold_masks(hd, k=k, fold_idx=fold_idx, val_ratio=val_ratio, seed=split_seed)

            original_splitter = gnn_service_mod.create_node_splits
            gnn_service_mod.create_node_splits = _fold_split
            try:
                service = GNNService(
                    checkpoint_dir=str(ckpt_dir),
                    hidden_channels=hidden,
                    num_heads=heads,
                    num_layers=layers,
                    dropout=dropout,
                    predict_edges=False,
                    qos_injection=qos_injection,
                    device=target_device,
                    use_bidirectional=_registry.bidirectional_for(variant),
                )
                service.train(
                    graph=train_graph,
                    structural_metrics=train_sm,
                    simulation_results=bundle.simulation,
                    rm_scores=bundle.rm,
                    num_epochs=effective_epochs,
                    lr=lr,
                    patience=min(60, epochs),
                    layer=layer,
                    qos_enabled=use_qos,
                    weight_decay=weight_decay,
                    warmup_T0=warmup_T0,
                    multitask_weight=multitask_weight,
                    rm_consistency_weight=rm_consistency_weight,
                    ranking_weight=ranking_weight,
                    pairwise_ranking_weight=pairwise_ranking_weight,
                    seeds=[seed],
                    mode=effective_mode,
                    rank_normalize_features=rank_normalize_features,
                    rank_normalize_labels=rank_normalize_labels,
                )
                conv = service._conversion_result
                test_ids = _test_node_ids(conv.hetero_data, conv.node_id_map)
                result = service.predict_from_data(conv.hetero_data, bundle.simulation, mode=effective_mode)
                pred_scores = {
                    nid: float(ns.composite_score)
                    for nid, ns in result.node_scores.items()
                    if nid in test_ids
                }
            finally:
                gnn_service_mod.create_node_splits = original_splitter

        else:
            raise ValueError(
                f"unrecognised variant {variant!r}; expected one of {sorted(KNOWN_VARIANTS)}"
            )

    except Exception as e:
        logger.error("  [%s] fold %d seed %d failed: %s", bundle.scenario_id, fold_idx, seed, e, exc_info=True)
        raise SeedFailed(str(e)) from e

    m = compute_inductive_metrics(
        pred_scores, true_impact, bundle.graph, population=eval_population,
    )
    m["seed"] = seed
    m["prediction_mode"] = mode
    m["variant"] = variant
    return m


def _seed_metrics(
    bundle: ScenarioBundle,
    k: int,
    fold_idx: int,
    seed: int,
    cfg: Dict[str, Any],
    target_device: torch.device,
    fold_dir: Path,
    resume: bool = False,
    cache_dir: Optional[Path] = None,
    done: Optional[List[Dict[str, Any]]] = None,
    errors: Optional[List[str]] = None,
    info: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if cfg["variant"] in _STRUCTURAL_VARIANTS and done:
        return _replicate_structural(done[0], seed)

    seed_dir = fold_dir / f"seed_{seed}"
    shard = seed_dir / "seed_result.json"
    fingerprint = _seed_fingerprint(bundle.scenario_id, k, fold_idx, seed, cfg, target_device, cache_dir)

    if resume and shard.exists():
        try:
            payload = json.loads(shard.read_text())
        except json.JSONDecodeError:
            payload = {}
        if payload.get("fingerprint") == fingerprint:
            logger.info("  [%s] fold %d seed %d: reusing stored fit", bundle.scenario_id, fold_idx, seed)
            if info is not None:
                info["reused"] = True
            return payload["metrics"]
        logger.info("  [%s] fold %d seed %d: stored fit fingerprint mismatch, re-running",
                    bundle.scenario_id, fold_idx, seed)

    if seed_dir.exists():
        shutil.rmtree(seed_dir)
    seed_dir.mkdir(parents=True, exist_ok=True)

    try:
        m = _run_seed(bundle, k, fold_idx, seed, cfg, target_device, fold_dir)
    except SeedFailed as exc:
        if errors is not None:
            errors.append(str(exc))
        return None

    shard.write_text(json.dumps({"fingerprint": fingerprint, "metrics": m}))
    return m


def _aggregate_fold(scenario_id: str, fold_idx: int, seed_metrics: List[Dict[str, Any]]) -> FoldResult:
    rho_vals = [m["spearman_rho"] for m in seed_metrics]
    f1_vals = [m["f1_at_k"] for m in seed_metrics]
    precision_vals = [m["precision_at_k"] for m in seed_metrics]
    recall_vals = [m["recall_at_k"] for m in seed_metrics]
    ndcg_vals = [m["ndcg_10"] for m in seed_metrics]
    rmse_vals = [m["rmse"] for m in seed_metrics]

    per_type_summary = aggregate_per_type(
        [m.get("per_type_rho", {}) for m in seed_metrics], value_key="rho"
    )

    return FoldResult(
        scenario_id=scenario_id,
        fold_idx=fold_idx,
        n_test=seed_metrics[0]["n"],
        seed_metrics=seed_metrics,
        mean_metrics={
            "spearman_rho": float(np.mean(rho_vals)),
            "f1_at_k": float(np.mean(f1_vals)),
            "precision_at_k": float(np.mean(precision_vals)),
            "recall_at_k": float(np.mean(recall_vals)),
            "ndcg_10": float(np.mean(ndcg_vals)),
            "rmse": float(np.mean(rmse_vals)),
        },
        std_metrics={
            "spearman_rho": float(np.std(rho_vals)),
            "f1_at_k": float(np.std(f1_vals)),
            "precision_at_k": float(np.std(precision_vals)),
            "recall_at_k": float(np.std(recall_vals)),
            "ndcg_10": float(np.std(ndcg_vals)),
            "rmse": float(np.std(rmse_vals)),
        },
        per_type_rho=per_type_summary,
    )


def _aggregate_scenario(scenario_id: str, fold_results: List[FoldResult]) -> ScenarioResult:
    fold_rhos = [f.mean_metrics["spearman_rho"] for f in fold_results]
    fold_f1s = [f.mean_metrics["f1_at_k"] for f in fold_results]
    fold_precisions = [f.mean_metrics["precision_at_k"] for f in fold_results]
    fold_recalls = [f.mean_metrics["recall_at_k"] for f in fold_results]
    fold_ndcgs = [f.mean_metrics["ndcg_10"] for f in fold_results]
    fold_rmses = [f.mean_metrics["rmse"] for f in fold_results]

    per_type_summary = aggregate_per_type(
        [f.per_type_rho for f in fold_results], value_key="mean", count_key="n_folds"
    )

    return ScenarioResult(
        scenario_id=scenario_id,
        fold_results=fold_results,
        mean_metrics={
            "spearman_rho": float(np.mean(fold_rhos)),
            "f1_at_k": float(np.mean(fold_f1s)),
            "precision_at_k": float(np.mean(fold_precisions)),
            "recall_at_k": float(np.mean(fold_recalls)),
            "ndcg_10": float(np.mean(fold_ndcgs)),
            "rmse": float(np.mean(fold_rmses)),
        },
        std_metrics={
            "spearman_rho": float(np.std(fold_rhos)),
            "f1_at_k": float(np.std(fold_f1s)),
            "precision_at_k": float(np.std(fold_precisions)),
            "recall_at_k": float(np.std(fold_recalls)),
            "ndcg_10": float(np.std(fold_ndcgs)),
            "rmse": float(np.std(fold_rmses)),
        },
        per_type_rho=per_type_summary,
    )


#: Per-worker state for ProcessPoolExecutor.
_WORKER_STATE: Dict[str, Any] = {}


def _worker_init(cache_dir: str, skip: List[str], expected_ids: List[str], torch_threads: int) -> None:
    torch.set_num_threads(max(1, torch_threads))
    logging.getLogger().setLevel(logging.WARNING)
    bundles = discover_scenarios(Path(cache_dir), skip=skip, min_scenarios=1)
    got = [b.scenario_id for b in bundles]
    if got != list(expected_ids):
        raise RuntimeError(
            f"worker corpus differs from the parent's: {got} != {list(expected_ids)}"
        )
    _WORKER_STATE["bundles"] = {b.scenario_id: b for b in bundles}


def _worker_seed(job: Tuple) -> Tuple[str, int, int, Optional[Dict[str, Any]], Optional[str], bool]:
    (scenario_id, k, fold_idx, seed, cfg, fold_dir_str,
     device_str, resume, cache_dir) = job
    bundle = _WORKER_STATE["bundles"][scenario_id]
    errors: List[str] = []
    info: Dict[str, Any] = {}
    m = _seed_metrics(
        bundle=bundle,
        k=k,
        fold_idx=fold_idx,
        seed=seed,
        cfg=cfg,
        target_device=torch.device(device_str),
        fold_dir=Path(fold_dir_str),
        resume=resume,
        cache_dir=Path(cache_dir) if cache_dir else None,
        errors=errors,
        info=info,
    )
    return scenario_id, fold_idx, seed, m, (errors[-1] if errors else None), bool(info.get("reused"))


def run_one_scenario(
    bundle: ScenarioBundle,
    k: int,
    seeds: List[int],
    layer: str,
    epochs: int,
    lr: float,
    hidden: int,
    heads: int,
    layers: int,
    dropout: float,
    workdir: Path,
    mode: str,
    variant: str,
    weight_decay: float,
    warmup_T0: Optional[int],
    multitask_weight: float,
    rm_consistency_weight: float,
    ranking_weight: float,
    pairwise_ranking_weight: float = 0.1,
    rank_normalize_features: bool = False,
    rank_normalize_labels: bool = False,
    qos_injection: str = "pooled",
    eval_population: str = "application",
    device: Optional[str] = "auto",
    resume: bool = False,
    cache_dir: Optional[Path] = None,
) -> ScenarioResult:
    """Repeated stratified k-fold within a single scenario's own graph."""
    if variant not in KNOWN_VARIANTS:
        raise ValueError(
            f"unrecognised variant {variant!r}; expected one of "
            f"{sorted(KNOWN_VARIANTS)}"
        )

    target_device = _resolve_device(device)
    cfg = _seed_cfg(
        variant=variant, layer=layer, epochs=epochs, lr=lr, hidden=hidden,
        heads=heads, layers=layers, dropout=dropout, mode=mode,
        weight_decay=weight_decay, warmup_T0=warmup_T0,
        multitask_weight=multitask_weight,
        rm_consistency_weight=rm_consistency_weight,
        ranking_weight=ranking_weight,
        pairwise_ranking_weight=pairwise_ranking_weight,
        rank_normalize_features=rank_normalize_features,
        rank_normalize_labels=rank_normalize_labels,
        qos_injection=qos_injection, eval_population=eval_population,
    )

    scenario_dir = workdir / bundle.scenario_id
    scenario_dir.mkdir(parents=True, exist_ok=True)
    fold_results: List[FoldResult] = []

    for fold_idx in range(k):
        fold_dir = scenario_dir / f"fold_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        seed_metrics: List[Dict[str, Any]] = []

        for seed in seeds:
            errors: List[str] = []
            info: Dict[str, Any] = {}
            m = _seed_metrics(
                bundle=bundle, k=k, fold_idx=fold_idx, seed=seed, cfg=cfg,
                target_device=target_device, fold_dir=fold_dir, resume=resume,
                cache_dir=cache_dir, done=seed_metrics, errors=errors, info=info,
            )
            if m is not None:
                seed_metrics.append(m)
                reused_s = "  (reused)" if info.get("reused") else ""
                logger.info(
                    "  [%s] fold %d seed %d: ρ=%.4f F1=%.4f NDCG=%.4f RMSE=%.4f (n_test=%d)%s",
                    bundle.scenario_id, fold_idx, seed,
                    m["spearman_rho"], m["f1_at_k"], m["ndcg_10"], m["rmse"], m["n"], reused_s,
                )

        if seed_metrics:
            fold_results.append(_aggregate_fold(bundle.scenario_id, fold_idx, seed_metrics))

    if not fold_results:
        raise RuntimeError(f"All folds failed for scenario {bundle.scenario_id}.")

    return _aggregate_scenario(bundle.scenario_id, fold_results)


def _run_kfold_parallel(
    bundles: List[ScenarioBundle],
    k: int,
    seeds: List[int],
    cfg: Dict[str, Any],
    target_device: torch.device,
    workdir: Path,
    jobs: int,
    resume: bool,
    cache_dir: Optional[Path],
    skip: List[str],
    torch_threads: int,
    expected_ids: List[str],
) -> List[ScenarioResult]:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    if cache_dir is None:
        raise ValueError("--jobs > 1 needs --cache-dir so each worker can load the corpus")

    mp_context = mp.get_context("spawn") if target_device.type == "cuda" else None

    queue = []
    bundle_k_map: Dict[str, int] = {}
    for bundle in bundles:
        this_k = min(k, bundle.n_labelled) if bundle.n_labelled >= 2 else k
        bundle_k_map[bundle.scenario_id] = this_k
        scenario_dir = workdir / bundle.scenario_id
        scenario_dir.mkdir(parents=True, exist_ok=True)
        for fold_idx in range(this_k):
            fold_dir = scenario_dir / f"fold_{fold_idx}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            for seed in seeds:
                queue.append((
                    bundle.scenario_id, this_k, fold_idx, seed, cfg,
                    str(fold_dir), str(target_device), resume, str(cache_dir),
                ))

    logger.info("Dispatching %d fits across %d workers.", len(queue), jobs)

    by_scenario: Dict[str, Dict[int, Dict[int, Dict[str, Any]]]] = {
        b.scenario_id: {} for b in bundles
    }
    guard = _FailFast()
    done_count = 0

    with ProcessPoolExecutor(
        max_workers=jobs,
        mp_context=mp_context,
        initializer=_worker_init,
        initargs=(str(cache_dir), list(skip), list(expected_ids), torch_threads),
    ) as pool:
        futures = {pool.submit(_worker_seed, job): job for job in queue}
        try:
            for fut in as_completed(futures):
                sc_id, fold_idx, seed, m, err, reused = fut.result()
                done_count += 1
                if m is not None:
                    if fold_idx not in by_scenario[sc_id]:
                        by_scenario[sc_id][fold_idx] = {}
                    by_scenario[sc_id][fold_idx][seed] = m
                    outcome = f"rho={m['spearman_rho']:.4f}"
                    if reused:
                        outcome += "  (reused)"
                else:
                    outcome = f"FAILED ({err})"

                logger.info("  [%d/%d] scenario=%s fold=%d seed=%d %s",
                            done_count, len(queue), sc_id, fold_idx, seed, outcome)
                guard.record(None if m is not None else (err or "unknown"))
        except SweepAborted:
            for fut in futures:
                fut.cancel()
            raise

    scenario_results: List[ScenarioResult] = []
    for bundle in bundles:
        this_k = bundle_k_map[bundle.scenario_id]
        sc_metrics = by_scenario.get(bundle.scenario_id, {})
        fold_results: List[FoldResult] = []
        for fold_idx in range(this_k):
            seed_metrics = [
                sc_metrics[fold_idx][s]
                for s in seeds
                if fold_idx in sc_metrics and s in sc_metrics[fold_idx]
            ]
            if seed_metrics:
                fold_results.append(_aggregate_fold(bundle.scenario_id, fold_idx, seed_metrics))

        if fold_results:
            scenario_results.append(_aggregate_scenario(bundle.scenario_id, fold_results))
        else:
            logger.warning("All folds failed for scenario %s", bundle.scenario_id)

    return scenario_results


def _run_kfold_serial(
    bundles: List[ScenarioBundle],
    k: int,
    seeds: List[int],
    cfg: Dict[str, Any],
    target_device: torch.device,
    workdir: Path,
    resume: bool = False,
    cache_dir: Optional[Path] = None,
) -> List[ScenarioResult]:
    scenario_results: List[ScenarioResult] = []
    failures: List[str] = []

    for i, bundle in enumerate(bundles):
        logger.info("════════════════════════════════════════════════════════════")
        logger.info("Scenario %d / %d   %s (%d nodes, %d labelled)",
                    i + 1, len(bundles), bundle.scenario_id, bundle.n_nodes, bundle.n_labelled)
        logger.info("════════════════════════════════════════════════════════════")

        this_k = min(k, bundle.n_labelled) if bundle.n_labelled >= 2 else k
        if this_k < k:
            logger.warning(
                "  [%s] only %d labelled nodes — reducing k %d -> %d for this scenario.",
                bundle.scenario_id, bundle.n_labelled, k, this_k,
            )

        try:
            res = run_one_scenario(
                bundle=bundle, k=this_k, seeds=seeds, workdir=workdir,
                device=str(target_device), resume=resume, cache_dir=cache_dir,
                **cfg,
            )
            scenario_results.append(res)
        except Exception as exc:
            logger.exception("  Scenario failed (%s): %s", bundle.scenario_id, exc)
            failures.append(f"{bundle.scenario_id}: {exc}")
            if not scenario_results and len(failures) >= _FAIL_FAST_SCENARIOS:
                raise RuntimeError(
                    f"First {_FAIL_FAST_SCENARIOS} scenarios failed ({failures}); "
                    "aborting sweep rather than training on."
                ) from exc

    return scenario_results


def run_kfold(
    bundles: List[ScenarioBundle],
    k: int,
    seeds: List[int],
    output_dir: Path,
    layer: str,
    epochs: int,
    lr: float,
    hidden: int,
    heads: int,
    layers: int,
    dropout: float,
    mode: str,
    variant: str,
    weight_decay: float,
    warmup_T0: Optional[int],
    multitask_weight: float,
    rm_consistency_weight: float,
    ranking_weight: float,
    pairwise_ranking_weight: float = 0.1,
    rank_normalize_features: bool = False,
    rank_normalize_labels: bool = False,
    qos_injection: str = "pooled",
    eval_population: str = "application",
    device: Optional[str] = "auto",
    jobs: int = 1,
    torch_threads: int = 1,
    resume: bool = False,
    cache_dir: Optional[Path] = None,
    skip: Optional[List[str]] = None,
) -> KFoldReport:
    output_dir.mkdir(parents=True, exist_ok=True)
    workdir = output_dir / "workspace"
    workdir.mkdir(exist_ok=True)

    target_device = _resolve_device(device)
    cfg = _seed_cfg(
        variant=variant, layer=layer, epochs=epochs, lr=lr, hidden=hidden,
        heads=heads, layers=layers, dropout=dropout, mode=mode,
        weight_decay=weight_decay, warmup_T0=warmup_T0,
        multitask_weight=multitask_weight,
        rm_consistency_weight=rm_consistency_weight,
        ranking_weight=ranking_weight,
        pairwise_ranking_weight=pairwise_ranking_weight,
        rank_normalize_features=rank_normalize_features,
        rank_normalize_labels=rank_normalize_labels,
        qos_injection=qos_injection, eval_population=eval_population,
    )

    scenario_ids = [b.scenario_id for b in bundles]

    if variant in _STRUCTURAL_VARIANTS:
        logger.info("Variant %s is training-free; running it serially.", variant)
        scenario_results = _run_kfold_serial(
            bundles=bundles, k=k, seeds=seeds, cfg=cfg,
            target_device=target_device, workdir=workdir,
            resume=resume, cache_dir=cache_dir,
        )
    elif jobs > 1:
        scenario_results = _run_kfold_parallel(
            bundles=bundles, k=k, seeds=seeds, cfg=cfg,
            target_device=target_device, workdir=workdir, jobs=jobs,
            resume=resume, cache_dir=cache_dir, skip=skip or [],
            torch_threads=torch_threads, expected_ids=scenario_ids,
        )
    else:
        scenario_results = _run_kfold_serial(
            bundles=bundles, k=k, seeds=seeds, cfg=cfg,
            target_device=target_device, workdir=workdir,
            resume=resume, cache_dir=cache_dir,
        )

    if not scenario_results:
        raise RuntimeError("All scenarios failed — nothing to report.")

    all_rhos = [r.mean_metrics["spearman_rho"] for r in scenario_results]
    all_f1s = [r.mean_metrics["f1_at_k"] for r in scenario_results]
    all_precisions = [r.mean_metrics["precision_at_k"] for r in scenario_results]
    all_recalls = [r.mean_metrics["recall_at_k"] for r in scenario_results]
    all_ndcgs = [r.mean_metrics["ndcg_10"] for r in scenario_results]

    return KFoldReport(
        scenario_results=scenario_results,
        overall_mean_rho=float(np.mean(all_rhos)),
        overall_std_rho=float(np.std(all_rhos)),
        overall_mean_f1=float(np.mean(all_f1s)),
        overall_mean_precision=float(np.mean(all_precisions)),
        overall_mean_recall=float(np.mean(all_recalls)),
        overall_mean_ndcg=float(np.mean(all_ndcgs)),
        n_scenarios=len(scenario_results),
        k_folds=k,
        n_seeds_per_fold=len(seeds),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Output writers
# ──────────────────────────────────────────────────────────────────────────────

def write_results_json(report: KFoldReport, path: Path) -> None:
    payload = {
        "summary": {
            "n_scenarios": report.n_scenarios,
            "k_folds": report.k_folds,
            "n_seeds_per_fold": report.n_seeds_per_fold,
            "overall_mean_spearman_rho": report.overall_mean_rho,
            "overall_std_spearman_rho": report.overall_std_rho,
            "overall_mean_f1_at_k": report.overall_mean_f1,
            "overall_mean_precision_at_k": report.overall_mean_precision,
            "overall_mean_recall_at_k": report.overall_mean_recall,
            "overall_mean_ndcg_10": report.overall_mean_ndcg,
        },
        "scenarios": [
            {
                "scenario_id": r.scenario_id,
                "n_folds": len(r.fold_results),
                "mean_metrics": r.mean_metrics,
                "std_metrics": r.std_metrics,
                "per_type_rho": r.per_type_rho,
                "folds": [
                    {
                        "fold_idx": f.fold_idx,
                        "n_test": f.n_test,
                        "mean_metrics": f.mean_metrics,
                        "std_metrics": f.std_metrics,
                        "per_type_rho": f.per_type_rho,
                        "seed_metrics": f.seed_metrics,
                    }
                    for f in r.fold_results
                ],
            }
            for r in report.scenario_results
        ],
    }
    path.write_text(json.dumps(payload, indent=2))
    logger.info("Wrote %s", path)


def write_per_fold_csv(report: KFoldReport, path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "scenario_id", "fold_idx", "seed",
            "spearman_rho", "f1_at_k", "precision_at_k", "recall_at_k",
            "ndcg_10", "rmse", "mae",
            "n", "prediction_mode",
        ])
        for r in report.scenario_results:
            for fold in r.fold_results:
                for m in fold.seed_metrics:
                    w.writerow([
                        r.scenario_id, fold.fold_idx, m["seed"],
                        f"{m['spearman_rho']:.4f}",
                        f"{m['f1_at_k']:.4f}",
                        f"{m['precision_at_k']:.4f}",
                        f"{m['recall_at_k']:.4f}",
                        f"{m['ndcg_10']:.4f}",
                        f"{m['rmse']:.4f}",
                        f"{m['mae']:.4f}",
                        m["n"], m.get("prediction_mode", ""),
                    ])
    logger.info("Wrote %s", path)


def write_summary_md(report: KFoldReport, path: Path) -> None:
    L: List[str] = []
    L.append("# Per-Domain K-Fold Evaluation Summary")
    L.append("")
    L.append(f"**Scenarios:** {report.n_scenarios}  ·  **k:** {report.k_folds}  ·  "
             f"**Seeds per fold:** {report.n_seeds_per_fold}")
    L.append("")
    L.append("## Cross-scenario")
    L.append("")
    L.append(f"- Spearman ρ : **{report.overall_mean_rho:.4f} ± {report.overall_std_rho:.4f}**")
    L.append(f"- F1 @ K     : {report.overall_mean_f1:.4f}")
    L.append(f"- Precision @ K : {report.overall_mean_precision:.4f}")
    L.append(f"- Recall @ K : {report.overall_mean_recall:.4f}")
    L.append(f"- NDCG @ 10  : {report.overall_mean_ndcg:.4f}")
    L.append("")
    L.append("## Per-scenario (in-domain fit)")
    L.append("")
    L.append("| Scenario | mean ρ | std ρ | mean F1 | mean Precision@K | mean Recall@K | mean NDCG@10 | folds |")
    L.append("|----------|--------|-------|---------|-------------------|----------------|--------------|-------|")
    for r in report.scenario_results:
        L.append(
            f"| {r.scenario_id} "
            f"| {r.mean_metrics['spearman_rho']:.4f} "
            f"| {r.std_metrics['spearman_rho']:.4f} "
            f"| {r.mean_metrics['f1_at_k']:.4f} "
            f"| {r.mean_metrics['precision_at_k']:.4f} "
            f"| {r.mean_metrics['recall_at_k']:.4f} "
            f"| {r.mean_metrics['ndcg_10']:.4f} "
            f"| {len(r.fold_results)} |"
        )
    path.write_text("\n".join(L) + "\n")
    logger.info("Wrote %s", path)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Per-domain repeated stratified k-fold evaluation (replaces cross-scenario LOSO).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--cache-dir", type=Path, default=Path("output/loso_cache"),
                   help="Per-scenario cache root (same layout as loso_evaluate.py)")
    p.add_argument("--output-dir", type=Path, default=Path("output/kfold"),
                   help="Output directory for k-fold results")
    p.add_argument("--layer", default="app", choices=["app", "infra", "mw", "system"])
    p.add_argument("--k", type=int, default=5, help="Number of folds per scenario")
    p.add_argument("--seeds", default="42,123,456,789,2024",
                   help="Comma-separated repeat seeds (model init randomness within each fold)")
    p.add_argument("--skip", default="",
                   help="Comma-separated scenario id substrings to skip")
    p.add_argument("--mode", default="gnn", choices=["gnn", "rm"],
                   help="Prediction mode for evaluation (default: gnn)")
    p.add_argument(
        "--variant",
        choices=list(KNOWN_VARIANTS),
        default="hgl_qos",
        help=(
            "Model architecture variant (default: hgl_qos). Display names come "
            "from saag/evaluation/variant_registry.py. "
            "hgl_qos [HGT-QoS] = QoS-embedded HGT on native graph; "
            "hgl     [HGT]     = QoS-masked HGT on native graph; "
            "gl_qos  [GAT-N-QoS] = homogeneous GAT with scalar w(e), native graph; "
            "gl      [GAT-N]     = unweighted homogeneous GAT, native graph; "
            "topology_rm [RM]  = RM composite scores only (no GNN); "
            "topo_baseline [Topo] / topo_qos [Topo-QoS] = training-free centrality "
            "on the DEPENDS_ON projection. "
            "NOTE: this harness runs gl/gl_qos on the NATIVE graph (unlike "
            "reproduce/main_table.py, which runs them on the projection), which is "
            "why they are reported as GAT-N/GAT-N-QoS."
        ),
    )
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    p.add_argument("--warmup-t0", type=int, default=None,
                    help="T_0 for CosineAnnealingWarmRestarts (default: max(50, epochs//4))")
    p.add_argument("--multitask-weight", type=float, default=0.5,
                    help="CriticalityLoss weight for per-dimension R/M/A/V MSE term")
    p.add_argument("--ranking-weight", type=float, default=0.3,
                    help="CriticalityLoss weight for the ListMLE ranking term")
    p.add_argument("--pairwise-ranking-weight", type=float, default=0.1,
                    help="CriticalityLoss weight for the pairwise margin-ranking term")
    p.add_argument("--rm-consistency-weight", type=float, default=0.0,
                    help="CriticalityLoss weight for RM consistency regularization on unlabeled nodes. "
                    "Default 0.0: the GNN and RM diagnostic pathways are trained independently. "
                    "Pass 0.1 (the pre-decoupling default) to reproduce the ablation arm.")
    p.add_argument("--rank-normalize-features", action="store_true",
                    help="Within-graph rank-normalize node features (BASE_METRIC_KEYS columns). "
                         "Off by default; ablation arm against the raw-feature path.")
    p.add_argument("--rank-normalize-labels", action="store_true",
                    help="Use within-graph rank normalization instead of IQR+sigmoid for label "
                         "targets. Off by default; ablation arm against the IQR+sigmoid path.")
    p.add_argument("--qos-injection", choices=["pooled", "typed"], default="pooled",
                    help="'pooled' (default): QoS edge dims mean-pooled with the edge-type "
                         "one-hot through one shared projection. 'typed': QoS gets its own "
                         "per-relation-type projection (RQ3 injection-site re-test).")
    p.add_argument(
        "--eval-population", default="application",
        choices=["application", "app_lib", "labeled"],
        help="Node population every variant is scored on. Defaults to "
             "'application', matching reproduce/main_table.py and "
             "cli/loso_evaluate.py.",
    )
    p.add_argument(
        "--jobs", "-j", type=int, default=1,
        help="Number of concurrent fit processes across (scenario, fold, seed) triplets (default: 1 = serial). "
             "Safe on CUDA: uses 'spawn' multiprocessing context with per-worker thread capping.",
    )
    p.add_argument(
        "--torch-threads", type=int, default=1,
        help="torch.set_num_threads per worker process (default: 1). Keeps intra-op parallelism from fighting across workers.",
    )
    p.add_argument(
        "--resume", action="store_true",
        help="Reuse cached per-seed fit results if scenario/fold/seed hyperparameters match.",
    )
    p.add_argument(
        "--device", default="auto", choices=["auto", "cuda", "cpu"],
        help="Device for model training/inference (default: auto -> cuda if available else cpu)",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    skip = [s.strip() for s in args.skip.split(",") if s.strip()]

    dev_desc = "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    if dev_desc == "cuda":
        dev_desc += f" ({torch.cuda.get_device_name(0)})"

    logger.info("Per-Domain K-Fold Evaluation")
    logger.info("  Cache:     %s", args.cache_dir)
    logger.info("  Output:    %s", args.output_dir)
    logger.info("  Device:    %s", dev_desc)
    logger.info("  Jobs:      %d concurrent fit(s), %d thread(s) each", args.jobs, args.torch_threads)
    logger.info("  Resume:    %s", "on" if args.resume else "off")
    logger.info("  Layer:     %s", args.layer)
    logger.info("  k:         %s", args.k)
    logger.info("  Seeds:     %s", seeds)
    logger.info("  Mode:      %s", args.mode)
    logger.info("  Variant:   %s", args.variant)
    logger.info("  Skip:      %s", skip if skip else "(none)")

    if not args.cache_dir.exists():
        logger.error("Cache dir not found: %s", args.cache_dir)
        logger.error("See cli/loso_evaluate.py's module docstring for the cache-population loop.")
        return 2

    # K-fold trains and tests within one scenario's own graph — unlike LOSO,
    # a single scenario is a valid target.
    bundles = discover_scenarios(args.cache_dir, skip=skip, min_scenarios=1)
    logger.info("Loaded %d scenarios for k-fold evaluation.", len(bundles))

    t0 = time.time()
    report = run_kfold(
        bundles=bundles, k=args.k, seeds=seeds, output_dir=args.output_dir,
        layer=args.layer, epochs=args.epochs, lr=args.lr,
        hidden=args.hidden, heads=args.heads, layers=args.layers,
        dropout=args.dropout, mode=args.mode, variant=args.variant,
        weight_decay=args.weight_decay, warmup_T0=args.warmup_t0,
        multitask_weight=args.multitask_weight,
        rm_consistency_weight=args.rm_consistency_weight,
        ranking_weight=args.ranking_weight,
        pairwise_ranking_weight=args.pairwise_ranking_weight,
        rank_normalize_features=args.rank_normalize_features,
        rank_normalize_labels=args.rank_normalize_labels,
        qos_injection=args.qos_injection,
        eval_population=args.eval_population,
        device=args.device,
        jobs=args.jobs,
        torch_threads=args.torch_threads,
        resume=args.resume,
        cache_dir=args.cache_dir,
        skip=skip,
    )
    elapsed = time.time() - t0
    logger.info("K-fold evaluation complete in %.1f s.", elapsed)

    write_results_json(report, args.output_dir / "results.json")
    write_per_fold_csv(report, args.output_dir / "per_fold_metrics.csv")
    write_summary_md(report, args.output_dir / "summary.md")

    print()
    print("=" * 64)
    print(f"  K-Fold ρ = {report.overall_mean_rho:.4f} ± {report.overall_std_rho:.4f}"
          f"  (n_scenarios = {report.n_scenarios}, k = {report.k_folds})")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
