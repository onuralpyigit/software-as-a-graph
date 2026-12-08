#!/usr/bin/env python3
"""
reproduce/extract_attention.py — Block G: ATM Case Study — Attention Extraction
============================================================================

Extracts HGT attention weights from a trained NodeCriticalityGNN and writes
them to attention_weights.json for rendering as an annotated subgraph.

HGT uses multi-head attention internally. This tool monkey-patches HGTConv
forward() to capture `alpha` (attention coefficients) per layer × head ×
edge. Compatible with torch_geometric >= 2.0.

Output: output/atm_case_study/attention_weights.json
  {
    "layer_<l>": {
      "<src_type>__<rel>__<dst_type>": {
        "edges": [[src_idx, dst_idx], ...],
        "heads": [[head0_alpha, ...], ...],   # (E, H)
        "mean_alpha": [float, ...]            # (E,) mean across heads
      }
    }
  }

Usage
-----
  # Use ATM checkpoint if available, otherwise train fresh on atm_system.json
  python reproduce/extract_attention.py
  python reproduce/extract_attention.py --scenario av_system --checkpoint output/my_ckpt
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger(__name__)

_RESULTS_DIR = Path("output/atm_case_study")
_LOSO_CACHE  = Path("output/loso_cache")
_SCENARIOS   = Path("data/scenarios")


# ── Attention capture ─────────────────────────────────────────────────────────

class _AttentionCapture:
    """Context manager that patches HGTConv to expose attention weights."""

    def __init__(self):
        self.weights: Dict[int, Dict] = {}  # layer_idx → per-rel attention

    def attach(self, model):
        """Register forward hooks on every HGTConv layer."""
        self._hooks = []
        for layer_idx, conv in enumerate(model.convs):
            hook = conv.register_forward_hook(
                self._make_hook(layer_idx)
            )
            self._hooks.append(hook)
        return self

    def detach(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def _make_hook(self, layer_idx: int):
        capture = self

        def hook(module, inputs, outputs):
            # HGTConv returns (out_dict, alpha_dict) if return_attention_weights=True
            # but vanilla forward returns just out_dict. We access internal alpha if stored.
            # PyG >= 2.3: HGTConv stores _alpha on the module after forward.
            alpha_dict = getattr(module, "_alpha", None)
            if alpha_dict is None:
                return
            capture.weights[layer_idx] = {}
            for rel_key, alpha in alpha_dict.items():
                if alpha is None:
                    continue
                src_t, etype, dst_t = rel_key
                key = f"{src_t}__{etype}__{dst_t}"
                capture.weights[layer_idx][key] = alpha.detach().cpu().numpy()

        return hook


@contextlib.contextmanager
def _capture_hgt_alpha():
    """Capture per-edge attention from HGTConv on PyG versions without an API for it.

    `HGTConv.forward` in PyG 2.x accepts no `return_attention_weights`, so the
    previous implementation always hit its own TypeError branch and emitted an
    empty result — every "attention" figure in this study was silently an empty
    dict. HGTConv concatenates all relations into one bipartite edge index and
    calls `propagate` once; inside `message` the attention is exactly the return
    value of `torch_geometric.utils.softmax`. We intercept that symbol where
    hgt_conv imported it, so the captured tensor *is* the alpha the layer used —
    no reimplementation of the scoring formula, and nothing about the forward
    pass changes.
    """
    import torch_geometric.nn.conv.hgt_conv as _hgt

    captured: List[Any] = []
    original = _hgt.softmax

    def _recording_softmax(src, index=None, ptr=None, num_nodes=None, *args, **kwargs):
        out = original(src, index, ptr, num_nodes, *args, **kwargs)
        captured.append(out.detach())
        return out

    _hgt.softmax = _recording_softmax
    try:
        yield captured
    finally:
        _hgt.softmax = original


def _extract_via_return_attention_weights(
    model, x_dict, edge_index_dict, edge_attr_dict
) -> Dict[str, Dict]:
    """Run the encoder layer by layer, capturing each HGTConv's attention."""
    h = {nt: model.input_proj[nt](x_dict[nt]) for nt in x_dict if nt in model.input_proj}
    all_weights: Dict[str, Dict] = {}

    # HGTConv builds its bipartite edge index by iterating edge_index_dict in order,
    # so the captured alpha rows follow that same concatenation order.
    rel_order = [(rel, edge_index_dict[rel].size(1)) for rel in edge_index_dict]

    for layer_idx, (conv, edge_enc) in enumerate(zip(model.convs, model.edge_encoders)):
        if edge_attr_dict:
            h = edge_enc(h, edge_index_dict, edge_attr_dict)

        with _capture_hgt_alpha() as captured:
            h_new = conv(h, edge_index_dict)

        layer_key = f"layer_{layer_idx}"
        all_weights[layer_key] = {}

        if captured:
            # One propagate() per layer → one softmax call over the concatenated index.
            alpha = captured[-1].cpu().numpy()          # (E_total, heads)
            offset = 0
            for rel, n_edges in rel_order:
                src_t, etype, dst_t = rel
                block = alpha[offset:offset + n_edges]
                offset += n_edges
                if block.size == 0:
                    continue
                ei_np = edge_index_dict[rel].cpu().numpy().T.tolist()
                all_weights[layer_key][f"{src_t}__{etype}__{dst_t}"] = {
                    "edges":      ei_np,
                    "heads":      block.tolist(),
                    "mean_alpha": block.mean(axis=-1).tolist(),
                }
            if offset != alpha.shape[0]:
                logger.warning(
                    "Attention rows (%d) do not match summed relation edges (%d) in "
                    "layer %d; relation slicing may be misaligned.",
                    alpha.shape[0], offset, layer_idx,
                )

        if isinstance(h_new, dict):
            for nt in h_new:
                if h_new[nt] is not None:
                    h[nt] = h_new[nt]

    return all_weights


# ── Data loading ──────────────────────────────────────────────────────────────

def _load_scenario(scenario: str, cache_dir: Optional[Path] = None) -> Tuple[Any, Dict, Dict, Dict]:
    """Load graph + metrics from cache or raw scenario JSON."""
    from saag.core.graph_io import build_graph_from_json as _build_graph_from_json
    from saag.evaluation.harness_data import (
        parse_failure_impact as _parse_failure_impact,
        parse_quality_scores as _parse_quality_scores,
        remap_node_ids as _remap_node_ids,
    )
    from saag.prediction.data_preparation import extract_structural_metrics_dict

    json_path = _SCENARIOS / f"{scenario}.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Scenario JSON not found: {json_path}")
    topology = json.loads(json_path.read_text())
    g = _build_graph_from_json(topology)

    base_cache = Path(cache_dir) if cache_dir is not None else _LOSO_CACHE
    cache = base_cache / scenario
    struct, sim, rm = {}, {}, {}
    if cache.exists():
        p_struct = cache / "structural_metrics.json"
        if p_struct.exists():
            struct = extract_structural_metrics_dict(json.loads(p_struct.read_text()))

        p_sim = cache / "failure_impact.json"
        if p_sim.exists():
            sim_raw = json.loads(p_sim.read_text())
            sim = _parse_failure_impact(sim_raw)

        p_rm = cache / "quality_scores.json"
        if p_rm.exists():
            rm_raw = json.loads(p_rm.read_text())
            rm = _parse_quality_scores(rm_raw)

        graph_nodes = set(str(n) for n in g.nodes())
        sim = _remap_node_ids(sim, graph_nodes)
        rm = _remap_node_ids(rm, graph_nodes)

    return g, struct, sim, rm


# ── Main extraction ───────────────────────────────────────────────────────────

def run_extraction(
    scenario: str,
    checkpoint_dir: Optional[Path],
    output_dir: Path,
    seed: int = 42,
    hidden: int = 64,
    num_heads: int = 4,
    num_layers: int = 3,
    dropout: float = 0.2,
    num_epochs: int = 100,
    device: Optional[str] = "auto",
) -> Path:
    import torch
    from saag.prediction.data_preparation import networkx_to_hetero_data, create_node_splits
    from saag.prediction.models.core import build_node_gnn

    torch.manual_seed(seed)
    np.random.seed(seed)

    target_device = torch.device(
        "cuda" if (device == "cuda" or (device in ("auto", None) and torch.cuda.is_available())) else "cpu"
    )
    print(f"  Device: {target_device}")

    print(f"  Loading scenario: {scenario}")
    g, struct, sim, rm = _load_scenario(scenario)

    conv = networkx_to_hetero_data(g, struct, sim, rm)
    data = conv.hetero_data
    create_node_splits(data, seed=seed)

    # Build or load model
    if checkpoint_dir and (checkpoint_dir / "best_model.pt").exists():
        print(f"  Loading checkpoint: {checkpoint_dir}")
        model = build_node_gnn(data.metadata(), hidden_channels=hidden,
                               num_heads=num_heads, num_layers=num_layers, dropout=dropout)
        model.load_state_dict(torch.load(checkpoint_dir / "best_model.pt", map_location=target_device))
        model.to(target_device)
    else:
        print(f"  No checkpoint found — training {num_epochs} epochs on {scenario}")
        from saag.prediction.trainer import GNNTrainer
        model = build_node_gnn(data.metadata(), hidden_channels=hidden,
                               num_heads=num_heads, num_layers=num_layers, dropout=dropout)
        model.to(target_device)
        ckpt_dir = output_dir / "checkpoint"
        trainer = GNNTrainer(model=model, checkpoint_dir=str(ckpt_dir),
                             lr=3e-4, num_epochs=num_epochs, patience=20)
        trainer.train(data)

    model.eval()
    print("  Extracting attention weights ...")

    x_dict  = {nt: data[nt].x.to(target_device) for nt in data.node_types if hasattr(data[nt], "x")}
    ei_dict = {rel: data[rel].edge_index.to(target_device) for rel in data.edge_types}
    ea_dict = {rel: data[rel].edge_attr.to(target_device) for rel in data.edge_types
               if hasattr(data[rel], "edge_attr")}

    with torch.no_grad():
        attn_data = _extract_via_return_attention_weights(model, x_dict, ei_dict, ea_dict)

    # Attach node ID mapping for interpretability
    node_id_map = conv.node_id_map  # {type: [nid, ...]}

    output: Dict[str, Any] = {
        "scenario": scenario,
        "seed": seed,
        "model_config": {
            "hidden_channels": hidden, "num_heads": num_heads,
            "num_layers": num_layers, "dropout": dropout,
        },
        "node_id_map": {nt: list(ids) for nt, ids in node_id_map.items()},
        "attention_by_layer": attn_data,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "attention_weights.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"  Saved: {out_path}")
    return out_path


# ── Console summary ───────────────────────────────────────────────────────────

def _print_attention_summary(attn_path: Path):
    data = json.loads(attn_path.read_text())
    attn = data.get("attention_by_layer", {})
    node_ids = data.get("node_id_map", {})

    print(f"\n  Attention Summary — {data.get('scenario', '?')}")
    for layer_key in sorted(attn):
        print(f"  {layer_key}:")
        rels = attn[layer_key]
        if not rels:
            print("    (no attention captured — HGTConv version may not expose alpha)")
            continue
        for rel_key, info in rels.items():
            edges = info.get("edges", [])
            means = info.get("mean_alpha", [])
            top_n = sorted(zip(means, edges), reverse=True)[:5]
            print(f"    {rel_key}  (E={len(edges)} edges)")
            for alpha, (src, dst) in top_n:
                src_t = rel_key.split("__")[0]
                dst_t = rel_key.split("__")[2]
                src_name = (node_ids.get(src_t, []) + ["?"])[src] if isinstance(src, int) else "?"
                dst_name = (node_ids.get(dst_t, []) + ["?"])[dst] if isinstance(dst, int) else "?"
                print(f"      α={alpha:.4f}  {src_name} → {dst_name}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Block G: Extract HGT attention weights.")
    p.add_argument("--scenario", default="atm_system",
                   help="Scenario name (default: atm_system)")
    p.add_argument("--checkpoint", type=Path, default=None,
                   help="Path to checkpoint dir with best_model.pt")
    p.add_argument("--output-dir", type=Path, default=_RESULTS_DIR)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--epochs", type=int, default=100,
                   help="Epochs to train if no checkpoint (default: 100)")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                   help="Device to use for training/inference (default: auto).")
    return p.parse_args()


def main():
    args = parse_args()
    print(f"\n  Block G — ATM Case Study: Attention Extraction")
    out_path = run_extraction(
        scenario=args.scenario,
        checkpoint_dir=args.checkpoint,
        output_dir=args.output_dir,
        seed=args.seed,
        hidden=args.hidden,
        num_heads=args.heads,
        num_layers=args.layers,
        num_epochs=args.epochs,
        device=args.device,
    )
    _print_attention_summary(out_path)
    print("\n  Done. Run: python reproduce/render_attention_subgraph.py")


if __name__ == "__main__":
    main()
