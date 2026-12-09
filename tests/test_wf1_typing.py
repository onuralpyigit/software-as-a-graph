"""Unit tests for metamodel well-formedness enforcement (WF1 typing and WF2 identity)."""
from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

from saag.core.graph_io import (
    WF1_SIGNATURES,
    build_graph_from_json,
    load_graph,
    validate_well_formedness,
)

ROOT = Path(__file__).resolve().parents[1]


def test_all_committed_scenarios_pass_wf1_and_wf2():
    scenario_paths = sorted((ROOT / "data" / "scenarios").glob("*.json"))
    network_paths = sorted((ROOT / "data" / "network").glob("*.json"))
    paths = [p for p in scenario_paths + network_paths if p.name != "MANIFEST.json"]
    assert len(paths) >= 15

    total_structural = 0
    for path in paths:
        g = load_graph(path, validate=True)
        raw = json.loads(path.read_text())
        g2 = build_graph_from_json(raw, validate=True)
        assert validate_well_formedness(g, strict=False) == []
        assert validate_well_formedness(g2, strict=False) == []
        total_structural += sum(
            1 for _, _, d in g.edges(data=True)
            if (d.get("type") or "").upper() in WF1_SIGNATURES
        )
    assert total_structural > 10_000


@pytest.mark.parametrize(
    "etype,src_type,dst_type",
    [
        ("PUBLISHES_TO", "Topic", "Application"),
        ("SUBSCRIBES_TO", "Node", "Topic"),
        ("ROUTES", "Application", "Topic"),
        ("RUNS_ON", "Topic", "Node"),
        ("USES", "Application", "Topic"),
        ("CONNECTS_TO", "Node", "Application"),
    ],
)
def test_wf1_rejects_malformed_edge_types(etype, src_type, dst_type):
    g = nx.DiGraph()
    g.add_node("u", type=src_type)
    g.add_node("v", type=dst_type)
    g.add_edge("u", "v", type=etype)
    with pytest.raises(ValueError, match="WF1"):
        validate_well_formedness(g, strict=True)


def test_wf2_rejects_empty_vertex_id():
    g = nx.DiGraph()
    g.add_node("", type="Application")
    with pytest.raises(ValueError, match="WF2"):
        validate_well_formedness(g, strict=True)


def test_build_graph_from_json_rejects_malformed_topology():
    bad = {
        "applications": [{"id": "A1"}],
        "topics": [{"id": "T1"}],
        "relationships": {
            "routes": [{"source": "A1", "target": "T1"}],  # Application cannot ROUTES
        },
    }
    with pytest.raises(ValueError, match="WF1"):
        build_graph_from_json(bad)


def test_wf1_rejects_unrecognized_edge_and_vertex_types():
    g = nx.DiGraph()
    g.add_node("A1", type="Application")
    g.add_node("T1", type="Topic")
    g.add_edge("A1", "T1", type="PUBLISH_TO")  # typo edge type
    with pytest.raises(ValueError, match="WF1"):
        validate_well_formedness(g, strict=True)

    g2 = nx.DiGraph()
    g2.add_node("X1", type="UnknownEntity")
    with pytest.raises(ValueError, match="WF1"):
        validate_well_formedness(g2, strict=True)

    g3 = nx.DiGraph()
    g3.add_node("A1", type="Application")
    g3.add_node("A2", type="Application")
    g3.add_edge("A1", "A2", type="DEPENDS_ON")
    with pytest.raises(ValueError, match="WF1"):
        validate_well_formedness(g3, strict=True, allow_derived=False)
    assert validate_well_formedness(g3, strict=False, allow_derived=True) == []


def test_wf3_rejects_cyclic_uses_and_invalid_trigger_policy():
    g = nx.DiGraph()
    g.add_node("L1", type="Library")
    g.add_node("L2", type="Library")
    g.add_edge("L1", "L2", type="USES")
    g.add_edge("L2", "L1", type="USES")
    with pytest.raises(ValueError, match="WF3"):
        validate_well_formedness(g, strict=True)

    g2 = nx.DiGraph()
    g2.add_node("A1", type="Application", trigger_policy="invalid_policy")
    with pytest.raises(ValueError, match="WF3"):
        validate_well_formedness(g2, strict=True)


def test_independent_dds_pipeline_trigger_policy_regression():
    """Regression for M2: architecture.json declares trigger_policy='all_of'."""
    from saag.simulation.runtime.behavior import policy_for

    arch = ROOT / "examples" / "independent_dds_pipeline" / "architecture.json"
    g = load_graph(arch, validate=True)
    assert policy_for(g.nodes["sensor"]).kind == "periodic"
    assert policy_for(g.nodes["perception"]).kind == "all_of"
    assert policy_for(g.nodes["planner"]).kind == "all_of"
    assert policy_for(g.nodes["monitor"]).kind == "periodic"
