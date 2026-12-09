"""Unit tests for M1 deployment_model='brokers' ablation and M3 scenario-level drift CIs."""
from __future__ import annotations

from pathlib import Path

from saag.core.graph_io import load_graph
from saag.simulation.message_flow_simulator import MessageFlowSimulator
from saag.testbed.deployment import build_deployment
from saag.validation.fidelity import summarize
from saag.simulation.calibration import TelemetryTrace

ROOT = Path(__file__).resolve().parents[1]


def test_deployment_model_brokers_builds_broker_stations_without_host_cpu_sharing():
    src = ROOT / "data" / "scenarios" / "tiny_system.json"
    g = load_graph(src)
    # Give every Node cpu_cores=1 so shared host CPU differs from unshared brokers_only
    for n, d in g.nodes(data=True):
        if d.get("type") == "Node":
            d["cpu_cores"] = 1

    res_brokers = MessageFlowSimulator(
        g, duration=15.0, seed=42, deployment_model="brokers",
        qos_semantics="dds", rng_streams="per_process", replica_aware=True,
        record_events=True,
    ).run()
    res_stations = MessageFlowSimulator(
        g, duration=15.0, seed=42, deployment_model="stations",
        qos_semantics="dds", rng_streams="per_process", replica_aware=True,
        record_events=True,
    ).run()

    # Both modes should emit broker forward events and valid deliveries
    tb = TelemetryTrace.from_records(res_brokers.events, 0.0, 15.0)
    ts = TelemetryTrace.from_records(res_stations.events, 0.0, 15.0)
    kinds_b = {e["kind"] for e in tb.events}
    kinds_s = {e["kind"] for e in ts.events}
    assert "forward" in kinds_b and "deliver" in kinds_b
    assert "forward" in kinds_s and "deliver" in kinds_s

    # Under cpu_cores=1, stations adds host-CPU queueing so p50/p95 latencies differ
    sb = summarize(tb)
    ss = summarize(ts)
    assert sb["latency_p50"] != ss["latency_p50"]


def test_brokers_and_stations_differ_by_host_pooling_when_cpu_cores_unset():
    """With cpu_cores unset, stations pools capacity=len(apps) across co-located apps (M/G/k),
    whereas brokers keeps per-app single-server stations (M/G/1)."""
    src = ROOT / "data" / "scenarios" / "tiny_system.json"
    g = load_graph(src)
    plan = build_deployment(src, open_loop=True, qos_semantics="dds")

    def _run(dm: str):
        r = MessageFlowSimulator(
            g, duration=15.0, seed=42, target_utilization=plan["target_utilization"],
            behavior_model="open_loop", deployment_model=dm,
            qos_semantics="dds", rng_streams="per_process", replica_aware=True,
            record_events=True,
        ).run()
        return summarize(TelemetryTrace.from_records(r.events, 0.0, 15.0))

    sb = _run("brokers")
    ss = _run("stations")
    # Pooled multi-server capacity reduces median queueing latency relative to isolated single-server stations
    common = sorted(set(sb["latency_p50"]) & set(ss["latency_p50"]))
    assert common
    assert sum(ss["latency_p50"][t] <= sb["latency_p50"][t] for t in common) >= len(common) - 1


def test_scenario_level_drift_ci_deduplicates_topologies():
    from reproduce.drift_sensitivity_and_cis import compute_scenario_level_summary

    da = {
        "per_scenario": {
            f"s{i}": {
                "calibrated_tolerances": {
                    "topic_rate": 0.05, "delivery_rate": 0.1,
                    "latency_p50": 0.6 + 0.05 * i, "latency_p95": 0.5 + 0.02 * i,
                    "deadline_miss_share": 0.05,
                },
                "heldout_fp_flags": [False, False],
                "followup_h23_tp_flag": True,
                "followup_h23_drifted_metrics": ["delivery_rate"] + (["latency_p95"] if i < 5 else []),
            }
            for i in range(8)
        }
    }
    de = {
        "part2_fresh_docker": {
            "per_scenario": {
                name: {
                    "calibrated_tolerances": {
                        "topic_rate": 0.05, "delivery_rate": 0.1,
                        "latency_p50": 0.7, "latency_p95": 0.6,
                        "deadline_miss_share": 0.05,
                    },
                    "heldout_unperturbed": [{"calibrated": False}] * 3,
                    "rate_plus_service_drift": [{"calibrated": True, "metrics": ["delivery_rate", "latency_p50"]}] * 2,
                    "latency_only_drift": [{"calibrated": True, "metrics": ["delivery_rate", "latency_p50"]}] * 2,
                }
                for name in ("s0", "fresh1", "fresh2", "fresh3")  # s0 overlaps study1_cv
            }
        }
    }
    res = compute_scenario_level_summary(da, de)
    assert res["scenario_level_cis"]["unique_topologies_n11"]["fp_any_rep"]["n"] == 11
    assert res["scenario_level_cis"]["unique_topologies_n11"]["fp_any_rep"]["k"] == 0
    assert res["scenario_level_cis"]["study1_cv_n8"]["h23_latency_family_tp"]["k"] == 5


def test_h23_replication_blinding_and_schedule():
    import ast
    from reproduce import h2_3_faithful_replication as h23

    src = (ROOT / "reproduce" / "h2_3_faithful_replication.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    top_imports = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module)
    forbidden = {"saag.validation.fidelity", "saag.simulation.message_flow_simulator", "reproduce._stats"}
    assert not (top_imports & forbidden)

    sched = h23.build_schedule()
    assert len(sched) == 28
    assert len({j["job_id"] for j in sched}) == 28
