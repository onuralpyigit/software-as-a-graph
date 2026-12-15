"""Unit tests & blinding/protocol guards for reproduce/confirmatory_study.py."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from reproduce import confirmatory_study as cs
from saag.core.graph_io import load_graph
from saag.testbed.compose import compose_spec


def test_require_frozen_guard(tmp_path: Path) -> None:
    unfrozen = tmp_path / "PREREG.md"
    unfrozen.write_text("# Draft\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        cs.require_frozen(prereg_path=unfrozen, allow_unfrozen=False)
    cs.require_frozen(prereg_path=unfrozen, allow_unfrozen=True)
    # Committed PREREGISTRATION.md must carry the frozen 2026-12-14 marker
    cs.require_frozen()


def test_no_top_level_simulator_or_stats_imports() -> None:
    """Blinding invariant: Phase 1 sweep runner must not import simulators or stats at module top level."""
    tree = ast.parse(Path(cs.__file__).read_text(encoding="utf-8"))
    forbidden = {
        "MessageFlowSimulator",
        "TelemetryCalibrator",
        "compare_steady_state",
        "detect_drift",
        "detect_baseline_relative_drift",
        "exact_wilcoxon",
        "hodges_lehmann_ci",
        "scipy",
    }
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                top.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                top.add(node.module.split(".")[0])
            for a in node.names:
                top.add(a.name)
    assert not (top & forbidden), f"Blinding violation: {top & forbidden}"


def test_schedule_sizes_disjoint_seeds_and_same_session_ch3() -> None:
    sched = cs.build_schedule(("ch1", "ch2", "ch3"))
    assert len(sched) == 32 + 32 + 60 == 124
    assert len({j["job_id"] for j in sched}) == 124
    assert len({j["key_seed"] for j in sched}) == 124
    # C-H3 jobs must keep each topology's 5 runs contiguous in one session
    ch3 = [j for j in sched if j["study"] == "ch3"]
    assert len(ch3) == 60
    for i in range(0, 60, 5):
        block = ch3[i : i + 5]
        assert len({j["scenario"] for j in block}) == 1
        assert [j["role"] for j in block] == ["nom", "nom", "nom", "nom_eval", "slow_150"]


def test_analyze_refuses_unsealed_manifest(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(json.dumps({"status": "in_progress", "completed": {}}))
    with pytest.raises(SystemExit, match="BLINDING GUARD"):
        cs.analyze_sealed_sweep(tmp_path)


def test_generated_topologies_pass_wf1_wf3_and_ch1_enforces_true_cpu_caps(tmp_path: Path) -> None:
    if not (cs.CONF_DATA_DIR / "MANIFEST.json").exists():
        pytest.skip("Run `python3 reproduce/confirmatory_study.py generate` first")
    for name, spec in cs.NEW_TOPOLOGY_SPECS.items():
        p = cs.CONF_DATA_DIR / f"{name}.json"
        assert p.exists()
        g = load_graph(p, validate=True)
        assert g.number_of_nodes() > 0
        raw = json.loads(p.read_text())
        assert len(raw["brokers"]) == spec["brokers"]

    # Verify C-H1 plan truly sets cpus=1 on every Docker container in compose_spec
    _, plan_ch1 = cs.build_ch1_plan("conf_dds_robotics", tmp_path)
    assert not plan_ch1["brokers"]
    assert plan_ch1["service_work"] == "cpu"
    cspec = compose_spec(plan_ch1, 35.0)
    assert all(svc.get("cpus") == 1 for svc in cspec["services"].values())

    # Verify C-H2 plan uses native MQTT
    _, plan_ch2 = cs.build_ch2_plan("conf_mqtt_building", tmp_path)
    assert plan_ch2["transport"] == "mqtt"
    assert len(plan_ch2["brokers"]) == 2

    # Verify standby_only_hosts recognizes black-box Mosquitto + standby-replica host N6 on conf_mqtt_clinic
    from saag.testbed.study import standby_only_hosts

    _, plan_clinic = cs.build_ch2_plan("conf_mqtt_clinic", tmp_path)
    assert "N6" in standby_only_hosts(plan_clinic)


def test_archive_telemetry_round_trip_non_empty(tmp_path: Path) -> None:
    from reproduce._fidelity import archive_telemetry
    from saag.simulation.calibration import make_event
    from saag.testbed.study import load_archived

    tb = tmp_path / "tb"
    (tb / "telemetry").mkdir(parents=True)
    rec = make_event(100.5, "saag.publish", "A0", "T0", **{"messaging.message.id": 1})
    (tb / "telemetry" / "N0.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    gz = tmp_path / "out.jsonl.gz"
    sha = archive_telemetry(tb, gz)
    assert len(sha) == 64
    assert gz.stat().st_size > 100 or len(load_archived(gz, 100.0, 10.0).events) == 1
    tr = load_archived(gz, 100.0, 10.0)
    assert len(tr.events) == 1
    assert tr.events[0]["t"] == pytest.approx(0.5)
