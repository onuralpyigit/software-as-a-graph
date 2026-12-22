"""Unit tests & blinding/protocol guards for reproduce/confirmatory_study.py."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import simpy

from reproduce import confirmatory_study as cs
from saag.core.graph_io import load_graph
from saag.simulation.calibration import TelemetryCalibrator, TelemetryTrace, make_event
from saag.simulation.message_flow_simulator import MessageFlowSimulator, ProcessorSharingResource
from saag.testbed.compose import compose_spec


def test_require_frozen_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    unfrozen = tmp_path / "PREREG.md"
    unfrozen.write_text("# Draft\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        cs.require_frozen(prereg_path=unfrozen, allow_unfrozen=False, require_clean_git=False)
    cs.require_frozen(prereg_path=unfrozen, allow_unfrozen=True)

    # Clean marker passes when clean git is mocked; dirty tree is rejected
    monkeypatch.setattr(cs, "_git_info", lambda: {"commit": "abc123", "dirty": False})
    cs.require_frozen(require_clean_git=True)

    monkeypatch.setattr(cs, "_git_info", lambda: {"commit": "abc123", "dirty": True})
    with pytest.raises(SystemExit, match="dirty"):
        cs.require_frozen(require_clean_git=True)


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
    assert len(sched) == 32 + 32 + 96 == 160
    assert len({j["job_id"] for j in sched}) == 160
    assert len({j["key_seed"] for j in sched}) == 160
    # H3 jobs must keep each topology's 8 runs contiguous in one session
    ch3 = [j for j in sched if j["study"] == "ch3"]
    assert len(ch3) == 96
    expected_roles = [r for r, _ in cs.CH3_ROLES]
    for i in range(0, 96, 8):
        block = ch3[i : i + 8]
        assert len({j["scenario"] for j in block}) == 1
        assert [j["role"] for j in block] == expected_roles


def test_analyze_refuses_unsealed_manifest(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(json.dumps({"status": "in_progress", "completed": {}}))
    with pytest.raises(SystemExit, match="BLINDING GUARD"):
        cs.analyze_sealed_sweep(tmp_path, write_md=False)


def test_processor_sharing_resource_exact_completion_times() -> None:
    """Analytical check: two jobs of work 1.0 and 2.0 starting at t=0 on capacity=1 finish at t=2.0 and t=3.0."""
    env = simpy.Environment()
    ps = ProcessorSharingResource(env, capacity=1)
    finished = {}

    def _job(name: str, delay: float, work: float):
        if delay > 0:
            yield env.timeout(delay)
        yield ps.serve(work)
        finished[name] = round(float(env.now), 6)

    env.process(_job("j1", 0.0, 1.0))
    env.process(_job("j2", 0.0, 2.0))
    env.run()
    assert finished["j1"] == pytest.approx(2.0, abs=1e-6)
    assert finished["j2"] == pytest.approx(3.0, abs=1e-6)

    # Staggered arrival check: jA(t=0, work=1.0), jB(t=0.5, work=1.0) -> jA finishes 1.5, jB finishes 2.0
    env2 = simpy.Environment()
    ps2 = ProcessorSharingResource(env2, capacity=1)
    fin2 = {}

    def _job2(name: str, delay: float, work: float):
        if delay > 0:
            yield env2.timeout(delay)
        yield ps2.serve(work)
        fin2[name] = round(float(env2.now), 6)

    env2.process(_job2("jA", 0.0, 1.0))
    env2.process(_job2("jB", 0.5, 1.0))
    env2.run()
    assert fin2["jA"] == pytest.approx(1.5, abs=1e-6)
    assert fin2["jB"] == pytest.approx(2.0, abs=1e-6)


def test_cpu_service_time_and_delay_broker_calibration() -> None:
    recs = []
    for i in range(1, 25):
        t = i * 0.1
        recs.append(make_event(t, "saag.publish", "A0", "T0", **{"messaging.message.id": i}))
        # Wall service_ms is inflated (20 ms) while CPU demand service_cpu_ms is 10 ms;
        # transit_ms has median 4.0 ms with one huge outlier (80 ms)
        trn = 80.0 if i == 24 else 4.0
        recs.append(make_event(
            t + 0.024, "saag.deliver", "A1", "T0",
            publisher="A0", latency_ms=24.0, service_ms=20.0, service_cpu_ms=10.0, transit_ms=trn,
        ))
    tr = TelemetryTrace.from_records(recs, start_s=0.0, end_s=2.5)
    plan = {"topics": {"T0": {"routers": ["B0"], "rate_hz": 10.0}}, "mqtt": {"default_broker": "B0"}}

    prof_wall = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(tr, use_cpu_service_time=False)
    prof_cpu = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(tr, use_cpu_service_time=True)
    assert prof_wall.service_time_dist["A1"]["mean_s"] == pytest.approx(0.020, rel=1e-3)
    assert prof_cpu.service_time_dist["A1"]["mean_s"] == pytest.approx(0.010, rel=1e-3)

    prof_dly = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(
        tr, plan=plan, infer_broker_transit=True, broker_transit_mode="delay"
    )
    assert prof_dly.broker_service_time_dist["B0"]["mode"] == "delay"
    assert prof_dly.broker_service_time_dist["B0"]["mean_s"] == pytest.approx(0.004, rel=1e-3)


def test_generated_topologies_pass_wf1_wf3_and_plans_are_sound(tmp_path: Path) -> None:
    if not (cs.CONF_DATA_DIR / "MANIFEST.json").exists():
        pytest.skip("Run `python3 reproduce/confirmatory_study.py generate` first")
    for name, spec in cs.NEW_TOPOLOGY_SPECS.items():
        p = cs.CONF_DATA_DIR / f"{name}.json"
        assert p.exists()
        g = load_graph(p, validate=True)
        assert g.number_of_nodes() > 0
        raw = json.loads(p.read_text())
        assert len(raw["brokers"]) == spec["brokers"]

    # H1 plan enforces cpus=1, brokerless, service_work="cpu", and median service >= 9.5 ms
    src_ch1, plan_ch1 = cs.build_ch1_plan("conf_dds_robotics", tmp_path)
    assert not plan_ch1["brokers"]
    assert plan_ch1["service_work"] == "cpu"
    cspec = compose_spec(plan_ch1, 35.0)
    assert all(svc.get("cpus") == 1 for svc in cspec["services"].values())
    # Smoke run ProcessorSharingResource in MessageFlowSimulator
    g1 = load_graph(src_ch1)
    res_ps = MessageFlowSimulator(
        g1, duration=5.0, seed=42, target_utilization=plan_ch1["target_utilization"],
        behavior_model="open_loop", deployment_model="stations", rng_streams="per_process",
        replica_aware=True, qos_semantics="dds", host_cpu_scheduling="ps", record_events=True,
    ).run()
    assert len(res_ps.events) > 0

    # H2 plan uses native MQTT and standby_only_hosts recognizes black-box Mosquitto host N6
    _, plan_ch2 = cs.build_ch2_plan("conf_mqtt_building", tmp_path)
    assert plan_ch2["transport"] == "mqtt"
    assert len(plan_ch2["brokers"]) == 2
    from saag.testbed.study import standby_only_hosts
    _, plan_clinic = cs.build_ch2_plan("conf_mqtt_clinic", tmp_path)
    assert "N6" in standby_only_hosts(plan_clinic)

    # H3 plans separate busiest-host slowdown from global 1.50x and 1.25x slowdowns
    _, p_nom, p_slows, busiest = cs.build_ch3_plans("conf_dds_robotics", "dds", tmp_path)
    host_changed = sum(
        1 for a, sp in p_slows["slow_150_host"]["apps"].items()
        if sp.get("service_mean_s") and sp["service_mean_s"] > p_nom["apps"][a]["service_mean_s"] * 1.4
    )
    glob_changed = sum(
        1 for a, sp in p_slows["slow_150_global"]["apps"].items()
        if sp.get("service_mean_s") and sp["service_mean_s"] > p_nom["apps"][a]["service_mean_s"] * 1.4
    )
    assert 0 < host_changed < glob_changed
    assert busiest in p_nom["hosts"]


def test_archive_telemetry_round_trip_non_empty(tmp_path: Path) -> None:
    from reproduce._fidelity import archive_telemetry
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


def test_part5_runner_blinding_schedule_and_path_isolation() -> None:
    """Part V (124-run primary study) and Part VI (160-run follow-up) stay blinded and isolated."""
    from reproduce import confirmatory_study_part5 as cs5

    # Freeze marker & AST blinding guard on Part V runner
    cs5.require_frozen()
    tree = ast.parse(Path(cs5.__file__).read_text(encoding="utf-8"))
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
    assert not (top & forbidden), f"Part V blinding violation: {top & forbidden}"

    # 124-job schedule with disjoint seeds and contiguous 5-run C-H3 blocks
    sched = cs5.build_schedule(("ch1", "ch2", "ch3"))
    assert len(sched) == 32 + 32 + 60 == 124
    assert len({j["job_id"] for j in sched}) == 124
    assert len({j["key_seed"] for j in sched}) == 124

    # Strict output & report path isolation from Part VI
    assert cs5.DEFAULT_OUT.name == "confirmatory_study_v1_20261214"
    assert cs5.DEFAULT_OUT != cs.DEFAULT_OUT
    assert cs5.RESULTS_MD.name == "CONFIRMATORY_RESULTS.md"
    assert cs.RESULTS_MD.name == "CONFIRMATORY_RESULTS_PART6.md"
    assert cs5.RESULTS_MD != cs.RESULTS_MD
