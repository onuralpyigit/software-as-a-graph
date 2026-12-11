"""Unit tests for the native MQTT 5.0 / Eclipse Mosquitto testbed back-end.

Runs without Docker, ``mosquitto``, or ``paho-mqtt`` installed: checks M2S
properties P1 (plan preservation), P2 (MQTT 5.0 QoS mapping & caveats),
P3 (compose & chaos compilation), wire envelope round-trip, and S2M black-box
broker transit calibration vs. default abstention.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("simpy")

from saag.simulation.calibration import TelemetryCalibrator, TelemetryTrace, make_event  # noqa: E402
from saag.simulation.runtime.faults import FaultSpec  # noqa: E402
from saag.testbed.chaos import plan_actions  # noqa: E402
from saag.testbed.compose import compose_spec, container_name, write_testbed  # noqa: E402
from saag.testbed.deployment import build_deployment  # noqa: E402
from saag.testbed.mqtt import (  # noqa: E402
    MQTT_BASE_PORT,
    _decode_sample,
    _encode_sample,
    mqtt_broker_endpoints,
    mqtt_caveats,
    mqtt_qos_spec,
    mqtt_topic_name,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_scenario(tmp_path: Path, brokers: bool = True) -> Path:
    data = {
        "nodes": [{"id": "H1", "name": "H1"}, {"id": "H2", "name": "H2"}],
        "brokers": [{"id": "B0", "name": "B0"}, {"id": "B1", "name": "B1"}] if brokers else [],
        "topics": [
            {
                "id": "t_rel",
                "name": "t_rel",
                "frequency": 20,
                "size": 128,
                "qos": {
                    "reliability": "RELIABLE",
                    "durability": "TRANSIENT_LOCAL",
                    "transport_priority": "HIGH",
                },
                "deadline_ms": 250,
                "history_depth": 10,
            },
            {
                "id": "t_be",
                "name": "t_be",
                "frequency": 10,
                "size": 64,
                "qos": {"reliability": "BEST_EFFORT", "durability": "VOLATILE"},
            },
        ],
        "applications": [
            {"id": "S", "name": "S", "app_type": "sensor"},
            {"id": "P", "name": "P", "app_type": "processor"},
            {"id": "K", "name": "K", "app_type": "actuator"},
        ],
        "libraries": [],
        "relationships": {
            "publishes_to": [{"from": "S", "to": "t_rel"}, {"from": "P", "to": "t_be"}],
            "subscribes_to": [{"from": "P", "to": "t_rel"}, {"from": "K", "to": "t_be"}],
            "routes": (
                [{"from": "B0", "to": "t_rel"}, {"from": "B1", "to": "t_rel"}]
                if brokers else []
            ),
            "runs_on": (
                [{"from": "S", "to": "H1"}, {"from": "P", "to": "H2"}, {"from": "K", "to": "H2"}]
                + ([{"from": "B0", "to": "H1"}, {"from": "B1", "to": "H1"}] if brokers else [])
            ),
            "connects_to": [{"from": "H1", "to": "H2"}],
            "uses": [],
        },
    }
    p = tmp_path / ("brokered.json" if brokers else "brokerless.json")
    p.write_text(json.dumps(data))
    return p


# ── P1: Plan preservation & transport selection ──────────────────────────────

def test_mqtt_plan_preserves_dds_plan_fields(tmp_path):
    sc = _make_scenario(tmp_path, brokers=True)
    dds_plan = build_deployment(sc, transport="dds")
    mqtt_plan = build_deployment(sc, transport="mqtt")

    for key in ("topics", "apps", "brokers", "hosts", "links", "network"):
        assert mqtt_plan[key] == dds_plan[key]
    assert "transport" not in dds_plan
    assert mqtt_plan["transport"] == "mqtt"
    assert mqtt_plan["mqtt"]["default_broker"] == "B0"
    eps = mqtt_plan["mqtt"]["brokers"]
    assert eps["B0"] == {"host": "H1", "container": "saag-H1", "port": MQTT_BASE_PORT}
    assert eps["B1"] == {"host": "H1", "container": "saag-H1", "port": MQTT_BASE_PORT + 1}


def test_auto_transport_selects_mqtt_for_brokered_and_dds_for_brokerless(tmp_path):
    p_brk = build_deployment(_make_scenario(tmp_path, brokers=True), transport="auto")
    p_no = build_deployment(_make_scenario(tmp_path, brokers=False), transport="auto")
    assert p_brk.get("transport") == "mqtt"
    assert p_no.get("transport", "dds") == "dds"


def test_mqtt_rejects_brokerless_and_invalid_transport(tmp_path):
    with pytest.raises(ValueError, match="Broker"):
        build_deployment(_make_scenario(tmp_path, brokers=False), transport="mqtt")
    with pytest.raises(ValueError, match="transport"):
        build_deployment(_make_scenario(tmp_path, brokers=True), transport="kafka")


# ── P2: MQTT 5.0 QoS mapping, caveats, and wire envelope ─────────────────────

def test_mqtt_qos_mapping():
    spec = mqtt_qos_spec({
        "reliability": "RELIABLE",
        "durability": "TRANSIENT_LOCAL",
        "history_depth": 10,
        "deadline_ms": 250,
        "liveliness_lease_s": 1.0,
    })
    assert spec == {
        "qos": 1,
        "retain": True,
        "history_keep_last_local": 10,
        "message_expiry_interval": 1,
        "keepalive_s": 2,
    }
    be = mqtt_qos_spec({"reliability": "BEST_EFFORT", "durability": "VOLATILE"})
    assert be == {"qos": 0, "retain": False, "history_keep_last_local": 100}
    assert mqtt_topic_name("sensor/temp+1#a") == "saag/sensor_temp_1_a"
    assert mqtt_topic_name("hb", "replica.A") == "saag/replica.A/hb"


def test_mqtt_caveats_logged_deterministically(tmp_path):
    plan = build_deployment(_make_scenario(tmp_path, brokers=True), transport="mqtt")
    caveats = plan["mqtt"]["caveats"]
    attrs = {c["attribute"] for c in caveats}
    assert {"transport_priority", "deadline_ms", "durability", "routers", "liveliness_lease_s", "saag.forward"} <= attrs
    route_cav = next(c for c in caveats if c["attribute"] == "routers")
    assert route_cav["topics"] == ["t_be"]
    assert route_cav["default_broker"] == "B0"


def test_mqtt_corpus_topologies_endpoints_and_caveats():
    for rel, expect_unrouted in (
        ("data/scenarios/scenario_14_realworld_homeassistant.json", False),
        ("data/scenarios/scenario_15_realworld_edgex.json", True),
        ("data/scenarios/scenario_04_healthcare.json", False),
    ):
        plan = build_deployment(ROOT / rel, transport="mqtt", qos_semantics="dds", open_loop=True)
        assert plan["transport"] == "mqtt"
        assert len(plan["mqtt"]["brokers"]) == len(plan["brokers"])
        # Ports on any shared host must be distinct.
        by_host = {}
        for b, ep in plan["mqtt"]["brokers"].items():
            by_host.setdefault(ep["host"], []).append(ep["port"])
        for ports in by_host.values():
            assert len(ports) == len(set(ports))
        attrs = {c["attribute"] for c in plan["mqtt"]["caveats"]}
        assert ("routers" in attrs) is expect_unrouted


def test_mqtt_wire_envelope_round_trip():
    sample = {"msg_id": 42, "publisher": "S", "created": 1234.567, "size": 256}
    raw_compact = _encode_sample(sample, carry_payload=False)
    assert _decode_sample(raw_compact) == sample
    raw_padded = _encode_sample(sample, carry_payload=True)
    assert len(raw_padded) == 256
    assert _decode_sample(raw_padded) == sample
    assert _decode_sample(b"\x00") is None


# ── P3: Compose & chaos compilation ──────────────────────────────────────────

def test_mqtt_compose_and_write_testbed(tmp_path):
    plan = build_deployment(_make_scenario(tmp_path, brokers=True), transport="mqtt")
    spec = compose_spec(plan, 30.0)
    svc = spec["services"][container_name("H1")]
    assert svc["image"] == "saag-testbed-mqtt:latest"
    assert svc["build"]["dockerfile"] == "Dockerfile.mqtt"
    assert "--transport" in svc["command"]
    assert svc["command"][svc["command"].index("--transport") + 1] == "mqtt"

    out = write_testbed(plan, tmp_path / "tb_mqtt", 30.0)
    assert (out / "Dockerfile.mqtt").exists()
    assert not (out / "Dockerfile").exists()


def test_mqtt_chaos_native_broker_caveats(tmp_path):
    plan = build_deployment(_make_scenario(tmp_path, brokers=True), transport="mqtt")
    faults = [
        FaultSpec("B0", "crash", 10.0),
        FaultSpec("B1", "freeze", 12.0, 4.0),
        FaultSpec("B0", "slowdown", 5.0, 3.0, {"k": 4.0}),
        FaultSpec("B1", "omission", 6.0, 3.0, {"p": 0.5}),
        FaultSpec("H1", "crash", 15.0),
        FaultSpec("H1|H2", "link_flap", 8.0, 4.0, {"deterministic": True}),
    ]
    cp = plan_actions(faults, plan, 30.0)
    controls = {(a.target, tuple(sorted(a.control.items()))) for a in cp.actions if a.kind == "control"}
    assert ("B0", (("crashed", True),)) in controls
    assert ("B1", (("frozen", True),)) in controls
    assert ("B1", ()) in controls
    assert [u["mode"] for u in cp.unsupported] == ["slowdown", "omission"]
    assert any(a.kind == "docker" and a.argv == ["docker", "kill", "saag-H1"] for a in cp.actions)
    assert any(a.kind == "partition" for a in cp.actions)


# ── S2M black-box broker transit calibration vs. abstention ──────────────────

def test_s2m_broker_transit_abstains_by_default_and_fits_when_enabled(tmp_path):
    plan = build_deployment(_make_scenario(tmp_path, brokers=True), transport="mqtt")
    records = []
    for i in range(1, 25):
        t = float(i) * 0.1
        records.append(make_event(t, "saag.publish", "S", "t_rel", **{"messaging.message.id": i}))
        records.append(make_event(
            t + 0.01, "saag.deliver", "P", "t_rel",
            publisher="S", latency_ms=10.0, service_ms=8.0, transit_ms=0.8 + (i % 3) * 0.2,
            **{"messaging.message.id": i},
        ))
    tr = TelemetryTrace.from_records(records, start_s=0.0, end_s=3.0)

    # Default: abstains on internal broker service time when saag.forward is absent.
    prof_default = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(tr, plan=plan)
    assert prof_default.broker_service_time_dist == {}
    assert "broker_service_source" not in prof_default.provenance

    # Opt-in black-box transit residual calibration: M/M/1 inversion S = W / (1 + lam * W).
    prof_transit = TelemetryCalibrator(warmup_s=0.0, infer_policies=False).calibrate(
        tr, plan=plan, infer_broker_transit=True
    )
    assert "B0" in prof_transit.broker_service_time_dist
    fit_b0 = prof_transit.broker_service_time_dist["B0"]
    assert fit_b0["observed_transit_mean_s"] == pytest.approx(0.001, rel=0.05)
    lam = fit_b0["arrival_hz"]
    assert lam > 0 and lam * fit_b0["mean_s"] < 0.81
    assert fit_b0["mean_s"] == pytest.approx(fit_b0["observed_transit_mean_s"] / (1.0 + lam * fit_b0["observed_transit_mean_s"]), rel=0.05)
    assert prof_transit.provenance["broker_service_source"] == "blackbox_transit_residual"
    assert prof_transit.provenance["broker_transit_inferred"] == ["B0"]
