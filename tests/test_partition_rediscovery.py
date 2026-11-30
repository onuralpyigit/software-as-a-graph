"""Unit tests for DDS post-partition peer rediscovery lag in I_dyn and S2M calibration."""
from __future__ import annotations

import networkx as nx
import pytest

from saag.simulation.calibration import (
    TelemetryCalibrator,
    TelemetryTrace,
    estimate_rediscovery_lag,
    make_event,
)
from saag.simulation.message_flow_simulator import MessageFlowSimulator
from saag.simulation.models import RuntimeTelemetryProfile
from saag.simulation.runtime.faults import FaultSpec, RuntimeFaultMode


def _two_host_graph() -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_node("N0", type="Node")
    g.add_node("N1", type="Node")
    g.add_node("SW0", type="NetworkDevice", role="switch")
    g.add_node("A0", type="Application")
    g.add_node("A1", type="Application")
    g.add_node("T0", type="Topic", frequency=10.0, size=64, qos={"reliability": "RELIABLE"})
    g.add_edge("A0", "T0", type="PUBLISHES_TO")
    g.add_edge("A1", "T0", type="SUBSCRIBES_TO")
    g.add_edge("A0", "N0", type="RUNS_ON")
    g.add_edge("A1", "N1", type="RUNS_ON")
    g.add_edge("N0", "SW0", type="CONNECTS_TO")
    g.add_edge("SW0", "N0", type="CONNECTS_TO")
    g.add_edge("N1", "SW0", type="CONNECTS_TO")
    g.add_edge("SW0", "N1", type="CONNECTS_TO")
    return g


def _first_delivery_after(events, t_heal: float) -> float:
    ts = [
        float(e["time_unix_s"])
        for e in events
        if e["name"] == "saag.deliver" and float(e["time_unix_s"]) >= t_heal
    ]
    assert ts, "expected deliveries after partition healed"
    return min(ts)


def test_rediscovery_lag_fires_only_when_partition_exceeds_lease():
    g = _two_host_graph()
    long_cut = [FaultSpec("SW0", RuntimeFaultMode.TRANSIENT_CRASH, start_s=10.0, duration_s=5.0)]
    short_cut = [FaultSpec("SW0", RuntimeFaultMode.TRANSIENT_CRASH, start_s=10.0, duration_s=0.4)]

    # Default rediscovery_delay_s=0.0 reconnects immediately (~0.1 s at 10 Hz)
    r_default = MessageFlowSimulator(
        g, duration=30.0, seed=42, deployment_model="stations", network_gating=True,
        qos_semantics="dds", liveliness_lease_s=1.0, faults=long_cut, record_events=True,
    ).run()
    assert _first_delivery_after(r_default.events, 15.0) - 15.0 < 1.0

    # With rediscovery_delay_s=5.0 and partition (5 s) >= lease (1 s): ~5 s blackout after heal
    r_redisc = MessageFlowSimulator(
        g, duration=30.0, seed=42, deployment_model="stations", network_gating=True,
        qos_semantics="dds", liveliness_lease_s=1.0, rediscovery_delay_s=5.0,
        faults=long_cut, record_events=True,
    ).run()
    lag = _first_delivery_after(r_redisc.events, 15.0) - 15.0
    assert 4.8 <= lag <= 6.0

    # With partition (0.4 s) < lease (1.0 s): peers do not expire -> immediate resume
    r_short = MessageFlowSimulator(
        g, duration=30.0, seed=42, deployment_model="stations", network_gating=True,
        qos_semantics="dds", liveliness_lease_s=1.0, rediscovery_delay_s=5.0,
        faults=short_cut, record_events=True,
    ).run()
    assert _first_delivery_after(r_short.events, 10.4) - 10.4 < 1.0


def test_deterministic_link_flap_works_without_network_gating():
    g = _two_host_graph()
    cut = [FaultSpec("N0|N1", RuntimeFaultMode.LINK_FLAP, start_s=10.0, duration_s=5.0,
                     params={"deterministic": True})]
    prof = RuntimeTelemetryProfile(rediscovery_delay_s=4.5)
    r = MessageFlowSimulator(
        g, duration=30.0, seed=42, deployment_model="stations", network_gating=False,
        qos_semantics="dds", liveliness_lease_s=1.0, telemetry_profile=prof,
        faults=cut, record_events=True,
    ).run()
    lag = _first_delivery_after(r.events, 15.0) - 15.0
    assert 4.3 <= lag <= 5.5


def test_estimate_rediscovery_lag_recovers_and_abstains():
    plan = {"apps": {"A0": {"hosts": ["N0"]}, "A1": {"hosts": ["N1"]}}}
    recs = [
        make_event(5.0, "saag.deliver", "A1", "T0", publisher="A0", latency_ms=5.0, service_ms=2.0),
        make_event(26.2, "saag.deliver", "A1", "T0", publisher="A0", latency_ms=5.0, service_ms=2.0),
    ]
    tr = TelemetryTrace.from_records(recs, start_s=0.0, end_s=40.0)
    est = estimate_rediscovery_lag(tr, partition_start_s=10.0, partition_end_s=20.0,
                                   isolated_hosts=["N0"], plan=plan, warmup_s=1.0)
    assert est["n_cross_streams_pre"] == 1
    assert est["n_resumed"] == 1
    assert est["rediscovery_delay_s"] == pytest.approx(6.2, abs=1e-6)

    # Without partition_window, calibrator abstains (None)
    prof_abstain = TelemetryCalibrator().calibrate(tr)
    assert prof_abstain.rediscovery_delay_s is None

    # With partition_window, calibrator populates rediscovery_delay_s
    prof_cal = TelemetryCalibrator().calibrate(
        tr, partition_window=(10.0, 20.0), isolated_hosts=["N0"], plan=plan
    )
    assert prof_cal.rediscovery_delay_s == pytest.approx(6.2, abs=1e-6)
