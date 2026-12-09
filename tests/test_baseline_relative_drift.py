"""Tests for baseline-relative (bias-corrected) steady-state drift detection."""
from __future__ import annotations

from saag.simulation.calibration import TelemetryTrace
from saag.validation.fidelity import (
    DEFAULT_TOLERANCES,
    calibrate_baseline_relative_tolerances,
    calibrate_tolerances,
    detect_baseline_relative_drift,
    detect_drift,
)


def _synth_trace(lat_ms: float, rate_hz: float = 10.0, dur_s: float = 10.0, jitter: float = 0.0) -> TelemetryTrace:
    events = []
    n = int(rate_hz * dur_s)
    for topic_idx in range(4):
        topic = f"T{topic_idx}"
        app = f"A{topic_idx}"
        for i in range(n):
            t = i / rate_hz
            lat = lat_ms * (1.0 + jitter * ((i % 3) - 1))
            events.append({"kind": "publish", "t": t, "app": f"P{topic_idx}", "topic": topic, "latency_ms": None})
            events.append({"kind": "deliver", "t": t + lat / 1000.0, "app": app, "topic": topic, "latency_ms": lat})
    return TelemetryTrace(events=events, start_s=0.0, end_s=dur_s)


def test_baseline_relative_tolerances_stay_tight_under_constant_sim_bias() -> None:
    # Simulator predicts 10 ms while counterpart systematically runs at 20 ms (100% sim bias),
    # with only ~3% run-to-run nominal jitter on the counterpart.
    sim = _synth_trace(lat_ms=10.0)
    baselines = [
        _synth_trace(lat_ms=19.8, jitter=0.02),
        _synth_trace(lat_ms=20.0, jitter=0.02),
        _synth_trace(lat_ms=20.3, jitter=0.02),
    ]
    raw_tol = calibrate_tolerances(sim, baselines)
    rel_tol = calibrate_baseline_relative_tolerances(baselines)

    # Raw simulator-vs-obs inflates p50 tolerance past 0.60, whereas baseline-relative stays at floor (0.25).
    assert raw_tol["latency_p50"] > 0.55
    assert rel_tol["latency_p50"] == DEFAULT_TOLERANCES["latency_p50"]
    assert rel_tol["latency_p95"] == DEFAULT_TOLERANCES["latency_p95"]


def test_baseline_relative_catches_moderate_slowdown_missed_by_raw_calibrated() -> None:
    sim = _synth_trace(lat_ms=10.0)
    baselines = [
        _synth_trace(lat_ms=19.8, jitter=0.02),
        _synth_trace(lat_ms=20.0, jitter=0.02),
        _synth_trace(lat_ms=20.2, jitter=0.02),
    ]
    raw_tol = calibrate_tolerances(sim, baselines)
    rel_tol = calibrate_baseline_relative_tolerances(baselines)

    # Held-out nominal trace: neither flags FP
    nominal = _synth_trace(lat_ms=20.1, jitter=0.02)
    assert not detect_drift(sim, nominal, tolerances=raw_tol)["drifted"]
    assert not detect_baseline_relative_drift(baselines, nominal, tolerances=rel_tol)["drifted"]

    # 1.40x pure latency slowdown (20 ms -> 28 ms, zero rate change):
    # Raw sim-vs-obs sees |10 - 28|/28 = 0.643 (borderline/missed if tol > 0.64),
    # while baseline-relative sees |28 - 20|/20 = 0.40 > 0.25 -> clean latency-only detection!
    slowed = _synth_trace(lat_ms=28.0, jitter=0.02)
    res_rel = detect_baseline_relative_drift(baselines, slowed, tolerances=rel_tol)
    assert res_rel["drifted"] is True
    assert res_rel["latency_drifted"] is True
    assert res_rel["delivery_drifted"] is False
    assert "latency_p50" in res_rel["drifted_metrics"]


def test_baseline_relative_handles_single_trace_fallback() -> None:
    single = [_synth_trace(lat_ms=15.0)]
    tol = calibrate_baseline_relative_tolerances(single)
    assert tol == DEFAULT_TOLERANCES
