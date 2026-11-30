"""Unit tests for noise-calibrated steady-state tolerances and family-split drift detection."""
from __future__ import annotations

from saag.simulation.calibration import TelemetryTrace, make_event
from saag.validation.fidelity import DEFAULT_TOLERANCES, calibrate_tolerances, detect_drift


def _synthetic_trace(rate_mult: float = 1.0, lat_ms: float = 10.0, dur_s: float = 20.0) -> TelemetryTrace:
    recs = []
    n_msgs = int(round(10 * dur_s * rate_mult))
    dt = dur_s / max(1, n_msgs)
    for i in range(n_msgs):
        t = i * dt
        recs.append(make_event(t, "saag.publish", "A0", "T0"))
        recs.append(make_event(t + lat_ms / 1000.0, "saag.deliver", "A1", "T0",
                               publisher="A0", latency_ms=lat_ms, service_ms=lat_ms * 0.5))
    return TelemetryTrace.from_records(recs, start_s=0.0, end_s=dur_s)


def test_calibrate_tolerances_adapts_noisy_latency_and_preserves_tight_rates():
    sim = _synthetic_trace(rate_mult=1.0, lat_ms=10.0)
    # Emulation has ~40% nominal p50/p95 latency offset but exact rates
    baselines = [
        _synthetic_trace(rate_mult=1.0, lat_ms=16.5),
        _synthetic_trace(rate_mult=1.0, lat_ms=17.0),
    ]
    tols = calibrate_tolerances(sim, baselines, margin=1.25, quantile=0.90)
    assert tols["topic_rate"] == DEFAULT_TOLERANCES["topic_rate"]
    assert tols["delivery_rate"] == DEFAULT_TOLERANCES["delivery_rate"]
    assert tols["latency_p50"] > DEFAULT_TOLERANCES["latency_p50"]

    # Held-out unperturbed run: default tolerances false-alarm, calibrated do not
    held_out_nom = _synthetic_trace(rate_mult=1.0, lat_ms=16.8)
    d_def = detect_drift(sim, held_out_nom)
    d_cal = detect_drift(sim, held_out_nom, tolerances=tols)
    assert d_def["drifted"] is True and d_def["latency_drifted"] is True
    assert d_cal["drifted"] is False
    assert d_cal["delivery_drifted"] is False and d_cal["latency_drifted"] is False

    # Genuine rate shift triggers delivery_drifted under calibrated tolerances
    held_out_rate = _synthetic_trace(rate_mult=1.5, lat_ms=16.8)
    d_rate = detect_drift(sim, held_out_rate, tolerances=tols)
    assert d_rate["drifted"] is True and d_rate["delivery_drifted"] is True

    # Genuine 3x latency slowdown triggers latency_drifted under calibrated tolerances
    held_out_slow = _synthetic_trace(rate_mult=1.0, lat_ms=45.0)
    d_slow = detect_drift(sim, held_out_slow, tolerances=tols)
    assert d_slow["drifted"] is True and d_slow["latency_drifted"] is True
    assert d_slow["delivery_drifted"] is False
