"""Service-time-only latency baseline (reproduce/latency_baselines.py)."""

from __future__ import annotations

import json
import math

import pytest

from reproduce.latency_baselines import SUMMARY, arm_counts, decide, mixture_quantile


def test_exponential_quantile():
    fit = {"dist": "exponential", "mean_s": 0.01, "cv": 1.0}
    assert mixture_quantile([fit], 95) == pytest.approx(-0.01 * math.log(0.05))
    assert mixture_quantile([fit, fit], 50) == pytest.approx(0.01 * math.log(2))


def test_lognormal_quantile_matches_simulator_parameters():
    # mean 10 ms, cv 0.5: the median is mean / sqrt(1 + cv^2), as in ServiceStation.sample_service_time.
    fit = {"dist": "lognormal", "mean_s": 0.01, "cv": 0.5}
    assert mixture_quantile([fit], 50) == pytest.approx(0.01 / math.sqrt(1.25))


def test_mixture_lies_between_its_components():
    a = {"dist": "exponential", "mean_s": 0.001, "cv": 1.0}
    b = {"dist": "exponential", "mean_s": 0.1, "cv": 1.0}
    assert mixture_quantile([a], 50) < mixture_quantile([a, b], 50) < mixture_quantile([b], 50)


def test_decision_rule():
    assert decide(0.05, 0.001) == "explained_by_baseline"
    assert decide(0.06, 0.004) == "simulator_adds_value"
    assert decide(0.06, 0.05) == "inconclusive"


def test_reported_tolerance_counts():
    counts = arm_counts(json.loads(SUMMARY.read_text()))
    assert counts["ch1"]["all"]["S3_S1"] == {"latency_p50": 4, "latency_p95": 7}
    assert counts["ch1"]["all"]["S1"]["latency_p95"] == 5
    assert counts["ch1"]["unsaturated"]["n"] == counts["ch1"]["unsaturated"]["S1"]["latency_p95"] == 5
    assert counts["ch2"]["all"]["S2"]["latency_p95"] == 7
