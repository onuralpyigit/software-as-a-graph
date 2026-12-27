"""Service-time-only latency baseline (reproduce/latency_baselines.py)."""

from __future__ import annotations

import json
import math

import pytest

from reproduce.latency_baselines import (
    SUMMARY,
    arm_counts,
    broker_quantile,
    decide,
    mixture_quantile,
    planned_broker_times,
    predict,
)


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
    assert decide(0.05, 0.001) == "advantage_below_margin"
    assert decide(0.06, 0.004) == "simulator_adds_value"
    assert decide(0.06, 0.05) == "inconclusive"


def test_reported_tolerance_counts():
    counts = arm_counts(json.loads(SUMMARY.read_text()))
    assert counts["ch1"]["all"]["S3_S1"] == {"latency_p50": 4, "latency_p95": 7}
    assert counts["ch1"]["all"]["S1"]["latency_p95"] == 5
    assert counts["ch1"]["unsaturated"]["n"] == counts["ch1"]["unsaturated"]["S1"]["latency_p95"] == 5
    assert counts["ch2"]["all"]["S2"]["latency_p95"] == 7


EXP = {"dist": "exponential", "mean_s": 0.01, "cv": 1.0}


def test_broker_time_is_added_without_queueing():
    # The sum of two exponentials with the same mean is Erlang-2: F(x) = 1 - e^-z (1 + z).
    z = broker_quantile(0.01, [EXP], 95) / 0.01
    assert 1.0 - math.exp(-z) * (1.0 + z) == pytest.approx(0.95, abs=1e-5)
    # Different means a, b: F(x) = 1 - (a e^{-x/a} - b e^{-x/b}) / (a - b).
    x = broker_quantile(0.02, [EXP], 50)
    assert 1.0 - (0.02 * math.exp(-x / 0.02) - 0.01 * math.exp(-x / 0.01)) / 0.01 == pytest.approx(0.5, abs=1e-5)


def test_negligible_broker_time_gives_the_service_time_baseline():
    assert broker_quantile(1e-7, [EXP], 95) == pytest.approx(mixture_quantile([EXP], 95), rel=1e-3)


def test_lognormal_service_with_broker_matches_sampling():
    np = pytest.importorskip("numpy")
    fit = {"dist": "lognormal", "mean_s": 0.004, "cv": 0.2}
    rng, sigma = np.random.default_rng(1), math.sqrt(math.log(1.04))
    draws = rng.exponential(0.002, 400_000) + rng.lognormal(math.log(0.004) - sigma**2 / 2, sigma, 400_000)
    for q in (50, 95):
        assert broker_quantile(0.002, [fit], q) == pytest.approx(float(np.percentile(draws, q)), rel=0.01)


def test_broker_is_the_first_router_and_unrouted_topics_have_none():
    plan = {"target_utilization": 0.5,
            "topics": {"a": {"routers": ["B0", "B1"], "rate_hz": 10.0}, "b": {"routers": ["B0"], "rate_hz": 40.0},
                       "c": {"routers": [], "rate_hz": 5.0}},
            "apps": {"s": {"subscribes": ["a", "b", "c"]}}}
    assert planned_broker_times(plan, {}) == {"B0": pytest.approx(0.01)}
    assert planned_broker_times(plan, {"a": 60.0}) == {"B0": pytest.approx(0.005)}
    p95 = predict(plan, {"s": EXP}, {"B0": 0.01})["latency_p95"]
    assert p95["a"] == p95["b"] > p95["c"] == pytest.approx(1000.0 * mixture_quantile([EXP], 95))
