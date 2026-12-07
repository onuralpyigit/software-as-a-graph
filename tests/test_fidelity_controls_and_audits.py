"""Unit tests for fidelity control experiments and statistical audit helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reproduce import fidelity_controls_and_audits as fca


def test_clopper_pearson_exact_bounds() -> None:
    lo0, hi0 = fca.clopper_pearson_ci(0, 28)
    assert lo0 == 0.0
    assert abs(hi0 - 0.1234) < 0.001

    lo24, hi24 = fca.clopper_pearson_ci(24, 24)
    assert hi24 == 1.0
    assert abs(lo24 - 0.8575) < 0.001

    lo16, hi16 = fca.clopper_pearson_ci(0, 16)
    assert lo16 == 0.0
    assert abs(hi16 - 0.2059) < 0.001


def test_evaluate_exclusion_rule_retain_and_narrow() -> None:
    # Build synthetic 13 scenarios: 3 saturated (>80% CPU), 10 unsaturated with strong improvement
    strong = {}
    for i in range(10):
        strong[f"s{i}"] = {
            "scenario": f"s{i}",
            "excluded": False,
            "max_peak_cpu_p95": 35.0,
            "latency_p50_err_S0": 0.45,
            "latency_p50_err_S2": 0.22 if i < 9 else 0.47,
            "latency_p95_err_S0": 0.30,
            "latency_p95_err_S2": 0.22,
            "seed42_latency_p50_err_S0": 0.45,
            "seed42_latency_p50_err_S2": 0.22 if i < 9 else 0.47,
        }
    for j in range(3):
        strong[f"sat{j}"] = {
            "scenario": f"sat{j}",
            "excluded": False,
            "max_peak_cpu_p95": 101.5,
            "latency_p50_err_S0": 0.55,
            "latency_p50_err_S2": 0.18,
            "latency_p95_err_S0": 0.45,
            "latency_p95_err_S2": 0.18,
        }

    res_keep = fca.evaluate_exclusion_rule(strong)
    assert res_keep["n"] == 10
    assert len(res_keep["excluded_scenarios"]) == 3
    assert res_keep["wins"] == 9
    assert res_keep["narrow_claim"] is False
    assert res_keep["verdict"] == "RETAIN_H2_1_CLAIM_WITH_SATURATION_CAVEAT"

    # Now make unsaturated subset weak (only 6/10 wins and small HL) -> must trigger narrowing
    weak = dict(strong)
    for i in range(4):
        weak[f"s{i}"] = {**strong[f"s{i}"], "latency_p50_err_S0": 0.30, "latency_p50_err_S2": 0.32}
    res_narrow = fca.evaluate_exclusion_rule(weak)
    assert res_narrow["narrow_claim"] is True
    assert res_narrow["verdict"] == "NARROW_TO_CPU_SATURATED_EMULATION"
    assert res_narrow["narrow_reasons"]


def test_pin_compose_to_cores(tmp_path: Path) -> None:
    compose = {
        "name": "saag-test",
        "services": {
            "saag-N0": {"image": "saag-testbed:latest"},
            "saag-N1": {"image": "saag-testbed:latest"},
            "saag-N2": {"image": "saag-testbed:latest"},
        },
    }
    p = tmp_path / "docker-compose.yml"
    p.write_text(json.dumps(compose), encoding="utf-8")
    mapping = fca.pin_compose_to_cores(p, ["N2", "N0", "N1"], ("0", "2", "4"))
    assert mapping == {"saag-N0": "0", "saag-N1": "2", "saag-N2": "4"}
    updated = json.loads(p.read_text(encoding="utf-8"))
    assert updated["services"]["saag-N0"]["cpuset"] == "0"
    assert updated["services"]["saag-N2"]["cpuset"] == "4"
