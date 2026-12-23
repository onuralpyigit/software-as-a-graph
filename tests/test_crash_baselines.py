"""Closed-form crash baselines with declared trigger policies (reproduce/crash_baselines.py)."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from scipy.stats import spearmanr

from reproduce.crash_baselines import r_infra_policies, rho_lower_bound
from reproduce.edt_revision_analyses import r_infra
from saag.testbed.deployment import build_deployment

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mesh():
    return build_deployment(ROOT / "examples" / "independent_dds_mesh" / "architecture.json",
                            open_loop=False, qos_semantics="dds")


def test_policies_close_the_cascade(mesh):
    # lidar feeds vision (all_of) and tracker (any_of, still fed by radar); planner needs vision.
    assert r_infra(mesh, "H_lidar")["stalled"] == {"lidar_node"}
    res = r_infra_policies(mesh, "H_lidar")
    assert res["stalled"] == {"lidar_node", "vision_node", "planner_node"}
    # lost: lidar_scan 10 Hz x 2 readers; expected: 20 + radar 20 + fused 30 + safety_cmd 10.
    assert res["impact"] == pytest.approx(20 / 80)


def test_any_of_survives_one_lost_input(mesh):
    assert r_infra_policies(mesh, "H_radar")["stalled"] == {"radar_node"}


def test_matches_r_infra_without_a_cascade(mesh):
    for host in ("H_radar", "H_planner", "H_safety"):
        a, b = r_infra(mesh, host), r_infra_policies(mesh, host)
        assert a["stalled"] == b["stalled"]
        assert a["impact"] == pytest.approx(b["impact"])


def test_open_loop_plan_is_unchanged():
    plan = build_deployment(ROOT / "data" / "scenarios" / "realworld_edgex.json", open_loop=True)
    for target in ("B0", "N0"):
        a, b = r_infra(plan, target), r_infra_policies(plan, target)
        assert a["stalled"] == b["stalled"]
        assert a["impact"] == pytest.approx(b["impact"])


def test_rho_lower_bound_is_never_violated():
    rng = random.Random(0)
    for _ in range(300):
        base = [rng.random() for _ in range(9)]
        x, y, z = ([v + rng.uniform(0, 0.6) * rng.random() for v in base] for _ in range(3))
        rho = lambda p, q: spearmanr(p, q).correlation  # noqa: E731
        assert rho(x, z) >= rho_lower_bound(rho(x, y), rho(y, z)) - 1e-9
    assert rho_lower_bound(1.0, 0.7) == pytest.approx(0.7)
