"""Unit tests for the faithful blinded H2.1 replication runner."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from reproduce import h2_1_faithful_replication as h21
from saag.testbed.compose import write_testbed
from saag.testbed.deployment import build_deployment


def test_require_frozen_guard(tmp_path: Path) -> None:
    unfrozen = tmp_path / "PREREG.md"
    unfrozen.write_text("# Protocol\n**Status: DRAFT**\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        h21.require_frozen(prereg_path=unfrozen, allow_unfrozen=False)

    # allow_unfrozen bypasses for dry-runs
    h21.require_frozen(prereg_path=unfrozen, allow_unfrozen=True)

    # Frozen file passes
    frozen = tmp_path / "PREREG_FROZEN.md"
    frozen.write_text("# Protocol\n**Status: FROZEN (2026-12-01)**\n", encoding="utf-8")
    h21.require_frozen(prereg_path=frozen, allow_unfrozen=False)

    # Real committed protocol must be frozen
    h21.require_frozen()


def test_sweep_module_has_no_top_level_simulator_or_comparison_imports() -> None:
    """Blinding invariant: module-level imports in the runner must not import simulator or stats."""
    src = Path(h21.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {
        "MessageFlowSimulator",
        "compare_steady_state",
        "fidelity_significance_v2",
        "exact_wilcoxon",
    }
    top_level_names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top_level_names.add(mod)
            for alias in node.names:
                top_level_names.add(alias.name)
    assert not (top_level_names & forbidden), f"Blinding violation: {top_level_names & forbidden}"


def test_build_schedule_is_deterministic_and_interleaved() -> None:
    sched1 = h21.build_schedule()
    sched2 = h21.build_schedule()
    assert sched1 == sched2
    assert len(sched1) == 13 * 3 == 39
    assert len({j["job_id"] for j in sched1}) == 39
    # Must interleave scenarios (not all 3 reps of every scenario consecutive)
    consecutive_same = sum(
        1 for a, b in zip(sched1, sched1[1:]) if a["scenario"] == b["scenario"]
    )
    assert consecutive_same < 10


def test_analyze_refuses_unsealed_manifest(tmp_path: Path) -> None:
    manifest = {
        "protocol": "docs/research/fidelity/PREREGISTRATION_H2_1.md",
        "git": {"commit": "deadbeef", "dirty": False},
        "status": "in_progress",
        "duration_s": 10.0,
        "warmup_s": 1.0,
        "scenarios": ["atm"],
        "schedule": [{"order": 0, "job_id": "atm__rep0", "scenario": "atm", "rep": 0, "key_seed": 1}],
        "completed": {},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SystemExit, match="BLINDING GUARD"):
        h21.analyze_sealed_sweep(tmp_path)


def test_execute_job_retries_on_failure_and_archives_valid_run(tmp_path: Path) -> None:
    src = h21.resolve_scenario_path("tiny_system")
    plan = build_deployment(src, open_loop=True, qos_semantics="dds")
    tb_dir = write_testbed(plan, tmp_path / "tb_tiny", duration_s=4.0, seed=42)
    job = {"order": 0, "job_id": "tiny_system__rep0", "scenario": "tiny_system", "rep": 0, "key_seed": 999}

    calls = {"n": 0}

    def flaky_runner(tb, duration_s, warmup_s, seed, mode):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"meta": {"returncode": 1, "start_unix": 0.0}, "cpu_p95": {}, "last_seen": None}
        return h21.measured_run(tb, duration_s, warmup_s, seed, mode="local")

    res = h21.execute_job(
        job,
        tb_dir,
        plan,
        tmp_path,
        mode="local",
        duration_s=4.0,
        warmup_s=1.0,
        runner=flaky_runner,
    )
    assert res["valid"] is True
    assert res["attempt_succeeded"] == 1
    assert len(res["failures"]) == 1
    assert "non-zero returncode" in res["failures"][0]["reason"]
    archive_path = tmp_path / res["trace_rel"]
    assert archive_path.exists()
    assert h21.sha256_file(archive_path) == res["trace_sha256"]

    # Attempts audit log records both failed and succeeded attempts
    attempts = [json.loads(l) for l in (tmp_path / "attempts.jsonl").read_text().splitlines() if l.strip()]
    assert len(attempts) == 2
    assert attempts[0]["valid"] is False
    assert attempts[1]["valid"] is True


def test_end_to_end_local_sweep_and_sealed_analysis(tmp_path: Path) -> None:
    """Verify full two-phase blinded sweep -> sealed analyze pipeline locally on tiny_system."""
    h21.main(
        [
            "sweep",
            "--mode",
            "local",
            "--scenarios",
            "tiny_system",
            "--duration",
            "4.0",
            "--warmup",
            "1.0",
            "--reps",
            "2",
            "--output",
            str(tmp_path),
        ]
    )
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "sealed"
    assert len(manifest["completed"]) == 2
    assert all(r["valid"] for r in manifest["completed"].values())

    md_path = tmp_path / "RESULTS_H2_1.md"
    h21.main(["analyze", "--output", str(tmp_path), "--results-md", str(md_path)])
    analysis = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    assert analysis["audit"]["valid_jobs"] == 2
    assert analysis["H2_1_rep_primary"]["n"] == 1
    assert analysis["descriptive_p95"]["n"] == 1
    assert "S0_within_35pct" in analysis["descriptive_p95"]
    assert md_path.exists()
    assert "Faithful Replication Results" in md_path.read_text(encoding="utf-8")
