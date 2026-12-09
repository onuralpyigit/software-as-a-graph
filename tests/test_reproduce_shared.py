"""Unit tests for shared SDK evaluation helpers, reproduce internal modules, and CLI decoupling."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from scipy.stats import t as t_dist, ttest_1samp

from reproduce import _corpus, _fidelity, _latex, _provenance, _stats
from saag.analysis.antipattern_detector import DEFAULT_EXCLUDED_PATTERNS
from saag.evaluation import harness_data, priors

ROOT = Path(__file__).resolve().parents[1]


def test_no_reproduce_imports_in_saag_cli_or_api() -> None:
    """Architectural invariant: saag/, cli/, and api/ must never import from reproduce/."""
    violations: list[str] = []
    for pkg in ("saag", "cli", "api"):
        pkg_dir = ROOT / pkg
        if not pkg_dir.exists():
            continue
        for py_file in sorted(pkg_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "reproduce" or alias.name.startswith("reproduce."):
                            violations.append(f"{py_file.relative_to(ROOT)}:{node.lineno} import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "reproduce" or mod.startswith("reproduce."):
                        violations.append(f"{py_file.relative_to(ROOT)}:{node.lineno} from {mod}")
    assert not violations, "Forbidden reproduce imports found:\n" + "\n".join(violations)


def test_default_excluded_patterns_canonical_constant() -> None:
    assert DEFAULT_EXCLUDED_PATTERNS == ["DEEP_PIPELINE"]


def test_harness_data_helpers() -> None:
    assert len(harness_data.ALL_SCENARIOS) == 7
    assert len(_corpus.FOLDS) == 12
    digest = harness_data.corpus_digest()
    assert isinstance(digest, str) and len(digest) == 64
    assert digest == _provenance.corpus_digest()

    assert harness_data.is_sparse({
        "a": {"composite": 0.0},
        "b": {"composite": 0.0},
        "c": {"composite": 0.5},
        "d": {"composite": 0.0},
        "e": {"composite": 0.0},
        "f": {"composite": 0.0},
    }) is True
    assert harness_data.is_sparse({
        "a": {"composite": 0.2},
        "b": {"composite": 0.4},
        "c": {"composite": 0.5},
    }) is False

    g = nx.DiGraph()
    g.add_node("A0", type="Application", weight=2.5)
    g.add_node("T0", type="Topic", weight=9.9)
    g.add_edge("A0", "T0", type="PUBLISHES", weight=3.0, qos_weight=4.5, reliability=1.0)
    remapped = harness_data.remap_node_ids({"a00": 0.9}, set(g.nodes))
    assert remapped == {"A0": 0.9}

    masked_g = harness_data.mask_qos_in_graph(g)
    assert masked_g.edges["A0", "T0"]["weight"] == 1.0
    assert masked_g.edges["A0", "T0"]["qos_weight"] == 1.0
    assert masked_g.edges["A0", "T0"]["reliability"] == 0.0
    # Original graph is not mutated
    assert g.edges["A0", "T0"]["weight"] == 3.0

    masked_s = harness_data.mask_qos_in_structural({"A0": {"betweenness": 0.4, "qos_weight": 0.8}})
    assert masked_s["A0"]["betweenness"] == 0.4
    assert masked_s["A0"]["qos_weight"] == 0.0


def test_priors_closed_forms_on_tiny_system() -> None:
    tiny = ROOT / "data" / "scenarios" / "tiny_system.json"
    topo = json.loads(tiny.read_text(encoding="utf-8"))
    cfs = priors.closed_forms(topo)
    assert set(cfs) == set(priors.CLOSED_FORMS)
    for key, scores in cfs.items():
        assert scores, f"{key} produced empty scores"
        assert all(v >= 0.0 for v in scores.values())

    normed = priors.rank_normalise({"a": 10.0, "b": 20.0, "c": 30.0})
    assert normed["a"] < normed["b"] < normed["c"]


def test_provenance_artifact_helpers(tmp_path: Path) -> None:
    res_dir = tmp_path / "results"
    bench_dir = tmp_path / "benchmarks"
    payload = {"metric": 0.75}
    written_path = _provenance.write_stamped_json(res_dir / "artifact.json", payload, seed=42)
    assert written_path.exists()
    assert payload["provenance"]["config"]["seed"] == 42
    assert _provenance.load_artifact("artifact.json", results_dir=res_dir, benchmarks_dir=bench_dir)["metric"] == 0.75
    assert _provenance.load_artifact("missing.json", results_dir=res_dir, benchmarks_dir=bench_dir) is None
    with pytest.raises(FileNotFoundError):
        _provenance.require_artifact("missing.json", results_dir=res_dir, benchmarks_dir=bench_dir)


def test_stats_shared_primitives() -> None:
    assert _stats.clean_float("1.25") == 1.25
    assert _stats.clean_float(float("nan")) is None
    assert _stats.clean_float(None) is None
    assert _stats.mean_opt([1.0, None, 3.0]) == 2.0

    assert _stats.spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert _stats.spearman_rho([1, 1, 1], [1, 2, 3]) is None

    ps = _stats.holm_map({"a": 0.01, "b": 0.04})
    assert ps["a"] == pytest.approx(0.02)
    assert ps["b"] == pytest.approx(0.04)

    rows = [{"name": "x", "p": 0.01}, {"name": "y", "p": 0.04}]
    _stats.holm_in_place(rows)
    assert rows[0]["p_holm"] == pytest.approx(0.02)
    assert rows[1]["p_holm"] == pytest.approx(0.04)

    diffs = [0.2, 0.25, 0.18, 0.3, 0.22, 0.19, 0.28, 0.24]
    hl, (lo, hi) = _stats.hodges_lehmann_ci(diffs)
    assert lo <= hl <= hi
    assert _stats.exact_wilcoxon(diffs, alternative="greater") < 0.01
    assert _stats.rank_biserial(diffs) == pytest.approx(1.0)
    assert _stats.tost_wilcoxon_exact([0.001, -0.001, 0.002, -0.002, 0.0, 0.001, -0.001, 0.002], delta=0.05) < 0.05

    cp_lo, cp_hi = _stats.clopper_pearson_ci(0, 16)
    assert cp_lo == 0.0 and math.isclose(cp_hi, 0.2059, abs_tol=1e-3)


def test_tost_nadeau_bengio_and_weighted_signflip() -> None:
    d = np.array([0.01, -0.02, 0.03, 0.0, 0.015, -0.01, 0.02, 0.005])
    m = 0.05
    out = _stats.tost_t(d, m)
    p_lo = ttest_1samp(d, -m, alternative="greater").pvalue
    p_hi = ttest_1samp(d, m, alternative="less").pvalue
    assert out["p"] == pytest.approx(max(p_lo, p_hi), abs=1e-12)
    half = t_dist.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    assert out["ci90"] == pytest.approx([d.mean() - half, d.mean() + half])
    assert out["equivalence_bound"] == pytest.approx(max(abs(d.mean() - half), abs(d.mean() + half)))

    large = np.full(12, 0.2) + np.linspace(-0.01, 0.01, 12)
    assert _stats.tost_t(large, 0.05)["p"] > 0.5
    assert _stats.tost_wilcoxon_dict(large, 0.05)["p"] > 0.5

    rng = np.random.default_rng(1)
    nb_d = rng.normal(0.05, 0.1, 12)
    assert _stats.nb_corrected_t(nb_d, 0.0)["p"] == pytest.approx(ttest_1samp(nb_d, 0.0).pvalue, abs=1e-12)
    assert _stats.nb_corrected_t(nb_d, 1 / 11)["p"] > _stats.nb_corrected_t(nb_d, 0.0)["p"]

    sf = _stats.weighted_signflip([1.0, 1.0, 1.0, -1.0], [1.0, 1.0, 1.0, 1.0])
    assert sf["delta_weighted"] == pytest.approx(0.5)
    assert sf["p_signflip"] == pytest.approx(10 / 16)


def test_latex_and_fidelity_helpers(tmp_path: Path) -> None:
    assert _latex.latex_escape("Hub & Spoke") == r"Hub \& Spoke"
    assert _latex.fmt_num(-0.125, nd=3) == "$-$0.125"
    assert _latex.fmt_num(0.125, nd=3, sign=True) == "+0.125"
    assert _latex.fmt_num(None) == "---"
    tbl = _latex.booktabs_table("Cap.", "tab:test", "lc", ["ColA", "ColB"], [r"x & 1 \\"])
    assert r"\label{tab:test}" in tbl and r"\toprule" in tbl

    assert _fidelity.resolve_scenario_path("atm").name == "atm_system.json"
    prereg = tmp_path / "PREREG.md"
    prereg.write_text("# Draft\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        _fidelity.require_frozen(prereg)
    _fidelity.require_frozen(prereg, allow_unfrozen=True)
