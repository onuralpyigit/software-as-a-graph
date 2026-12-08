"""
reproduce/_provenance.py — provenance stamping and shared artifact JSON I/O
===========================================================================

Every reproduce artifact records which commit, dirty state, corpus digest, and
configuration produced it. This module also centralises loading artifacts from
``results/`` (with transparent fallback to ``data/benchmarks/``) and writing
provenance-stamped JSON outputs.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from saag.evaluation.harness_data import corpus_digest

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
DATA_BENCHMARKS_DIR = ROOT / "data" / "benchmarks"
_MANIFEST = ROOT / "data" / "scenarios" / "MANIFEST.json"


def _git(*args: str) -> Optional[str]:
    """Run a git command, returning None outside a repository or without git."""
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def stamp(**config: Any) -> Dict[str, Any]:
    """Provenance block for an artifact: commit state plus the run's own config."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--", ".", ":(exclude)results")
    return {
        "commit": commit,
        "dirty": bool(status) if status is not None else None,
        "corpus_digest": corpus_digest(),
        "config": dict(config),
    }


def load_artifact(
    name: str,
    results_dir: Path = RESULTS_DIR,
    benchmarks_dir: Path = DATA_BENCHMARKS_DIR,
) -> Optional[Dict[str, Any]]:
    """Load *name* from *results_dir*, falling back to *benchmarks_dir*; None if absent."""
    p = results_dir / name
    if p.exists():
        return json.loads(p.read_text())
    alt = benchmarks_dir / name
    if alt.exists():
        return json.loads(alt.read_text())
    return None


def require_artifact(
    name: str,
    results_dir: Path = RESULTS_DIR,
    benchmarks_dir: Path = DATA_BENCHMARKS_DIR,
) -> Dict[str, Any]:
    """Load *name* from *results_dir* or *benchmarks_dir*, raising FileNotFoundError if absent."""
    data = load_artifact(name, results_dir=results_dir, benchmarks_dir=benchmarks_dir)
    if data is None:
        raise FileNotFoundError(
            f"Artifact '{name}' not found in {results_dir} or {benchmarks_dir}."
        )
    return data


def write_stamped_json(
    path: Path,
    payload: Dict[str, Any],
    *,
    base_provenance: Optional[Mapping[str, Any]] = None,
    mirror_dirs: Sequence[Path] = (),
    trailing_newline: bool = False,
    **config: Any,
) -> Path:
    """Attach provenance to *payload* and write formatted JSON to *path* (and optional *mirror_dirs*)."""
    if base_provenance is not None:
        merged_cfg = {**dict(base_provenance.get("config", {})), **config}
        payload["provenance"] = {**dict(base_provenance), "config": merged_cfg}
    else:
        payload["provenance"] = stamp(**config)

    text = json.dumps(payload, indent=2, sort_keys=False)
    if trailing_newline:
        text += "\n"

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    for d in mirror_dirs:
        d.mkdir(parents=True, exist_ok=True)
        target = d / path.name
        if target.resolve() != path.resolve():
            target.write_text(text)
    return path


__all__ = [
    "ROOT",
    "RESULTS_DIR",
    "DATA_BENCHMARKS_DIR",
    "corpus_digest",
    "stamp",
    "load_artifact",
    "require_artifact",
    "write_stamped_json",
]
