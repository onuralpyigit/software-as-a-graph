#!/usr/bin/env python3
"""Package SHA-256-verified sealed trace archives for Zenodo deposit (edt-sosym-submission-v1).

Verifies every archived trace's SHA-256 checksum against its sealed manifest.json
before packaging into deterministic versioned tar archives under ``dist/`` alongside
``SHA256SUMS.txt`` and ``ARCHIVE_MANIFEST.json``.

Usage:
    python3 reproduce/package_zenodo_archive.py
    python3 reproduce/package_zenodo_archive.py --include-study1
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "dist"
RELEASE_TAG = "edt-sosym-submission-v1"

SEALED_STUDIES: List[Tuple[str, str]] = [
    ("part3_h2_1_rep", "results/h2_1_faithful_replication"),
    ("part4_h2_3_rep", "results/h2_3_faithful_replication"),
    ("part5_confirmatory_124", "results/confirmatory_study_v1_20261214"),
    ("part6_followup_160", "results/confirmatory_study"),
]

METADATA_NAMES = ("manifest.json", "attempts.jsonl", "summary.json", "analysis.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sealed_study(rel_dir: str) -> Dict[str, Any]:
    study_dir = ROOT / rel_dir
    manifest_path = study_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "sealed":
        raise RuntimeError(f"Manifest not sealed: {manifest_path} (status={manifest.get('status')!r})")

    completed = manifest.get("completed") or {}
    verified_traces: List[Path] = []
    for job_id, rec in sorted(completed.items()):
        trace_rel = rec.get("trace_rel")
        expected_sha = rec.get("trace_sha256") or rec.get("sha256")
        if not trace_rel or not expected_sha:
            raise RuntimeError(f"Missing trace_rel or sha256 in {manifest_path} for {job_id}")
        tpath = study_dir / trace_rel
        if not tpath.exists():
            raise FileNotFoundError(f"Missing sealed trace for {job_id}: {tpath}")
        actual_sha = sha256_file(tpath)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"SHA-256 mismatch for {tpath}: expected {expected_sha}, got {actual_sha}"
            )
        verified_traces.append(tpath)
    if len(verified_traces) != len(completed):
        raise RuntimeError(f"Expected {len(completed)} traces in {study_dir}, verified {len(verified_traces)}")

    meta_files = [study_dir / name for name in METADATA_NAMES if (study_dir / name).exists()]
    return {
        "rel_dir": rel_dir,
        "sealed_utc": manifest.get("sealed_utc"),
        "n_completed": len(completed),
        "n_verified_traces": len(verified_traces),
        "manifest_sha256": sha256_file(manifest_path),
        "files": sorted(meta_files + verified_traces),
    }


def _tar_filter(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


def build_tar(out_path: Path, files: List[Path]) -> Dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Traces are already gzip-compressed (.jsonl.gz), so uncompressed tar avoids
    # redundant re-compression while remaining deterministic and fast to verify.
    with tarfile.open(out_path, "w") as tf:
        for p in files:
            arcname = str(p.relative_to(ROOT))
            tf.add(p, arcname=arcname, filter=_tar_filter)
    size_bytes = out_path.stat().st_size
    return {
        "file": out_path.name,
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / (1024 * 1024), 2),
        "n_files": len(files),
        "sha256": sha256_file(out_path),
    }


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output directory (default: dist/)")
    ap.add_argument("--tag", default=RELEASE_TAG, help="Release tag prefix")
    ap.add_argument(
        "--include-study1",
        action="store_true",
        help="Also archive Study 1 (~12 GiB under results/fidelity_study/) into a separate tar",
    )
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    study_summaries: Dict[str, Any] = {}
    all_files: List[Path] = []
    for key, rel_dir in SEALED_STUDIES:
        info = verify_sealed_study(rel_dir)
        all_files.extend(info.pop("files"))
        study_summaries[key] = info
        print(
            f"[verified] {key:24s} traces={info['n_verified_traces']:3d}  "
            f"manifest_sha256={info['manifest_sha256'][:16]}..."
        )

    archives: List[Dict[str, Any]] = []
    main_tar = out_dir / f"{args.tag}-sealed-traces-parts3-6.tar"
    archives.append(build_tar(main_tar, all_files))
    print(f"[packed]   {main_tar.name} ({archives[-1]['size_mib']} MiB, sha256={archives[-1]['sha256']})")

    if args.include_study1:
        s1_dir = ROOT / "results" / "fidelity_study"
        if not s1_dir.exists():
            raise FileNotFoundError(f"Missing Study 1 directory: {s1_dir}")
        s1_files = sorted(p for p in s1_dir.rglob("*") if p.is_file())
        s1_tar = out_dir / f"{args.tag}-study1-traces.tar"
        archives.append(build_tar(s1_tar, s1_files))
        print(f"[packed]   {s1_tar.name} ({archives[-1]['size_mib']} MiB, sha256={archives[-1]['sha256']})")

    sums_path = out_dir / "SHA256SUMS.txt"
    sums_lines = [f"{a['sha256']}  {a['file']}\n" for a in archives]
    sums_path.write_text("".join(sums_lines), encoding="utf-8")

    manifest_out = {
        "release_tag": args.tag,
        "packaged_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "studies": study_summaries,
        "archives": archives,
    }
    (out_dir / "ARCHIVE_MANIFEST.json").write_text(
        json.dumps(manifest_out, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[done]     Wrote {sums_path.relative_to(ROOT)} and ARCHIVE_MANIFEST.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
