#!/usr/bin/env python3
"""
Fault-free repeat of the standalone DDS pipeline (examples/independent_dds_pipeline/), needed for the
service-time baseline in Table S31. The original evaluation (independent_dds_eval.py) reused one folder,
so its calibration and evaluation traces were overwritten. Settings are those of the original.

    python reproduce/independent_dds_latency_repeat.py [--out results/independent_dds_latency_repeat]

Runs one calibration and three evaluation runs of 35 s in Docker and keeps every trace. The errors are
computed by latency_baselines.py. Run nothing else on the machine meanwhile.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reproduce.independent_dds_eval import run_independent_pipeline  # noqa: E402
from reproduce.latency_baselines import DURATION_S  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "independent_dds_latency_repeat")
    work = ap.parse_args().out.resolve() / "work"
    if work.exists():
        raise SystemExit(f"{work} exists; refusing to overwrite its traces")
    for run in ("cal", "ss_0", "ss_1", "ss_2"):
        trace = run_independent_pipeline(work / run, DURATION_S)
        print(f"{run}: {len(trace.events)} events", flush=True)


if __name__ == "__main__":
    main()
