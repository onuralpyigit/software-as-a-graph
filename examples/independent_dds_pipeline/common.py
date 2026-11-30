"""Shared IDL types and tiny standalone OpenTelemetry-shaped JSONL logger.

Intentionally imports ZERO modules from ``saag`` so the pipeline is an
independently authored Cyclone DDS application.
"""
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from cyclonedds.core import Policy, Qos
from cyclonedds.idl import IdlStruct
from cyclonedds.idl.types import float64, int64, sequence, uint8
from cyclonedds.util import duration


@dataclass
class SensorMsg(IdlStruct):
    seq: int64
    publisher: str
    created_unix_s: float64
    payload: sequence[uint8]


def make_qos(reliable: bool = True, depth: int = 20, deadline_ms: float = 0.0, lease_s: float = 1.0) -> Qos:
    policies = [
        Policy.Reliability.Reliable(duration(milliseconds=100)) if reliable else Policy.Reliability.BestEffort,
        Policy.Durability.Volatile,
        Policy.History.KeepLast(depth),
        Policy.Liveliness.Automatic(duration(milliseconds=int(lease_s * 1000))),
    ]
    if deadline_ms > 0:
        policies.append(Policy.Deadline(duration(milliseconds=int(deadline_ms))))
    return Qos(*policies)


class JsonlLogger:
    def __init__(self, path: str, service_name: str) -> None:
        self.service = service_name
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a", buffering=1)

    def emit(self, name: str, topic: str, **attrs) -> None:
        rec = {
            "time_unix_s": time.time(),
            "name": name,
            "attributes": {
                "service.name": self.service,
                "messaging.destination.name": topic,
                **attrs,
            },
        }
        self._fh.write(json.dumps(rec) + "\n")

    def close(self) -> None:
        self._fh.close()


def cpu_work(payload_bytes: bytes, iterations: int) -> bytes:
    """Real deterministic CPU work over payload bytes (no time.sleep)."""
    acc = payload_bytes or b"\x00" * 64
    for _ in range(iterations):
        acc = hashlib.sha256(acc).digest()
    return acc


def wait_for_start() -> Tuple[float, float]:
    """Signal readiness and wait for the orchestrator's synchronized start file."""
    ctrl = Path(os.environ["CONTROL_DIR"])
    host = os.environ["HOST_ID"]
    dur = float(os.environ.get("RUN_DURATION_S", "35.0"))
    (ctrl / f"ready-{host}").write_text("ready\n")
    start_file = ctrl / "start.json"
    while not start_file.exists():
        time.sleep(0.05)
    t0 = float(json.loads(start_file.read_text())["start_unix"])
    rem = t0 - time.time()
    if rem > 0:
        time.sleep(rem)
    return t0, dur
