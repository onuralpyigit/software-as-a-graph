"""Independently authored 7-container non-linear Cyclone DDS robotics mesh.

Intentionally imports ZERO modules from ``saag``. Uses real Cyclone DDS IDL
structs, WaitSet polling, and real GIL-releasing SHA-256 CPU work across a
branching/fan-in DAG with both conjunctive (all_of) and disjunctive (any_of)
reactive nodes.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from cyclonedds.core import InstanceState, Policy, Qos, ReadCondition, SampleState, ViewState, WaitSet
from cyclonedds.domain import DomainParticipant
from cyclonedds.idl import IdlStruct
from cyclonedds.idl.types import float64, int64, sequence, uint8
from cyclonedds.pub import DataWriter
from cyclonedds.sub import DataReader, InvalidSample
from cyclonedds.topic import Topic
from cyclonedds.util import duration


@dataclass
class MeshFrame(IdlStruct):
    seq: int64
    publisher: str
    created_unix_s: float64
    payload: sequence[uint8]


TOPIC_SPECS: Dict[str, Tuple[bool, int, int, int]] = {
    # topic: (reliable, depth, deadline_ms, payload_bytes)
    "lidar_scan": (True, 20, 250, 2048),
    "radar_scan": (False, 20, 150, 512),
    "vision_tracks": (True, 20, 250, 512),
    "fused_tracks": (True, 20, 250, 512),
    "motion_plan": (True, 20, 250, 256),
    "safety_cmd": (True, 20, 250, 128),
}

# Per-role configuration: (service_name, mode, inputs, output, rate_hz, cpu_iters)
ROLE_CONFIGS = {
    "H_lidar": ("lidar_node", "periodic", [], "lidar_scan", 10.0, 8000),
    "H_radar": ("radar_node", "periodic", [], "radar_scan", 20.0, 2500),
    "H_vision": ("vision_node", "all_of", ["lidar_scan"], "vision_tracks", 10.0, 10000),
    "H_tracker": ("tracker_node", "any_of", ["lidar_scan", "radar_scan"], "fused_tracks", 10.0, 7500),
    "H_planner": ("planner_node", "all_of", ["vision_tracks", "fused_tracks"], "motion_plan", 10.0, 9000),
    "H_safety": ("safety_node", "any_of", ["fused_tracks", "motion_plan"], "safety_cmd", 10.0, 7000),
    "H_actuator": ("actuator_node", "sink", ["motion_plan", "safety_cmd", "fused_tracks"], None, 0.0, 4000),
}


def make_qos(reliable: bool, depth: int, deadline_ms: int, lease_s: float = 1.0) -> Qos:
    policies = [
        Policy.Reliability.Reliable(duration(milliseconds=100)) if reliable else Policy.Reliability.BestEffort,
        Policy.Durability.Volatile,
        Policy.History.KeepLast(depth),
        Policy.Liveliness.Automatic(duration(milliseconds=int(lease_s * 1000))),
    ]
    if deadline_ms > 0:
        policies.append(Policy.Deadline(duration(milliseconds=deadline_ms)))
    return Qos(*policies)


def cpu_work(data: bytes, iterations: int) -> bytes:
    acc = data or b"\x00" * 64
    for _ in range(iterations):
        acc = hashlib.sha256(acc).digest()
    return acc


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


def wait_for_start() -> Tuple[float, float]:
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


def main() -> None:
    host = os.environ["HOST_ID"]
    service_name, mode, inputs, output_topic, rate_hz, cpu_iters = ROLE_CONFIGS[host]
    domain_id = int(os.environ.get("DDS_DOMAIN_ID", "78"))
    dp = DomainParticipant(domain_id)

    readers: Dict[str, Tuple[DataReader, ReadCondition]] = {}
    ws = WaitSet(dp)
    for tname in inputs:
        rel, depth, dl, _ = TOPIC_SPECS[tname]
        r = DataReader(dp, Topic(dp, f"mesh_{tname}", MeshFrame), qos=make_qos(rel, depth, dl))
        c = ReadCondition(r, SampleState.Any | ViewState.Any | InstanceState.Any)
        ws.attach(c)
        readers[tname] = (r, c)

    writer = None
    out_bytes = 128
    if output_topic:
        rel, depth, dl, out_bytes = TOPIC_SPECS[output_topic]
        writer = DataWriter(dp, Topic(dp, f"mesh_{output_topic}", MeshFrame), qos=make_qos(rel, depth, dl))

    log = JsonlLogger(f"{os.environ['TELEMETRY_DIR']}/{host}.jsonl", service_name)
    t0, dur = wait_for_start()
    stop_at = t0 + dur
    seq = 0
    freshness_window = 0.6

    if mode == "periodic":
        period = 1.0 / rate_hz
        next_t = t0
        payload_seed = b"\x2a" * out_bytes
        while True:
            now = time.time()
            if now >= stop_at:
                break
            if now < next_t:
                time.sleep(min(0.005, next_t - now))
                continue
            digest = cpu_work(payload_seed[:64], cpu_iters)
            buf = (digest * ((out_bytes // len(digest)) + 1))[:out_bytes]
            seq += 1
            writer.write(MeshFrame(seq=seq, publisher=service_name, created_unix_s=time.time(), payload=list(buf)))
            log.emit("saag.publish", output_topic, **{"messaging.message.id": seq})
            next_t += period
    else:
        last_seen: Dict[str, float] = {t: -1e9 for t in inputs}
        last_digest = b"\x11" * 32
        period = (1.0 / rate_hz) if rate_hz > 0 else 0.0
        next_emit = t0 + period

        while time.time() < stop_at:
            ws.wait(duration(milliseconds=10))
            now = time.time()
            for tname, (r, c) in readers.items():
                for s in r.take(N=64, condition=c):
                    if isinstance(s, InvalidSample):
                        continue
                    t_in = time.time()
                    # Per-sample processing CPU work
                    per_in_iters = max(800, cpu_iters // max(1, len(inputs)))
                    last_digest = cpu_work(bytes(s.payload[:64]), per_in_iters)
                    t_out = time.time()
                    last_seen[tname] = t_out
                    log.emit(
                        "saag.deliver", tname,
                        **{
                            "saag.publisher": s.publisher,
                            "saag.latency_ms": (t_out - s.created_unix_s) * 1000.0,
                            "saag.service_ms": (t_out - t_in) * 1000.0,
                            "messaging.message.id": s.seq,
                        },
                    )
            if writer is not None and period > 0:
                now = time.time()
                if now >= next_emit:
                    fresh = [now - last_seen[t] <= freshness_window for t in inputs]
                    can_emit = all(fresh) if mode == "all_of" else any(fresh)
                    if can_emit:
                        buf = (last_digest * ((out_bytes // len(last_digest)) + 1))[:out_bytes]
                        seq += 1
                        writer.write(MeshFrame(seq=seq, publisher=service_name, created_unix_s=now, payload=list(buf)))
                        log.emit("saag.publish", output_topic, **{"messaging.message.id": seq})
                    while next_emit <= now:
                        next_emit += period

    log.close()


if __name__ == "__main__":
    main()
