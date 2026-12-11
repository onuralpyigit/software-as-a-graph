"""Independently authored 7-container native MQTT 5.0 smart-building IoT mesh.

Intentionally imports ZERO modules from ``saag``. Communicates exclusively over
two dedicated official ``eclipse-mosquitto:2.0`` broker containers via
``paho-mqtt`` MQTT 5.0 clients, executing real GIL-releasing SHA-256 CPU work
across conjunctive (``all_of``) and disjunctive (``any_of``) reactive services.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import paho.mqtt.client as mqtt

# topic -> (mqtt_qos, broker_host, payload_bytes)
TOPIC_SPECS: Dict[str, Tuple[int, str, int]] = {
    "temp_readings": (0, "iot-h_broker_ingest", 512),
    "motion_events": (1, "iot-h_broker_ingest", 256),
    "env_state": (1, "iot-h_broker_ingest", 512),
    "hvac_cmd": (1, "iot-h_broker_control", 256),
}

# host -> (service_name, mode, inputs, output_topic, rate_hz, cpu_iters)
ROLE_CONFIGS: Dict[str, Tuple[str, str, List[str], Optional[str], float, int]] = {
    "H_temp": ("temp_sensor", "periodic", [], "temp_readings", 10.0, 5000),
    "H_motion": ("motion_sensor", "periodic", [], "motion_events", 20.0, 2500),
    "H_aggregator": ("env_aggregator", "any_of", ["temp_readings", "motion_events"], "env_state", 8.0, 7500),
    "H_controller": ("hvac_controller", "all_of", ["temp_readings", "env_state"], "hvac_cmd", 15.0, 7000),
    "H_actuator": ("building_actuator", "sink", ["motion_events", "env_state", "hvac_cmd"], None, 0.0, 4000),
}

STALENESS_S: Dict[str, float] = {
    "temp_readings": 0.45,
    "motion_events": 0.30,
    "env_state": 0.50,
    "hvac_cmd": 0.35,
}


def cpu_work(seed_bytes: bytes, iterations: int) -> bytes:
    acc = seed_bytes or b"\x00" * 64
    for _ in range(iterations):
        acc = hashlib.sha256(acc).digest()
    return acc


class JsonlLogger:
    def __init__(self, path: str, service_name: str) -> None:
        self.service = service_name
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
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
        with self._lock:
            self._fh.write(json.dumps(rec) + "\n")

    def close(self) -> None:
        with self._lock:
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


def connect_broker(
    client_id: str,
    broker_host: str,
    subs: List[Tuple[str, int]],
    inbox: "queue.Queue[Tuple[str, float, dict]]",
    keepalive_s: int = 2,
) -> mqtt.Client:
    connected = threading.Event()
    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=client_id,
        protocol=mqtt.MQTTv5,
    )
    client.max_inflight_messages_set(1000)
    client.reconnect_delay_set(min_delay=0.2, max_delay=1.0)

    def on_connect(c, _u, _f, rc, _props=None):
        ok = not rc.is_failure if hasattr(rc, "is_failure") else (rc == 0)
        if ok:
            for t, q in subs:
                c.subscribe(f"iot/{t}", qos=q)
            connected.set()

    def on_message(_c, _u, msg):
        recv_t = time.time()
        try:
            data = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return
        topic = msg.topic.split("/", 1)[1] if "/" in msg.topic else msg.topic
        inbox.put((topic, recv_t, data))

    client.on_connect = on_connect
    client.on_message = on_message

    deadline = time.time() + 30.0
    while time.time() < deadline:
        try:
            client.connect(broker_host, 1883, keepalive=keepalive_s)
            client.loop_start()
            if connected.wait(timeout=5.0):
                return client
            client.loop_stop()
        except Exception:
            time.sleep(0.2)
    raise TimeoutError(f"Could not connect to MQTT broker {broker_host}:1883")


def main() -> None:
    host = os.environ["HOST_ID"]
    service_name, mode, inputs, output_topic, rate_hz, cpu_iters = ROLE_CONFIGS[host]
    keepalive_s = int(os.environ.get("MQTT_KEEPALIVE_S", "2"))

    # Group topics by broker host so each service connects only to needed brokers.
    needed_brokers: Dict[str, List[Tuple[str, int]]] = {}
    for t in inputs:
        q, bhost, _ = TOPIC_SPECS[t]
        needed_brokers.setdefault(bhost, []).append((t, q))
    if output_topic is not None:
        _, bhost, _ = TOPIC_SPECS[output_topic]
        needed_brokers.setdefault(bhost, [])

    inbox: "queue.Queue[Tuple[str, float, dict]]" = queue.Queue()
    clients: Dict[str, mqtt.Client] = {}
    for idx, (bhost, subs) in enumerate(sorted(needed_brokers.items())):
        clients[bhost] = connect_broker(
            f"iot-{service_name}-{idx}-{os.getpid()}", bhost, subs, inbox, keepalive_s=keepalive_s
        )

    logger = JsonlLogger(f"{os.environ['TELEMETRY_DIR']}/{host}.jsonl", service_name)
    t0, dur = wait_for_start()
    end_t = t0 + dur

    last_fresh: Dict[str, float] = {t: t0 for t in inputs}
    fresh_lock = threading.Lock()
    stop = threading.Event()

    def worker() -> None:
        while not stop.is_set():
            try:
                topic, recv_t, data = inbox.get(timeout=0.05)
            except queue.Empty:
                continue
            start_t = time.time()
            cpu_work(data.get("pad", "").encode("utf-8")[:64], cpu_iters)
            done_t = time.time()
            created = float(data["created"])
            with fresh_lock:
                last_fresh[topic] = done_t
            logger.emit(
                "saag.deliver",
                topic,
                **{
                    "saag.publisher": data["publisher"],
                    "saag.created_unix_s": created,
                    "saag.latency_ms": (done_t - created) * 1000.0,
                    "saag.service_ms": (done_t - start_t) * 1000.0,
                    "saag.transit_ms": max(0.0, (recv_t - created) * 1000.0),
                    "messaging.message.id": int(data["seq"]),
                },
            )

    w_thread = threading.Thread(target=worker, daemon=True)
    if inputs:
        w_thread.start()

    if output_topic is not None and rate_hz > 0:
        out_qos, out_broker, out_size = TOPIC_SPECS[output_topic]
        out_client = clients[out_broker]
        pad = "0" * max(0, out_size - 96)
        period = 1.0 / rate_hz
        nxt = t0
        seq = 0
        while True:
            now = time.time()
            if now >= end_t:
                break
            if nxt > now:
                time.sleep(min(nxt - now, 0.02))
                continue
            nxt += period
            now = time.time()

            should_emit = True
            if mode == "all_of":
                with fresh_lock:
                    should_emit = all((now - last_fresh.get(t, 0.0)) <= STALENESS_S[t] for t in inputs)
            elif mode == "any_of":
                with fresh_lock:
                    should_emit = any((now - last_fresh.get(t, 0.0)) <= STALENESS_S[t] for t in inputs)

            if not should_emit:
                continue

            if mode == "periodic":
                cpu_work(b"sensor", cpu_iters)
                now = time.time()

            seq += 1
            msg = json.dumps({
                "seq": seq,
                "publisher": service_name,
                "created": now,
                "pad": pad,
            }, separators=(",", ":")).encode("utf-8")
            info = out_client.publish(f"iot/{output_topic}", payload=msg, qos=out_qos)
            # Only emit saag.publish once handed to MQTT client (independent of broker crash).
            _ = info
            logger.emit("saag.publish", output_topic, **{"messaging.message.id": seq})
    else:
        while time.time() < end_t:
            time.sleep(0.05)

    stop.set()
    if inputs:
        w_thread.join(timeout=2.0)
    for c in clients.values():
        c.loop_stop()
        c.disconnect()
    logger.close()


if __name__ == "__main__":
    main()
