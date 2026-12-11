"""
Native MQTT 5.0 / Eclipse Mosquitto transport for the emulated testbed.

`mqtt_qos_spec` and `mqtt_caveats` are pure-data mappings from the model's
topic/plan attributes to MQTT 5.0 policies and explicit caveats, so M2S P1-P3
checks run in pytest without ``paho-mqtt`` or ``mosquitto`` installed.

=====================  =======================================================
corpus field           MQTT 5.0 policy / caveat
=====================  =======================================================
reliability            RELIABLE -> QoS 1 (at-least-once TCP + PUBACK);
                       BEST_EFFORT -> QoS 0 (fire-and-forget TCP)
durability             VOLATILE -> retain=False; TRANSIENT_LOCAL / TRANSIENT /
                       PERSISTENT -> retain=True (caveat: retains latest 1
                       sample per topic, not KeepLast(d))
history_depth          enforced locally in subscriber station queue (caveat:
                       no broker-side per-topic KeepLast(d))
deadline_ms            MQTT 5.0 MessageExpiryInterval = max(1, ceil(ms/1000))
                       (caveat: 1 s integer granularity; no DDS Deadline status)
transport_priority     not enforced on wire in MQTT 5.0 (caveat logged; local
                       subscriber station still serves highest priority first)
liveliness_lease_s     MQTT keepalive = max(2, ceil(lease_s)) s (caveat:
                       client-broker TCP session, not peer-to-peer DDS lease)
=====================  =======================================================

For modelled ``Broker`` vertices, each host container spawns one unmodified
native ``mosquitto`` C daemon subprocess per resident broker on deterministic
ports (``MQTT_BASE_PORT + idx``). Host crashes (``docker kill``) and host
``tc`` partitions therefore affect all co-hosted apps and brokers together
(Rule 6 shared host fate), while individual broker CRASH / TRANSIENT_CRASH /
FREEZE faults send SIGKILL / restart / SIGSTOP / SIGCONT to that broker's
``mosquitto`` PID.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import signal
import socket
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from saag.simulation.calibration import make_event

from .runtime import Control, HEARTBEAT_TOPIC

logger = logging.getLogger(__name__)

MQTT_BASE_PORT = 1883
MQTT_CONNECT_TIMEOUT_S = 30.0
_HDR_STRUCT = struct.Struct("!H")


def mqtt_topic_name(topic: str, partition: str = "") -> str:
    """Sanitise model topic id to an MQTT topic path without wildcards."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(topic))
    if partition and partition not in ("ingress", "egress", "direct"):
        p_safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(partition))
        return f"saag/{p_safe}/{safe}"
    return f"saag/{safe}"


def mqtt_qos_spec(topic: Mapping[str, Any]) -> Dict[str, Any]:
    """Pure-data mapping from model topic QoS attributes to MQTT 5.0 parameters."""
    reliable = str(topic.get("reliability", "RELIABLE")).upper() != "BEST_EFFORT"
    durability = str(topic.get("durability", "VOLATILE")).upper()
    retain = durability in ("TRANSIENT_LOCAL", "TRANSIENT", "PERSISTENT")
    spec: Dict[str, Any] = {
        "qos": 1 if reliable else 0,
        "retain": retain,
        "history_keep_last_local": int(topic.get("history_depth") or 100),
    }
    deadline_ms = topic.get("deadline_ms")
    if deadline_ms is not None and float(deadline_ms) > 0:
        spec["message_expiry_interval"] = max(1, int(math.ceil(float(deadline_ms) / 1000.0)))
    lease_s = topic.get("liveliness_lease_s")
    if lease_s is not None and float(lease_s) > 0:
        spec["keepalive_s"] = max(2, int(math.ceil(float(lease_s))))
    return spec


def mqtt_broker_endpoints(
    brokers: Mapping[str, Mapping[str, Any]],
    host_container_fn: Callable[[str], str],
    base_port: int = MQTT_BASE_PORT,
) -> Dict[str, Dict[str, Any]]:
    """Assign deterministic ``(container, port)`` endpoints per modelled broker."""
    by_host: Dict[str, List[str]] = {}
    for b in sorted(brokers):
        h = str(brokers[b]["host"])
        by_host.setdefault(h, []).append(b)
    endpoints: Dict[str, Dict[str, Any]] = {}
    for h, blist in sorted(by_host.items()):
        cname = host_container_fn(h)
        for idx, b in enumerate(sorted(blist)):
            endpoints[b] = {
                "host": h,
                "container": cname,
                "port": base_port + idx,
            }
    return endpoints


def mqtt_caveats(plan: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Machine-readable M2S caveats where DDS-shaped model QoS exceeds MQTT 5.0."""
    caveats: List[Dict[str, Any]] = []
    topics = plan.get("topics") or {}
    brokers = sorted((plan.get("brokers") or {}).keys())
    default_broker = brokers[0] if brokers else None

    prio_topics = sorted(
        t for t, s in topics.items()
        if str(s.get("priority", "MEDIUM")).upper() not in ("", "MEDIUM")
    )
    if prio_topics:
        caveats.append({
            "kind": "qos_unsupported_on_wire",
            "attribute": "transport_priority",
            "count": len(prio_topics),
            "reason": "MQTT 5.0 has no wire-level transport priority; enforced locally in subscriber stations.",
        })

    deadline_topics = sorted(
        t for t, s in topics.items()
        if s.get("deadline_ms") is not None and float(s["deadline_ms"]) > 0
    )
    if deadline_topics:
        caveats.append({
            "kind": "qos_approximate",
            "attribute": "deadline_ms",
            "count": len(deadline_topics),
            "reason": "Mapped to MQTT 5.0 MessageExpiryInterval (1 s integer granularity); no native broker deadline status.",
        })

    durable_topics = sorted(
        t for t, s in topics.items()
        if str(s.get("durability", "VOLATILE")).upper() in ("TRANSIENT_LOCAL", "TRANSIENT", "PERSISTENT")
    )
    if durable_topics:
        caveats.append({
            "kind": "qos_approximate",
            "attribute": "durability",
            "count": len(durable_topics),
            "reason": "Mapped to MQTT retain=True (retains only latest 1 sample per topic, not KeepLast(d) history).",
        })

    unrouted = sorted(t for t, s in topics.items() if not s.get("routers"))
    if unrouted and default_broker is not None:
        caveats.append({
            "kind": "topology_fallback_route",
            "attribute": "routers",
            "topics": unrouted,
            "default_broker": default_broker,
            "reason": f"Unrouted topics mapped to default MQTT broker {default_broker}.",
        })

    if plan.get("liveliness_lease_s") is not None:
        caveats.append({
            "kind": "qos_approximate",
            "attribute": "liveliness_lease_s",
            "reason": "Mapped to MQTT client-broker TCP keepalive (>=2 s), not peer-to-peer DDS liveliness.",
        })

    caveats.append({
        "kind": "telemetry_blackbox_broker",
        "attribute": "saag.forward",
        "reason": "Unmodified native Mosquitto broker emits no internal saag.forward events; S2M abstains on internal broker service time unless black-box transit calibration is enabled.",
    })
    return caveats


def _encode_sample(sample: Mapping[str, Any], carry_payload: bool) -> bytes:
    header = json.dumps({
        "msg_id": int(sample.get("msg_id", 0)),
        "publisher": str(sample.get("publisher", "")),
        "created": float(sample.get("created", 0.0)),
        "size": int(sample.get("size", 64)),
    }, separators=(",", ":")).encode("utf-8")
    prefix = _HDR_STRUCT.pack(len(header)) + header
    if carry_payload:
        want = int(sample.get("size", 64))
        pad = max(0, want - len(prefix))
        if pad:
            return prefix + (b"\x00" * pad)
    return prefix


def _decode_sample(payload: bytes) -> Optional[Dict[str, Any]]:
    if len(payload) < _HDR_STRUCT.size:
        return None
    (hdr_len,) = _HDR_STRUCT.unpack_from(payload, 0)
    if len(payload) < _HDR_STRUCT.size + hdr_len:
        return None
    try:
        return json.loads(payload[_HDR_STRUCT.size:_HDR_STRUCT.size + hdr_len].decode("utf-8"))
    except Exception:
        return None


def _wait_tcp(host: str, port: int, timeout_s: float = 10.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"Mosquitto broker did not open {host}:{port} within {timeout_s}s")


class MosquittoBrokerProcess:
    """Manages one unmodified native ``mosquitto`` C daemon inside a host container."""

    def __init__(
        self,
        broker: str,
        port: int,
        criticality_info: Optional[Mapping[str, Any]] = None,
        max_queued_messages: int = 1000,
    ) -> None:
        self.broker = broker
        self.port = int(port)
        self.criticality_info = dict(criticality_info) if criticality_info else {}
        self.max_queued_messages = int(max_queued_messages)
        self._control = Control()
        self._last_health_state: Optional[str] = None
        self._proc: Optional[subprocess.Popen] = None
        self._conf_path: Optional[Path] = None
        self._frozen = False
        self._crashed = False

    @property
    def control(self) -> Control:
        return self._control

    @control.setter
    def control(self, value: Control) -> None:
        self._control = value
        self._apply_control()

    def _write_conf(self) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", self.broker)
        conf_path = Path(tempfile.gettempdir()) / f"saag_mosquitto_{safe}_{self.port}.conf"
        conf_path.write_text(
            f"listener {self.port} 0.0.0.0\n"
            f"allow_anonymous true\n"
            f"max_queued_messages {self.max_queued_messages}\n"
            f"persistence false\n"
            f"log_dest none\n"
        )
        return conf_path

    def _spawn(self) -> None:
        if self._conf_path is None or not self._conf_path.exists():
            self._conf_path = self._write_conf()
        self._proc = subprocess.Popen(
            ["mosquitto", "-c", str(self._conf_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _wait_tcp("127.0.0.1", self.port, timeout_s=10.0)
        self._frozen = False
        self._crashed = False

    def start(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._spawn()

    def _apply_control(self) -> None:
        c = self._control
        if c.crashed and not self._crashed:
            if self._proc is not None and self._proc.poll() is None:
                if self._frozen:
                    try:
                        os.kill(self._proc.pid, signal.SIGCONT)
                    except OSError:
                        pass
                try:
                    os.kill(self._proc.pid, signal.SIGKILL)
                    self._proc.wait(timeout=3.0)
                except OSError:
                    pass
            self._crashed = True
            self._frozen = False
        elif not c.crashed and self._crashed:
            self._spawn()

        if not self._crashed and self._proc is not None and self._proc.poll() is None:
            if c.frozen and not self._frozen:
                try:
                    os.kill(self._proc.pid, signal.SIGSTOP)
                    self._frozen = True
                except OSError:
                    pass
            elif not c.frozen and self._frozen:
                try:
                    os.kill(self._proc.pid, signal.SIGCONT)
                    self._frozen = False
                except OSError:
                    pass

    def health_state(self) -> Tuple[str, str]:
        c = self._control
        if c.crashed:
            return "crashed", "control:crashed"
        if c.frozen:
            return "frozen", "control:frozen"
        return "healthy", "nominal"

    def state_events(self, now: float) -> List[Dict[str, Any]]:
        state, reason = self.health_state()
        if state == self._last_health_state:
            return []
        self._last_health_state = state
        attrs: Dict[str, Any] = {"state": state, "reason": reason}
        if self.criticality_info.get("level"):
            attrs["criticality"] = self.criticality_info["level"]
            attrs["criticality_provenance"] = self.criticality_info.get("provenance", "default")
        return [make_event(now, "saag.health", self.broker, **attrs)]

    def shutdown(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            if self._frozen:
                try:
                    os.kill(self._proc.pid, signal.SIGCONT)
                except OSError:
                    pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
                except Exception:
                    pass
        self._proc = None


class MqttTransport:
    """Native MQTT 5.0 transport connecting host applications to Mosquitto brokers."""

    def __init__(
        self,
        plan: Mapping[str, Any],
        host: str,
        carry_payload: bool = False,
    ) -> None:
        import paho.mqtt.client as mqtt
        from paho.mqtt.packettypes import PacketTypes
        from paho.mqtt.properties import Properties

        self._mqtt = mqtt
        self._PacketTypes = PacketTypes
        self._Properties = Properties
        self.plan = plan
        self.host = host
        self.carry_payload = carry_payload
        self._mqtt_cfg = plan.get("mqtt") or {}
        self._broker_endpoints: Dict[str, Dict[str, Any]] = self._mqtt_cfg.get("brokers") or {}
        self._default_broker: Optional[str] = self._mqtt_cfg.get("default_broker")
        self._lease_s = float(plan.get("liveliness_lease_s", 1.0))
        self._keepalive_s = max(2, int(math.ceil(self._lease_s)))
        self._lock = threading.Lock()
        self._clients: Dict[str, Any] = {}
        self._connected: Dict[str, bool] = {}
        self._conn_events: Dict[str, threading.Event] = {}
        # (broker_id, mqtt_topic) -> list of (qos, callback)
        self._subs: Dict[Tuple[str, str], List[Tuple[int, Callable[[Dict[str, Any]], None]]]] = {}
        self._client_seq = 0

    def _routers_for(self, topic: str, qos: Mapping[str, Any]) -> List[str]:
        routers = list(qos.get("routers") or [])
        if not routers and topic in (self.plan.get("topics") or {}):
            routers = list(self.plan["topics"][topic].get("routers") or [])
        if not routers and self._default_broker is not None:
            routers = [self._default_broker]
        return routers

    def _ensure_client(self, broker_id: str) -> Any:
        with self._lock:
            if broker_id in self._clients:
                return self._clients[broker_id]
            ep = self._broker_endpoints[broker_id]
            self._client_seq += 1
            cid = f"saag-{self.host}-{broker_id}-{os.getpid()}-{self._client_seq}"
            client = self._mqtt.Client(
                callback_api_version=self._mqtt.CallbackAPIVersion.VERSION2,
                client_id=cid,
                protocol=self._mqtt.MQTTv5,
            )
            client.max_inflight_messages_set(1000)
            client.reconnect_delay_set(min_delay=0.2, max_delay=1.0)
            ev = threading.Event()
            self._connected[broker_id] = False
            self._conn_events[broker_id] = ev

            def on_connect(_c, _userdata, _flags, reason_code, _properties=None):
                ok = not reason_code.is_failure if hasattr(reason_code, "is_failure") else (reason_code == 0)
                if ok:
                    self._connected[broker_id] = True
                    ev.set()
                    with self._lock:
                        to_sub = [
                            (mtopic, max(q for q, _ in cbs))
                            for (b, mtopic), cbs in self._subs.items()
                            if b == broker_id and cbs
                        ]
                    for mtopic, q in to_sub:
                        _c.subscribe(mtopic, qos=q)

            def on_disconnect(_c, _userdata, _disconnect_flags, _reason_code, _properties=None):
                self._connected[broker_id] = False

            def on_message(_c, _userdata, msg):
                sample = _decode_sample(msg.payload)
                if sample is None:
                    return
                with self._lock:
                    cbs = list(self._subs.get((broker_id, msg.topic), ()))
                for _, cb in cbs:
                    cb(sample)

            client.on_connect = on_connect
            client.on_disconnect = on_disconnect
            client.on_message = on_message
            self._clients[broker_id] = client

        ep = self._broker_endpoints[broker_id]
        target_host = "127.0.0.1" if ep["host"] == self.host else ep["container"]
        target_port = int(ep["port"])
        deadline = time.time() + MQTT_CONNECT_TIMEOUT_S
        last_err: Optional[Exception] = None
        while time.time() < deadline:
            try:
                client.connect(target_host, target_port, keepalive=self._keepalive_s)
                client.loop_start()
                if ev.wait(timeout=5.0):
                    return client
                client.loop_stop()
            except Exception as exc:
                last_err = exc
                time.sleep(0.2)
        raise TimeoutError(
            f"MqttTransport({self.host}) could not connect to broker {broker_id} "
            f"at {target_host}:{target_port}: {last_err}"
        )

    def writer(
        self,
        topic: str,
        partition: str,
        qos: Mapping[str, Any],
        owner: Optional[str] = None,
    ) -> Callable[[Dict[str, Any]], None]:
        routers = self._routers_for(topic, qos)
        clients = [(b, self._ensure_client(b)) for b in routers]
        mtopic = mqtt_topic_name(topic, partition if topic == HEARTBEAT_TOPIC else "")
        spec = mqtt_qos_spec(qos)
        mqos = int(spec["qos"])
        retain = bool(spec["retain"])
        expiry = spec.get("message_expiry_interval")

        def send(sample: Dict[str, Any]) -> None:
            payload = _encode_sample(sample, self.carry_payload)
            props = None
            if expiry is not None:
                props = self._Properties(self._PacketTypes.PUBLISH)
                props.MessageExpiryInterval = int(expiry)
            chosen_client = None
            for b, c in clients:
                if self._connected.get(b):
                    chosen_client = c
                    break
            if chosen_client is None and clients:
                chosen_client = clients[0][1]
            if chosen_client is not None:
                chosen_client.publish(mtopic, payload=payload, qos=mqos, retain=retain, properties=props)

        return send

    def subscribe(
        self,
        topic: str,
        partition: str,
        qos: Mapping[str, Any],
        callback: Callable[[Dict[str, Any]], None],
        owner: Optional[str] = None,
    ) -> None:
        routers = self._routers_for(topic, qos)
        mtopic = mqtt_topic_name(topic, partition if topic == HEARTBEAT_TOPIC else "")
        mqos = int(mqtt_qos_spec(qos)["qos"])
        for b in routers:
            client = self._ensure_client(b)
            with self._lock:
                self._subs.setdefault((b, mtopic), []).append((mqos, callback))
            if self._connected.get(b):
                client.subscribe(mtopic, qos=mqos)

    def close(self) -> None:
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
            self._connected.clear()
        for c in clients:
            try:
                c.loop_stop()
                c.disconnect()
            except Exception:
                pass
