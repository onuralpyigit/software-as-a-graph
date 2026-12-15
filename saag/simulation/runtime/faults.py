"""
Runtime fault library and the controller that executes it inside a SimPy run.

`MessageFlowSimulator` historically injected one permanent crash-stop of one
component at ``fault_time``. Real outages start as gray failures, recover, fail
over and hit the deployment (brokers, hosts, links) rather than a single
process. `RuntimeController` owns all of that for one run:

* the fault schedule (`FaultSpec`), with recovery for bounded faults;
* the deployment in the data path (``deployment_model="stations"``): broker
  stations on ROUTES with failover after a detection lease, host CPU shared by
  co-located applications (RUNS_ON), and -- with ``network_gating`` --
  host/link reachability over CONNECTS_TO;
* hot-standby failover for components that declare ``hotstandby``;
* a binned delivery timeline from which recovery time is measured.

Nothing here runs unless the simulator is asked for it: with no faults list, no
deployment model, no hot standby and the declared workload, the controller is
not constructed and the engine takes its historical code path.

Only raw structural edges are read (ROUTES, RUNS_ON, CONNECTS_TO, PUBLISHES_TO,
SUBSCRIBES_TO).

`RuntimeFaultMode` is deliberately separate from `models.FailureMode`, which
belongs to `FailureSimulator` (the Validate-stage oracle); extending that enum
would change the oracle's semantics.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from saag.core.network import NETWORK_TYPES, Fabric, link_key, place

from .._stats import derive_seed
from ..calibration import make_event


class RuntimeFaultMode(str, Enum):
    CRASH = "crash"                       # permanent crash-stop (the historical fault)
    TRANSIENT_CRASH = "transient_crash"   # crash, then restart after duration_s
    FREEZE = "freeze"                     # stops serving and emitting; queues keep filling
    SLOWDOWN = "slowdown"                 # service time x k; output period x k with no station
    OMISSION = "omission"                 # drops each emission with probability p
    BABBLING = "babbling"                 # publishes at k x its rate
    BUFFER_LEAK = "buffer_leak"           # reader queue capacity shrinks by beta/s
    REDELIVERY_STORM = "redelivery_storm"  # re-sends its retained history `copies` times
    LINK_FLAP = "link_flap"               # Gilbert-Elliott good/bad (cut) link


#: Modes that end on their own and must declare a duration.
BOUNDED_MODES = frozenset({RuntimeFaultMode.TRANSIENT_CRASH, RuntimeFaultMode.FREEZE})

DEPLOYMENT_MODELS: Tuple[str, ...] = ("none", "brokers", "stations")
OVERLOAD_MODELS: Tuple[str, ...] = ("none", "saturation")
NETWORK_MODELS: Tuple[str, ...] = ("none", "queued")


@dataclass(frozen=True)
class FaultSpec:
    """One fault: what, how, when, for how long.

    ``target`` is a component id, or ``"a|b"`` for the CONNECTS_TO link between
    a and b (LINK_FLAP only). ``duration_s=None`` lasts until the end of the run.

    ``params`` by mode:

    =================  ===========================================================
    SLOWDOWN           ``k`` (default 4.0), or ``k_mu`` / ``k_sigma`` for
                       k ~ LogNormal(mu, sigma) drawn once per fault
    OMISSION           ``p`` (default 0.5)
    BABBLING           ``k`` (default 5.0)
    BUFFER_LEAK        ``beta`` slots lost per second (default 10.0)
    REDELIVERY_STORM   ``copies`` (default 1)
    LINK_FLAP          ``mean_good_s`` (default 2.0), ``mean_bad_s`` (default 0.5)
    =================  ===========================================================
    """

    target: str
    mode: RuntimeFaultMode = RuntimeFaultMode.CRASH
    start_s: float = 0.0
    duration_s: Optional[float] = None
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", RuntimeFaultMode(self.mode))
        if self.mode in BOUNDED_MODES and self.duration_s is None:
            raise ValueError(f"{self.mode.value} needs a duration_s")
        if self.duration_s is not None and self.duration_s <= 0:
            raise ValueError(f"duration_s must be positive, got {self.duration_s!r}")
        if self.start_s < 0:
            raise ValueError(f"start_s must be >= 0, got {self.start_s!r}")
        if self.mode == RuntimeFaultMode.LINK_FLAP and "|" not in self.target:
            raise ValueError("link_flap targets a link: 'a|b'")
        p = self.params
        if self.mode == RuntimeFaultMode.BUFFER_LEAK and "beta" in p:
            if float(p["beta"]) <= 0:
                raise ValueError(f"buffer_leak beta must be positive, got {p['beta']!r}")
        if self.mode == RuntimeFaultMode.SLOWDOWN and "k" in p:
            if float(p["k"]) <= 0:
                raise ValueError(f"slowdown k must be positive, got {p['k']!r}")
        if self.mode == RuntimeFaultMode.BABBLING and "k" in p:
            if float(p["k"]) <= 0:
                raise ValueError(f"babbling k must be positive, got {p['k']!r}")
        if self.mode == RuntimeFaultMode.OMISSION and "p" in p:
            prob = float(p["p"])
            if not 0.0 <= prob <= 1.0:
                raise ValueError(f"omission p must lie in [0, 1], got {p['p']!r}")
        if self.mode == RuntimeFaultMode.LINK_FLAP:
            for key in ("mean_good_s", "mean_bad_s"):
                if key in p and float(p[key]) <= 0:
                    raise ValueError(f"link_flap {key} must be positive, got {p[key]!r}")

    @property
    def end_s(self) -> Optional[float]:
        return None if self.duration_s is None else self.start_s + self.duration_s

    def to_dict(self) -> Dict[str, Any]:
        return {"target": self.target, "mode": self.mode.value, "start_s": self.start_s,
                "duration_s": self.duration_s, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FaultSpec":
        return cls(target=d["target"], mode=d.get("mode", "crash"),
                   start_s=float(d.get("start_s", 0.0)),
                   duration_s=d.get("duration_s"), params=d.get("params", {}))


class RuntimeController:
    """Executes faults and deployment semantics for one `MessageFlowSimulator` run."""

    def __init__(
        self,
        env,
        sim,
        failed_nodes: Set[str],
        fanouts: Mapping[str, Any],
        stations: Mapping[str, Any],
        sub_queues: Mapping[Tuple[str, str], Any],
        pub_edges: List[Tuple[str, str, dict]],
        sub_edges: List[Tuple[str, str, dict]],
        faults: List[FaultSpec],
        primary_target: Optional[str],
        recorder: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.env = env
        self.sim = sim
        self.graph = sim.graph
        self.failed = failed_nodes
        self.fanouts = fanouts
        self.stations = stations
        self.sub_queues = sub_queues
        self.faults = list(faults)
        self.primary = primary_target
        self.recorder = recorder
        self.deployment = sim.deployment_model in ("brokers", "stations")
        self.share_host_cpu = sim.deployment_model == "stations"

        self.node_type = {n: d.get("type") for n, d in self.graph.nodes(data=True)}
        self.publishers_of: Dict[str, List[str]] = defaultdict(list)
        self.readers_of: Dict[str, List[str]] = defaultdict(list)
        self.publications: Dict[str, Set[str]] = defaultdict(set)
        for src, tgt, _ in pub_edges:
            self.publishers_of[tgt].append(src)
            self.publications[src].add(tgt)
        for src, tgt, _ in sub_edges:
            self.readers_of[tgt].append(src)

        # ── Deployment (RUNS_ON, ROUTES, CONNECTS_TO) ───────────────────────
        self.hosts_of: Dict[str, List[str]] = defaultdict(list)
        self.routers_of: Dict[str, List[str]] = defaultdict(list)
        links: List[Tuple[str, str, Optional[float]]] = []
        self.link_latency_s: Dict[frozenset, float] = {}
        default_lat_s = max(0.0, float(getattr(sim, "default_link_latency_ms", 0.0))) / 1000.0
        for src, tgt, data in self.graph.edges(data=True):
            etype = data.get("type")
            if etype == "RUNS_ON":
                self.hosts_of[src].append(tgt)
            elif etype == "ROUTES" and tgt in fanouts:
                self.routers_of[tgt].append(src)
            elif etype == "CONNECTS_TO":
                links.append((src, tgt, data.get("capacity_mbps")))
                lat = data.get("latency_ms")
                lk = link_key(src, tgt)
                lat_s = max(0.0, float(lat)) / 1000.0 if lat is not None else default_lat_s
                if lk not in self.link_latency_s:
                    self.link_latency_s[lk] = lat_s
                else:
                    self.link_latency_s[lk] = min(self.link_latency_s[lk], lat_s)
        for comp in self.hosts_of:
            self.hosts_of[comp].sort()
        for t in self.routers_of:
            self.routers_of[t].sort()
        self.residents: Dict[str, Set[str]] = defaultdict(set)
        for comp, hosts in self.hosts_of.items():
            for h in hosts:
                self.residents[h].add(comp)

        net_vertices = [n for n, t in self.node_type.items() if t in NETWORK_TYPES]
        # Opt-in, as everywhere else in the repo: the corpus's CONNECTS_TO is a
        # sparse host mesh, not a complete network, so treating it as the only
        # way between hosts would partition hosts it never meant to isolate.
        self.fabric = (Fabric(net_vertices, links)
                       if (self.deployment and sim.network_gating and links) else None)
        self.network_queued = bool(
            self.fabric is not None and getattr(sim, "network_model", "none") == "queued"
        )
        self.cut: Set[frozenset] = set()
        self._islands: Optional[Dict[str, int]] = None
        self._paths: Dict[Tuple[str, str], Optional[List[Tuple[str, str]]]] = {}
        self._has_network_faults: bool = any(f.mode == RuntimeFaultMode.LINK_FLAP for f in self.faults)
        self._gating_active: bool = bool(self.fabric is not None or self._has_network_faults)
        self._all_hosts: List[str] = sorted(
            set(self.residents.keys()) | {n for n, t in self.node_type.items() if t == "Node"}
        )
        self._sep_since: Dict[Tuple[str, str], float] = {}
        self._rediscover_until: Dict[Tuple[str, str], float] = {}
        self.link_resources: Dict[frozenset, Any] = {}
        if self.network_queued:
            import simpy
            for lk, cap in self.fabric.capacity.items():
                if cap is not None and float(cap) > 0:
                    self.link_resources[lk] = simpy.Resource(self.env, capacity=1)

        #: Current routing broker per brokered topic (None: no live broker).
        self.router_of: Dict[str, Optional[str]] = {
            t: (rs[0] if rs else None) for t, rs in self.routers_of.items()}
        self.broker_stations: Dict[str, Any] = {}
        if self.deployment:
            self._build_broker_stations()
        if self.share_host_cpu:
            self._share_host_cpu()

        # ── Fault state ─────────────────────────────────────────────────────
        #: Why each component is down; it comes back when the set empties.
        self.down_causes: Dict[str, Set[str]] = defaultdict(set)
        self.freeze_causes: Dict[str, Set[str]] = defaultdict(set)
        self.frozen: Set[str] = set()
        self.rate_mult: Dict[str, float] = {}
        self.omission: Dict[str, float] = {}
        #: Output slowdown of station-less apps, and the emission credit per (app, topic).
        self.emit_slowdown: Dict[str, float] = {}
        self._omission_causes: Dict[str, Dict[str, float]] = defaultdict(dict)
        self._rate_mult_causes: Dict[str, Dict[str, float]] = defaultdict(dict)
        self._emit_slowdown_causes: Dict[str, Dict[str, float]] = defaultdict(dict)
        self._emit_credit: Dict[Tuple[str, str], float] = {}
        self._recovery_events: Dict[str, Any] = {}
        self._thaw_events: Dict[str, Any] = {}
        self.ever_failed: Set[str] = set()
        self.lost_at_broker = 0
        #: DDS status recorder, set by the simulator when ``dds_status`` is on.
        self.status: Any = None
        self.events: List[Dict[str, Any]] = []

        # ── Timeline (recovery measurement) ─────────────────────────────────
        self.bin_s = float(sim.timeline_bin_s)
        self.expected_bins: Dict[int, int] = defaultdict(int)
        self.delivered_bins: Dict[int, int] = defaultdict(int)

        self._rng = random.Random(derive_seed(sim.seed, "runtime-controller"))
        #: Components brought down by overload, in the order they went.
        self.overloaded: List[str] = []
        if sim.overload_model == "saturation":
            env.process(self._overload_monitor())
        for i, spec in enumerate(self.faults):
            env.process(self._fault_process(i, spec))

    # ── Deployment construction ─────────────────────────────────────────────

    def _build_broker_stations(self) -> None:
        """One service station per broker, sized from the load it routes."""
        from ..message_flow_simulator import ServiceStation

        load: Dict[str, float] = defaultdict(float)
        for t, br in self.router_of.items():
            if br is not None:
                load[br] += self.sim.calibration_rate(t)
        for br in sorted({b for rs in self.routers_of.values() for b in rs}):
            declared = self.graph.nodes.get(br, {}).get("capacity_msgs_s")
            calibrated = False
            if declared:
                service = 1.0 / float(declared)
            elif self.sim._calibration_active and load.get(br, 0.0) > 0:
                service = self.sim.target_utilization / load[br]
                calibrated = True
            else:
                service = self.sim.default_processing_time_s
            self.broker_stations[br] = ServiceStation(
                env=self.env, subscriber_id=br, service_time_s=service,
                distribution=(self.sim.service_distribution
                              if self.sim._calibration_active else "uniform"),
                calibrated=calibrated, measure_from=self.sim.warmup_s,
            )
        prof = getattr(self.sim, "telemetry_profile", None)
        if prof is not None:
            broker_fits = getattr(prof, "broker_service_time_dist", None) or {}
            for br, fit in sorted(broker_fits.items()):
                st = self.broker_stations.get(br)
                if st is None:
                    continue
                st.service_time_s = float(fit["mean_s"])
                dist = fit.get("dist", "lognormal")
                st.distribution = dist if dist in ("exponential", "lognormal", "uniform", "constant") else "lognormal"
                st.cv = float(fit.get("cv", 1.0))
                st.non_queueing = (fit.get("mode") == "delay")
                st.calibrated = False

    def _share_host_cpu(self) -> None:
        """Co-located applications queue for one host CPU (RUNS_ON).

        Capacity is the host's declared ``cpu_cores``; absent that, one core
        per resident station, so the host is no busier at baseline than its
        residents were alone and contention appears only when a fault (a
        babbling neighbour, a slowdown, a failover) adds work.
        """
        import simpy

        by_host: Dict[str, List[str]] = defaultdict(list)
        for app in sorted(self.stations):
            hosts = self.hosts_of.get(app)
            if hosts:
                by_host[place(hosts)].append(app)
        self.host_cpu: Dict[str, Any] = {}
        scheduling = getattr(self.sim, "host_cpu_scheduling", "fifo")
        if scheduling == "ps":
            from ..message_flow_simulator import ProcessorSharingResource
            for host, apps in sorted(by_host.items()):
                cores = self.graph.nodes.get(host, {}).get("cpu_cores")
                capacity = int(cores) if cores else len(apps)
                ps = ProcessorSharingResource(self.env, capacity=max(1, capacity))
                self.host_cpu[host] = ps
                for app in apps:
                    # Keep each app's own single-worker resource lock; share host CPU via PS.
                    self.stations[app].ps_resource = ps
        else:
            for host, apps in sorted(by_host.items()):
                cores = self.graph.nodes.get(host, {}).get("cpu_cores")
                capacity = int(cores) if cores else len(apps)
                res = simpy.PriorityResource(self.env, capacity=max(1, capacity))
                self.host_cpu[host] = res
                for app in apps:
                    self.stations[app].resource = res

    # ── Hooks called from the SimPy processes ───────────────────────────────

    def interval(self, app: str, base: float) -> float:
        """Inter-emission interval after any babbling multiplier."""
        k = self.rate_mult.get(app)
        return base / k if k else base

    def withhold(self, app: str, rng: random.Random, topic: str = "") -> bool:
        """True when a frozen, slowed or omitting publisher skips this emission.

        A slowed app keeps its schedule and emits one tick in k, rather than
        stretching its interval: the schedule is the demand its readers expect,
        and a longer interval would shrink demand and delivery together, so the
        slowdown would cancel itself out of the delivery rate. No draw is taken,
        so this cannot shift the publisher's random stream.
        """
        if app in self.frozen:
            return True
        k = self.emit_slowdown.get(app)
        if k:
            credit = self._emit_credit.get((app, topic), 1.0) + 1.0 / k
            if credit < 1.0:
                self._emit_credit[(app, topic)] = credit
                return True
            self._emit_credit[(app, topic)] = credit - 1.0
        p = self.omission.get(app)
        return bool(p) and rng.random() < p

    def is_frozen(self, app: str) -> bool:
        return app in self.frozen

    def thawed(self, app: str):
        return self._thaw_events[app]

    def recovered(self, app: str):
        """Event that fires when *app* comes back (never, for a permanent crash)."""
        if app not in self._recovery_events:
            self._recovery_events[app] = self.env.event()
        return self._recovery_events[app]

    def on_demand(self, topic: str, now: float) -> None:
        readers = sum(1 for r in self.readers_of.get(topic, ()) if r != self.primary)
        self.expected_bins[int(now // self.bin_s)] += readers

    def on_delivered(self, app: str, window_time: float) -> None:
        if app != self.primary:
            self.delivered_bins[int(window_time // self.bin_s)] += 1

    def publish(self, fanout, msg) -> None:
        """Route *msg* through its broker (if any) and fan it out."""
        gate = self._gate(msg.publisher_id) if self._gating_active else None
        if not self.deployment or not self.routers_of.get(msg.topic_id):
            if self.network_queued:
                self._fanout_queued(msg.publisher_id, fanout, msg)
            else:
                fanout.publish(msg, self.failed, gate=gate)
            return
        broker = self.router_of.get(msg.topic_id)
        if broker is None or broker in self.failed:
            # Until the lease expires the writers keep sending to the dead
            # broker; after it, a topic with no live broker has nowhere to go.
            self.lost_at_broker += 1
            if self.recorder is not None:
                self.recorder.append(make_event(
                    self.env.now, "saag.drop", broker or msg.publisher_id, msg.topic_id,
                    reason="broker_down", **{"messaging.message.id": msg.msg_id}))
            fanout.publish_lost(msg)
            return
        if gate is not None and not self._reachable(msg.publisher_id, broker):
            self.lost_at_broker += 1
            if self.recorder is not None:
                self.recorder.append(make_event(
                    self.env.now, "saag.drop", broker, msg.topic_id,
                    reason="network_partition", **{"messaging.message.id": msg.msg_id}))
            fanout.publish_lost(msg)
            return
        self.env.process(self._broker_forward(broker, fanout, msg))

    def _broker_forward(self, broker: str, fanout, msg):
        if self.network_queued:
            ok = yield from self._traverse_network(msg.publisher_id, broker, msg)
            if not ok:
                self.lost_at_broker += 1
                if self.recorder is not None:
                    self.recorder.append(make_event(
                        self.env.now, "saag.drop", broker, msg.topic_id,
                        reason="network_partition", **{"messaging.message.id": msg.msg_id}))
                fanout.publish_lost(msg)
                return
        station = self.broker_stations[broker]
        station.arrivals += 1
        # A frozen relay holds what it receives and drains it on thaw, as a
        # frozen application does with its input queue.
        while broker in self.frozen:
            yield self._thaw_events[broker]
        if getattr(station, "non_queueing", False):
            service = station.sample_service_time(self._rng)
            if service > 0:
                station.record_service(service)
                yield self.env.timeout(service)
        else:
            with station.resource.request() as req:
                yield req
                service = station.sample_service_time(self._rng)
                if service > 0:
                    station.record_service(service)
                    yield self.env.timeout(service)
        while broker in self.frozen:
            yield self._thaw_events[broker]
        if broker in self.failed:
            self.lost_at_broker += 1
            if self.recorder is not None:
                self.recorder.append(make_event(
                    self.env.now, "saag.drop", broker, msg.topic_id,
                    reason="broker_down", **{"messaging.message.id": msg.msg_id}))
            fanout.publish_lost(msg)
            return
        if self.recorder is not None:
            self.recorder.append(make_event(
                self.env.now, "saag.forward", broker, msg.topic_id,
                service_ms=service * 1000.0, **{"messaging.message.id": msg.msg_id}))
        if self.network_queued:
            self._fanout_queued(broker, fanout, msg)
        else:
            gate = (lambda sub: self._reachable(broker, sub)) if self._gating_active else None
            fanout.publish(msg, self.failed, gate=gate)

    def _shortest_path(self, ha: str, hb: str) -> Optional[List[Tuple[str, str]]]:
        """Cached shortest path of directed hops (u, v) from *ha* to *hb*."""
        if ha == hb:
            return []
        key = (ha, hb)
        if key in self._paths:
            return self._paths[key]
        if not self._reachable(ha, hb):
            self._paths[key] = None
            return None
        from collections import deque
        prev: Dict[str, Optional[str]] = {ha: None}
        q = deque([ha])
        while q:
            u = q.popleft()
            if u == hb:
                break
            for v in sorted(self.fabric.adj.get(u, ())):
                if v in prev or v in self.failed or link_key(u, v) in self.cut:
                    continue
                prev[v] = u
                q.append(v)
        if hb not in prev:
            self._paths[key] = None
            return None
        hops: List[Tuple[str, str]] = []
        cur = hb
        while prev[cur] is not None:
            p = prev[cur]
            hops.append((p, cur))
            cur = p
        hops.reverse()
        self._paths[key] = hops
        return hops

    def _traverse_network(self, sender: str, receiver: str, msg):
        """Yield serialization + propagation delays along the shortest live path.

        Returns True if the message reached *receiver*, False if dropped by a
        partition or cut link.
        """
        ha, hb = self._host(sender), self._host(receiver)
        if ha is None or hb is None or ha == hb:
            return True
        hops = self._shortest_path(ha, hb)
        if hops is None:
            return False
        bits = float(getattr(msg, "payload_size_bytes", 64)) * 8.0
        for u, v in hops:
            lk = link_key(u, v)
            if lk in self.cut or u in self.failed or v in self.failed:
                return False
            res = self.link_resources.get(lk)
            cap_mbps = self.fabric.capacity.get(lk)
            if res is not None and cap_mbps is not None and cap_mbps > 0:
                tx_s = bits / (float(cap_mbps) * 1e6)
                with res.request() as req:
                    yield req
                    if lk in self.cut or u in self.failed or v in self.failed:
                        return False
                    if tx_s > 0:
                        yield self.env.timeout(tx_s)
            lat_s = self.link_latency_s.get(lk, 0.0)
            if lat_s > 0:
                yield self.env.timeout(lat_s)
        return receiver not in self.failed

    def _deliver_over_network(self, sender: str, sub_id: str, fanout, sq, msg):
        ok = yield from self._traverse_network(sender, sub_id, msg)
        if not ok:
            if sq.status is not None:
                sq.status.lost(fanout.topic_id, sub_id, self.env.now)
            if self.recorder is not None:
                self.recorder.append(make_event(
                    self.env.now, "saag.drop", sub_id, fanout.topic_id,
                    reason="network_partition", **{"messaging.message.id": msg.msg_id}))
            return
        sq._try_put(msg, fanout.stats)

    def _fanout_queued(self, sender: str, fanout, msg) -> None:
        """Fan out *msg* over queued network links (co-located readers enqueue immediately)."""
        for sub_id, sq in fanout._queues.items():
            if sub_id in self.failed:
                continue
            if fanout.compat is not None and not fanout.compat(msg.publisher_id, sub_id):
                continue
            ha, hb = self._host(sender), self._host(sub_id)
            if ha is None or hb is None or ha == hb:
                sq._try_put(msg, fanout.stats)
            elif not self._reachable(sender, sub_id):
                if sq.status is not None:
                    sq.status.lost(fanout.topic_id, sub_id, self.env.now)
                if self.recorder is not None:
                    self.recorder.append(make_event(
                        self.env.now, "saag.drop", sub_id, fanout.topic_id,
                        reason="network_partition", **{"messaging.message.id": msg.msg_id}))
            else:
                self.env.process(self._deliver_over_network(sender, sub_id, fanout, sq, msg))
        fanout.stats.total_published += 1
        fanout._history.append(msg)

    # ── Reachability over CONNECTS_TO ───────────────────────────────────────

    def _host(self, comp: str) -> Optional[str]:
        if self.fabric is not None:
            if comp in self.fabric.vertices:
                return comp
            hosts = [h for h in self.hosts_of.get(comp, ()) if h in self.fabric.vertices]
            return place(hosts, self.failed) if hosts else None
        if self.node_type.get(comp) == "Node":
            return comp
        hosts = list(self.hosts_of.get(comp, ()))
        return place(hosts, self.failed) if hosts else None

    def _pair_physically_connected(self, ha: str, hb: str) -> bool:
        if ha == hb:
            return ha not in self.failed
        if self.fabric is not None:
            if self._islands is None:
                self._islands = self.fabric.islands(self.failed, self.cut)
            ia, ib = self._islands.get(ha), self._islands.get(hb)
            return ia is not None and ia == ib
        if ha in self.failed or hb in self.failed:
            return False
        return link_key(ha, hb) not in self.cut

    def _reachable(self, a: str, b: str) -> bool:
        ha, hb = self._host(a), self._host(b)
        if ha is None or hb is None:
            return True   # not on the modelled network: no network constraint
        if ha == hb:
            return ha not in self.failed
        if not self._pair_physically_connected(ha, hb):
            return False
        if self._rediscover_until:
            pair = (ha, hb) if ha < hb else (hb, ha)
            if self.env.now < self._rediscover_until.get(pair, 0.0):
                return False
        return True

    def _gate(self, publisher: str) -> Callable[[str], bool]:
        return lambda sub: self._reachable(publisher, sub)

    def _network_changed(self) -> None:
        self._islands = (
            self.fabric.islands(self.failed, self.cut) if self.fabric is not None else None
        )
        self._paths.clear()
        redisc_s = float(getattr(self.sim, "rediscovery_delay_s", 0.0) or 0.0)
        if redisc_s <= 0.0 or not self._gating_active:
            return
        lease_s = float(getattr(self.sim, "liveliness_lease_s", 1.0))
        now = float(self.env.now)
        live = [h for h in self._all_hosts if h not in self.failed]
        for i, ha in enumerate(live):
            for hb in live[i + 1:]:
                pair = (ha, hb)
                if not self._pair_physically_connected(ha, hb):
                    self._sep_since.setdefault(pair, now)
                else:
                    t_sep = self._sep_since.pop(pair, None)
                    if t_sep is not None and (now - t_sep) >= lease_s:
                        self._rediscover_until[pair] = max(
                            self._rediscover_until.get(pair, 0.0), now + redisc_s
                        )

    # ── Kill / revive ───────────────────────────────────────────────────────

    def _kill(self, comp: str, cause: str) -> None:
        self.down_causes[comp].add(cause)
        if comp in self.failed:
            return
        self.failed.add(comp)
        self.ever_failed.add(comp)
        if self.status is not None:
            self.status.down(comp, self.env.now)
        self._recovery_events.setdefault(comp, self.env.event())
        self._log("down", comp, cause)
        if self.node_type.get(comp) in NETWORK_TYPES:
            self._network_changed()
            for r in sorted(self.residents.get(comp, ())):
                if self.sim.replica_aware and not all(
                        h in self.failed for h in self.hosts_of.get(r, ())):
                    continue
                self._kill(r, f"host:{comp}")
        if self.node_type.get(comp) == "Broker":
            self.env.process(self._reroute_after_lease(comp))
        if self.sim.hot_standby and self._has_standby(comp):
            self.env.process(self._failover(comp))

    def _revive(self, comp: str, cause: str) -> None:
        causes = self.down_causes.get(comp, set())
        causes.discard(cause)
        if causes or comp not in self.failed:
            return
        self.failed.discard(comp)
        self._log("up", comp, cause)
        if self.status is not None:
            self.status.up(comp, self.env.now)
        ev = self._recovery_events.pop(comp, None)
        if ev is not None and not ev.triggered:
            ev.succeed()
        if self.node_type.get(comp) in NETWORK_TYPES:
            self._network_changed()
            for r in sorted(self.residents.get(comp, ())):
                self._revive(r, f"host:{comp}")
        if self.node_type.get(comp) == "Broker":
            self._reroute_all()

    def _has_standby(self, comp: str) -> bool:
        flag = self.graph.nodes.get(comp, {}).get("hotstandby")
        return bool(flag) and str(flag).lower() not in ("false", "0", "no")

    def _failover(self, comp: str):
        """A hot standby takes over after the detection delay."""
        yield self.env.timeout(self.sim.failover_delay_s)
        if comp in self.failed:
            self._log("failover", comp, "hotstandby")
            self.down_causes[comp] = {"standby"}
            self._revive(comp, "standby")

    def _lease(self, topics: Iterable[str]) -> float:
        rates = [self.sim.topic_aggregate_rate(t) for t in topics]
        rate = max(rates) if rates else 0.0
        return max(1.0, 3.0 / rate) if rate > 0 else 1.0

    def _reroute_after_lease(self, broker: str):
        routed = [t for t, b in self.router_of.items() if b == broker]
        yield self.env.timeout(self._lease(routed))
        self._reroute_all()

    def _reroute_all(self) -> None:
        for t, rs in self.routers_of.items():
            live = [b for b in rs if b not in self.failed]
            new = live[0] if live else None
            if new != self.router_of.get(t):
                self._log("reroute", t, f"{self.router_of.get(t)}->{new}")
                self.router_of[t] = new

    _TRACE_STATES = {
        "down": "down",
        "up": "up",
        "overload": "overload",
        "freeze": "freeze",
        "thaw": "thaw",
        "failover": "takeover",
    }

    def _log(self, what: str, comp: str, detail: str) -> None:
        self.events.append({"t": round(self.env.now, 6), "event": what,
                            "component": comp, "detail": detail})
        if self.recorder is not None and what in self._TRACE_STATES:
            self.recorder.append(make_event(
                self.env.now, "saag.state", comp,
                state=self._TRACE_STATES[what], detail=detail))

    # ── Fault processes ─────────────────────────────────────────────────────

    def _targets(self, comp: str) -> List[str]:
        """A host's gray failure degrades every resident; otherwise just comp."""
        if self.node_type.get(comp) in NETWORK_TYPES:
            return sorted(self.residents.get(comp, ()))
        return [comp]

    def _fault_process(self, i: int, spec: FaultSpec):
        env = self.env
        yield env.timeout(max(0.0, spec.start_s - env.now))
        mode, cause = spec.mode, f"fault{i}"
        p = spec.params
        self._log("fault", spec.target, mode.value)

        if mode in (RuntimeFaultMode.CRASH, RuntimeFaultMode.TRANSIENT_CRASH):
            self._kill(spec.target, cause)
            if mode == RuntimeFaultMode.TRANSIENT_CRASH:
                yield env.timeout(spec.duration_s)
                self._revive(spec.target, cause)
                yield from self._storm_on_recovery(spec)
            return

        if mode == RuntimeFaultMode.FREEZE:
            targets = self._targets(spec.target)
            for t in targets:
                was_frozen = bool(self.freeze_causes[t])
                self.freeze_causes[t].add(cause)
                if not was_frozen:
                    self.frozen.add(t)
                    self._thaw_events[t] = env.event()
                    self._log("freeze", t, cause)
                    if self.status is not None:
                        self.status.down(t, env.now)
            yield env.timeout(spec.duration_s)
            for t in targets:
                self.freeze_causes[t].discard(cause)
                if not self.freeze_causes[t] and t in self.frozen:
                    self.frozen.discard(t)
                    self._log("thaw", t, cause)
                    if self.status is not None and t not in self.failed:
                        self.status.up(t, env.now)
                    ev = self._thaw_events.pop(t, None)
                    if ev is not None and not ev.triggered:
                        ev.succeed()
            return

        if mode == RuntimeFaultMode.SLOWDOWN:
            if "k_mu" in p:
                k = math.exp(self._rng.gauss(float(p["k_mu"]), float(p.get("k_sigma", 0.5))))
            else:
                k = float(p.get("k", 4.0))
            targets = self._targets(spec.target)
            stations = [self.stations[t] for t in targets if t in self.stations]
            if spec.target in self.broker_stations:
                stations.append(self.broker_stations[spec.target])
            self._log("slowdown_k", spec.target, f"{k:.4f}")
            for st in stations:
                st.slowdown *= k
            # An app with no inputs has no station: its work is the emission itself.
            # An app with a station keeps emitting, because below saturation it still
            # handles every input, only later. A k below 1 cannot beat the schedule.
            throttled = [t for t in targets if t not in self.stations and t not in self.broker_stations]
            for t in throttled:
                self._emit_slowdown_causes[t][cause] = max(1.0, k)
                self.emit_slowdown[t] = max(self._emit_slowdown_causes[t].values())
            yield from self._until_end(spec)
            for st in stations:
                st.slowdown /= k
            for t in throttled:
                self._emit_slowdown_causes[t].pop(cause, None)
                if self._emit_slowdown_causes[t]:
                    self.emit_slowdown[t] = max(self._emit_slowdown_causes[t].values())
                else:
                    self.emit_slowdown.pop(t, None)
            return

        if mode in (RuntimeFaultMode.OMISSION, RuntimeFaultMode.BABBLING):
            is_omission = mode == RuntimeFaultMode.OMISSION
            book = self.omission if is_omission else self.rate_mult
            causes_map = self._omission_causes if is_omission else self._rate_mult_causes
            value = float(p.get("p", 0.5)) if is_omission else float(p.get("k", 5.0))
            targets = self._targets(spec.target)
            for t in targets:
                causes_map[t][cause] = value
                book[t] = max(causes_map[t].values())
            yield from self._until_end(spec)
            for t in targets:
                causes_map[t].pop(cause, None)
                if causes_map[t]:
                    book[t] = max(causes_map[t].values())
                else:
                    book.pop(t, None)
            return

        if mode == RuntimeFaultMode.BUFFER_LEAK:
            beta = float(p.get("beta", 10.0))
            queues = [q for (tid, sid), q in self.sub_queues.items()
                      if sid in self._targets(spec.target)]
            end = spec.end_s
            while end is None or env.now < end:
                yield env.timeout(1.0 / beta)
                for q in queues:
                    q.capacity_override = max(1, q.capacity - 1)
            for q in queues:
                q.capacity_override = None
            return

        if mode == RuntimeFaultMode.REDELIVERY_STORM:
            self._storm(spec.target, int(p.get("copies", 1)))
            return

        if mode == RuntimeFaultMode.LINK_FLAP:
            a, b = spec.target.split("|", 1)
            key = link_key(a, b)
            if p.get("deterministic"):
                self.cut.add(key)
                self._network_changed()
                self._log("link_bad", spec.target, "")
                yield from self._until_end(spec)
                self.cut.discard(key)
                self._network_changed()
                self._log("link_good", spec.target, "")
                return
            good, bad = float(p.get("mean_good_s", 2.0)), float(p.get("mean_bad_s", 0.5))
            end = spec.end_s
            while end is None or env.now < end:
                yield env.timeout(self._rng.expovariate(1.0 / good))
                self.cut.add(key)
                self._network_changed()
                self._log("link_bad", spec.target, "")
                yield env.timeout(self._rng.expovariate(1.0 / bad))
                self.cut.discard(key)
                self._network_changed()
                self._log("link_good", spec.target, "")
            return

    def _until_end(self, spec: FaultSpec):
        """Wait out the fault; an unbounded one holds until the run ends."""
        if spec.duration_s is not None:
            yield self.env.timeout(spec.duration_s)
        else:
            yield self.env.event()   # never triggered

    def _storm_on_recovery(self, spec: FaultSpec):
        copies = int(spec.params.get("storm_copies", 0))
        if copies > 0:
            self._storm(spec.target, copies)
        return
        yield  # pragma: no cover - makes this a generator

    def _storm(self, comp: str, copies: int) -> None:
        """Flush retained history to every live reader `copies` times.

        The pub-sub form of a retry storm: on reconnect or restart, RELIABLE
        writers re-send what they hold. The samples keep their original creation
        time, so most miss their deadline -- but each one still costs service
        time at the reader, which is what makes the storm hurt.
        """
        from ..message_flow_simulator import Message

        topics = sorted(self.publications.get(comp, set())
                        | {t for t, b in self.router_of.items() if b == comp})
        for t in topics:
            fo = self.fanouts[t]
            broker = self.router_of.get(t) if (self.deployment and self.routers_of.get(t)) else None
            if self.deployment and self.routers_of.get(t) and (broker is None or broker in self.failed):
                continue
            sender = broker or comp
            for _ in range(max(0, copies)):
                for original in list(fo._history):
                    msg = Message(msg_id=original.msg_id, topic_id=t,
                                  publisher_id=original.publisher_id,
                                  created_at=original.created_at,
                                  payload_size_bytes=original.payload_size_bytes,
                                  window_at=self.env.now)
                    for sub_id, sq in fo._queues.items():
                        if sub_id in self.failed:
                            continue
                        if fo.compat is not None and not fo.compat(original.publisher_id, sub_id):
                            continue
                        if self.fabric is not None and not self._reachable(sender, sub_id):
                            continue
                        fo.stats.replayed_total += 1
                        if sq._try_put(msg, fo.stats):
                            fo.stats.replayed_enqueued += 1
        self._log("storm", comp, f"copies={copies}")

    # ── Overload ────────────────────────────────────────────────────────────

    def _overload_monitor(self):
        """Crash whatever is offered more work than it can do over a window.

        The signal is offered load: arrivals x mean service time / capacity. It
        does not fluctuate with the service draws, unlike a busy fraction or a
        standing backlog: at 1 Hz and rho 0.65 a queue stays backlogged for ~17 s
        by chance, so either of those would crash a healthy component. Host CPUs
        are checked too, because a shared core can saturate while no resident does.
        """
        window = self.sim.overload_window_s
        queues_of: Dict[str, List[Any]] = defaultdict(list)
        for (_, sub), queue in self.sub_queues.items():
            queues_of[sub].append(queue)
        arrivals = lambda c: (self.broker_stations[c].arrivals if c in self.broker_stations  # noqa: E731
                              else sum(q.offered for q in queues_of[c]))
        watched = sorted(set(self.stations) | set(self.broker_stations))
        seen = {c: arrivals(c) for c in watched}
        while True:
            yield self.env.timeout(window)
            work: Dict[str, float] = {}
            for c in watched:
                count, seen[c] = arrivals(c) - seen[c], arrivals(c)
                st = self.broker_stations.get(c) or self.stations[c]
                work[c] = count * st.service_time_s * st.slowdown / window
                if c not in self.failed and work[c] / st.concurrency >= self.sim.overload_utilization:
                    self._overload(c)
            for host in sorted(self.host_cpu):
                cores = self.graph.nodes[host].get("cpu_cores")
                if not cores or host in self.failed:
                    continue
                load = sum(work[c] for c in self.residents[host]
                           if c in self.stations and c not in self.failed)
                if load / float(cores) >= self.sim.overload_utilization:
                    self._overload(host)

    def _overload(self, comp: str) -> None:
        if comp not in self.overloaded:
            self.overloaded.append(comp)
        self._log("overload", comp, "")
        self._kill(comp, "overload")
        if self.sim.overload_restart_s is not None:
            self.env.process(self._restart_after_overload(comp))

    def _restart_after_overload(self, comp: str):
        yield self.env.timeout(self.sim.overload_restart_s)
        self._revive(comp, "overload")

    # ── Results ─────────────────────────────────────────────────────────────

    def time_to_recover(self, pre_until: float, after: float, tolerance: float = 0.95) -> Optional[float]:
        """Seconds after *after* until a timeline bin regains ``tolerance`` x the pre-fault rate."""
        def rate(b: int) -> Optional[float]:
            e = self.expected_bins.get(b, 0)
            return self.delivered_bins.get(b, 0) / e if e else None

        warm = int(self.sim.warmup_s // self.bin_s)
        pre = [r for b in range(warm, int(pre_until // self.bin_s))
               if (r := rate(b)) is not None]
        if not pre:
            return None
        target = tolerance * (sum(pre) / len(pre))
        first = int(math.ceil(after / self.bin_s))
        last = int(self.sim.duration // self.bin_s)
        for b in range(first, last):
            r = rate(b)
            if r is not None and r >= target:
                return round(b * self.bin_s - after, 6)
        return None

    def labeled_components(self) -> Set[str]:
        """Brokers and hosts this run can genuinely observe, beyond apps."""
        if not self.deployment:
            return set()
        brokers = {b for rs in self.routers_of.values() for b in rs}
        hosts = {h for h, rs in self.residents.items() if rs}
        return brokers | hosts
