## Model-to-System Generation and System-to-Model Calibration

This section presents **C2**, two transformations that connect the model to a running counterpart. *Model to system* (M2S) compiles $\mathcal{G}$ into containers. *System to model* (S2M) estimates a parameter profile $\hat\theta$ for $I_{\mathrm{dyn}}$ from observed traces and never modifies $\mathcal{G}$. Because the two directions do not form a bidirectional lens, we claim no round-trip laws. Instead, we test four properties of M2S and state when S2M must abstain.

### Model to system (M2S): generating dual-middleware counterparts

M2S takes a well-formed model $\mathcal{G}$, a fault list $\mathcal{F}$ and a transport mode. The mode is `dds`, `mqtt` or `auto`, which selects MQTT when the model has `Broker` vertices and peer-to-peer DDS otherwise. M2S deterministically produces three artefacts, $\mathcal{M}: (\mathcal{G}, \mathcal{F}) \mapsto (\mathcal{P}, \mathcal{C}, \mathcal{A})$:

- a resolved deployment plan $\mathcal{P}$ (`deployment.json`);
- a Docker bundle $\mathcal{C}$ with one container per modelled host on a shared bridge; and
- timed fault actions $\mathcal{A}$, with machine-readable caveats for features that the middleware cannot reproduce (Table 3; Online Resource 1, Tables S2–S3).

Compilation runs in three stages:

1. **Plan resolution:** Topic rates, QoS settings, broker routes, replica roles, trigger policies and mean service times (sized to target utilisation $u = 0.65$) are computed once into $\mathcal{P}$, using the simulators' own resolution functions. These values are therefore shared by both sides (§5).
2. **Middleware lowering:** The plan is realised on one of two stacks. With *DDS* (Cyclone DDS 11.0.1), brokerless models become peer-to-peer participants. If a model declares `Broker` vertices, M2S emulates them with relay workers (`BrokerRelay`) that sleep for the planned broker service time. This emulated mode is not used in the confirmatory study. With *MQTT* (Eclipse Mosquitto 2.0.21, MQTT 5.0), each modelled broker runs as one unmodified `mosquitto` daemon on port $1883 + i$, and clients use `paho-mqtt` 2.1.0. DDS features without an MQTT equivalent are reported as caveats. On both stacks, an application placed on several hosts runs one active replica (lowest host ID) and warm standbys with a 1 s lease. Timing stubs replace the application logic. They either sleep or burn CPU time with SHA-256 hashing, under Docker CPU limits that match `cpu_cores`.
3. **Packaging and chaos compilation:** M2S builds separate DDS and MQTT Docker images and compiles $\mathcal{F}$ into timed fault actions. Containers, middleware topics and trace attributes keep the element IDs of the model, which provides trace links by construction [11, 12].

**Table 3.** M2S mappings from $\mathcal{G}$ and `FaultSpec` to Cyclone DDS 11.0.1, Eclipse Mosquitto 2.0.21 (MQTT 5.0) and Docker chaos actions (Online Resource 1, Tables S2–S3, S26)

| Layer | Model / Fault Construct | Counterpart Realisation |
| --- | --- | --- |
| DDS QoS | `reliability`, `durability`, `history_depth`, `deadline`, `priority`, liveliness | `Reliable` (100 ms max blocking) / `BestEffort`; `Volatile`–`Persistent`; `KeepLast`($d$); `Deadline`; `TransportPriority` (0–3); `Liveliness.Automatic`(1 s) |
| MQTT QoS | `reliability`, `durability`, `deadline`, liveliness | QoS 1 / QoS 0; `retain` (latest 1 sample); `MessageExpiryInterval` ($\ge 1$ s); TCP keepalive ($\ge 2$ s); `priority` and `KeepLast` enforced locally + logged as caveats |
| Topology | Broker, replica, workload mode | Peer-to-peer DDS or emulated `BrokerRelay`; one native `mosquitto` daemon per broker; warm-standby replicas; stubs that sleep or burn CPU time |
| Faults | Host, application, broker and network faults | `docker kill`/`start`/`pause`; polled control files (0.1 s); `tc` ingress drops between disconnected hosts |
| Caveats | Unsupported faults and QoS gaps | Logged as machine-readable `caveats`, never skipped silently |

**Correctness properties.** Forty-four automated tests (34 DDS, 10 MQTT; Table S6) check four properties:

- **P1, plan preservation:** resolved topics, routes, residents and replicas match the simulator's resolution on both stacks.
- **P2, QoS and caveat mapping:** the generated settings match Table 3.
- **P3, fault compilation:** supported faults target the same elements as in the model, and unsupported ones produce caveats.
- **P4, in-process parity:** without Docker, the stub runtime reproduces the simulator's stall sets and DDS status counters.

### System to model (S2M): calibration and identifiability

$I_{\mathrm{dyn}}$ and both counterparts write the same OpenTelemetry-shaped JSONL trace format (Online Resource 1, §S3), so one parser serves both sides. From traces after warm-up, S2M fits the parameters in Table 4. The guiding rule is that a parameter without a signature in the trace is not guessed: S2M abstains and keeps the planned value.

**Table 4.** Parameters that S2M estimates, the signal each one needs, and when S2M abstains (thresholds: Online Resource 1, §S3)

| Parameter | Signal used | Abstains when |
| --- | --- | --- |
| Publication rate | Publish events, after removing silent periods | No publish events |
| Service time (mean, CV) of applications | Delivery and deadline-miss events | Too few samples |
| Service time of instrumented brokers | Forward events | No forward events, as with unmodified brokers |
| Arrival burstiness (Poisson or two-state MMPP) | Gaps between messages | The stream is periodic |
| Trigger policy (periodic, any-of, all-of, $k$-of-$n$) | Input outages that discriminate between policies | The trace is fault-free |
| Recovery lag after a partition | Resumed streams after a healed partition | No partition occurred |
| Staleness windows | None | Always |

**Optional estimate for unmodified brokers.** An unmodified broker does not report its internal service time. An optional estimator infers it from the mean transit time $\bar{W}_b$ that clients observe between publishing and receiving, before any subscriber queueing. It treats the broker as an M/M/1 queue with arrival rate $\lambda_b$ and solves for the service time:

$$
S_b = \min\!\left(\frac{\bar{W}_b}{1 + \lambda_b \bar{W}_b},\; \frac{0.80}{\lambda_b}\right). \tag{4}
$$

The cap keeps utilisation $\rho_b = \lambda_b S_b$ at or below 0.80, so that the simulated queue stays stable. Using $\bar{W}_b$ directly as the service time would make the queue unstable whenever $\lambda_b \bar{W}_b \ge 1$.

**When do simulator and trace agree?** We compare four steady-state metrics per topic or reader: topic rate, delivery rate, median latency (p50) and tail latency (p95). In words, a simulated trace is consistent with an observed one if at least 80% of the entities fall within tolerance on every metric and the overall share of missed deadlines is similar:

$$
\mathrm{Cons}(\theta, \tau; \varepsilon) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau; \varepsilon_m\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le \varepsilon_{\mathrm{miss}}. \tag{5}
$$

Here, $\sigma$ is the simulated trace, $\tau$ the observed one, and $s_m$ the fraction of shared entities whose relative error on metric $m$ is at most $\varepsilon_m$. The default tolerances are 5% (topic rate), 10% (delivery rate), 25% (p50), 35% (p95) and $\varepsilon_{\mathrm{miss}} = 0.05$ (Table S4). Calibration fits $\hat\theta$ on one trace and is always evaluated on a separate one.

### Drift detection

Drift detection asks a different question: has the running system changed? We compare two detectors:

- The *raw* detector compares new runs with the simulator. A constant transport offset alone can exceed the default latency tolerance. The tolerances are therefore widened to $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$, where $q_{0.85}$ is the 85th percentile of the errors in three nominal runs.
- The *nominal-relative* detector compares new runs with the per-entity median of three nominal observed runs. The simulator is not involved, so its constant offset plays no role. Tolerances stay at their defaults unless the variation between nominal runs requires more.

Equation (5) thus assesses the simulator, whereas the nominal-relative detector monitors the system and signals when S2M should recalibrate.
