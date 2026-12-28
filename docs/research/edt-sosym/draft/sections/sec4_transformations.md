## Model-to-System Generation and System-to-Model Calibration

Two transformations (**C2**) connect the model to a running counterpart. *Model to system* (M2S) compiles $\mathcal{G}$ into containers; *system to model* (S2M) estimates a parameter profile $\hat\theta$ for $I_{\mathrm{dyn}}$ from observed traces and never modifies $\mathcal{G}$. The pair is not a symmetric bidirectional transformation [62, 63], and we claim no round-trip laws.

### Model to system (M2S): generating dual-middleware counterparts

M2S takes a well-formed model $\mathcal{G}$, a fault list $\mathcal{F}$ and a transport mode: `dds`, `mqtt` or `auto`, which selects MQTT when the model has `Broker` vertices and peer-to-peer DDS otherwise. It is deterministic and produces three artefacts, $\mathcal{M}: (\mathcal{G}, \mathcal{F}) \mapsto (\mathcal{P}, \mathcal{C}, \mathcal{A})$: a resolved deployment plan $\mathcal{P}$, a Docker bundle $\mathcal{C}$ with one container per modelled host, and timed fault actions $\mathcal{A}$. Features that the middleware cannot reproduce are reported as machine-readable caveats (Table 3).

Topic rates, QoS settings, broker routes, replica roles, trigger policies and mean service times (sized to target utilisation $u = 0.65$) are resolved into $\mathcal{P}$ by the simulators' own functions; both sides thus share them (§5).

The plan is then realised on one of two stacks. On *DDS* (Cyclone DDS 11.0.1), brokerless models become peer-to-peer participants. If a model declares `Broker` vertices, M2S emulates them with relay workers (`BrokerRelay`) that sleep for the planned broker service time, a mode that the confirmatory study does not use. On *MQTT* (Eclipse Mosquitto 2.0.21, MQTT 5.0), each modelled broker runs as one unmodified `mosquitto` daemon. On both stacks, replicated applications run one active replica and warm standbys with a 1 s lease, and timing stubs that either sleep or burn CPU time replace the application logic, under Docker CPU limits that match `cpu_cores`. Containers, middleware topics and trace attributes keep the element IDs of the model, which provides trace links by construction [11, 12].

**Table 3.** M2S mappings from $\mathcal{G}$ and `FaultSpec` to Cyclone DDS 11.0.1, Eclipse Mosquitto 2.0.21 (MQTT 5.0) and Docker chaos actions (Online Resource 1, Tables S2–S3, S26)

| Layer | Model / Fault Construct | Counterpart Realisation |
| --- | --- | --- |
| DDS QoS | `reliability`, `durability`, `history_depth`, `deadline`, `priority`, liveliness | `Reliable` (100 ms max blocking) / `BestEffort`; `Volatile`–`Persistent`; `KeepLast`($d$); `Deadline`; `TransportPriority` (0–3); `Liveliness.Automatic`(1 s) |
| MQTT QoS | `reliability`, `durability`, `deadline`, liveliness | QoS 1 / QoS 0; `retain` (latest 1 sample); `MessageExpiryInterval` ($\ge 1$ s); TCP keepalive ($\ge 2$ s); `priority` and `KeepLast` enforced locally + logged as caveats |
| Topology | Broker, replica, workload mode | Peer-to-peer DDS or emulated `BrokerRelay`; one native `mosquitto` daemon per broker; warm-standby replicas; stubs that sleep or burn CPU time |
| Faults | Host, application, broker and network faults | `docker kill`/`start`/`pause`; polled control files (0.1 s); `tc` ingress drops between disconnected hosts |
| Caveats | Unsupported faults and QoS gaps | Logged as machine-readable `caveats`, never skipped silently |

Forty-four automated tests (Table S6) check four properties. *Plan preservation* (P1): resolved topics, routes, residents and replicas match the simulator's resolution on both stacks. *QoS and caveat mapping* (P2): the generated settings match Table 3. *Fault compilation* (P3): supported faults target the same elements as in the model, and unsupported ones produce caveats. *In-process parity* (P4): without Docker, the stub runtime reproduces the simulator's stall sets and DDS status counters.

### System to model (S2M): calibration and identifiability

$I_{\mathrm{dyn}}$ and both counterparts write the same OpenTelemetry-shaped JSONL trace format (Online Resource 1, §S3), so one parser serves both sides. From traces after warm-up, S2M fits the parameters in Table 4. A parameter without a signature in the trace is not guessed: S2M abstains and keeps the planned value.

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

**Optional estimate for unmodified brokers.** An unmodified broker does not report its internal service time. An optional estimator infers it from the mean transit time $\bar{W}_b$ that clients observe before any subscriber queueing, treating the broker as an M/M/1 queue with arrival rate $\lambda_b$:

$$
S_b = \min\!\left(\frac{\bar{W}_b}{1 + \lambda_b \bar{W}_b},\; \frac{0.80}{\lambda_b}\right). \tag{4}
$$

The cap keeps utilisation $\rho_b = \lambda_b S_b$ at or below 0.80. Using $\bar{W}_b$ directly as the service time would make the simulated queue unstable whenever $\lambda_b \bar{W}_b \ge 1$.

**When do simulator and trace agree?** We compare topic rate, delivery rate, median latency (p50) and tail latency (p95) per topic or reader. A simulated trace is consistent with an observed one if at least 80% of the entities fall within tolerance on every metric and the overall share of missed deadlines is similar:

$$
\mathrm{Cons}(\theta, \tau; \varepsilon) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau; \varepsilon_m\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le \varepsilon_{\mathrm{miss}}. \tag{5}
$$

Here, $\sigma$ is the simulated trace, $\tau$ the observed one, and $s_m$ the fraction of shared entities whose relative error on metric $m$ is at most $\varepsilon_m$. The default tolerances are 5% (topic rate), 10% (delivery rate), 25% (p50), 35% (p95) and $\varepsilon_{\mathrm{miss}} = 0.05$ (Table S4). Calibration and evaluation always use separate traces.

### Drift detection

Drift detection asks not whether the simulator is accurate but whether the running system has changed and S2M should recalibrate. We compare two detectors. The *raw* detector compares new runs with the simulator. Since a constant transport offset alone can exceed the default latency tolerance, its tolerances are widened to $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$, where $q_{0.85}$ is the 85th percentile of the errors in three nominal runs. The *nominal-relative* detector instead compares new runs with the per-entity median of three nominal observed runs. The simulator's constant offset then plays no role, and tolerances stay at their defaults unless the variation between nominal runs requires more.
