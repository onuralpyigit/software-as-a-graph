## Model-to-System Generation and System-to-Model Calibration

This section presents **C2**. M2S compiles $\mathcal{G}$ into a containerised counterpart. S2M estimates a parameter profile $\hat\theta$ for $I_{\mathrm{dyn}}$ from observed traces and never modifies $\mathcal{G}$. The two directions do not form a bidirectional lens [36, 37], so we claim no round-trip laws. Instead, we test four correctness properties of M2S, and we bound S2M with a consistency relation and explicit abstention rules.

### Model to system (M2S): generating dual-middleware counterparts

M2S defines a deterministic compilation $\mathcal{M}: (\mathcal{G}, \mathcal{F}) \mapsto (\mathcal{P}, \mathcal{C}, \mathcal{A})$. Given a well-formed graph $\mathcal{G}$, a unified fault list $\mathcal{F}$ and a transport mode (`dds`, `mqtt` or `auto`, which selects MQTT when `Broker` vertices exist and peer-to-peer DDS otherwise), it emits a resolved deployment plan $\mathcal{P}$ (`deployment.json`), a Docker bundle $\mathcal{C}$ with one container per modelled host on a shared bridge, and timed chaos actions plus machine-readable caveats $\mathcal{A}$ (Table 3; Online Resource 1, Tables S2–S3).

Compilation runs in three stages:

1. **Plan resolution:** Topic rates, QoS settings, broker routes, replica roles, trigger policies and mean service times (sized to target utilisation $u = 0.65$) are computed once into $\mathcal{P}$ using the simulators' own resolution functions.
2. **Middleware lowering:** The plan is realised on one of two stacks. With *DDS* (Cyclone DDS 11.0.1), brokerless models become peer-to-peer participants. If a model declares `Broker` vertices, M2S emulates them with relay workers (`BrokerRelay`) that sleep for the planned broker service time. This emulated mode is not used in the confirmatory study (§5.2). With *MQTT* (Eclipse Mosquitto 2.0.21, MQTT 5.0), each modelled broker runs as one unmodified `mosquitto` daemon on port $1883 + i$, and clients use `paho-mqtt` 2.1.0. DDS features without an MQTT equivalent are reported as caveats. On both stacks, an application placed on several hosts runs one active replica (lowest host ID) and warm standbys with a 1 s lease. Timing stubs replace the application logic. They either sleep or burn CPU time with SHA-256 hashing, under Docker CPU limits that match `cpu_cores`.
3. **Packaging and chaos compilation:** M2S packages $\mathcal{C}$ with separate DDS and MQTT Docker images and compiles $\mathcal{F}$ into timed chaos actions. Carrying modelled element IDs straight into containers, middleware topics and trace attributes establishes trace links by construction [11, 12].

**Table 3.** M2S mappings from $\mathcal{G}$ and `FaultSpec` to Cyclone DDS 11.0.1, Eclipse Mosquitto 2.0.21 (MQTT 5.0) and Docker chaos actions (Online Resource 1, Tables S2–S3, S26)

| Layer | Model / Fault Construct | Counterpart Realisation |
| --- | --- | --- |
| DDS QoS | `reliability`, `durability`, `history_depth`, `deadline`, `priority`, liveliness | `Reliable` (100 ms max blocking) / `BestEffort`; `Volatile`–`Persistent`; `KeepLast`($d$); `Deadline`; `TransportPriority` (0–3); `Liveliness.Automatic`(1 s) |
| MQTT QoS | `reliability`, `durability`, `deadline`, liveliness | QoS 1 / QoS 0; `retain` (latest 1 sample); `MessageExpiryInterval` ($\ge 1$ s); TCP keepalive ($\ge 2$ s); `priority` and `KeepLast` enforced locally + logged as caveats |
| Topology | Broker, replica, workload mode | Brokerless DDS peer-to-peer (or legacy `BrokerRelay`); MQTT native `mosquitto` C daemon per broker ($1883+i$); warm-standby replicas (1 s); `sleep` or CPU-capped `cpu` burn |
| Faults | Host / app / broker / network faults | `docker kill`/`start`/`pause`; polled control files (0.1 s; `SIGKILL`/`SIGSTOP` on native `mosquitto` PIDs); `tc` ingress drops over disconnected `connects_to` pairs |
| Caveats | Unsupported faults & QoS gaps | Buffer leak, redelivery storm, host omission, native-broker slowdown/omission/babbling, and MQTT QoS approximations logged as machine-readable `caveats` |

**Correctness properties.** Forty-four automated tests (34 DDS, 10 MQTT; Table S6) check four executable properties: **P1** (*plan preservation*: resolved topics, routes, residents and replicas match simulator resolution on both back-ends), **P2** (*QoS and caveat mapping*: data-only DDS/MQTT mappings match Table 3), **P3** (*fault compilation*: supported faults target identical elements and unsupported modes emit caveats), and **P4** (*in-process parity*: without Docker, the stub runtime reproduces simulator stall sets and DDS-status counters, leaving live middleware dynamics to §6).

### System to model (S2M): telemetry, calibration and identifiability

$I_{\mathrm{dyn}}$ and both middleware counterparts emit one shared OpenTelemetry-shaped JSONL trace schema (`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`, `health`; Online Resource 1, §S3), preventing dual-parser drift. From post-warm-up traces, S2M fits six parameter groups into $\hat\theta$ (thresholds in §S3). Publication rates are estimated after silent periods have been removed. Delivery, deadline-miss and forward events give the means and coefficients of variation (CVs) of service times, for applications and for instrumented brokers. Repeated calibrations are smoothed with an exponential moving average.

Three further parameter groups are fitted only when traces contain identifying signal:

- **Arrival burstiness:** classifies periodic, Poisson or two-state Markov-modulated Poisson process (MMPP) streams, abstaining on periodic runs;
- **Trigger policies:** infers *periodic*, *any-of*, *all-of* or `k_of_n:$K$` from discriminating input outages, abstaining on fault-free traces; and
- **Post-partition recovery lag:** estimates `rediscovery_delay_s` only after a healed network partition.

S2M abstains by default on parameters that leave no signature in the traces. These include staleness windows, recovery lag without a fault, and the internal service time of an unmodified broker, which emits no `forward` events. For such brokers, an optional estimator uses the mean transit time $\bar{W}_b$ that clients observe between publishing and receiving, before any subscriber queueing. It treats the broker as an M/M/1 queue with arrival rate $\lambda_b$ and solves for the service time:

$$
S_b = \min\!\left(\frac{\bar{W}_b}{1 + \lambda_b \bar{W}_b},\; \frac{0.80}{\lambda_b}\right). \tag{3}
$$

The cap keeps utilisation $\rho_b = \lambda_b S_b$ at or below 0.80, so that the simulated queue stays stable. Using $\bar{W}_b$ directly as the service time would make the queue unstable whenever $\lambda_b \bar{W}_b \ge 1$.

**Tolerance-based consistency and drift detection.** We judge simulator-to-trace agreement on four steady-state metrics $m \in \{\text{topic\_rate}, \text{delivery\_rate}, \text{latency\_p50}, \text{latency\_p95}\}$ and overall deadline-miss share. For each metric $m$, let $s_m(\sigma,\tau;\varepsilon_m) = |\mathcal{E}_m|^{-1}\sum_{k\in\mathcal{E}_m}\mathbb{I}[|s_k-o_k|/|o_k|\le\varepsilon_m]$ be the fraction of shared entities whose simulated value $s_k$ falls within relative tolerance $\varepsilon_m$ of observed value $o_k$ (defining relative error as $0$ when $s_k=o_k=0$ and $\infty$ when $o_k=0<s_k$). Consistency holds when at least 80% of shared entities pass every metric and deadline-miss share stays within $\varepsilon_{\mathrm{miss}}$:

$$
\mathrm{Cons}(\theta, \tau; \varepsilon) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau; \varepsilon_m\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le \varepsilon_{\mathrm{miss}}. \tag{4}
$$

Default tolerances are $\varepsilon^{\mathrm{def}} = (0.05, 0.10, 0.25, 0.35)$ and $\varepsilon_{\mathrm{miss}}^{\mathrm{def}} = 0.05$ (Table S4). Calibration fits $\hat\theta$ on $\tau_{\mathrm{cal}}$ and checks Eq. (4) on a disjoint trace $\tau_{\mathrm{eval}}$.

Drift detection asks a different question: has the running system changed? We compare two detectors:

- The *raw* detector compares new runs with the simulator. A constant transport offset alone can exceed the default latency tolerance, so the tolerances are widened to $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$, where $q_{0.85}$ is the 85th percentile of the errors in three nominal runs.
- The *nominal-relative* detector compares new runs with the per-entity median $\bar{o}_k$ of three nominal observed runs. The simulator is not involved, so its constant offset plays no role. Tolerances stay at $\varepsilon^{\mathrm{def}}$ unless the variation between nominal runs requires more.

Equation (4) thus assesses simulator fidelity, whereas the nominal-relative detector monitors the system and signals when S2M should recalibrate.
