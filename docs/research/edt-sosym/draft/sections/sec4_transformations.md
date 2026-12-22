## Model-to-System Generation and System-to-Model Calibration

Our M2S generator and S2M calibrator are deliberately asymmetric. M2S compiles $\mathcal{G}$ one-way into a containerised counterpart, whereas S2M estimates a parameter profile $\hat\theta$ for $I_{\mathrm{dyn}}$ from observed traces without modifying $\mathcal{G}$. Because neither direction forms a classical bidirectional lens [35, 36], we claim no round-trip BX laws. Instead, we verify four correctness properties on M2S and bound S2M with a tolerance-based consistency relation and explicit abstention rules.

### Model to system (M2S): generating dual-middleware counterparts

M2S defines a deterministic compilation $\mathcal{M}: (\mathcal{G}, \mathcal{F}) \mapsto (\mathcal{P}, \mathcal{C}, \mathcal{A})$. Given a well-formed graph $\mathcal{G}$, a unified fault list $\mathcal{F}$ and a transport mode (`dds`, `mqtt` or `auto`, which selects MQTT when `Broker` vertices exist and peer-to-peer DDS otherwise), it emits a resolved deployment plan $\mathcal{P}$ (`deployment.json`), a Docker bundle $\mathcal{C}$ with one container per modelled host on a shared bridge, and timed chaos actions plus machine-readable caveats $\mathcal{A}$ (Table 3; Online Resource 1, Tables S2–S3).

Compilation runs in three stages:

1. **Plan resolution:** Topic rates, QoS settings, broker routes, replica roles, trigger policies and mean service times (sized to target utilisation $u = 0.65$) are computed once into $\mathcal{P}$ using the simulators' own resolution functions.
2. **Middleware lowering:** Under `dds` (Cyclone DDS 11.0.1), brokerless models compile directly into peer-to-peer DDS participants; for backward compatibility when a model declares `Broker` vertices under `dds`, M2S creates ingress/egress relay workers (`BrokerRelay`) that sleep for the plan's broker `service_mean_s`, a synthetic mode isolated from native brokerless DDS in §6.3. Under `mqtt` (Eclipse Mosquitto 2.0.21, MQTT 5.0), each broker-hosting container launches one unmodified C `mosquitto` daemon on deterministic port $1883 + i$, removing synthetic relay sleeps while preserving Rule 6 shared host fate under kills and network cuts; clients connect via `paho-mqtt` 2.1.0, and DDS constructs without MQTT wire equivalents emit explicit caveats rather than failing silently. Across both stacks, multi-hosted applications run lowest-ID active and 1 s warm-standby replicas. Timing stubs replace application logic (using a DDS WaitSet poller or MQTT 5.0 client loop that avoids Python Global Interpreter Lock (GIL) callback stalls) in either sleep mode or GIL-releasing SHA-256 CPU-burn mode under Docker CPU caps matching `cpu_cores`.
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

$I_{\mathrm{dyn}}$ and both middleware counterparts emit one shared OpenTelemetry-shaped JSONL trace schema (`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`, `health`; Online Resource 1, §S3), preventing dual-parser drift. From post-warm-up traces, S2M fits six parameter groups into $\hat\theta$ (thresholds in §S3). Outage-robust rate estimators recover active publication frequencies by subtracting silence windows, while delivery, deadline-miss and forward events fit application and instrumented-broker service means and coefficients of variation (CVs). Rolling re-calibration updates are smoothed via an exponential moving average (EMA).

Three further parameter groups are fitted only when traces contain identifying signal:

- **Arrival burstiness:** classifies periodic, Poisson or two-state Markov-modulated Poisson process (MMPP) streams, abstaining on periodic runs;
- **Trigger policies:** infers *periodic*, *any-of*, *all-of* or `k_of_n:$K$` from discriminating input outages, abstaining on fault-free traces; and
- **Post-partition recovery lag:** estimates `rediscovery_delay_s` only after a healed network partition.

Parameters lacking trace signatures—staleness windows, latent burstiness, fault-free recovery lag and internal service times of unmodified black-box brokers that emit no `forward` events—remain abstained by default. For black-box MQTT brokers, an opt-in estimator reads client-observed publish-to-receive transit sojourn $\bar{W}_b$ (`transit_ms`, measured prior to subscriber queueing) and applies M/M/1 sojourn inversion over the calibrated broker arrival rate $\lambda_b$:

$$
S_b = \min\!\left(\frac{\bar{W}_b}{1 + \lambda_b \bar{W}_b},\; \frac{0.80}{\lambda_b}\right). \tag{3}
$$

Capping $\rho_b = \lambda_b S_b \le 0.80 < 1$ prevents the single-server queue blow-up triggered by naive substitution $S_b \leftarrow \bar{W}_b$ whenever $\lambda_b \bar{W}_b \ge 1$ (§6.3).

**Tolerance-based consistency and drift detection.** We judge simulator-to-trace agreement on four steady-state metrics $m \in \{\text{topic\_rate}, \text{delivery\_rate}, \text{latency\_p50}, \text{latency\_p95}\}$ and overall deadline-miss share. For each metric $m$, let $s_m(\sigma,\tau;\varepsilon_m) = |\mathcal{E}_m|^{-1}\sum_{k\in\mathcal{E}_m}\mathbb{I}[|s_k-o_k|/|o_k|\le\varepsilon_m]$ be the fraction of shared entities whose simulated value $s_k$ falls within relative tolerance $\varepsilon_m$ of observed value $o_k$ (defining relative error as $0$ when $s_k=o_k=0$ and $\infty$ when $o_k=0<s_k$). Consistency holds when at least 80% of shared entities pass every metric and deadline-miss share stays within $\varepsilon_{\mathrm{miss}}$:

$$
\mathrm{Cons}(\theta, \tau; \varepsilon) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau; \varepsilon_m\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le \varepsilon_{\mathrm{miss}}. \tag{4}
$$

Default tolerances are $\varepsilon^{\mathrm{def}} = (0.05, 0.10, 0.25, 0.35)$ and $\varepsilon_{\mathrm{miss}}^{\mathrm{def}} = 0.05$ (Table S4). Calibration fits $\hat\theta$ on $\tau_{\mathrm{cal}}$ and checks Eq. (4) on a disjoint trace $\tau_{\mathrm{eval}}$.

When monitoring runtime regressions, constant single-host transport offsets push raw simulator-versus-observation latency errors past 25%, causing declared defaults to alarm on every nominal baseline. A *noise-calibrated* detector (`calibrate_tolerances`) avoids nominal false alarms by widening $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$ over three nominal runs, at the cost of wide latency thresholds (§6.2). Our *nominal-relative drift detector* (`detect_baseline_relative_drift`) instead compares incoming runs directly against the per-entity median $\bar{o}_k$ of three nominal observed traces. Any constant simulator offset $\bar{o}_k - s_k$ cancels identically, keeping tolerances at the declared floors $\varepsilon^{\mathrm{def}}$ under leave-one-out jitter bounds. Equation (4) therefore audits simulator fidelity, whereas nominal-relative drift monitors live regressions to trigger S2M re-calibration.
