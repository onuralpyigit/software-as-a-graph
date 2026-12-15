## Round-Trip Engineering: M2S Generation and S2M Calibration

Our M2S generator and S2M calibrator are intentionally asymmetric. M2S compiles $\mathcal{G}$ one-way into a containerised emulated counterpart, whereas S2M statistically estimates a parameter profile $\hat\theta$ for $I_{\mathrm{dyn}}$ from traces without rewriting $\mathcal{G}$. Because neither stage is a classical bidirectional lens [31, 32], we claim no round-trip BX laws. Instead, we check four executable correctness properties on M2S and define a tolerance-based consistency relation with explicit identifiability limits on S2M.

### Model to system (M2S): generating dual-middleware counterparts

M2S implements a deterministic compilation $\mathcal{M}: (\mathcal{G}, \mathcal{F}) \mapsto (\mathcal{P}, \mathcal{C}, \mathcal{A})$. Given a well-formed graph $\mathcal{G}$, unified fault list $\mathcal{F}$ and transport mode (`dds`, `mqtt` or `auto`, which selects MQTT when `Broker` vertices exist and peer-to-peer DDS otherwise), it produces a resolved deployment plan $\mathcal{P}$ (`deployment.json`), a Docker bundle $\mathcal{C}$ (one container per modelled host on a shared bridge), and timed chaos actions plus caveats $\mathcal{A}$. Compilation proceeds in three stages (Table 4; Tables S2–S3):

1. **Deployment plan resolution:** Resolves topic rates, QoS, broker routes, replicas, trigger policies and mean service times (sized to target utilisation $u = 0.65$) once into $\mathcal{P}$ using the simulators' own resolution functions.
2. **Platform-specific middleware mapping and stub runtime:** @@BLOCK3@@ Multi-hosted applications run lowest-ID active and 1 s warm-standby replicas. Application logic is replaced by timing stubs—publisher threads, one priority worker over bounded queues, and a WaitSet poller (DDS) or MQTT 5.0 client loop avoiding Python Global Interpreter Lock (GIL) callback stalls—supporting both a sleep mode and a CPU-bound mode burning GIL-releasing SHA-256 work under Docker container CPU caps matching `cpu_cores`.
3. **Build context, unified faults and trace links:** Emits $\mathcal{C}$ (using distinct DDS and MQTT Docker images) and compiles $\mathcal{F}$ into timed chaos actions (Table 4); unsupported fault modes log machine-readable `caveats`. Carrying modelled element IDs directly into containers, middleware topics and trace attributes establishes trace links by construction [11, 12].

**Table 4.** Summary of M2S mappings from $\mathcal{G}$ and `FaultSpec` to Cyclone DDS 11.0.1, Eclipse Mosquitto 2.0.21 (MQTT 5.0) and Docker chaos actions (Online Resource 1, Tables S2–S3, S26)

| Layer | Model / Fault Construct | Counterpart Realisation |
| --- | --- | --- |
| DDS QoS | `reliability`, `durability`, `history_depth`, `deadline`, `priority`, liveliness | `Reliable` (100 ms max blocking) / `BestEffort`; `Volatile`–`Persistent`; `KeepLast`($d$); `Deadline`; `TransportPriority` (0–3); `Liveliness.Automatic`(1 s) |
| MQTT QoS | `reliability`, `durability`, `deadline`, liveliness | QoS 1 / QoS 0; `retain` (latest 1 sample); `MessageExpiryInterval` ($\ge 1$ s); TCP keepalive ($\ge 2$ s); `priority` and `KeepLast` enforced locally + logged as caveats |
| Topology | Broker, replica, workload mode | Brokerless DDS peer-to-peer (or legacy `BrokerRelay`); MQTT native `mosquitto` C daemon per broker ($1883+i$); warm-standby replicas (1 s); `sleep` or CPU-capped `cpu` burn |
| Faults | Host / app / broker / network faults | `docker kill`/`start`/`pause`; polled control files (0.1 s; `SIGKILL`/`SIGSTOP` on native `mosquitto` PIDs); `tc` ingress drops over disconnected `connects_to` pairs |
| Caveats | Unsupported faults & QoS gaps | Buffer leak, redelivery storm, host omission, native-broker slowdown/omission/babbling, and MQTT QoS approximations logged as machine-readable `caveats` |

**Correctness properties.** Forty-four automated tests (34 DDS + 10 MQTT; Table S6) verify four executable M2S properties:

- **P1 (Plan preservation):** Resolved topics, routes, host residents and replicas match simulator resolution across both back-ends.
- **P2 (QoS and caveat mapping):** Data-only DDS and MQTT 5.0 QoS mappings and caveat generators match Table 4.
- **P3 (Fault compilation):** Supported faults target identical elements and unsupported modes emit explicit caveats.
- **P4 (In-process parity):** Without Docker, the stub runtime matches simulator stall sets and DDS-status counters (live middleware behaviour is evaluated in §6).

### System to model (S2M): telemetry, calibration and identifiability

Both $I_{\mathrm{dyn}}$ and both middleware counterparts emit one shared OpenTelemetry-shaped JSONL trace schema (`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`, `health`; §S3), eliminating dual-parser drift. From post-warm-up traces, S2M fits six parameter groups into $\hat\theta$ and abstains whenever traces lack identifying signal (thresholds in §S3):

1. *Outage-robust topic rates:* Recovers active publication rates while subtracting silence windows.
2. *Service-time distributions:* Fits mean and coefficient of variation (CV) for applications and instrumented brokers from delivery, deadline-miss and forward events.
3. *Workload burstiness:* Classifies periodic, Poisson or two-state Markov-modulated Poisson process (MMPP) arrivals; abstains on periodic runs.
4. *Observable trigger policies:* Infers *periodic*, *any-of*, *all-of* or `k_of_n:$K$` under discriminating input outages; abstains on fault-free traces.
5. *Post-partition recovery lag:* Estimates `rediscovery_delay_s` from partition heal; abstains on fault-free traces.
6. *Incremental EMA blending:* Smooths rolling re-calibration updates via an exponential moving average (EMA).

Parameters without observable trace signatures—staleness windows, latent burstiness, fault-free recovery lag and internal service times of unmodified black-box brokers (which emit no `forward` events)—are marked abstained by default. When calibrating against black-box MQTT brokers, an opt-in estimator reads client-observed publish-to-receive transit sojourn $\bar{W}_b$ (`transit_ms`, recorded before subscriber queueing) and applies M/M/1 sojourn inversion over calibrated broker arrival rate $\lambda_b$:

$$
S_b = \min\!\left(\frac{\bar{W}_b}{1 + \lambda_b \bar{W}_b},\; \frac{0.80}{\lambda_b}\right). \tag{3}
$$

This guarantees single-server stability ($\rho_b = \lambda_b S_b \le 0.80 < 1$) where naive substitution $S_b \leftarrow \bar{W}_b$ causes queue blow-up whenever $\lambda_b \bar{W}_b \ge 1$ (§6.3).

**Tolerance-based consistency.** To judge whether a calibrated simulator agrees with an observed trace $\tau$, we check four steady-state metrics $m \in \{\text{topic\_rate}, \text{delivery\_rate}, \text{latency\_p50}, \text{latency\_p95}\}$ plus overall deadline-miss share. For each metric $m$, let $s_m(\sigma,\tau;\varepsilon_m) = |\mathcal{E}_m|^{-1}\sum_{k\in\mathcal{E}_m}\mathbb{I}[|s_k-o_k|/|o_k|\le\varepsilon_m]$ be the fraction of shared entities whose simulated value $s_k$ stays within relative tolerance $\varepsilon_m$ of observed value $o_k$ (taking relative error as $0$ when $s_k=o_k=0$, and $\infty$ when $o_k=0<s_k$). Consistency holds when at least 80% of shared entities pass on every metric and deadline-miss share stays within $\varepsilon_{\mathrm{miss}}$:

$$
\mathrm{Cons}(\theta, \tau; \varepsilon) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau; \varepsilon_m\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le \varepsilon_{\mathrm{miss}}. \tag{4}
$$

Default tolerances are $\varepsilon^{\mathrm{def}} = (0.05, 0.10, 0.25, 0.35)$ and $\varepsilon_{\mathrm{miss}}^{\mathrm{def}} = 0.05$ (Table S4). Calibration always fits $\hat\theta$ on $\tau_{\mathrm{cal}}$ and evaluates Eq. (4) on a strictly disjoint trace $\tau_{\mathrm{eval}}$.

**Noise-calibrated vs. nominal-relative drift detection.** Simulator-vs-observed drift detection flags $\neg\mathrm{Cons}(\hat\theta, \tau_{\mathrm{new}}; \hat\varepsilon)$ separately for delivery and latency metric families. Unmodelled single-host transport offsets push raw simulator-vs-observation latency errors past 25%, causing declared defaults to trigger constant false alarms. A *noise-calibrated* detector (`calibrate_tolerances`) avoids false positives by setting $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$ across three nominal runs, but inflates p50 tolerances to 47–185% (§6.2). To avoid simulator-bias inflation when monitoring runtime regressions, our *nominal-relative drift detector* (`detect_baseline_relative_drift`) replaces the simulator reference $s_k$ with the per-entity median $\bar{o}_k$ of three nominal observed traces. Any constant simulator offset $\bar{o}_k - s_k$ cancels identically, keeping tolerances at the declared floors $\varepsilon^{\mathrm{def}}$ under leave-one-out jitter bounds. The two checks are complementary: Eq. (4) audits simulator-to-system fidelity, whereas nominal-relative drift monitors runtime regressions to trigger S2M re-calibration.
