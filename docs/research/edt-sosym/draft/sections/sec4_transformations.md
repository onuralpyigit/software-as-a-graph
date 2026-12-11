## Round-Trip Engineering: M2S Generation and S2M Calibration

Our M2S generator and S2M calibrator are intentionally asymmetric. M2S compiles $\mathcal{G}$ one-way into a containerised emulated counterpart, whereas S2M statistically estimates a parameter profile $\hat\theta$ for $I_{\mathrm{dyn}}$ from traces without rewriting $\mathcal{G}$. Because neither stage is a classical bidirectional lens [31, 32], we claim no round-trip BX laws. Instead, we check four executable correctness properties on M2S and define a tolerance-based consistency relation with explicit identifiability limits on S2M.

### Model to system (M2S): generating the emulated counterpart

M2S implements a deterministic compilation $\mathcal{M}: (\mathcal{G}, \mathcal{F}) \mapsto (\mathcal{P}, \mathcal{C}, \mathcal{A})$. Given a well-formed graph $\mathcal{G}$ and unified fault list $\mathcal{F}$, it produces a resolved deployment plan $\mathcal{P}$ (`deployment.json`), a Docker + Cyclone DDS 11.0.1 bundle $\mathcal{C}$ (one container per modelled host on a shared bridge), and timed chaos actions plus caveats $\mathcal{A}$. Compilation proceeds in three stages (Table 4; Tables S2–S3):

1. **Deployment plan resolution:** Resolves topic rates, QoS, broker routes, replicas, trigger policies and mean service times (sized to target utilisation $u = 0.65$) once into $\mathcal{P}$ using the simulators' own resolution functions.
2. **Middleware mapping and stub runtime:** Maps QoS attributes to Cyclone DDS policies with a 1 s `AUTOMATIC` liveliness lease. Because OMG DDS is natively brokerless, topologies declaring `Broker` vertices compile them into ingress/egress relay processes (`BrokerRelay`) across DDS partitions with 1 s failover, whereas brokerless topologies run peer-to-peer native DDS (§6.3). Each relay worker sleeps for an exponentially distributed draw matching the deployment plan's declared broker `service_mean_s` before republishing onto the egress partition (always using sleep, even in CPU-bound mode). Broker-hop latency therefore combines a shared-plan sleep duration with one real extra DDS forwarding hop. Multi-hosted applications run lowest-ID active and 1 s warm-standby replicas. Application logic is replaced by timing stubs—publisher threads, one priority worker over bounded queues, and a WaitSet poller avoiding Python Global Interpreter Lock (GIL) callback stalls. Application stubs support both a default sleep mode and a CPU-bound mode executing GIL-releasing SHA-256 work under Docker CPU caps matching `cpu_cores` (§6.3).
3. **Build context, unified faults and trace links:** Emits $\mathcal{C}$ and compiles $\mathcal{F}$ into timed chaos actions (Table 4); unsupported fault modes log machine-readable `caveats` rather than failing silently. Carrying modelled element IDs directly into containers, DDS topics and trace attributes creates trace links by construction [11, 12].

**Table 4.** Summary of M2S mappings from $\mathcal{G}$ and `FaultSpec` to Cyclone DDS 11.0.1 and Docker chaos actions (full detail in Online Resource 1, Tables S2–S3)

| Layer | Model / Fault Construct | Counterpart Realisation |
| --- | --- | --- |
| QoS | `reliability`, `durability`, `history_depth` | `Reliable` (100 ms max blocking) / `BestEffort`; `Volatile`–`Persistent`; `KeepLast`($d$, default 100) |
| QoS | `deadline`, `transport_priority`, liveliness | `Deadline` (when declared); `TransportPriority` (0–3); plan-wide `Liveliness.Automatic`(1 s) |
| Topology | Broker, replica, workload mode | Ingress/egress relay sleeping for plan `service_mean_s` (1 s failover; omitted if brokerless); warm-standby replicas (1 s); `sleep` or CPU-capped `cpu` app burn |
| Faults | Host crash / transient / freeze / slowdown | `docker kill` (and `start`); `docker pause`/`unpause`; resident slowdown control files |
| Faults | App/broker faults; link flap / switch crash | Polled control files (0.1 s); `tc` ingress unicast+multicast drops over disconnected `connects_to` pairs |
| Caveats | Buffer leak, redelivery storm, host omission | Logged as machine-readable `caveats` (never silently skipped) |

**Correctness properties.** Thirty-four automated tests (Table S6) verify four executable M2S properties:

- **P1 (Plan preservation):** Resolved topics, routes, host residents and replicas match simulator resolution.
- **P2 (QoS mapping):** Data-only QoS mappings match Table 4.
- **P3 (Fault compilation):** Supported faults target identical elements and unsupported modes emit caveats.
- **P4 (In-process parity):** Without Docker, the stub runtime matches simulator stall sets and DDS-status counters (live DDS behaviour is tested in §5).

### System to model (S2M): telemetry, calibration and identifiability

Both $I_{\mathrm{dyn}}$ and the counterpart emit one shared OpenTelemetry-shaped JSONL trace schema (`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`, `health`; §S3), eliminating dual-parser drift. From post-warm-up traces, S2M fits six parameter groups into $\hat\theta$ and abstains whenever traces lack identifying signal (thresholds in §S3):

1. *Outage-robust topic rates:* Recovered within 3% median error on synthetic ATM.
2. *Service-time distributions:* Mean and coefficient of variation (CV) for applications and brokers from delivery, deadline-miss and forward events; recovered within 1% on ATM.
3. *Workload burstiness:* Classifies periodic, Poisson or two-state Markov-modulated Poisson process (MMPP) arrivals; abstains on periodic runs.
4. *Observable trigger policies:* Infers *periodic*, *any-of*, *all-of* or `k_of_n:$K$` under discriminating outages (100% accuracy on ATM); abstains on fault-free traces.
5. *Post-partition rediscovery lag:* Estimates `rediscovery_delay_s` from partition recovery; abstains on fault-free traces.
6. *Incremental EMA blending:* Smooths rolling re-calibration updates via an exponential moving average (EMA).

Parameters without observable trace signatures—staleness windows, latent burstiness and fault-free rediscovery lag—are always marked abstained rather than guessed.

**Tolerance-based consistency.** To judge whether a calibrated simulator agrees with an observed trace $\tau$, we check four steady-state metrics $m \in \{\text{topic\_rate}, \text{delivery\_rate}, \text{latency\_p50}, \text{latency\_p95}\}$ plus overall deadline-miss share. For each metric $m$, let $s_m(\sigma,\tau;\varepsilon_m) = |\mathcal{E}_m|^{-1}\sum_{k\in\mathcal{E}_m}\mathbb{I}[|s_k-o_k|/|o_k|\le\varepsilon_m]$ be the fraction of shared entities whose simulated value $s_k$ stays within relative tolerance $\varepsilon_m$ of observed value $o_k$ (taking relative error as $0$ when $s_k=o_k=0$, and $\infty$ when $o_k=0<s_k$). Consistency holds when at least 80% of shared entities pass on every metric and deadline-miss share stays within $\varepsilon_{\mathrm{miss}}$:

$$
\mathrm{Cons}(\theta, \tau; \varepsilon) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau; \varepsilon_m\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le \varepsilon_{\mathrm{miss}}. \tag{3}
$$

Default tolerances are $\varepsilon^{\mathrm{def}} = (0.05, 0.10, 0.25, 0.35)$ and $\varepsilon_{\mathrm{miss}}^{\mathrm{def}} = 0.05$ (Table S4). Calibration always fits $\hat\theta$ on $\tau_{\mathrm{cal}}$ and evaluates Eq. (3) on a disjoint trace $\tau_{\mathrm{eval}}$.

**Noise-calibrated vs. nominal-relative drift detection.** Simulator-vs-observed drift detection flags $\neg\mathrm{Cons}(\hat\theta, \tau_{\mathrm{new}}; \hat\varepsilon)$ separately for delivery and latency metric families. On a single host, unmodelled transport offsets push raw simulator-vs-observation latency errors past 25%, causing declared defaults to trigger constant false alarms. A *noise-calibrated* detector (`calibrate_tolerances`) avoids false positives by setting $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$ across three nominal runs—where $q_{0.85}$ is the linear-interpolated 85th percentile over all pooled per-entity errors ($N = 3|\mathcal{E}_m|$ entity–run observations; $N = 3$ for scalar deadline-miss share). However, this inflates latency tolerances to 57–105% (§6.2).

To avoid simulator-bias inflation when monitoring runtime regressions, we therefore evaluate a *nominal-relative drift detector* (an observation-to-nominal baseline regression check, implemented as `detect_baseline_relative_drift`). Replacing the simulator reference $s_k$ with the per-entity median $\bar{o}_k$ of three nominal observed traces removes the simulator prediction $s_k$ from the steady-state check entirely: any constant bias $\bar{o}_k - s_k$ cancels identically, leaving a direct comparison of $\tau_{\mathrm{new}}$ against $\bar{o}_k$ under leave-one-out jitter tolerances floored at $\varepsilon^{\mathrm{def}}$. Thus, the two checks serve complementary roles: Eq. (3) evaluates simulator-to-system fidelity, whereas nominal-relative drift detection monitors observation-to-nominal regressions to trigger S2M re-calibration of $I_{\mathrm{dyn}}$ when runtime behaviour shifts.
