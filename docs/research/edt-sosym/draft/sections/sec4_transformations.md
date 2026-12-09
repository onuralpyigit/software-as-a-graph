## Round-Trip Engineering: M2S Generation and S2M Calibration

M2S and S2M are intentionally asymmetric: M2S compiles $\mathcal{G}$ one-way into a container counterpart, while S2M statistically estimates a parameter profile $\hat\theta$ for $I_{\mathrm{dyn}}$ from traces without rewriting $\mathcal{G}$. Neither claims classical BX round-trip laws [31, 32]; instead we check four M2S correctness properties and define a tolerance-based S2M consistency relation with identifiability bounds.

### Model to system (M2S): generating the executable counterpart

Formally, M2S implements a deterministic compilation $\mathcal{M}: (\mathcal{G}, \mathcal{F}) \mapsto (\mathcal{P}, \mathcal{C}, \mathcal{A})$ mapping a well-formed graph $\mathcal{G}$ and unified fault list $\mathcal{F}$ into a resolved deployment plan $\mathcal{P}$ (`deployment.json`), a Docker + Cyclone DDS 11.0.1 container bundle $\mathcal{C}$ (one container per modelled host on a shared bridge), and timed chaos actions plus caveats $\mathcal{A}$ in three stages (Table 3; Tables S2–S3):

1. **Deployment plan resolution:** Resolves topic rates, QoS, broker routes, replicas, trigger policies and mean service times (sized to target utilisation $u = 0.65$) once into $\mathcal{P}$ via the simulators' own resolution functions.
2. **Middleware mapping and stub runtime:** Maps QoS to Cyclone DDS policies (1 s `AUTOMATIC` liveliness). Because OMG DDS is natively brokerless, topologies with `Broker` vertices compile them into ingress/egress relay processes across DDS partitions (1 s failover) to emulate brokered pub–sub architectures, whereas topologies with no brokers run peer-to-peer native DDS (§6.3). Multi-hosted apps run lowest-ID active / 1 s warm-standby replicas. Application logic is replaced by timing stubs (publisher threads, one priority worker on bounded queues, WaitSet poller avoiding Python Global Interpreter Lock (GIL) callback stalls) supporting `service_work="sleep"` (default) and `service_work="cpu"` (GIL-releasing SHA-256 burn under Docker `cpus` caps matching `cpu_cores`, §6.3).
3. **Build context, unified faults and trace links:** Emits $\mathcal{C}$ and compiles $\mathcal{F}$ into timed chaos actions (Table 3); unsupported modes log machine-readable `caveats`. Carrying modelled element IDs into containers, topics and trace attributes creates trace links by construction [11, 12].

**Table 3.** Summary of M2S mappings from $\mathcal{G}$ and `FaultSpec` to Cyclone DDS 11.0.1 and Docker chaos actions (full detail in Online Resource 1, Tables S2–S3)

| Layer | Model / Fault Construct | Counterpart Realisation |
| --- | --- | --- |
| QoS | `reliability`, `durability`, `history_depth` | `Reliable` (100 ms max blocking) / `BestEffort`; `Volatile`–`Persistent`; `KeepLast`($d$, default 100) |
| QoS | `deadline`, `transport_priority`, liveliness | `Deadline` (when declared); `TransportPriority` (0–3); plan-wide `Liveliness.Automatic`(1 s) |
| Topology | Broker, replica, `service_work` | Ingress/egress relay (1 s failover; omitted if brokerless); warm-standby replicas (1 s); `sleep` or CPU-capped `burn_cpu` |
| Faults | Host crash / transient / freeze / slowdown | `docker kill` (and `start`); `docker pause`/`unpause`; resident slowdown control files |
| Faults | App/broker faults; link flap / switch crash | Polled control files (0.1 s); `tc` ingress unicast+multicast drops over disconnected `connects_to` pairs |
| Caveats | Buffer leak, redelivery storm, host omission | Logged as machine-readable `caveats` (never silently skipped) |

**Correctness properties.** Thirty-four automated tests (Table S6) check four executable properties: **P1 (plan preservation)**—resolved topics, routes, residents and replicas match simulator resolution; **P2 (QoS mapping)**—data-only mappings match Table 3; **P3 (fault compilation)**—supported faults target identical elements and unsupported modes emit caveats; and **P4 (in-process parity)**—without Docker, the stub runtime matches simulator stall sets and DDS-status counters (real-DDS behaviour is tested in §5).

### System to model (S2M): telemetry, calibration and identifiability

Both $I_{\mathrm{dyn}}$ and the counterpart emit one shared OpenTelemetry-shaped JSONL trace schema (`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`, `health`; §S3), preventing dual-parser drift. From post-warm-up traces, S2M fits six parameter groups into $\hat\theta$ and abstains when traces lack signal (thresholds in §S3): (1) *outage-robust topic rates* (within 3% median error on synthetic ATM); (2) *app/broker service-time distributions* (mean and coefficient of variation, CV, from `deliver`, `deadline_miss` and `forward` events; within 1% on ATM); (3) *workload burstiness* (periodic, two-state Markov-modulated Poisson process (MMPP) or Poisson; abstains on periodic runs); (4) *observable trigger policies* (*periodic*, *any-of*, *all-of*, `k_of_n:$K$` under discriminating outages; 100% accuracy on ATM, abstains when fault-free); (5) *post-partition rediscovery lag* (`rediscovery_delay_s`; abstains when fault-free); and (6) *incremental exponential moving average (EMA)* blending for rolling re-calibration. Staleness windows, latent burstiness and fault-free rediscovery lag remain explicitly abstained.

**Consistency and baseline-relative drift.** Over steady-state metrics $m \in \{\text{topic\_rate}, \text{delivery\_rate}, \text{latency\_p50}, \text{latency\_p95}\}$ comparing trace $\sigma$ against $\tau$, let $s_m(\sigma,\tau;\varepsilon_m) = |\mathcal{E}_m|^{-1}\sum_{k\in\mathcal{E}_m}\mathbb{I}[|s_k-o_k|/|o_k|\le\varepsilon_m]$ be the share of shared entities within tolerance $\varepsilon_m$ ($0$ if $s_k=o_k=0$; $\infty$ if $o_k=0<s_k$). Tolerance-based consistency is

$$
\mathrm{Cons}(\theta, \tau; \varepsilon) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau; \varepsilon_m\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le \varepsilon_{\mathrm{miss}}, \tag{3}
$$

with defaults $\varepsilon^{\mathrm{def}} = (0.05, 0.10, 0.25, 0.35)$ and $\varepsilon_{\mathrm{miss}}^{\mathrm{def}} = 0.05$ (Table S4). Calibration fits $\hat\theta$ on $\tau_{\mathrm{cal}}$ and evaluates on disjoint $\tau_{\mathrm{eval}}$. Batch drift flags $\neg\mathrm{Cons}(\hat\theta, \tau_{\mathrm{new}}; \hat\varepsilon)$ separately for delivery and latency families. Because unmodelled single-machine transport offsets push raw simulator-vs-observation latency errors past 25%, `calibrate_tolerances` sets $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$ over three nominal runs—which suppresses false positives at the cost of widening latency tolerances to 57–105% (§6.2). To separate constant simulator bias from true runtime regressions, we also evaluate a *baseline-relative* detector (`detect_baseline_relative_drift`) that compares $\tau_{\mathrm{new}}$ against the per-entity median $\bar{o}_k$ of the three nominal baselines (algebraically equivalent to subtracting per-entity simulator bias) with leave-one-out jitter tolerances floored at $\varepsilon^{\mathrm{def}}$.
