## Round-Trip Engineering: M2S Generation and S2M Calibration

M2S and S2M are deliberately asymmetric: M2S is a one-way generator to an executable counterpart, while S2M is a statistical estimator from traces to $I_{\mathrm{dyn}}$ parameters. Neither is a BX lens [25, 26] and S2M does not rewrite $\mathcal{G}$; instead we state correctness properties for M2S and a tolerance-based consistency relation for S2M.

### Model to system (M2S): generating the executable counterpart

M2S compiles $\mathcal{G}$ into a Docker + Cyclone DDS 11.0.1 deployment (one container per modelled host) in three stages (Figure 3; QoS and chaos mappings in Online Resource 1, Tables S2–S3). **(1) Plan:** resolves rates, QoS, routes, replicas, trigger policies and mean service times (at 0.65 target utilisation) once into `deployment.json` using the same functions as the simulators, preventing divergent model readings. **(2) Middleware mapping and stub runtime:** maps topic QoS (including a 1 s automatic liveliness lease) to Cyclone DDS, emulates modelled brokers as ingress/egress relay processes (DDS itself is brokerless) with 1 s active/standby failover, runs lowest-ID active replicas with 1 s warm-standby takeover, and replaces business logic with publisher, worker and WaitSet-poller timing stubs (avoiding Python GIL stalls on DDS receive callbacks). **(3) Build context, faults and trace links:** emits a pinned Dockerfile/Compose bundle and compiles one shared `FaultSpec` list into `docker kill`/`pause` (hosts), control files (apps/brokers) and `tc` ingress drops (partitions), logging unexecutable fault modes (buffer leaks, redelivery storms, host-level omissions) as machine-readable `caveats`. Carrying modelled element IDs into containers, topics and telemetry yields trace links by construction [11, 12].

![Figure 3](../../figures/fig3_m2s.png)

**Figure 3.** The three-stage M2S transformation (§4.1) and checked properties P1–P4. Stage 1 resolves runtime semantics once into `deployment.json` via the same functions used by the simulators (dotted arrow), creating the shared-construction rows of Table 5. Double border: model; dashed border: running counterpart

**Correctness properties.** Rather than proving M2S correct, we test four properties (34 tests, Online Resource 1, Table S6): **P1 (plan preservation)**—all topics, routes, residents and replicas match simulator parameters; **P2 (QoS mapping)**—contracts match Table S2; **P3 (fault compilation)**—supported `FaultSpec`s target the same elements and unsupported ones emit caveats; and **P4 (in-process parity)**—without Docker, the runtime reproduces simulator stall sets and DDS-status counters (whether P4 survives real middleware is tested in §5).

### System to model (S2M): telemetry, calibration and identifiability

Both $I_{\mathrm{dyn}}$ and the counterpart emit the same OpenTelemetry-shaped JSONL trace schema (eight event types; full schema and estimator thresholds in Online Resource 1, §S3), eliminating dual-parser drift. From the post-warm-up window, S2M fits six parameter groups into a calibrated profile $\hat\theta$ for $I_{\mathrm{dyn}}$ (R5) and abstains when traces cannot identify a parameter: (1) outage-robust topic rates; (2) application and broker service-time distributions (including late `deadline_miss` samples to avoid survivor bias); (3) workload burstiness (periodic, Poisson or MMPP); (4) observable trigger policies (*periodic*, *any-of*, *all-of*, `k_of_n:$K$`) when discriminating outages occur; (5) post-partition rediscovery lag (`rediscovery_delay_s`) when partition traces are present; and (6) incremental EMA updates for rolling re-calibration.

**Consistency relation.** Let $\sigma(\mathcal{G}, \theta)$ be the simulated trace under profile $\theta$, $\tau$ an observed trace, and $s_m(\sigma, \tau)$ the share of entities within tolerance $\varepsilon_m$ (Table S4) for each steady-state metric $m$ (topic rate, delivery rate, p50 and p95 latency). We define

$$
\mathrm{Cons}(\theta, \tau) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le 0.05, \tag{1}
$$

where $\mathrm{miss}$ is the deadline-miss share. Calibration fits $\hat\theta$ on $\tau_{\mathrm{cal}}$ and is evaluated on a disjoint $\tau_{\mathrm{eval}}$; batch drift detection (R7) flags $\neg\mathrm{Cons}(\hat\theta, \tau_{\mathrm{new}})$, optionally using baseline-calibrated tolerances $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$ (`calibrate_tolerances`) with separate delivery- and latency-family flags. Automated tests verify recovery and abstention on the synthetic 74-component ATM scenario and small unit round trips (Table 4): periodic traces cannot identify staleness windows or latent burstiness, so twin outputs retain that uncertainty.

**Table 4.** Parameter recovery and identifiability tests [P]: simulate with known parameters, calibrate and compare on (a) synthetic ATM (74 components) and (b) unit round trips

| Parameter | Recovered? | Evidence |
| --- | --- | --- |
| Topic rates (ATM) | yes | median rel. error 3% (outage-robust) |
| App / broker service mean & CV | yes | 1% median rel. error on ATM ($\le 3.6$ SE); broker via `forward` |
| Trigger policy (*any/all/k_of_n*) | if observable | 16–17/17 answered on ATM (100% correct); $K=2$ in unit ramp |
| Workload burstiness (MMPP) | if bursty | burst ratio/fraction recovered; abstains on periodic traces |
| Rediscovery lag | if partitioned | from heal-to-resume deliveries; abstains on fault-free traces |
| Staleness window | no | unidentifiable from periodic traces (abstains) |
