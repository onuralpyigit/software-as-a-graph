## 4. Round-Trip Engineering: Model-to-System Generation and System-to-Model Calibration

The two directions of the twin are deliberately asymmetric. M2S is a one-way generator from the model to an executable counterpart; S2M is a statistical estimator from counterpart traces to simulator parameters. Neither is a bidirectional transformation in the sense of BX theory [25, 26]: S2M does not update the architecture model and no round-trip laws are claimed. Instead, M2S has stated correctness properties and S2M has an explicit, tolerance-based consistency relation.

### 4.1 Model to system (M2S): generating the executable counterpart

<span id="sec:tracelinks" label="sec:tracelinks">[sec:tracelinks]</span>

To satisfy R4 before deployment, M2S compiles one model instance into a Docker + Cyclone DDS deployment (one container per modelled host) in three stages (Figure 3). Messages traverse real Cyclone DDS 11.0.1 wire protocols, Linux bridge networking, OS scheduling and kernel-level `tc`/`docker` faults; application business logic is replaced by timing stubs. QoS and chaos mapping tables are given in Online Resource 1 (Tables S2–S3).

![figure](../../figures/fig3_m2s.png)

**Fig. 3** The model-to-system (M2S) transformation in its three stages (§4.1) and where each correctness property P1–P4 is checked. Stage 1 resolves all runtime semantics once into `deployment.json`, using the functions that also configure the simulators (dotted arrow); this sharing is the source of the dependent rows of Table 5. Stage 2 maps the plan onto DDS: QoS policies, relay processes for brokers (DDS itself has no brokers), standby instances for replicas and timing stubs for application logic. Stage 3 emits the build context, compiles fault specifications into timed chaos actions and carries modelled element identifiers into telemetry. Double border: model; dashed border: running counterpart

1.  **Deployment plan:** resolves topic rates, QoS contracts, broker routes, host residents, replicas, trigger policies and mean service times (sized to a 0.65 target utilisation) once into `deployment.json`, using the same functions that configure the simulators. Disagreements between simulator and counterpart therefore cannot come from divergent readings of the model.

2.  **Middleware mapping and stub runtime:** maps each topic’s QoS contract (reliability, durability, history depth, deadline, priority, payload size, 1 s automatic liveliness lease) to Cyclone DDS policies. DDS has no brokers, so a modelled *broker* is emulated by a relay process bridging an ingress and an egress partition, with 1 s active/standby lease failover; relay endpoints are excluded from application DDS status. *Replicas* run one instance per host; the lowest identifier is active and warm standbys take over after 1 s. Each stub runs publisher threads, one worker thread servicing bounded queues, and a DDS WaitSet poller thread (listener callbacks on DDS receive threads would stall on the Python global interpreter lock).

3.  **Pinned build context, unified faults and trace links:** emits a Dockerfile, a Compose file (shared bridge with `NET_ADMIN`), pinned Cyclone DDS 11.0.1 and a snapshot of the framework code. One `FaultSpec` list drives both the simulators and chaos compilation: `docker kill`/`pause` for hosts, polled control files for application and broker faults, and `tc` ingress drops for link and device partitions. Faults the counterpart cannot execute (buffer leaks, redelivery storms, host-level omissions) are logged as machine-readable `caveats`. Containers, DDS topics, control files and telemetry carry the modelled element identifiers, which gives trace links by construction [11, 12].

**Correctness properties of M2S.** We do not prove M2S correct; we state four properties and check each with executable tests (34 tests, Online Resource 1, Table S6). **P1 (plan preservation):** every topic, route, host resident and replica of $\mathcal{G}$ appears in the plan with the rate and service time the simulators use. **P2 (QoS mapping):** every topic QoS contract maps to the DDS policy set of Table S2. **P3 (fault compilation):** every supported `FaultSpec` compiles to a chaos action on the same modelled element, and every unsupported one to a caveat. **P4 (behavioural parity in process):** run in process without Docker, the generated runtime reproduces the simulator’s fault cascades (stall sets) and DDS-status counters on test topologies. P4 holds by design in process; whether it survives real middleware is exactly what the fidelity assessment of §5 measures.

### 4.2 System to model (S2M): telemetry, calibration and identifiability

<span id="sec:identifiability" label="sec:identifiability">[sec:identifiability]</span>

The S2M transformation maps observed traces into a *calibrated profile* overriding declared values in $I_{\mathrm{dyn}}$ (R5), recording provenance per fitted value and abstaining when telemetry cannot identify a parameter. Both $I_{\mathrm{dyn}}$ and the counterpart emit the same OpenTelemetry-shaped JSON-lines schema (seven operational event types—`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`—plus `health` for operational summaries; specification and estimator thresholds in Online Resource 1, §S3), thereby eliminating dual-parser drift.

In the post-warm-up window, the calibrator fits five parameter groups: (1) *outage-robust topic rates* (active duration minus crash silence gaps); (2) *application and broker service times* (exponential or lognormal, fitted from `deliver`+`deadline_miss` and `forward` events respectively, with `deadline_miss` included to avoid the 45% survivor bias observed on ATM); (3) *workload burstiness* (periodic, Poisson or a Markov-modulated Poisson process, MMPP, chosen from the inter-arrival coefficient of variation, CV, and Fano-factor segmentation); (4) *trigger policies* (*periodic*, *any-of*, *all-of* or `k_of_n:K`) derived from emission rates across input-freshness states when discriminating outages occur, abstaining otherwise; and (5) *incremental exponential-moving-average (EMA) updates* (`update_profile`, $\alpha = 0.5$) for rolling re-calibration. Semantically mismatched slots used by other simulators (e.g. per-edge failure correlations) are intentionally left blank.

**Consistency relation.** Let $\theta$ be a parameter profile, $\sigma(\mathcal{G}, \theta)$ the trace $I_{\mathrm{dyn}}$ produces under it, and $\tau$ an observed trace in the shared schema. For each steady-state metric $m$ (topic rate, delivery rate, p50 and p95 latency) with tolerance $\varepsilon_m$ (Online Resource 1, Table S4), let $s_m(\sigma, \tau)$ be the share of entities whose relative error is within $\varepsilon_m$. We define $$\mathrm{Cons}(\theta, \tau) \iff \forall m:\ s_m\bigl(\sigma(\mathcal{G}, \theta), \tau\bigr) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le 0.05,
  \label{eq:cons}$$ where $\mathrm{miss}$ is the deadline-miss share. Calibration seeks a profile $\hat\theta$ with $\mathrm{Cons}(\hat\theta, \tau_{\mathrm{cal}})$ on a calibration trace and is evaluated on a disjoint trace $\tau_{\mathrm{eval}}$; batch drift detection (R7) reports $\neg\mathrm{Cons}(\hat\theta, \tau_{\mathrm{new}})$ on new data. Eq. (1) is a test, not an estimator objective: the estimators below fit each parameter group separately.

We verify parameter recovery as automated tests (Table 4) on the synthetic 74-component ATM scenario, generated from an ATM domain template (60 s fault-free and 200 s staggered-outage traces) plus small synthetic unit round trips (2–5 apps, one seed). The negative rows are a modelling result in their own right: periodic traces cannot narrow staleness windows or latent burstiness, so twin conclusions that depend on them must keep that uncertainty.

**Table 4** Parameter recovery: simulate with known parameters, calibrate the trace and compare [P]. (a) ATM identifiability experiment. (b) Unit round trips on small synthetic systems (one seed)

<div class="tabular">

lll Parameter & Recovered? & Evidence\
\
Topic rates & yes & median relative error 3% (outage-robust on fault traces)\
App service mean & CV & yes & median relative error 1%; all 30 apps within $\le 3.6$ standard errors\
Trigger policy & yes, if observable & 16–17 of 17 apps with inputs/outputs answered, 100% correct across true staleness windows of 2, 3 or 6 periods\
Staleness window & no & no estimator; not determined by trace\
Workload burstiness & no, if periodic & periodic declared workload leaves burst ratio unobservable\
\
Broker service mean & CV & yes & from `forward` events of simulator and testbed relays\
`k_of_n:K` trigger policy & yes & $K = 2$ identified on 3-input app from partial-outage ramp\
Workload burstiness (MMPP) & yes, if bursty & burst ratio 4.0 recovered in 1.5–6.0; burst fraction 0.1 in 0.02–0.35; zero false positives on periodic/Poisson traces\

</div>

---

← [sec3_architecture](sec3_architecture.md) | [Index](../draft.md) | [sec5_fidelity](sec5_fidelity.md) →
