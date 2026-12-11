## Fidelity Assessment and Empirical Design

We operationalise fidelity across three trace dimensions (§5.1), separate independent evidence from shared construction (§5.1), and evaluate $I_{\mathrm{dyn}}$ through registered studies, blinded replications, causal ablations, native brokerless DDS and native MQTT controls, and three standalone applications (§5.2).

### Fidelity dimensions and independence analysis

Each advisory fidelity report compares one simulated ($I_{\mathrm{dyn}}$) trace against one observed trace along three dimensions:

1. **Steady state:** Per-entity relative errors checked against the tolerance-based consistency relation in Eq. (3).
2. **Fault response:** Observed impact $I_{\mathrm{obs}}(v)$ applies Eq. (1) directly to counterpart traces (reproducing engine $I_{\mathrm{dyn}}$ within $2\times 10^{-4}$ on simulated traces). Impact rankings are compared via Spearman's $\rho$ (reported only for $n \ge 5$ targets), and stall sets via Jaccard similarity $J$. A publisher is marked stalled if it remains silent for $\max(1\,\text{s}, 3/\hat r, 1.5\cdot\text{max pre-fault gap})$ until run end.
3. **Middleware status:** Counts of entities reporting non-zero DDS liveliness, deadline or sample-loss events, excluding unmodelled relay processes.

Because the counterpart is compiled from $\mathcal{G}$, reporting agreement that holds by construction as “fidelity” would be circular [53]. Table 5 classifies each counterpart mechanism prior to any trace comparison. Only the independent row counts as fidelity evidence, and every `hybrid-verify` report logs this scope bound.

Steady-state latency is only *partially* independent. Under sleep stubs, shared plan parameters govern both application and broker-relay service times (§4.1), determining 85–99% of nominal latency scale. By contrast, Cyclone DDS transport, Linux bridge networking, Linux Completely Fair Scheduler (CFS) CPU sharing and queueing contention are genuinely independent. Section 6.3 separates these contributions using a five-arm ablation, a native brokerless DDS control, single-core CPU-bound controls, P-core pinning and a near-zero service-time control.

**Table 5.** Independence analysis of the emulated counterpart. Only the independent row counts as fidelity evidence

| Counterpart part | Independent? | Consequence | Hypotheses / controls |
| --- | --- | --- | --- |
| DDS delivery, discovery and liveliness; native Mosquitto TCP forwarding, QoS 0/1 and reconnect; Linux bridge and CFS scheduling; elapsed time; kills and `tc` partitions | yes | what fidelity results can speak to | H2.1-rep (partial); brokerless, CPU & native MQTT controls; partitions; jitter in H2.3-rep |
| Topic rates, service times, broker relays, queue bounds, failover rule, placement | no (same plan) | not independent fidelity evidence | H2.2a/b, H2.3-rep, H1; baseline scale & broker hops of H2.1 |
| Trigger policies and late-drop handling | no (shared config) | reactive stub agreement is circular | reactive stub runs (non-stub checked in §6.3) |
| Application logic | no (stubs) | excludes real business logic | all stub studies (non-stub apps in §6.3) |

### Registered studies, blinded replications and environment

Study protocols were frozen in our public repository [15] (not an external registry) prior to simulator comparison (claim tables and amendments in §S4, Table S5). The unit of analysis is the *scenario*. Topic rates are scaled by $\kappa \le 1$ so the busiest host stays within pilot capacity $B_h = 3{,}033$ msg/s, and latency is compared only on full-rate scenarios ($\kappa = 1$). We evaluate five nested simulator arms alongside closed-form $\mathbf{R}$, $\mathbf{R}_{\mathrm{infra}}$ (Eq. (2)) and static/graph model tiers ($G_{\mathrm{an}}, I^*, I_{\mathrm{comp}}$):

- **S0:** Published baseline $I_{\mathrm{dyn}}$ engine.
- **S1:** S0 plus DDS deadline semantics.
- **S2$_{\mathrm{brokers}}$:** S1 plus per-process RNG, warm-standby replicas and broker-relay stations.
- **S2:** Full simulator arm adding shared host-CPU pools on top of S2$_{\mathrm{brokers}}$.
- **S3:** Full S2 arm calibrated on disjoint counterpart traces.

**Registered studies and Study 2 deviation disclosure.** **Study 1** ($n = 8$ full-rate scenarios) tested whether S2 ranks open-loop publisher crashes better than S0 (**H1**) using a one-sided exact Wilcoxon test [57] ($\alpha = 0.05$, Hodges–Lehmann (HL) shift, Holm-corrected secondary hypotheses H2–H5). **Study 2** ($n = 14$) was designed after Study 1's outcomes were known, adding one restored topology and five hand-curated open-source-software (OSS)-inspired topologies (one scaled to $\kappa = 0.74$ and excluded from latency). It tested S2 vs. S0 on p50 latency (**H2.1**, $n = 13$), infrastructure crash ranking and stall sets against 0.85 (**H2.2a/b**), perturbed calibration (**H2.3**) and publisher omissions (**H2.4**).

During execution, Study 2's runner departed from its frozen protocol in four ways: fixed run order, omitted validity checks and reruns, unblinded per-scenario analysis and missing trace archiving. It also overran its budget (853 runs / 18 h) and skipped three descriptive analyses (full audit in Online Resource 1, Table S12). Accordingly, all unreplicated Study 2 rows in Table 10 are separated and explicitly qualified as *deviated execution*.

**Faithful blinded replications and controls.** To ensure no headline claim rests on deviated execution, we re-executed both load-bearing positive hypotheses under strict two-phase blinding. Sweeps ran with zero simulator or analysis imports, globally shuffled schedules, automated validity checks with reruns, SHA-256 verification on sealed gzip trace archives, and 5-seed simulator aggregation. **H2.1-rep** ($n = 13$, 39/39 valid runs, 0 reruns) was followed by a five-arm causal ablation, a four-topology native brokerless DDS control, and a 12-run single-core CPU-bound control. **H2.3-rep** ($n = 14$, 28/28 valid runs, 0 reruns) evaluated disjoint calibration and evaluation traces under Study 2's $+50\%/-35\%$ rate shift and $2\times$ service-time slowdown.

**Execution environment and CPU metric.** All Docker runs executed on one Linux workstation: Intel Core i7-1370P (14 physical cores: 6 P-cores with SMT and 8 E-cores; 20 logical CPUs), 30 GiB RAM, Ubuntu Linux kernel `7.0.0-44-generic`, Docker `29.1.3`, Cyclone DDS 11.0.1 and Eclipse Mosquitto 2.0.21 (`paho-mqtt` 2.1.0; official `eclipse-mosquitto:2.0` image for the standalone IoT mesh). Runs used sleep-mode stubs with no container CPU pinning or caps except in the dedicated P-core and single-core CPU-bound controls. *Peak CPU p95* polls `docker stats` at 1 Hz over $[5\,\text{s}, T]$ (100% = one logical core), computes the linear-interpolated 95th percentile per container, and takes the maximum across containers and repetitions. Study 1 applied an 80% CPU limit only in its initial pilot ramp calibrating $B_h$. In both Study 1 and H2.1-rep, run validity enforced container liveness and $\le 10\%$ rate error while logging CPU descriptively, which is why the three 101–102% CPU topologies remained in H2.1-rep.

**Code-invariance verification.** Automated git worktree diffing and regression checks between Study 2 (`0bbe06af`) and H2.1-rep (`b8143b02`) confirmed zero bytes changed in core testbed execution files. Additive follow-up code (WF1 validation, partition lag and drift calibration) remained inert on fault-free S0/S2 runs, reproducing bit-exact (0.000 ms) S0 and S2 steady-state latencies (Tables S16–S22).
