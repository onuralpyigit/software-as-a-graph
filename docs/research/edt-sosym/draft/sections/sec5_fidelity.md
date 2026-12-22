## Independence-Aware Fidelity Assessment and Empirical Design

This section presents our central methodological contribution (**C3**): an independence-aware method for judging how far agreement between a pre-deployment DTP and its model-generated counterpart qualifies as fidelity evidence rather than agreement by shared construction. We define three trace-level fidelity dimensions (§5.1), classify counterpart mechanisms upfront as *independent*, *shared* or *stubbed* (§5.1), and evaluate $I_{\mathrm{dyn}}$ through a blinded cross-middleware confirmatory study alongside earlier sweeps, partition tests, crash-tier benchmarks and three standalone applications (§5.2).

### Fidelity dimensions and independence analysis

Each advisory report compares one simulated ($I_{\mathrm{dyn}}$) trace with one observed counterpart trace across three dimensions:

1. **Steady state:** Per-entity relative errors checked against the tolerance-based consistency relation in Eq. (4).
2. **Fault response:** Observed impact $I_{\mathrm{obs}}(v)$ applies Eq. (1) directly to counterpart traces (matching engine $I_{\mathrm{dyn}}$ within $2\times 10^{-4}$ on simulated traces). Rankings are compared via Spearman's $\rho$ (reported only for $n \ge 5$ targets) and stall sets via Jaccard similarity $J$, marking a publisher stalled when it stays silent for $\max(1\,\text{s}, 3/\hat r, 1.5\cdot\text{max pre-fault gap})$ until run end.
3. **Middleware status:** On Cyclone DDS, counts of entities reporting non-zero liveliness, deadline or sample-loss events (excluding legacy `BrokerRelay` processes). Native Mosquitto exposes no equivalent per-entity counters (only agent-side deadline and cache counters are emitted; disconnects are not logged as status events), so this dimension is evaluated on DDS only.

Because the emulated counterpart is compiled from $\mathcal{G}$, treating agreement that holds by construction as “fidelity” would be circular [57]. Table 4 therefore classifies each counterpart mechanism as *independent*, *shared* or *stubbed* before any trace comparison. Only the independent row qualifies as fidelity evidence, crash rankings are additionally checked against the closed-form structural baselines ($\mathbf{R}, \mathbf{R}_{\mathrm{infra}}$, Eq. (2)), and every `hybrid-verify` report records this boundary.

**Table 4.** Independence-aware classification of the emulated counterpart (C3). Only the *Independent* row qualifies as fidelity evidence; *Shared* rows reflect agreement by shared construction

| Counterpart part | Classification | Consequence | Evaluated by |
| --- | --- | --- | --- |
| DDS delivery, discovery and liveliness; native Mosquitto TCP forwarding, QoS 0/1 and reconnect; Linux bridge and CFS scheduling; elapsed time; kills and `tc` partitions | Independent | fidelity evidence (what fidelity claims can speak to) | Confirmatory C-H1, C-H2, C-H3; native MQTT crashes; partitions; standalone apps |
| Topic rates, service times, legacy DDS broker relays, queue bounds, failover rule, placement | Shared (same plan) | agreement by shared construction; not fidelity evidence | Crash consistency ($\mathbf{R}_{\mathrm{infra}}$); perturbation recovery round trip |
| Trigger policies and late-drop handling | Shared (same config) | reactive stub agreement is circular | Non-stub apps in §6.3 |
| Application logic | Stubbed | excludes real business logic | Non-stub apps in §6.3 |

### Empirical design and confirmatory study

Table 5 maps every empirical evidence source in this paper, separating the primary confirmatory study (Part V) from verification tests, preliminary sweeps, replications and exploratory evaluations.

**Table 5.** Overview of all empirical evidence sources in this paper, ordered from confirmatory to exploratory. Only the first row tests confirmatory pre-specified Part V hypotheses (Table 6); all other rows provide verification, preliminary context, replication or exploratory insight

| Evidence source (purpose) | Status | Scale ($n$, runs) | RQ | Evidence class |
| --- | --- | --- | --- | --- |
| Part V: C-H1–C-H3 (DDS CPU, MQTT cal., drift; Table 6) | Confirmatory (pre-specified) | 16 topos, 124 runs | RQ2, RQ3 | independent |
| Automated test suite (WF1–WF3, parity, P1–P4; S6) | Verification | 33 models, 156 tests | RQ1 | consistency |
| H2.3-rep (14-topo perturbed cal.; §6.2, S20) | Replication (pre-specified) | 14 topos, 28 runs | RQ2 | parameter recovery |
| Study 1 (open-loop crashes, tier bench.; Fig. 4, S9/S11/S23) | Preliminary (H1 inconcl.) | 8 topos, 2,738 obs / 10,950 sim | RQ3 | shared construction |
| Study 2 (expanded DDS sweep; S10, S12) | Preliminary (4 dev.) | 14 topos, 853 runs | — | superseded |
| H2.1-rep + 5-arm ablation (`BrokerRelay`; S16, S21) | Replication + ablation | 13 topos, 39 runs | RQ3 | confounded |
| Part VI: H1–H3 (PS CPU, MQTT strata, drift; Tables S5b–S5c) | Exploratory follow-up (designed after Part V) | 16 topos, 160 runs | RQ2, RQ3 | independent (descriptive) |
| Iterative Docker cal. & ATM synth. (S8) | Exploratory | 3 topos + synth. ATM | RQ2 | parameter recovery |
| DDS drift dose-response $1.25\times$–$3.00\times$ (S19, S24) | Exploratory | 6 topos, 5 levels | RQ2 | independent |
| DDS `tc` partitions & floor ctrl. (S13, S18) | Exploratory | 7 (14) + 3 (9) runs | RQ3 | independent |
| Native Mosquitto faults & partitions (S26) | Exploratory | 3 topos, 44 runs | RQ3 | indep. / shared |
| Three author-written DDS & MQTT apps (Table 8) | Exploratory (non-stub) | 3 apps (4/7/7 ctrs) | RQ3 | indep. / descriptive |

**Simulator arms and confirmatory design (Part V).** We evaluate four nested simulator arms alongside closed-form baselines ($\mathbf{R}, \mathbf{R}_{\mathrm{infra}}$, Eq. (2)) and static/graph tiers ($G_{\mathrm{an}}, I^*, I_{\mathrm{comp}}$): **S0** is the baseline $I_{\mathrm{dyn}}$ engine without broker stations or host-CPU pools; **S1** adds DDS deadline semantics, per-process RNG streams and replica awareness using independent per-application stations; **S2** adds broker stations and shared non-preemptive host-CPU pools (`PriorityResource`); and **S3** calibrates S2 (or S1, denoted S3$_{\mathrm{S1}}$, pre-specified as a secondary C-H1 comparison alongside S3$_{\mathrm{S2}}$) on a strictly disjoint counterpart trace, splitting on native MQTT into default abstention (S3$_{\mathrm{abstain}}$) versus M/M/1 transit inversion (S3$_{\mathrm{transit}}$, Eq. (3)).

Our primary confirmatory study (`PREREGISTRATION.md`, Part V) evaluates **16 unique topologies**—eight unseen topologies generated via `GenerationService` (seeds 9101–9104 for brokerless DDS and 9201–9204 for brokered MQTT; stored separately in `data/scenarios_confirmatory/` so the committed v1 corpus manifest stays untouched and never simulated during development prior to Part V execution; Table S5c) plus eight existing topologies run with fresh seeds—totalling **124 Docker runs** (Table 6).

**Table 6.** Cross-middleware confirmatory design (Part V; 124 blinded Docker runs across 16 topologies; 35 s runs, 5 s warm-up, 5-seed simulator median for C-H1/C-H2 and single seed 42 for C-H3's raw comparator, disjoint calibration and evaluation; protocol provenance in Table S5c)

| Study | Question | $n$ (runs) | Configuration & arms | Pre-specified test & decision rule |
| --- | --- | --- | --- | --- |
| **C-H1** | Brokerless 1-core CPU-capped host pools (DDS) | 8 (32) | Brokerless DDS, `service_work="cpu"`, Docker `cpus=1` asserted per host ($u \approx 0.75$); S1 vs. S2 (plus secondary S3$_{\mathrm{S1}}$ vs. S3$_{\mathrm{S2}}$); 1 cal + 3 eval | Exact Wilcoxon (Holm across primary C-H1a p50 one-sided expecting S2 $<$ S1 and secondary C-H1b p95 two-sided); C-H1a confirmed iff $p_{\mathrm{Holm}} < 0.05$, $\mathrm{HL} > 0$, $\ge 6/8$ wins |
| **C-H2** | Native Mosquitto M/M/1 transit calibration (MQTT) | 8 (32) | Native Mosquitto 2.0.21 (`–transport mqtt`), sleep stubs; S2 vs. S3$_{\mathrm{abstain}}$ vs. S3$_{\mathrm{transit}}$ (plus S0); 1 cal + 3 eval | 4-way Holm one-sided exact Wilcoxon (S3$_{\mathrm{transit}}$ vs. S2 & S3$_{\mathrm{abstain}}$ on p50/p95); confirmed iff $p_{\mathrm{Holm}} < 0.05$, $\mathrm{HL} > 0$, delivery err $\le 0.05$ |
| **C-H3** | Nominal-relative drift: same-session FP & global $1.50\times$ recall | 12 (60) | 6 brokerless DDS + 6 native MQTT; same-session 3 nominal fit + 1 held-out nominal (FP) + 1 pure global $1.50\times$ slowdown (TP); raw comparator uses S2 seed 42 | C-H3a: FP $\le 1/12$ and med p50 tol $\le 0.30$; C-H3b: recall $\ge 10/12$ (one-sided binomial $p < 0.02$ vs. 0.50), $\ge$ raw recall, narrower p50 tol (one-sided Wilcoxon $p < 0.01$) |

**Protocol provenance and preliminary studies.** All study protocols are consolidated in one file (`docs/research/fidelity/PREREGISTRATION.md` [17]) in our public Git repository rather than an external registry, with the *scenario* as the unit of analysis. Both H2.3-rep (Part IV, executed on dirty tree `dbfab5bb` and committed 20.3 h post-run in `555e10ee`) and Part V (executed on dirty tree `b475250c` and committed 5.9 h post-run together with its 124-run results in `f27323d7`) were pre-specified locally before execution and committed post-run, so neither carries an independent pre-execution timestamp (dated provenance correction notes appear in `PREREGISTRATION.md`, and Online Resource 1, Table S5c records full commit dates, execution timestamps, SHA-256 digests and working-tree diffs across all six studies, Parts I–VI).

Four earlier studies motivated Part V's strict separation of brokerless DDS and native Mosquitto (Table S5b). Study 1 ($n = 8$, 2,738 observed counterpart runs and 10,950 simulator runs) was inconclusive on open-loop publisher-crash ranking (S2 vs. S0: HL $+0.014$, one-sided $p = 0.098$, TOST $p = 0.098$); its archived traces supply the crash benchmark in Fig. 4 and Table S23. Study 2 ($n = 14$, 853 runs) suffered four protocol deviations (fixed run order, omitted validity checks, unblinded analysis and no trace archiving; Table S12), so we replicated its two positive hypotheses under full safeguards: H2.1-rep ($n = 13$, 39 runs) and H2.3-rep ($n = 14$, 28 runs, reported in §6.2). A five-arm ablation on H2.1-rep's archived traces (Table S21) then revealed that synthetic DDS `BrokerRelay` sleeps drove 97% of the S0$\to$S2 p50 gain ($35.8\% \to 22.6\%$, HL $+0.145$ of $+0.150$, $p = 0.0017$), whereas host-CPU pools added zero sleep-stub benefit ($p = 0.63$). Finally, a follow-up study designed after seeing Part V's outcomes and reusing its 16 topologies (Part VI, 160 runs; `reproduce/confirmatory_study.py`, Tables S5b–S5c) is reported only descriptively: it tested exact preemptive processor sharing (`S2_PS`), a non-queueing median broker-delay arm (`S3_delay`) under controlled broker misspecification, and localized/mild drift regimes, reinforcing the negative C-H1/C-H2 findings and the positive C-H3 drift result.

**Blinding and testbed environment.** Phase 1 of the Part V runner (`reproduce/confirmatory_study_part5.py` `sweep`, restored verbatim from commit `f27323d7` to stay isolated from Part VI) imports no simulator, calibrator or statistical code (checked by an AST unit test), runs globally shuffled schedules while keeping each C-H3 topology's five runs contiguous within one session, verifies container liveness and $\le 10\%$ rate error, and seals gzip archives with SHA-256 checksums before Phase 2 (`analyze`) unlocks. All Docker runs executed on one Linux workstation: Intel Core i7-1370P (14 physical cores, 20 logical CPUs), 30 GiB RAM, Ubuntu Linux kernel `7.0.0-44-generic`, Docker `29.1.3`, Cyclone DDS 11.0.1 and Eclipse Mosquitto 2.0.21 (`paho-mqtt` 2.1.0; official `eclipse-mosquitto:2.0` image for the standalone IoT mesh). *Peak CPU p95* polls `docker stats` at 1 Hz over $[5\,\text{s}, T]$ (100% = one logical core) and records the highest container 95th percentile.
