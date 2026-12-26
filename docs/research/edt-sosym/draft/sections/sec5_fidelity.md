## Independence-Aware Fidelity Assessment and Empirical Design

This section presents our main contribution (**C3**): a method for deciding how much of the agreement between a DTP and its generated counterpart counts as fidelity evidence. Section 5.1 describes the method. Section 5.2 describes the experiments in which we apply it.

### The assessment method

The counterpart is compiled from $\mathcal{G}$. Treating agreement that holds by construction as fidelity would therefore be circular [58]. The method avoids this in three steps.

**Step 1: classify mechanisms before comparing traces.** Each counterpart mechanism is assigned to one of three classes (Table 4):

- *Independent:* the behaviour comes from real middleware or the operating system, and the model does not prescribe it.
- *Shared:* the simulator and the counterpart read the same value or rule from the deployment plan.
- *Stubbed:* the counterpart replaces the real mechanism with a placeholder.

Only agreement on independent mechanisms counts as fidelity evidence.

**Table 4.** Classification of counterpart mechanisms (C3). Only the *Independent* row can provide fidelity evidence

| Counterpart part | Class | What agreement means | Evaluated by |
| --- | --- | --- | --- |
| DDS delivery, discovery and liveliness; Mosquitto forwarding, QoS 0/1 and reconnect; Linux bridge and Completely Fair Scheduler (CFS); elapsed time; kills and `tc` partitions | Independent | Fidelity evidence | C-H1, C-H2; partitions; latency of the standalone applications |
| Topic rates, service times, emulated DDS broker relays, queue bounds, failover rule, placement | Shared (same plan) | Agreement by shared construction | Crashes in Studies 1 and 2 and on Mosquitto ($\mathbf{R}_{\mathrm{infra}}$); parameter recovery |
| Trigger policies and late-drop handling | Shared (same configuration) | Agreement by shared construction | Reactive cascades in the standalone applications (§6.3) |
| Application logic | Stubbed | Real business logic is not tested | Standalone applications (§6.3) |

**Step 2: compare one simulated and one observed trace.** Each report compares an $I_{\mathrm{dyn}}$ trace with a counterpart trace in three dimensions:

1. **Steady state:** per-entity relative errors, checked against the consistency relation in Eq. (4).
2. **Fault response:** observed impact $I_{\mathrm{obs}}(v)$ applies Eq. (1) to counterpart traces. Rankings are compared with Spearman's $\rho$ (only for $n \ge 5$ targets) and stall sets with Jaccard similarity $J$. A publisher counts as stalled when it stays silent until the end of the run for at least $\max(1\,\text{s}, 3/\hat r, 1.5\cdot\text{max pre-fault gap})$.
3. **Middleware status:** the number of entities reporting liveliness, deadline or sample-loss events. Mosquitto exposes no equivalent per-entity counters, so this dimension is evaluated on DDS only.

**Step 3: test crash agreement against closed-form baselines.** Crash rankings are also compared with the baselines $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ (Eq. (2)). A baseline may use only information declared in the deployment plan, and no simulated time, queues or observed traces. If a baseline predicts the observed crashes about as well as the simulator does, the agreement is attributed to shared construction. For applications with reactive triggers, we also apply the declared trigger policies to $\mathbf{R}_{\mathrm{infra}}$ (added after seeing the results, §6.3), because it ignores them otherwise. Our companion manuscript uses related formulas to check whether a *ranker* merely restates a simulator [17]. Here, the question is whether the *simulator* adds anything beyond the plan when both are compared with an observed counterpart. Every `hybrid-verify` report records this boundary.

### Empirical design

Table 5 lists all evidence used in this paper. Only Part V, the first row, tests confirmatory hypotheses. The other rows are verification, preliminary, replication or exploratory work.

**Table 5.** Evidence sources, ordered from confirmatory to exploratory. Tables S*n* are in Online Resource 1

| Evidence source | Status | Scale | RQ | What it can show |
| --- | --- | --- | --- | --- |
| Part V, C-H1 and C-H2: DDS host CPU, MQTT calibration (Table 6) | Confirmatory | 16 topologies, 64 runs | RQ3 | fidelity (independent) |
| Part V, C-H3: drift detection (Table 6) | Confirmatory | 12 topologies, 60 runs | RQ2 | monitor performance (C2) |
| Automated tests (S6) | Verification | 33 models, 156 tests | RQ1 | consistency |
| H2.3-rep: recovery of perturbed parameters (S20) | Replication | 14 topologies, 28 runs | RQ2 | parameter recovery |
| Study 1: open-loop crashes (S9, S11, S23) | Preliminary, inconclusive | 8 topologies, 2,738 observed and 10,950 simulator runs | RQ3 | shared construction |
| Study 2: larger DDS sweep (S10–S12) | Preliminary, 4 deviations | 14 topologies, 853 runs | RQ3 | superseded; crashes: not fidelity evidence |
| H2.1-rep and ablation of emulated relays (S16, S21) | Replication | 13 topologies, 39 runs | RQ3 | confounded |
| Part VI: follow-up designed after Part V (S5b, S5c) | Exploratory | 16 topologies, 160 runs | RQ2, RQ3 | descriptive only |
| Iterative calibration; synthetic ATM (S8) | Exploratory | 3 topologies; synthetic ATM | RQ2 | parameter recovery |
| DDS drift at $1.25\times$–$3.00\times$ (S19, S24) | Exploratory | 6 topologies, 5 levels | RQ2 | monitor performance (C2) |
| DDS partitions and latency-floor controls (S13, S18) | Exploratory | 14 and 9 runs | RQ3 | fidelity (independent) |
| Mosquitto faults and partitions (S26) | Exploratory | 3 topologies, 44 runs | RQ3 | latency, partitions: independent; crashes: shared |
| Three standalone applications (Table 8) | Exploratory | 4, 7 and 7 containers | RQ3 | latency, partitions: independent; crashes: shared |

**Simulator arms.** We compare four versions of the $I_{\mathrm{dyn}}$ simulator:

- **S0** is the baseline engine, without broker stations or host-CPU pools.
- **S1** adds DDS deadline semantics and replica awareness. Each application is an independent service station.
- **S2** adds broker stations and host-CPU pools shared by co-located applications. The pools are non-preemptive.
- **S3** is calibrated on a separate counterpart trace. S3$_{\mathrm{S1}}$ and S3$_{\mathrm{S2}}$ calibrate S1 and S2. On MQTT, S3$_{\mathrm{abstain}}$ leaves the broker service time uncalibrated, whereas S3$_{\mathrm{transit}}$ estimates it with Eq. (3).

**Confirmatory study (Part V).** Part V comprises 124 Docker runs on 16 topologies: eight generated for this study and not used during development, and eight existing ones run with fresh seeds. It has three blocks (Table 6). C-H1 and C-H2 test simulator timing on independent mechanisms. C-H3 tests the drift detector. The detector compares counterpart runs with other counterpart runs, so C-H3 evaluates our monitor (C2) and is not evidence of simulator fidelity.

**Table 6.** Confirmatory design (Part V). All runs last 35 s with a 5 s warm-up; calibration and evaluation runs are disjoint. C-H1 and C-H2 use the median of five simulator seeds; the raw comparator in C-H3 uses seed 42 only (see text). HL: Hodges–Lehmann estimate

| Block | Question | $n$ (runs) | Setup | Decision rule |
| --- | --- | --- | --- | --- |
| **C-H1** | Do shared host-CPU pools (S2) reduce latency error compared with independent stations (S1)? | 8 (32) | Brokerless DDS; CPU-burning stubs; one CPU core per host ($u \approx 0.75$); 1 calibration and 3 evaluation runs. Secondary: S3$_{\mathrm{S1}}$ vs. S3$_{\mathrm{S2}}$ | C-H1a (primary, p50, one-sided): Holm-adjusted $p < 0.05$, HL $> 0$ and $\ge 6/8$ wins. C-H1b (secondary, p95): two-sided. Exact Wilcoxon tests |
| **C-H2** | Does transit-based broker calibration (S3$_{\mathrm{transit}}$) reduce latency error? | 8 (32) | Native Mosquitto; sleep stubs; 1 calibration and 3 evaluation runs. Compared with S2 and S3$_{\mathrm{abstain}}$ | Four one-sided exact Wilcoxon tests (p50 and p95): Holm-adjusted $p < 0.05$, HL $> 0$ and median delivery error $\le 0.05$ |
| **C-H3** | Does nominal-relative drift detection avoid false alarms and detect a global $1.50\times$ slowdown? | 12 (60) | 6 DDS and 6 MQTT topologies; per topology, 3 nominal fitting runs, 1 held-out nominal run and 1 run with all application service times slowed | C-H3a: false positives $\le 1/12$ and median p50 tolerance $\le 0.30$. C-H3b: recall $\ge 10/12$ (binomial $p < 0.02$ vs. 0.50), at least the raw recall, and p50 tolerances narrower than raw (Wilcoxon $p < 0.01$) |

One detail departs from the protocol. The protocol specifies five-seed simulator medians throughout, but the raw comparator in C-H3 was computed with seed 42 only. This affects the raw tolerances used for comparison in C-H3b, not the nominal-relative detector itself. Part VI repeated the comparison with five seeds and gave the same conclusion (§6.2).

**Earlier and follow-up studies.** Study 1 was inconclusive on whether S2 ranks publisher crashes better than S0 (one-sided $p = 0.098$); its archived traces provide the crash benchmark in Fig. 4. Study 2 had four protocol deviations. We repeated its latency and calibration hypotheses with full safeguards as H2.1-rep and H2.3-rep. Its crash hypotheses (H2.2) also met their thresholds, but we did not repeat them and do not count them as fidelity evidence (§6.3). An ablation of H2.1-rep then showed that most of the apparent S2 latency gain came from sleep times in our emulated DDS broker relays, not from real middleware behaviour (Table S21). For this reason, Part V uses only brokerless DDS and native Mosquitto. Part VI was designed after the Part V results were known and reuses the same topologies, so we report it only descriptively. Among other changes, it adds a version of S2 in which co-located applications share the CPU by exact processor sharing. Table S5b lists every hypothesis and outcome, including the inconclusive and negative ones.

**Protocol registration.** All protocols are kept in one file in our public Git repository [18], not in an external registry. The scenario is the unit of analysis. H2.3-rep and Part V were specified locally before execution but committed only afterwards, about 20 hours and 6 hours after the runs. Neither therefore has an independent timestamp from before execution. The reported Part V sweep is also the second one. A first complete sweep of 124 runs was discarded because a path error had left all its trace archives empty. The analysis stopped on the empty traces, so no simulator comparison was obtained. Before repeating the sweep, we fixed the error and changed one validity rule, which had rejected all nine runs of one MQTT topology because native brokers write no trace records. Table S5c gives the full timeline, commits and file digests.

**Blinding and testbed.** The Part V sweep runner contains no simulator, calibration or statistics code, which a unit test checks. It shuffles the run order, but keeps the five C-H3 runs of each topology in one session. It checks container liveness and requires a topic-rate error of at most 10%. The analysis can start only after all traces have been sealed with SHA-256 checksums. All runs used one Linux workstation (Intel Core i7-1370P, 20 logical CPUs, 30 GiB RAM, Docker 29.1.3). Peak CPU is the highest 95th percentile of any container, sampled at 1 Hz, where 100% is one logical core.
