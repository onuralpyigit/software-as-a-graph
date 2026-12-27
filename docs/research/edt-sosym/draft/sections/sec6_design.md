## Study Design

Table 6 lists all evidence to which we apply the method. Only the first two rows, the confirmatory study, are reported as confirmatory.

**Table 6.** Evidence sources. Tables S*n* are in Online Resource 1

| Evidence source | Status | Scale | RQ | What it can show |
| --- | --- | --- | --- | --- |
| C-H1 and C-H2: DDS host CPU, MQTT calibration (Table 7) | Confirmatory | 16 topologies, 64 runs | RQ3 | simulator timing |
| C-H3: drift detection (Table 7) | Confirmatory | 12 topologies, 60 runs | RQ2 | monitor performance |
| Automated tests (S6) | Verification | 33 models, 156 tests | RQ1 | consistency |
| H2.3-rep: recovery of perturbed parameters (S20) | Replication | 14 topologies, 28 runs | RQ2 | parameter recovery |
| H2.1-rep and ablation of emulated relays (S16, S21) | Replication | 13 topologies, 39 runs | RQ3 | confounded |
| Study 1: crashes (S9, S11, S23) | Preliminary, inconclusive | 8 topologies, 2,738 observed runs | RQ3 | shared construction |
| Study 2: larger DDS sweep (S10–S12) | Preliminary, 4 deviations | 14 topologies, 853 runs | RQ3 | superseded |
| Service-time baseline for latency (S31) | Post hoc | the 64 runs of C-H1 and C-H2; 12 standalone runs | RQ3 | Step 3 for latency |
| Follow-up study (S5b, S5c, S29) | Exploratory | 16 topologies, 160 runs | RQ2, RQ3 | descriptive only |
| DDS drift at $1.25\times$–$3.00\times$ (S19, S24) | Exploratory | 6 topologies, 5 levels | RQ2 | monitor performance |
| Network partitions and latency floor (S13, S18, S26) | Exploratory | 7 DDS and 3 MQTT topologies | RQ3 | independent behaviour |
| Mosquitto crashes (S26) | Exploratory | 3 topologies, 13 crashes | RQ3 | shared construction |
| Three standalone applications (Table 10) | Exploratory | 4, 7 and 7 containers | RQ3 | crashes: shared; latency: descriptive |

### Versions of the simulator

We compare several versions of $I_{\mathrm{dyn}}$. The labels in parentheses are those used in the protocols and in Online Resource 1.

- **Baseline engine** (S0): no broker stations and no host-CPU model.
- **Independent stations** (S1): adds DDS deadline semantics and replica awareness. Each application is served independently of the others on its host.
- **Shared CPU pool** (S2): applications on one host compete for a non-preemptive CPU pool. Brokers are stations with their planned service time, so we call this version *planned broker times* in the MQTT experiments.
- **Calibrated versions** (S3), fitted on a separate counterpart trace. On DDS, these are *calibrated independent stations* (S3$_{\mathrm{S1}}$) and the *calibrated shared pool* (S3$_{\mathrm{S2}}$). On MQTT, *abstaining calibration* (S3$_{\mathrm{abstain}}$) leaves the broker time at its planned value, whereas *transit calibration* (S3$_{\mathrm{transit}}$) estimates it with Eq. (4).

### Confirmatory study

The pre-specified confirmatory study (Part V of the protocol file) comprises 124 Docker runs in three blocks (Table 7). The topology is the unit of analysis: repeated runs of a topology are not counted as separate observations. C-H1 and C-H2 test two proposed improvements of simulator timing. C-H3 tests the drift detector, which compares counterpart runs only and is therefore not evidence of simulator fidelity.

**Topologies.** The study uses 16 topologies. Eight were generated for it and not used during development. The other eight are existing models that were run with fresh seeds. They come from only six base models, because EdgeX and Home Assistant appear both in C-H1 and in C-H2. For C-H1, we removed the brokers from the four existing models (ATM, Autoware, EdgeX and Home Assistant) so that they run as peer-to-peer DDS.

**Table 7.** Design of the confirmatory study. All runs last 35 s with a 5 s warm-up. Calibration and evaluation runs are separate. HL: Hodges–Lehmann estimate

| Block | Question | $n$ (runs) | Setup | Decision rule |
| --- | --- | --- | --- | --- |
| **C-H1** | Does a shared CPU pool reduce latency error compared with independent stations? | 8 (32) | Brokerless DDS; stubs that burn CPU time; one CPU core per host; planned load of the busiest host $u \approx 0.75$; 1 calibration and 3 evaluation runs | C-H1a (primary, p50, one-sided): Holm-adjusted $p < 0.05$, HL $> 0$ and $\ge 6/8$ wins. C-H1b (secondary, p95): two-sided. Exact Wilcoxon tests |
| **C-H2** | Does transit calibration of the broker reduce latency error? | 8 (32) | Native Mosquitto; stubs that sleep; 1 calibration and 3 evaluation runs | Four one-sided exact Wilcoxon tests (p50 and p95, against planned broker times and abstaining calibration): Holm-adjusted $p < 0.05$, HL $> 0$ and median delivery error $\le 0.05$ |
| **C-H3** | Does nominal-relative drift detection avoid false alarms and detect a global $1.50\times$ slowdown? | 12 (60) | 6 DDS and 6 MQTT topologies; per topology, 3 nominal fitting runs, 1 held-out nominal run and 1 run with all application service times slowed | C-H3a: false positives $\le 1/12$ and median p50 tolerance $\le 0.30$. C-H3b: recall $\ge 10/12$ (binomial $p < 0.02$ vs. 0.50), at least the raw recall, and p50 tolerances narrower than raw (Wilcoxon $p < 0.01$) |

**Blinding and testbed.** The program that ran the containers contains no simulator, calibration or statistics code, which a unit test checks. It shuffles the run order, but keeps the five C-H3 runs of each topology in one session. A run is valid only if its containers stay alive and its topic rates are within 10% of the plan. The analysis can start only after all traces have been sealed with SHA-256 checksums. Simulator results are medians over five seeds. All runs used one Linux workstation (Intel Core i7-1370P, 20 logical CPUs, 30 GiB RAM, Docker 29.1.3).

**Protocol specification and deviations.** All protocols are kept in one file in our public Git repository [16]. They were not registered in an external registry, so we do not claim formal preregistration. Readers should know four facts, which Table S5c documents in full:

- The protocols of the confirmatory study and of H2.3-rep were written before the runs but committed only afterwards, by about 6 and 20 hours. They have no independent timestamp from before execution.
- The reported sweep is the second one. A path error had left all trace archives of the first sweep empty. It was discarded before any simulator comparison was possible.
- Between the two sweeps, one validity rule was changed. It had rejected all nine runs of one MQTT topology because native brokers write no trace records.
- In C-H3, the raw comparator used one simulator seed instead of five. The follow-up study repeated this comparison with five seeds and reached the same conclusion.

### Earlier and follow-up studies

Study 1 was inconclusive on whether the shared CPU pool ranks publisher crashes better than the baseline engine (one-sided $p = 0.098$). Its archived traces provide the crash benchmark in Fig. 5. Study 2 had four protocol deviations, so we repeated its latency and calibration hypotheses with full safeguards as H2.1-rep and H2.3-rep. An ablation of H2.1-rep showed that most of the apparent latency gain came from sleep times in our own emulated DDS broker relays (Table S21). For this reason, the confirmatory study uses only brokerless DDS and native Mosquitto.

The follow-up study (Part VI) was designed after the confirmatory results were known and reuses the same topologies. We therefore report it only descriptively. Table S5b lists every hypothesis and outcome of all studies, including the inconclusive and negative ones.
