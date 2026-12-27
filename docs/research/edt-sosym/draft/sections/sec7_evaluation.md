## Evaluation

The evaluation uses 33 architecture models and three standalone applications [16]. The models are a synthetic ATM system at five sizes (29–444 components; 74 in the default version) and its two-tier switch variant (`atm_two_tier`), twelve generated domain topologies, two generated topologies for size tests (29 and 960 components), five hand-curated models inspired by open-source systems (Autoware, EdgeX, Home Assistant, Train-Ticket and cloud microservices), and the eight topologies generated for the confirmatory study. We wrote the three standalone applications ourselves, without using the SaG code.

### Overview of outcomes

Table 8 summarises the hypothesis tests. Neither proposed improvement of the simulator was confirmed, whereas the drift detector and parameter recovery met their criteria. The last column matters most: none of the confirmed results is evidence of simulator fidelity.

**Table 8.** Outcomes of the confirmatory hypotheses and of the replication H2.3-rep (Online Resource 1, Tables S5b, S20 and S28)

| Hypothesis | Wins | Effect and 95% CI | $p$ | Outcome | What it tests |
| --- | --- | --- | --- | --- | --- |
| C-H1a: shared CPU pool lowers DDS p50 error | 1/8 | HL $-0.246$ [$-0.541, +0.058$] | 0.980<sup>a</sup> | not confirmed | simulator timing |
| C-H1b (secondary): shared CPU pool changes DDS p95 error | 0/8 | HL $-0.650$ [$-1.222, -0.247$] | 0.0156<sup>a</sup> | error increased | simulator timing |
| C-H2a/b: transit calibration lowers MQTT p50 error | 4/8 | HL $+0.044$ [$-0.113, +0.203$] | 0.922<sup>b</sup> | not confirmed | simulator timing |
| C-H2c/d: transit calibration lowers MQTT p95 error | 3/8 | HL $-0.011$ [$-0.095, +0.073$] | 1.000<sup>b</sup> | not confirmed | simulator timing |
| C-H3a: no false alarms | 0/12 | [0.0%, 26.5%] | —<sup>c</sup> | **confirmed** | drift monitor |
| C-H3b: detects $1.50\times$ slowdowns | 12/12 | [73.5%, 100%] | 0.00024<sup>d</sup> | **confirmed** | drift monitor |
| H2.3-rep: calibration lowers delivery error | 14/14 | HL $+0.078$ [$+0.021, +0.174$] | 0.00012<sup>e</sup> | **confirmed** | parameter recovery |

*Positive HL values mean that the error decreased. <sup>a</sup>Exact Wilcoxon, Holm-adjusted over C-H1a (one-sided) and C-H1b (two-sided). <sup>b</sup>One-sided exact Wilcoxon, Holm-adjusted over four tests. Effects are shown against planned broker times; against abstaining calibration, the CIs are [$-0.126, +0.177$] (p50) and [$-0.098, +0.111$] (p95). <sup>c</sup>Decided by thresholds, not by a test. <sup>d</sup>One-sided binomial test against 0.50; the second criterion, narrower tolerances than the raw detector, also gave $p = 0.00024$. <sup>e</sup>Two-sided exact Wilcoxon.*

### RQ1: Consistency across twin artefacts

We check consistency with 156 automated tests rather than a formal proof (Table S6). They cover the well-formedness rules on all 33 models, including malformed graphs that must be rejected; the agreement of derived dependencies between implementations, rule by rule; the separation of raw and derived relations; the four M2S properties (44 tests); and the hybrid-verification, drift-detection and blinding logic.

During development, these tests exposed three silent defects. The change simulator applied only one of the seven rules, which set all of its scores to zero. Rule 1 counted a topic twice when it was reachable both directly and through a library. A misspelled configuration key silently turned an all-of trigger into any-of in one standalone application. All three are fixed and covered by tests.

### RQ2: Parameter recovery and drift detection

**Which parameters can be recovered?** On synthetic ATM traces, S2M recovered topic rates within 3%, service times within 1%, and all observable trigger policies. It abstained on staleness windows and on periodic burstiness, as intended. H2.3-rep then tested recovery through real Cyclone DDS. We shifted 40% of the topic rates by $+50\%$ or $-35\%$ and doubled the service time on the busiest host. Calibration reduced the delivery error on separate traces in all 14 topologies, from a median of 6.2% to 1.8%. Because the perturbed values belong to the shared plan, this shows that S2M recovers known parameters, not that the simulator is faithful.

**Does drift detection work without false alarms? (Confirmatory C-H3.)** Yes, within limits. A detector that compares observed with simulated latency must tolerate the constant offset between the two. With default tolerances, it raised an alarm on every nominal run (Table S11c). Wider tolerances remove these alarms, but the median p50 tolerance then grows to 56.0%. The nominal-relative detector avoids the offset (§4.3):

- **False alarms (C-H3a):** none of the 12 held-out nominal runs raised an alarm. The tolerances stayed at the declared 25% (p50) and 35% (p95) on every topology.
- **Detection (C-H3b):** all 12 global $1.50\times$ slowdowns were detected.

Three limits apply. First, the raw detector also found all 12 slowdowns. The benefit is narrower tolerances, not better recall. Second, evidence for milder or local slowdowns is only exploratory. In the follow-up study, the detector found all 12 cases of a $1.50\times$ slowdown of one host and all 12 of a global $1.25\times$ slowdown, against 10 of 12 each for the raw detector. Third, the nominal runs must reflect the current host load. In one exploratory test, week-old nominal runs caused a false alarm on a saturated host (Table S24).

### RQ3, part 1: Behaviour with independent mechanisms

**Do shared CPU pools improve timing on DDS? (Confirmatory C-H1.)** No. We expected the shared CPU pool to reduce the median latency error, because co-located applications do compete for one core. The opposite trend appeared (Fig. 4). The p50 error improved on only 1 of 8 topologies, and its median rose from 0.349 to 0.677. The p95 error increased on all 8, and its median rose from 0.244 to 0.861.

CPU saturation does not explain this. On Autoware, EdgeX and Home Assistant, the busiest container reached about 101% of its core, although we had planned a load of about 75% (Table S28a). On the five other topologies, however, the shared pool also increased the p95 error every time. Saturation did affect the independent stations: without calibration, their p95 error stayed within 35% on all five unsaturated topologies and on none of the three saturated ones.

Calibration did not rescue the shared pool either: its median errors grew to 1.193 (p50) and 1.727 (p95). One possible reason is that measured service times already contain the waiting caused by CPU contention, so that the pool counts it twice. This is not a full explanation. The pool without calibration uses planned service times, and it failed as well. In the follow-up study, we fitted a pool with exact processor sharing to measured CPU time, which excludes waiting. It was still worse than calibrated independent stations on all 8 topologies (Table S29). We have not established the cause. We conclude only that the CPU-pool models tested here do not represent single-core container execution on this testbed.

![Figure 4](../../figures/fig4_ch1_cpu.png)

**Figure 4.** Latency errors on the eight DDS topologies of C-H1. Arrows lead from independent stations to the shared CPU pool. Crosses show the service-time baseline, computed from the same calibration run as the triangles. Dashed lines mark the tolerances. $^{\star}$Generated for this study. †Busiest container saturated its core (about 101% CPU)

**Does calibrated simulation reproduce latency? (Post hoc.)** At first sight, yes for tail latency. Calibrated independent stations reached a median p95 error of 0.119, with 7 of 8 topologies within the 35% tolerance. Step 3 changes this picture. The service-time baseline uses the same calibration data, but no queueing and no simulation (Table 9).

**Table 9.** Step 3 for latency: simulator against service-time baseline on the eight topologies each of C-H1 (DDS, calibrated independent stations) and C-H2 (MQTT, planned broker times). A positive HL value favours the simulator (Online Resource 1, Table S31)

| Metric |  |  | HL and 95% CI | Verdict (margin 0.05) |  |  |
| --- | --- | --- | --- | --- | --- | --- |
|  | Simulator | Baseline | Simulator | Baseline |  |  |
| DDS p95 | 0.119 | 0.166 | 7/8 | 7/8 | $+0.040$ [$+0.017, +0.064$] | advantage below margin; not counted |
| DDS p50 | 0.286 | 0.401 | 4/8 | 2/8 | $+0.077$ [$+0.049, +0.138$] | simulator adds value |
| MQTT p95 | 0.278 | 0.363 | 7/8 | 3/8 | $+0.121$ [$+0.019, +0.159$] | simulator adds value |
| MQTT p50 | 0.351 | 0.485 | 2/8 | 1/8 | $+0.109$ [$-0.068, +0.236$] | simulator adds value |

*Median error*

*Within tolerance*

- **Tail latency (p95): not counted as fidelity evidence.** The baseline is also within 35% on 7 of 8 topologies. The simulator had the lower error on 7 of 8 ($p = 0.008$), so it is not useless, but its median advantage of 0.040 is below our margin. Without calibration, the comparison was inconclusive (Table S31). This does not mean that the agreement was built in. It means that calibrated service times alone predict tail latency almost as well.
- **Median latency (p50): evidence on four topologies only.** The simulator had the lower error on all 8 topologies ($p = 0.004$), and the advantage of 0.077 exceeds the margin (Step 3). Simulated queueing thus appears to add information. However, only 4 of 8 topologies met the 25% tolerance (Step 2). We therefore count this agreement only as limited fidelity evidence, and only for those four.

Two further comparisons put these errors in context. A second counterpart run predicts the evaluation runs far better than the simulator does: its median errors are 0.033 (p50) and 0.045 (p95). Much of the remaining error is therefore not random variation. Part of it may be the transport floor of 0.65–3.36 ms, which the simulator does not model (Table S18).

**Can the times of unmodified brokers be calibrated on Mosquitto? (Confirmatory C-H2.)** Not reliably. Transit calibration kept every simulated queue stable and had the lowest median p50 error (0.300, against 0.351 with planned broker times and 0.358 with abstaining calibration). Its median p95 error, however, was the highest (0.320, against 0.278 and 0.287). The baseline engine, which has no broker stations, had the lowest (0.247). Transit calibration improved p50 on 4 of 8 topologies and p95 on 3 of 8 (Table S28b).

A possible reason is a mismatch between the queueing model and the broker. Mosquitto probably forwards a message within microseconds, so that most of the observed transit time is a fixed offset in the network stack and the client. An M/M/1 queue describes such an offset poorly. We have not established this as the cause. A simpler fixed-delay estimate in the follow-up study was not confirmed either (Table S5b). After seeing the results, we noticed that all four p50 improvements were on existing models and none on the new ones, which we cannot explain. We therefore keep abstention as the default.

**Does simulated latency on Mosquitto pass Step 3? (Post hoc.)** For tail latency, yes, but the evidence is limited. With planned broker times and no calibration, the simulator was within 35% on 7 of 8 topologies. The baseline adds the same broker times to the service times, without queueing; we committed its rule before computing the result. The simulator had the lower p95 error on 7 of 8 topologies ($p = 0.012$), and the advantage of 0.121 exceeds the margin (Table 9). We therefore count this agreement as limited fidelity evidence, and only for the seven topologies within the tolerance. Two findings weaken it. With either calibrated version, the same comparison was inconclusive ($p = 0.074$ each). The baseline engine had a lower median error without any broker stations, so the result does not support our broker model. For p50, the simulator also beat the baseline, but only 2 of 8 topologies met the tolerance.

**What happens during network partitions?** The simulator models partitions only partly. In exploratory tests, we cut the network for ten seconds on seven DDS topologies and, for three of them, also on Mosquitto (Tables S13, S26). Two effects worked in opposite directions. Reconnection added delay: a median lag of 0.21–4.39 s on DDS and 0.68–2.14 s on Mosquitto. Reliable delivery shortened outages, because buffered messages were replayed after the cut. Adding a single reconnection delay of 0.59 s to $I_{\mathrm{dyn}}$ improved the impact error on only 3 of 5 held-out topologies. A better model would need to combine reconnection with buffering.

### RQ3, part 2: Agreement by shared construction

Crash effects depend mainly on placement, routing and trigger policies, which both sides read from the same plan.

**Is agreement on crash rankings fidelity evidence?** No. The simulator ranked the crashes of Study 1 very well, but so did the closed-form baselines:

- **Publisher crashes:** $\mathbf{R}$ reached a median $\rho$ of 0.931, against 0.916 for the simulator.
- **Broker and host crashes:** $\mathbf{R}_{\mathrm{infra}}$ reached a median $\rho$ of 0.993, against 0.984. It also matched the stall sets at least as well on all 8 topologies (Fig. 5).

A formula that uses only the deployment plan thus explains these crashes as well as simulation does. In Study 2, the simulator again ranked the impacts well (median $\rho = 0.979$), but the observed impact of each target was not saved. The baseline can therefore only be bounded (Table S11b). Because we cannot rule out shared construction, we do not count this agreement either.

The dependency view and the graph simulators correlated less with observed message loss ($\rho = 0.40$–$0.65$; Table S23). They rank components by QoS-weighted criticality, whereas message loss depends on the raw message rate.

![Figure 5](../../figures/fig5_infra.png)

**Figure 5.** Infrastructure crashes in Study 1 (8 topologies, 172 targets, observed repetition 0 only; Online Resource 1, Table S11): simulator (circle) and closed-form baseline $\mathbf{R}_{\mathrm{infra}}$ (diamond), each compared with the observed counterpart. Both axes start at 0.88, not at zero

**Do Mosquitto crashes give a different picture?** No. In 13 exploratory crash tests on three brokered topologies, the simulator matched all observed stall sets, and so did $\mathbf{R}_{\mathrm{infra}}$. Their median impact errors were 0.011 and 0.014 (Table S26). Two cases are still instructive, because the simulated impact was clearly wrong:

- **Uncalibrated standby broker.** On Home Assistant, killing the active broker moved traffic to a standby that had carried none before, so S2M had abstained on its service time. The planned value saturated the simulated queue (impact 0.899, against 0.179 observed).
- **Replica split-brain.** On Healthcare, replica heartbeats travel through the data broker. When it failed, all 20 standby replicas became active at once and duplicated deliveries (impact 0.235 simulated, $-0.142$ observed). This dependency comes from our generator, not from MQTT, and neither $\mathcal{G}$ nor $I_{\mathrm{dyn}}$ represents it.

**Do the cascades hold in applications without generated stubs?** The generated stubs share their trigger logic with the simulator. To test cascades without them, we wrote two DDS robotics applications, one of which is the running example, and one MQTT building-automation application. They use no SaG code and perform real CPU work. The simulator predicted the stall sets of all 15 crashes exactly (Table 10).

This is still shared construction, because we also declared the trigger policies in the models. $\mathbf{R}_{\mathrm{infra}}$ alone ignores these policies and matched only 7 of 15 stall sets. With the policies added, it matched all 15, with the same median impact error as the simulator (0.001; Table S30). The simulator therefore executes declared policies correctly, but it does not discover them.

S2M provides a partial check, because it does not read the declared policies. Of the eight any-of or all-of policies, it recovered four from crash traces and gave no result for three. For the eighth, an all-of service with a single input, it returned any-of, which is equivalent in this case.

**Table 10.** Exploratory results on three standalone applications written by the authors: latency errors after calibration, and crashes whose stall set was predicted exactly (Online Resource 1, Tables S15, S25, S27 and S30)

| Application | p50 error | p95 error | Stall sets: simulator | Stall sets: $\mathbf{R}_{\mathrm{infra}}$ | Stall sets: $\mathbf{R}_{\mathrm{infra}}$ + policies |
| --- | --- | --- | --- | --- | --- |
| DDS pipeline (4 containers) | 0.368 | 0.096 | 3/3 | 1/3 | 3/3 |
| DDS mesh (7 containers) | 0.468 | 0.389 | 6/6 | 3/6 | 6/6 |
| MQTT building automation (7 containers) | 0.214 | 0.238 | 6/6 | 3/6 | 6/6 |

Calibrated latency was mixed. Only the MQTT application met both tolerances. We also computed the service-time baseline (Table S31). For p95, the simulator's advantage was below the margin on the DDS pipeline and above it on the other two applications, but the DDS mesh missed the tolerance. For p50, the baseline was more accurate than the simulator on the MQTT application. A single application allows no statistical test, so we do not count any of these results.

### RQ4: Cost of twin services and counterpart

Costs range from under a second to many hours on one machine (Table S32):

- **Graph checks and simulators:** at most 1.01 s for the change gate on models with 29–444 components.
- **Queue-flow simulation:** 1.5–4.3 s per fault.
- **Hybrid verification:** 107.4 min on `atm`. It screened 39 faults in simulation and tested only 8 of them on Docker, about one fifth of an exhaustive test.
- **Confirmatory study:** 95.3 min for 124 runs.

This suggests a staged use: graph checks for each commit, simulation for each change set, a Docker shortlist at milestones, and full sweeps offline.
