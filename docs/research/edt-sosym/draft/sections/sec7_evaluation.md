## Evaluation

The evaluation uses 33 architecture models and three standalone applications [16]. The models are a synthetic ATM system at five sizes (29–444 components; 74 in the default version) and its two-tier switch variant (`atm_two_tier`), twelve generated domain topologies, two generated topologies for size tests (29 and 960 components), five hand-curated models inspired by open-source systems (Autoware, EdgeX, Home Assistant, Train-Ticket and cloud microservices), and the eight topologies generated for the confirmatory study. We wrote the three standalone applications ourselves, without using the SaG code.

### Overview of outcomes

Neither proposed improvement of the simulator was confirmed, whereas the drift detector and parameter recovery met their criteria (Table 8). None of these confirmed results is evidence of simulator fidelity.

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

We check consistency with 156 automated tests rather than a formal proof (Table S6). They cover the well-formedness rules on all 33 models and on malformed graphs, the rule-by-rule agreement of derived dependencies between implementations, the separation of raw and derived relations, the M2S properties, and the hybrid-verification, drift-detection and blinding logic. During development, these tests exposed three silent defects, all now fixed. The change simulator applied only one of the seven rules, which set all of its scores to zero. Rule 1 counted a topic twice when it was reachable both directly and through a library. In one standalone application, a misspelled key turned an all-of trigger into any-of.

### RQ2: Parameter recovery and drift detection

**Parameter recovery.** On synthetic ATM traces, S2M recovered topic rates within 3%, service times within 1%, and all observable trigger policies, and it abstained on staleness windows and periodic burstiness, as intended. H2.3-rep then tested recovery through real Cyclone DDS, with 40% of the topic rates shifted by $+50\%$ or $-35\%$ and the service time on the busiest host doubled. On separate traces, calibration reduced the delivery error in all 14 topologies, from a median of 6.2% to 1.8%. Because the perturbed values belong to the shared plan, this shows parameter recovery, not simulator fidelity.

**Drift detection (confirmatory, C-H3).** With default tolerances, the raw detector raised an alarm on every nominal run, because of the constant offset between observed and simulated latency (Table S11c). Wider tolerances remove these alarms, but the median p50 tolerance then grows to 56.0%. The nominal-relative detector avoids the offset. Its tolerances stayed at the declared 25% (p50) and 35% (p95) on every topology. It raised no alarm on 12 held-out nominal runs (C-H3a) and found all 12 global $1.50\times$ slowdowns (C-H3b).

Three limits apply. The raw detector also found all 12 slowdowns, so the benefit is narrower tolerances, not better recall. Evidence for milder or local slowdowns is only exploratory (in the follow-up study, 12 of 12 detected for a $1.50\times$ slowdown of one host and for a global $1.25\times$ slowdown, against 10 of 12 each for the raw detector). Finally, the nominal runs must reflect the current host load, since week-old runs caused a false alarm on a saturated host in one exploratory test (Table S24).

### RQ3, part 1: Behaviour with independent mechanisms

**Shared CPU pools on DDS (confirmatory, C-H1).** Co-located applications compete for one core, so we expected the shared CPU pool to reduce the median latency error. The opposite trend appeared (Fig. 4). The p50 error improved on only 1 of 8 topologies, and its median rose from 0.349 to 0.677; the p95 error increased on all 8, with a median rising from 0.244 to 0.861.

CPU saturation does not explain this. The busiest container did reach about 101% of its core on three topologies, although we had planned a load of about 75% (Table S28a), but the shared pool also increased the p95 error on each of the five others. Saturation did affect the independent stations: their uncalibrated p95 error stayed within 35% on all five unsaturated topologies and on none of the three saturated ones.

Calibration did not rescue the shared pool either: its median errors grew to 1.193 (p50) and 1.727 (p95). Measured service times may already contain the waiting caused by CPU contention, which the pool would then count twice, but the pool with planned service times failed as well. In the follow-up study, a pool with exact processor sharing, fitted to CPU time without waiting, was still worse than calibrated independent stations on all 8 topologies (Table S29). We have not established the cause, only that the tested CPU-pool models do not represent single-core container execution here.

![Figure 4](../../figures/fig4_ch1_cpu.png)

**Figure 4.** Latency errors on the eight DDS topologies of C-H1. Arrows lead from independent stations to the shared CPU pool. Crosses show the service-time baseline, computed from the same calibration run as the triangles. Dashed lines mark the tolerances. $^{\star}$Generated for this study. †Busiest container saturated its core (about 101% CPU)

**Calibrated latency on DDS (post hoc).** Calibrated independent stations reached a median p95 error of 0.119, with 7 of 8 topologies within the 35% tolerance. Step 3 qualifies this apparent success. The service-time baseline, which uses the same calibration data but no queueing and no simulation, is also within 35% on 7 of 8 topologies (Table 9). The simulator had the lower error on 7 of 8 ($p = 0.008$), but its median advantage of 0.040 is below our margin, so we do not count the p95 result as fidelity evidence. This does not mean that the simulator is unfaithful or that the agreement was built in, only that calibrated service times alone predict tail latency almost as well. Without calibration, the comparison was inconclusive (Table S31).

**Table 9.** Step 3 for latency: simulator against service-time baseline on the eight topologies each of C-H1 (DDS, calibrated independent stations) and C-H2 (MQTT, planned broker times). A positive HL value favours the simulator. Verdicts use one-sided tests, whereas the confidence intervals are two-sided (Online Resource 1, Table S31)

| Metric |  |  | HL and 95% CI | Verdict (margin 0.05) |  |  |
| --- | --- | --- | --- | --- | --- | --- |
|  | Simulator | Baseline | Simulator | Baseline |  |  |
| DDS p95 | 0.119 | 0.166 | 7/8 | 7/8 | $+0.040$ [$+0.017, +0.064$] | advantage below margin; not counted |
| DDS p50 | 0.286 | 0.401 | 4/8 | 2/8 | $+0.077$ [$+0.049, +0.138$] | simulator adds value |
| MQTT p95 | 0.278 | 0.363 | 7/8 | 3/8 | $+0.121$ [$+0.019, +0.159$] | simulator adds value |
| MQTT p50 | 0.351 | 0.485 | 2/8 | 1/8 | $+0.109$ [$-0.068, +0.236$] | simulator adds value |

*Median error*

*Within tolerance*

Median latency gave the reverse pattern. The simulator had the lower p50 error on all 8 topologies ($p = 0.004$), and the advantage of 0.077 exceeds the margin, so simulated queueing appears to add information. However, only 4 of 8 topologies met the 25% tolerance of Step 2. We count this as limited fidelity evidence, and only for those four.

A second counterpart run predicts the evaluation runs far better, with median errors of 0.033 (p50) and 0.045 (p95), so much of the remaining error is not random variation. Part of it may be the transport floor of 0.65–3.36 ms, which the simulator does not model (Table S18).

**Broker calibration on Mosquitto (confirmatory, C-H2).** Transit calibration did not improve latency reliably. It improved p50 on 4 of 8 topologies and p95 on 3 of 8, and although its median p50 error was the lowest of all versions (0.300, against 0.351 with planned broker times), its median p95 error was the highest (0.320, against 0.278). The baseline engine had the lowest p95 error (0.247; Table S28b).

Mosquitto probably forwards a message within microseconds, so that most of the observed transit time is a fixed offset, which an M/M/1 queue describes poorly. We have not established this as the cause, and a simpler fixed-delay estimate in the follow-up study was not confirmed either (Table S5b). All four p50 improvements were on existing models and none on the new ones, a pattern we noticed after seeing the results and cannot explain. Abstention therefore remains the default.

**Latency on Mosquitto against the baseline (post hoc).** With planned broker times and no calibration, the simulator was within 35% on 7 of 8 topologies for p95. The baseline adds the same broker times to the service times, without queueing; we committed its rule before computing the result. The simulator had the lower error on 7 of 8 topologies ($p = 0.012$, uncorrected), and the advantage of 0.121 exceeds the margin (Table 9). We count this as limited fidelity evidence, and only for those seven topologies. Two findings weaken it: with either calibrated version, the same comparison was inconclusive ($p = 0.074$ each), and the baseline engine had a lower median error without any broker stations, so the result does not support our broker model. For p50, the simulator also beat the baseline, but only 2 of 8 met the tolerance.

The $p$-values of these post hoc tests are uncorrected. The p50 result on DDS also holds after a Holm correction over all four DDS comparisons in Table S31 ($p = 0.016$). The p95 result on MQTT does not hold after a correction over all six MQTT comparisons ($p = 0.059$), although the comparison with planned broker times had been named as the deciding one before the result was computed. The evidence for MQTT is therefore the weaker of the two.

**Network partitions (exploratory).** We cut the network for ten seconds on seven DDS topologies and, for three of them, also on Mosquitto (Tables S13, S26). Reconnection added a median lag of 0.21–4.39 s on DDS and 0.68–2.14 s on Mosquitto, whereas reliable delivery shortened outages by replaying buffered messages. These effects work in opposite directions, so the simulator models partitions only partly: adding a single reconnection delay to $I_{\mathrm{dyn}}$ improved the impact error on only 3 of 5 held-out topologies.

### RQ3, part 2: Agreement by shared construction

**Crash rankings.** Crash effects depend mainly on placement, routing and trigger policies, which both sides read from the same plan. The simulator ranked the crashes of Study 1 very well, but so did the closed-form baselines. For publisher crashes, $\mathbf{R}$ reached a median $\rho$ of 0.931, against 0.916 for the simulator. For broker and host crashes, $\mathbf{R}_{\mathrm{infra}}$ reached 0.993, against 0.984, and matched the stall sets at least as well on all 8 topologies (Fig. 5). Since crashes follow shared placement and routing and a plan-only formula matches simulation, this agreement is shared construction, not fidelity evidence.

In Study 2, the simulator again ranked the impacts well (median $\rho = 0.979$), but the observed impact of each target was not saved, so the baseline can only be bounded (Table S11b) and we do not count this agreement either. The dependency view and the graph simulators correlated less with observed message loss ($\rho = 0.40$–$0.65$; Table S23), because they rank by QoS-weighted criticality, not by message rate.

![Figure 5](../../figures/fig5_infra.png)

**Figure 5.** Infrastructure crashes in Study 1 (8 topologies, 172 targets, observed repetition 0 only; Online Resource 1, Table S11): simulator (circle) and closed-form baseline $\mathbf{R}_{\mathrm{infra}}$ (diamond), each compared with the observed counterpart. Both axes start at 0.88, not at zero

**Mosquitto crashes (exploratory).** In 13 crash tests on three brokered topologies, the simulator and $\mathbf{R}_{\mathrm{infra}}$ both matched all observed stall sets, with median impact errors of 0.011 and 0.014 (Table S26). The simulated impact was clearly wrong twice. On Home Assistant, traffic moved to a standby broker that S2M had not been able to calibrate, and its planned service time saturated the simulated queue (impact 0.899, against 0.179 observed). On Healthcare, the failed broker also carried the replica heartbeats, so that all 20 standby replicas became active at once and duplicated deliveries (0.235 simulated, $-0.142$ observed). This split-brain comes from our generator, not from MQTT, and $\mathcal{G}$ does not represent it.

**Cascades in standalone applications (exploratory).** The generated stubs share their trigger logic with the simulator. To test cascades without them, we wrote two DDS robotics applications, one of which is the running example, and one MQTT building-automation application. The simulator predicted the stall sets of all 15 crashes exactly (Table 10). This is still shared construction, because we also declared the trigger policies in the models. $\mathbf{R}_{\mathrm{infra}}$ alone, which ignores these policies, matched only 7 of 15 stall sets; with the policies added, it matched all 15, with the same median impact error as the simulator (0.001; Table S30). The simulator therefore executes declared policies correctly, but it does not discover them. S2M, which does not read them, recovered four of eight any-of or all-of policies from crash traces, gave no result for three, and returned an equivalent policy for one (Tables S15, S25, S27).

**Table 10.** Exploratory results on three standalone applications written by the authors: latency errors after calibration, and crashes whose stall set was predicted exactly (Online Resource 1, Tables S15, S25, S27 and S30)

| Application | p50 error | p95 error | Stall sets: simulator | Stall sets: $\mathbf{R}_{\mathrm{infra}}$ | Stall sets: $\mathbf{R}_{\mathrm{infra}}$ + policies |
| --- | --- | --- | --- | --- | --- |
| DDS pipeline (4 containers) | 0.368 | 0.096 | 3/3 | 1/3 | 3/3 |
| DDS mesh (7 containers) | 0.468 | 0.389 | 6/6 | 3/6 | 6/6 |
| MQTT building automation (7 containers) | 0.214 | 0.238 | 6/6 | 3/6 | 6/6 |

Calibrated latency was mixed, and only the MQTT application met both tolerances; with one application, no baseline test of added value is possible (Table S31).

### RQ4: Cost of twin services and counterpart

Graph checks and graph simulators took at most 1.01 s, reached by the change gate on models with 29–444 components, and queue-flow simulation took 1.5–4.3 s per fault (Table S32). Hybrid verification of `atm` took 107.4 min, screening 39 faults in simulation and testing only 8 of them on Docker, about one fifth of an exhaustive test. The 124 runs of the confirmatory study took 95.3 min. This suggests a staged use: graph checks for each commit, simulation for each change set, a Docker shortlist at milestones, and full sweeps offline.
