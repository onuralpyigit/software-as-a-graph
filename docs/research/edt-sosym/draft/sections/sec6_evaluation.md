## Evaluation

The evaluation uses 33 architecture models and three standalone applications [18]. The models are a synthetic ATM system at five sizes (29–444 components; 74 in the default version) and its two-tier switch variant (`atm_two_tier`), twelve generated domain topologies, two generated topologies for size tests (29 and 960 components), five hand-curated models inspired by open-source systems (Autoware, EdgeX, Home Assistant, Train-Ticket and cloud microservices), and the eight topologies generated for Part V. We wrote the three standalone applications ourselves, without using the SaG code (§6.3).

### RQ1: Consistency across twin artefacts

We check consistency with 156 automated tests rather than a formal proof (Online Resource 1, Table S6). The tests cover five areas:

- the well-formedness rules WF1–WF3 on all 33 models, plus malformed graphs that must be rejected;
- rule-by-rule agreement of the derived `depends_on` edges between the simulators and the graph repositories;
- the separation of raw and derived relations, and byte-identical regeneration of the generated models;
- the M2S properties P1–P4 on DDS and Mosquitto (44 tests); and
- the hybrid-verification, drift-detection and blinding logic.

During development, these tests exposed three silent defects. The change simulator re-derived only one of the seven rules, which set all $I_M$ scores to zero. Rule 1 counted a topic twice when it was reachable both directly and through a library, which shifted weights by up to $\Delta w = 0.374$. An unrecognised `trigger_policy` key silently turned `all_of` into `any_of` in one standalone application and caused a false stall mismatch ($J = 0.50$). All three are fixed and covered by tests.

### RQ2: Parameter recovery and drift detection

**Which parameters can be recovered?** On synthetic ATM traces, S2M recovered topic rates within 3%, service means and CVs within 1%, and all observable trigger policies. It abstained on staleness windows and on periodic burstiness, as intended. H2.3-rep then tested recovery through real Cyclone DDS. We shifted 40% of the topic rates by $+50\%$ or $-35\%$ and doubled the service time on the busiest host. Calibration (S3) reduced delivery error on separate evaluation traces in all 14 topologies. The median error fell from 6.2% to 1.8% (HL $+0.078$, 95% CI [$+0.021$, $+0.174$], two-sided exact Wilcoxon $p = 0.00012$; Table S20). The perturbed values are shared-plan parameters (Table 4). The result therefore shows that S2M recovers known parameters; it is not fidelity evidence.

**Does drift detection work without false alarms? (Confirmatory C-H3.)** A detector that compares observed latency with simulated latency has to tolerate the constant offset between the two. With the default tolerances, it raised an alarm on every nominal run (Table S11c). Widening the tolerances to the observed noise removes these alarms, but the median p50 tolerance then grows to 56.0% (range 46.5–184.9%; Table S28c). The nominal-relative detector avoids the offset by comparing new runs with earlier nominal runs (§4.2).

Both criteria were met on the 12 topologies (60 of 60 runs valid; Table 9):

- **C-H3a, false alarms:** none of the 12 held-out nominal runs raised an alarm (95% CI [0.0%, 26.5%]). The tolerances stayed at the declared 25% (p50) and 35% (p95) on every topology.
- **C-H3b, detection:** all 12 global $1.50\times$ slowdowns were detected (95% CI [73.5%, 100%], one-sided binomial $p = 0.00024$). The p50 tolerances were narrower than the raw ones (25.0% vs. 56.0%, one-sided exact Wilcoxon $p = 0.00024$).

Three limits apply. First, the raw detector also found all 12 slowdowns. C-H3 therefore confirms narrower tolerances at equal recall, not better recall. The raw tolerances come from a single simulator seed; with five seeds in Part VI, the raw median was 59.4% and the conclusion did not change. Second, evidence for milder or local slowdowns is only exploratory. In Part VI, the detector found 12 of 12 cases, against 10 of 12 for the raw detector, both for a $1.50\times$ slowdown of one host and for a global $1.25\times$ slowdown; the difference is not significant (one-sided McNemar $p = 0.25$). Third, the nominal runs must reflect the current host load. In one exploratory test, week-old nominal runs caused a false alarm on a saturated host (Table S24).

### RQ3: Agreement, divergence and shared construction

**Do shared host-CPU pools improve timing on DDS? (Confirmatory C-H1.)** No. We expected S2, which lets co-located applications compete for one CPU pool, to reduce median latency error compared with the independent stations of S1. The opposite trend appeared on eight brokerless topologies with one CPU core per host (32 of 32 runs valid; Fig. 3, Table S28a):

- **C-H1a, median latency:** S2 improved only 1 of 8 topologies. The median p50 error rose from 0.349 to 0.677 (HL $-0.246$, 95% CI [$-0.541$, $+0.058$], one-sided $p_{\mathrm{Holm}} = 0.980$).
- **C-H1b, tail latency:** S2 improved no topology. The median p95 error rose from 0.244 to 0.861 (HL $-0.650$, 95% CI [$-1.222$, $-0.247$], two-sided $p_{\mathrm{Holm}} = 0.0156$).

Calibration did not rescue the shared pools. Calibrated independent stations (S3$_{\mathrm{S1}}$) reached a median p95 error of 0.119, with 7 of 8 topologies inside the 35% tolerance. Their median p50 error remained 0.286, with only 4 of 8 inside 25%. Calibrated shared pools (S3$_{\mathrm{S2}}$) had larger median errors of 1.193 (p50) and 1.727 (p95).

We have not established the cause. For the calibrated pools, one possible explanation is that measured service times already contain the waiting caused by CPU contention, so that a shared pool counts it twice. This cannot explain the C-H1 result itself, because S2 uses planned service times.

In Part VI, we also tested exact processor sharing. With planned service times, it did not improve significantly on the non-preemptive pool ($p_{\mathrm{Holm}} = 0.594$ for p50 and $0.148$ for p95; Table S5b). With fitted CPU times, it reduced p95 error on 7 of 8 topologies (HL $+0.197$, uncorrected one-sided $p = 0.012$) but made no clear difference for p50 (4 of 8, $p = 0.156$). Its errors remained larger than those of S3$_{\mathrm{S1}}$ on all 8 topologies for both metrics. The comparisons with fitted CPU times are secondary analyses (Table S29).

In addition, the simulator does not model the DDS and operating-system transport floor of 0.65–3.36 ms (Table S18). We conclude only that the CPU-pool models tested here do not represent single-core container execution on this testbed.

![Figure 3](../../figures/fig3_ch1_cpu.png)

**Figure 3.** C-H1 on eight brokerless DDS topologies with one CPU core per host. Arrows lead from independent stations S1 (open circle) to shared host-CPU pools S2 (filled circle). Triangles show calibrated independent stations S3$_{\mathrm{S1}}$. Dashed lines mark the declared tolerances. $^{\star}$Generated for Part V

**Can black-box broker times be calibrated on Mosquitto? (Confirmatory C-H2.)** Not reliably. S3$_{\mathrm{transit}}$ estimates the broker service time from observed transit times (Eq. (3)). On eight brokered topologies (32 of 32 runs valid; Table 7), it kept every simulated queue stable, with a median delivery error of 0.007, and had the lowest median p50 error (0.300, against 0.351 for S2 and 0.358 for S3$_{\mathrm{abstain}}$). It was not consistently better, however. It improved p50 on 4 of 8 topologies (HL $+0.044$, $p_{\mathrm{Holm}} = 0.922$) and p95 on 3 of 8 ($p_{\mathrm{Holm}} = 1.000$). For p95, S3$_{\mathrm{transit}}$ had the highest median error (0.320), and the baseline engine S0 the lowest (0.247).

After seeing these results, we noticed that all four p50 improvements were on existing models and none on the four new ones. We had not planned to compare these groups, and we cannot explain the difference. In Part VI, neither S3$_{\mathrm{transit}}$ nor a simpler fixed-delay estimate was confirmed, even when broker times were deliberately misspecified (Table S5b). We therefore keep abstention as the default and treat broker calibration as exploratory.

**Table 7.** C-H2: relative latency errors on eight Mosquitto topologies (Online Resource 1, Table S28b). Bold marks the lowest error among S2, S3$_{\mathrm{abstain}}$ (abs) and S3$_{\mathrm{transit}}$ (trn)

| Topology (CPU p95) | Plan / Obs. ms | p50: S2 / S3$_{\mathrm{abs}}$ / S3$_{\mathrm{trn}}$ | p95: S2 / S3$_{\mathrm{abs}}$ / S3$_{\mathrm{trn}}$ | Deliv. err |
| --- | --- | --- | --- | --- |
| `conf_mqtt_building`$^{\star}$ (18.0%) | 5.0–9.3 / 15.2–16.2 | .321 / **.310** /.385 | **.287** /.307 /.373 | .002 |
| `conf_mqtt_grid`$^{\star}$ (13.7%) | 9.3–9.8 / 6.6–12.9 | .254 / **.245** /.288 | .218 / **.198** /.327 | .005 |
| `conf_mqtt_warehouse`$^{\star}$ (17.3%) | 6.1–10.9 / 8.8–15.5 | **.162** /.183 /.250 | .202 / **.198** /.251 | .008 |
| `conf_mqtt_clinic`$^{\star}$ (14.0%) | 9.5–11.3 / 6.8–12.5 | .120 / **.103** /.312 | .219 / **.196** /.313 | .006 |
| `homeassistant` (37.0%) | 2.1–6.1 / 3.0–10.1 | .449 /.416 / **.314** | .343 / **.306** /.353 | .007 |
| `edgex` (47.1%) | 1.9–7.7 / 1.4–29.3 | .694 /.680 / **.428** | .523 /.599 / **.436** | .010 |
| `healthcare` (7.1%) | 50.0–59.1 / 8.6–14.6 | .467 /.406 / **.247** | .269 /.268 / **.210** | .032 |
| `integration_hub` (14.3%) | 5.8–11.6 / 2.7–14.7 | .381 /.415 / **.242** | .326 /.378 / **.239** | .032 |
| **Median ($n = 8$)** | — | .351 /.358 / **.300** | **.278** /.287 /.320 | **.007** |

*$^{\star}$Generated for Part V; the other four are existing models. S0 medians: 0.356 (p50) and 0.247 (p95). Delivery error is shown for S3$_{\mathrm{transit}}$.*

**How does the simulator behave under Mosquitto broker and host crashes?** In 13 exploratory crash probes on three brokered topologies, simulated and observed stall sets matched exactly ($J = 1.000$; Table S26). The closed-form baseline $\mathbf{R}_{\mathrm{infra}}$ gave the same stall sets and predicted the observed impacts about as well (median absolute error 0.014, against 0.011 for the simulator). Under Step 3, we therefore do not count this agreement as fidelity evidence. The simulated impact diverged in two situations:

- **Uncalibrated standby broker.** On `homeassistant`, killing the active broker moved traffic to a standby that had carried none before. S2M had therefore abstained on its service time. The planned value saturated the simulated queue (impact 0.899, against 0.179 observed). The baseline, which has no queues, gave 0.180.
- **Replica split-brain.** On `healthcare`, replica heartbeats travel through the data broker. When it failed, all 20 standby replicas became active at once and duplicated deliveries (impact 0.235 simulated, $-0.142$ observed). The impact also differed when the host of this broker failed (0.552 simulated, 0.353 observed). The baseline missed this effect as well (0.161 and 0.570). The heartbeat dependency comes from our generator, not from MQTT, and neither $\mathcal{G}$ nor $I_{\mathrm{dyn}}$ represents it.

**What happens during network partitions?** In exploratory tests, we cut the network for ten seconds on seven DDS topologies and, for three of them, also on Mosquitto (Tables S13, S26). Two effects worked in opposite directions. Reconnection added delay: 0.21–4.39 s median lag for peer rediscovery on DDS, and 0.68–2.14 s for reconnection on Mosquitto. Reliable delivery shortened outages, because buffered messages were replayed after the cut. Adding a single rediscovery delay of 0.59 s to $I_{\mathrm{dyn}}$ improved impact error on only 3 of 5 held-out topologies. A single delay is thus not sufficient; a model would need to combine rediscovery with buffering.

**Is agreement on crash rankings fidelity evidence?** No. We compared all model tiers with the crashes observed in Study 1 ($n = 8$ topologies; 2,738 observed runs and 10,950 simulator runs; Table S23). For publisher crashes, the closed-form baseline $\mathbf{R}$ ranked impact about as well as the simulator (median $\rho = 0.931$ against 0.916 for S2). For infrastructure crashes, $\mathbf{R}_{\mathrm{infra}}$ matched or exceeded S2 on ranking in 6 of 8 topologies (median $\rho = 0.993$ against 0.984) and on stall sets in all 8 (median $J = 1.000$ against 0.939; Fig. 4). A formula that uses only the deployment plan thus explains these crashes as well as simulation does. Following Step 3 of our method, we classify the agreement as shared construction.

Study 2 crashed all brokers and hosts on 14 topologies, including the eight of Study 1. S2 again ranked the impacts well (median $\rho = 0.979$; Table S10), but the observed impact of each target was not saved. We can therefore only bound the correlation between $\mathbf{R}_{\mathrm{infra}}$ and the observations: it is at least 0.910 at the median and at least 0.689 on every topology (Table S11b). This does not show that $\mathbf{R}_{\mathrm{infra}}$ is as accurate as S2. Because we cannot rule out shared construction, we do not count this agreement as fidelity evidence.

Static and graph-based tiers correlated less with observed message loss ($\rho = 0.40$–$0.65$). They rank components by QoS-weighted criticality $w(t)$, whereas message loss depends on the raw rate $r_t$.

![Figure 4](../../figures/fig5_infra.png)

**Figure 4.** Infrastructure crashes in Study 1 (8 topologies, 172 targets, observed repetition 0 only; Online Resource 1, Table S11): simulator S2 (circle) and closed-form baseline $\mathbf{R}_{\mathrm{infra}}$ (diamond), each compared with the observed counterpart. Both axes start at 0.88, not at zero

**Do the cascades hold in applications without generated stubs?** The generated stubs share their trigger logic with the simulator. To test cascades without them, we wrote two DDS robotics applications and one MQTT building-automation mesh. They use no SaG code and perform real CPU work (Table 8; Tables S15, S25, S27). The simulator predicted the stall set of all 15 injected crashes exactly. It also separated crashes that stop both branches of a pipeline from crashes that a redundant input survives.

This agreement depends on the design, because we also wrote the models and declared the trigger policies in them. It shows that $I_{\mathrm{dyn}}$ executes declared policies correctly, not that it discovers them. Because the simulator and the applications follow the same declared policies, we classify this agreement as shared construction and do not count it as fidelity evidence. The closed-form baseline supports this. $\mathbf{R}_{\mathrm{infra}}$ alone ignores trigger policies and matched only 7 of the 15 stall sets (median absolute impact error 0.025, against 0.001 for the simulator). With the declared policies added, it matched all 15, with a median error of 0.001 (Table S30). We defined this extension after seeing the results.

A partial check comes from S2M, which does not read the declared policies. The applications declare eight any-of or all-of policies. From crash traces, S2M recovered four of them and gave no result for three. For one all-of service with a single input, it returned any-of; with one input, the two policies are equivalent.

Calibrated latency was mixed. The MQTT mesh reached both tolerances (p50 error 0.214, p95 error 0.238). The two DDS applications kept p50 errors of 0.368 and 0.468.

**Table 8.** Exploratory results on three standalone applications written by the authors (Online Resource 1, Tables S15, S25 and S27). Arrows show errors before and after calibration, or before and after adding a reconnection delay

| Application | Cal. error (deliv. / p50 / p95) | Crash $\rho$ | Stall $J$ (max res.) | Recovered any-of / all-of policies | 10 s partition err |
| --- | --- | --- | --- | --- | --- |
| 4-container DDS pipeline (4 hosts, 3 faulted) | 0.000 / $20.3\!\to\!0.368$ / $28.9\!\to\!0.096$ | —<sup>a</sup> | 3/3, $1.000$ ($\le 0.004$) | `planner` $\to$ `all_of` (1 of 2) | $1.70\!\to\!1.10$ s (lag 2.26 s) |
| 7-container DDS mesh (7 hosts, 6 faulted) | 0.000 / $8.35\!\to\!0.468$ / $33.0\!\to\!0.389$ | **1.000** | **6/6, 1.000** ($\le 0.013$) | `planner_node` $\to$ `all_of`; `safety_node` $\to$ `any_of` (2 of 4)<sup>e</sup> | $1.37\!\to\!0.77$ s<sup>b</sup> (lag 2.46 s) |
| 7-container MQTT IoT mesh (2 brokers + 5 app hosts, 6 faulted) | 0.000 / $7.81\!\to\!\mathbf{0.214}$ / $3.89\!\to\!\mathbf{0.238}$ | **1.000** | **6/6, 1.000** ($\le 0.008$) | `hvac_controller` $\to$ `all_of` (1 of 2; `env_aggregator` abstained<sup>c</sup>) | $0.86\!\to\!0.03$ s<sup>d</sup> (lag 1.18 s) |

*<sup>a</sup>Spearman $\rho$ omitted for $n < 5$ (§5.1). <sup>b</sup>Cross-loss error drops $0.046 \to 0.026$. <sup>c</sup>No single crash enters both partial- and total-staleness states for `any_of`. <sup>d</sup>Out-of-sample transfer of 3-topology MQTT median lag ($\hat\tau_{\mathrm{mqtt}} = 0.89$ s; rel-loss error $0.029 \to 0.001$; in-sample $\hat\tau = 1.18$ s gives 0.32 s). <sup>e</sup>`vision_node`, an all-of service with one input, was inferred as `any_of`, which is equivalent; `tracker_node` gave no result.*

Table 9 summarises the outcomes of Part V and H2.3-rep.

**Table 9.** Outcomes of the Part V hypotheses and of the replication H2.3-rep (Online Resource 1, Tables S5b, S20 and S28)

| Hypothesis | Wins | Effect and 95% CI | $p$ | Outcome | What it tests |
| --- | --- | --- | --- | --- | --- |
| C-H1a: S2 vs. S1, DDS p50 | 1/8 | HL $-0.246$ [$-0.541, +0.058$] | 0.980<sup>a</sup> | not confirmed | simulator fidelity |
| C-H1b (secondary): S2 vs. S1, DDS p95 | 0/8 | HL $-0.650$ [$-1.222, -0.247$] | 0.0156<sup>a</sup> | S2 is worse | simulator fidelity |
| C-H2a/b: S3$_{\mathrm{transit}}$ vs. S2 / S3$_{\mathrm{abstain}}$, MQTT p50 | 4/8 | HL $+0.044$ [$-0.113, +0.203$] | 0.922<sup>b</sup> | not confirmed | simulator fidelity |
| C-H2c/d: S3$_{\mathrm{transit}}$ vs. S2 / S3$_{\mathrm{abstain}}$, MQTT p95 | 3/8 | HL $-0.011$ [$-0.095, +0.073$] | 1.000<sup>b</sup> | not confirmed | simulator fidelity |
| C-H3a: false alarms | 0/12 | [0.0%, 26.5%]; median tolerance 25% | —<sup>c</sup> | **confirmed** | drift monitor (C2) |
| C-H3b: recall at $1.50\times$ | 12/12 | [73.5%, 100%] | 0.00024<sup>d</sup> | **confirmed** | drift monitor (C2) |
| H2.3-rep: S3 vs. S2, delivery error | 14/14 | HL $+0.078$ [$+0.021, +0.174$] | 0.00012<sup>e</sup> | **confirmed** | parameter recovery |

*Positive HL values favour the first-named arm. <sup>a</sup>Exact Wilcoxon, Holm-adjusted over C-H1a (one-sided) and C-H1b (two-sided). <sup>b</sup>One-sided exact Wilcoxon, Holm-adjusted over four tests. Effects are shown for the comparison with S2; for S3$_{\mathrm{abstain}}$, the CIs are [$-0.126, +0.177$] (p50) and [$-0.098, +0.111$] (p95). <sup>c</sup>Decided by thresholds, not by a test. <sup>d</sup>One-sided binomial test against 0.50; the second criterion, narrower tolerances than the raw detector, also gave $p = 0.00024$ (one-sided exact Wilcoxon). <sup>e</sup>Two-sided exact Wilcoxon.*

### RQ4: Cost of twin services and counterpart

Costs range from under a second to many hours on one machine (Table 10). On `atm`, `hybrid-verify` screened 39 faults in simulation and tested only 8 shortlisted ones on Docker. This took 107.4 min, with roughly one fifth of the Docker probes that exhaustive testing would need. These costs suggest a staged use: graph checks for each commit, simulation for each change set, shortlisted Docker probes at milestones, and full sweeps offline.

**Table 10.** Measured single-machine cost of twin services and containerised counterpart sweeps

| Artefact | Workload | Cost |
| --- | --- | --- |
| Change gate (analysis + checks) | ATM scale family, 29–444 components | 0.01–1.01 s |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152) | 0.06–0.45 s |
| Queue-flow simulator ($I_{\mathrm{dyn}}$) | per fault (`atm`/`av`) | 1.5–4.3 s |
| Hybrid verification (in-process / Docker) | `tiny_system` (17); `atm` (39 screened, 8 probed $\times$ 3) | 54.2 s; 107.4 min |
| Confirmatory suite (DDS + Mosquitto) | C-H1 (32) + C-H2 (32) + C-H3 (60) = 124 runs | 95.3 min ($\approx$46 s/run) |
| Fault, standalone & preliminary sweeps | MQTT faults (44); IoT mesh (18); H2.3-rep (28); Study 1 (2,738 obs. runs) | 36.4 m; 12.9 m; 34.9 m; $\approx$56 h |
