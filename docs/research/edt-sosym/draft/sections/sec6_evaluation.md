## 6. Evaluation

We answer RQ1–RQ4 of §1. Each number carries a provenance tag: **[P]** (prototype runs, regenerable from committed artefacts), **[S1]** or **[S2]** (the registered studies), or **[PH]** (post-hoc analyses added for this revision, not part of either registration; Online Resource 1, Tables S11–S12).

**Subjects.** All subjects are architecture models in our byte-reproducible corpus [15]: a synthetic 74-component ATM scenario and a five-member ATM scale family (29–444 components), all generated from an ATM domain template; eleven scenarios generated from other domain templates; two pilots excluded from the studies (`tiny_system`: 4 hosts, 12 applications, 2 brokers; and an integration-hub pilot); and five hand-curated topologies inspired by open-source systems (Autoware.universe, EdgeX Foundry, Home Assistant, Train-Ticket and a cloud microservices benchmark; 22–41 applications, 6–8 hosts). For the latter, component and topic names follow the projects’ documentation, while rates, QoS, placement and brokers were chosen by us and request–response interactions were mapped to topics; they are not extracted from the running systems.

### 6.1 RQ1: Consistency across twin artefacts

Consistency is *tested*, not verified: 103 executable tests run in continuous integration [P]. They cover rule-by-rule `DEPENDS_ON` parity between the simulator’s re-derivation and the repository (15 tests, at least one per rule), in-memory vs. graph-database repository parity (3), the absence of derived-edge reads in simulation code (1), separation of the labelling and validation simulators (8), byte-identical scenario regeneration (21), the M2S properties P1–P4 (34) and `hybrid-verify` contracts (21; Online Resource 1, Table S6). On `atm`, `microservices`, `hub_and_spoke`, `av` and a network variant of ATM, the simulator’s derivation agrees with the repository’s arc for arc and weight for weight; Rule 7 is exercised only by the network variant and unit tests.

The tests found two real defects. The simulator’s original re-derivation implemented one rule of seven and silently set $I_M$ to zero for every scored component; and the in-memory repository counted a topic twice under Rule 1 when it was reachable both directly and through a library (up to $\Delta w = 0.374$ on `av`). Both are fixed, and the parity tests above now pin the corrected behaviour [P].

**Answer to RQ1.** Executable parity tests keep the derivation rules consistent across the simulator, the two repositories and the generated counterpart’s plan; they found and now guard against two silent defects. They give evidence of consistency on the tested scenarios, not a proof.

### 6.2 RQ2: Calibration identifiability, recovery and drift

**Identifiability.** Table 5 shows that on the synthetic ATM scenario calibration recovers topic rates to within 3%, application service means and CVs to within 1%, and observable trigger policies with 100% accuracy, while staleness windows and periodic burstiness are not identifiable [P]. On Study 1’s unperturbed counterparts, S2 already had zero delivery error in 7 of 8 scenarios, so calibration had nothing to correct (H5 not significant) [S1].

**Recovery under misspecification.** We perturbed the counterpart’s plan ($+50\%/-35\%$ on 40% of topic rates and $2\times$ service time on the busiest host), calibrated $I_{\mathrm{dyn}}$ on one run and evaluated on a disjoint run. On three Docker counterparts [P], batch calibration cut median delivery error by 77% on `tiny_system` ($0.277 \to 0.064$), 96% on `atm` ($0.053 \to 0.002$) and 87% on `autoware_ros2` ($0.284 \to 0.036$), and p50/p95 latency error by 10–63%; three rolling EMA windows lowered delivery error monotonically on all three (Online Resource 1, Table S8). In Study 2 [S2], S3 had lower delivery error than S2 on all 14 topologies (median $0.082 \to 0.018$; H2.3). Because the perturbation acts on rates and service times—rows of Table 6 that the counterpart reproduces by construction—these results show that the calibrator recovers known parameter shifts through real middleware, with DDS and scheduling jitter as the only independent ingredient. They are evidence that S2M works as a parameter-recovery round trip, not independent fidelity evidence.

**Drift detection.** At the declared tolerances, `detect_drift` (i.e. $\neg\mathrm{Cons}$) flagged every perturbed run but also every unperturbed baseline (FP rate 1.00 on three scenarios) [P], so as configured it does not discriminate. A post-hoc split by metric family over 43 unperturbed and 17 perturbed runs [PH] shows why: the delivery-family conditions (topic rate, delivery rate, deadline misses) flag 12% of unperturbed runs (all five in one scenario, `iot_smart_city`) and 100% of perturbed runs, while the latency conditions flag 100% of both. On a single-machine counterpart, p50 latency error routinely exceeds the 25% tolerance even without drift (7 of 13 Study 2 topologies under S2), so latency tolerances must be derived from measured counterpart noise before drift detection can be used. Under a behavioural shift (*periodic* $\to$ *all-of*), the residual diagnostic correctly inferred *all-of* on two of three topologies and *any-of* on `atm` [P].

**Answer to RQ2.** Rates, service times and observable trigger policies are recoverable; staleness windows and periodic burstiness are not. Calibration recovers injected parameter shifts on every topology tested, which validates the S2M round trip rather than the simulator’s fidelity. Drift detection does not work at the declared latency tolerances.

### 6.3 RQ3: Agreement and divergence on independent behaviour

**Smoke test and a middleware divergence [P].** On `tiny_system` in Docker (4 containers, 1 Hz; Online Resource 1, Table S7), fault-free, host-crash and broker-failover runs agreed on stalled readers ($J = 1.0$) and on DDS `liveliness_alive_count` for all 15 readers, with per-reader delivery within 5.9%. In a 10 s switch-crash partition on a two-host chain, deliveries stopped within 0.2 s as simulated, but resumed about 6 s after the partition healed, whereas $I_{\mathrm{dyn}}$ reconnects instantly: with partitions longer than the 1 s liveliness lease we configured, Cyclone DDS expires the remote participants and must rediscover them. This is documented DDS discovery behaviour that $I_{\mathrm{dyn}}$ omits, observed once on one topology and one lease setting; the multi-scenario measurement registered for Study 2 was not executed (Table 7), and $I_{\mathrm{dyn}}$ has not yet been extended to model it.

**Steady-state latency [S1, S2].** Modelling per-host processing stations (S2) lowered p50 latency error relative to S0 on 11 of 13 full-rate topologies in Study 2 (median $0.376 \to 0.258$; HL $+0.135$ [$+0.071$, $+0.225$]; H2.1), consistent with Study 1’s descriptive $0.41 \to 0.25$. This is the clearest independent result, but it is an improvement, not attainment: under S2, 7 of 13 topologies remain above the 25% p50 tolerance and two (`iot_smart_city`, `healthcare`) became slightly worse; p95 error is within the 35% tolerance on all 13.

**Publisher crashes [S1].** Study 1’s primary contrast was inconclusive (HL $+0.014$ [$-0.002$, $+0.094$]; 25/256 for both superiority and equivalence): all arms and the closed-form reference R sat at the counterpart’s noise ceiling (median $\rho \approx 0.92$ vs. a leave-one-repetition-out ceiling of 0.93). Under open-loop behaviour a publisher crash removes only its direct readers’ deliveries, which R computes from the shared plan; the contrast therefore exercised shared construction, not independent behaviour.

**Infrastructure crashes against a structural reference [S1, S2, PH].** In Study 2, S2 ranked broker and host crash impact at median $\rho = 0.979$ (range 0.916–1.000) and matched observed stall sets exactly ($J = 1.000$) on all 14 topologies (H2.2a/b). To test whether this agreement needs the simulator, we compare it with a closed-form reference R$_{\mathrm{infra}}$ computed from the deployment plan alone: a crash stalls exactly the publishing components it removes (a host’s single-hosted residents) and loses their deliveries plus those of topics routed only by failed brokers. Study 2 did not store per-target observations, so the observed comparison uses Study 1’s eight scenarios (Table 8). There, R$_{\mathrm{infra}}$ ranks infrastructure impact as well as S2 (median $\rho$ 0.993 vs. 0.984; at least as high in 6 of 8) and matches observed stall sets at least as well (median $J$ 1.000 vs. 0.939). No broker crash stalled any reader in any scenario (42 broker targets), so broker stall agreement is agreement on the empty set. On Study 2’s 14 topologies, S2 and R$_{\mathrm{infra}}$ agree with each other at median $\rho$ 0.993 and $J$ 0.964 on the simulated side [PH]. We therefore read H2.2 as evidence that the simulator and the counterpart implement the same crash semantics, i.e. consistency of shared construction, not as independent fidelity evidence.

**Table 8** Infrastructure (broker and host) crashes on Study 1’s eight scenarios [S1, PH]: S2 vs. the closed-form structural reference R$_{\mathrm{infra}}$, both scored against the observed counterpart. $J$ uses the current stall rule on both sides; values in parentheses use the rule in force during Study 1

| Scenario          | Targets | Brokers stalling none | $\rho$ S2 | $\rho$ R$_{\mathrm{infra}}$ |        $J$ S2 | $J$ R$_{\mathrm{infra}}$ |
|:------------------|--------:|----------------------:|----------:|----------------------------:|--------------:|-------------------------:|
| `iot_smart_city`  |      37 |                   6/6 |     0.993 |                       0.994 |         0.898 |                    0.965 |
| `healthcare`      |      12 |                   3/3 |     0.972 |                       0.993 | 0.905 (0.282) |                    0.988 |
| `hub_and_spoke`   |      15 |                   2/2 |     0.904 |                       0.921 |         0.933 |                    1.000 |
| `microservices`   |      22 |                   6/6 |     0.995 |                       0.997 |         0.955 |                    1.000 |
| `telecom_ran`     |      29 |                   8/8 |     0.953 |                       0.989 |         0.920 |                    0.982 |
| `realtime_gaming` |      18 |                   5/5 |     0.989 |                       0.993 |         0.944 |                    1.000 |
| `logistics_fleet` |      26 |                   7/7 |     0.997 |                       0.994 |         0.962 |                    1.000 |
| `atm`             |      13 |                   5/5 |     0.978 |                       0.901 |         1.000 |                    1.000 |
| Median            |         |                 42/42 |     0.984 |                       0.993 |         0.939 |                    1.000 |

**Effect of the stall-rule change [PH].** Recomputing Study 1’s observed and simulated stall sets with the rule changed before Study 2’s freeze raises S2’s stall agreement on `healthcare` from 0.28 to 0.90 and leaves the other seven scenarios unchanged (Table 8); the change removed a false stall and did not otherwise alter Study 1’s infrastructure results. Study 2’s $J = 1.000$ also uses a different aggregation: the union of observed stall sets over three repetitions, where Study 1 used the first repetition.

**Grey failure [S2].** For probabilistic omissions ($p = 0.5$ over 10 s) at the three highest fan-out publishers, both S2 and an unscaled crash reference stayed within 0.001–0.028 of the observed impact, and neither was better (HL $+0.0003$ [$-0.0006$, $+0.0021$]; H2.4 not significant): the impacts were too small to discriminate.

**Table 9** Registered hypotheses and outcomes [S1, S2]. “Wins”: topologies where the hypothesis direction held. With $n$ of $n$ wins, the exact Wilcoxon test returns its minimum attainable $p$ ($2^{-14}$ one-sided at $n = 14$), so $p$ adds no information beyond the sign count. “Evidence type” follows Table 6 and §6.3

| Hypothesis                                       | Wins  | Effect: HL [95% CI]              | Decision        | Evidence type       |     |     |     |
|:-------------------------------------------------|:------|:-----------------------------------|:----------------|:--------------------|:----|:----|:----|
| H1: S2 vs. S0, publisher ranking [S1]          | 6/8   | $+0.014$ [$-0.002$, $+0.094$]    | inconclusive    | shared construction |     |     |     |
| H2.1: p50 latency error S0 $-$ S2 [S2]         | 11/13 | $+0.135$ [$+0.071$, $+0.225$]    | better          | independent         |     |     |     |
| H2.2a: infrastructure $\rho - 0.85$ [S2]       | 14/14 | $+0.124$ [$+0.108$, $+0.139$]    | significant     | consistency         |     |     |     |
| H2.2b: infrastructure $J - 0.85$ [S2]          | 14/14 | $+0.150$ [$+0.150$, $+0.150$]    | significant     | consistency         |     |     |     |
| H2.3: delivery error S2 $-$ S3, perturbed [S2] | 14/14 | $+0.096$ [$+0.034$, $+0.182$]    | significant     | parameter recovery  |     |     |     |
| H2.4: omission error vs. crash reference [S2]  | –     | $+0.0003$ [$-0.0006$, $+0.0021$] | not significant | independent         |     |     |     |

**Answer to RQ3.** Against behaviour that is independent of the model, $I_{\mathrm{dyn}}$ improves with host-contention modelling but misses its declared p50 latency tolerance on most topologies, omits DDS participant rediscovery after partitions, and cannot be distinguished from a crash reference on small grey failures. Its agreement on infrastructure crashes and on publisher crashes is matched by closed-form references and reflects shared construction. All counterpart evidence concerns $I_{\mathrm{dyn}}$ only.

### 6.4 RQ4: Cost of the twin’s services and counterpart

Table 10 spans sub-second graph checks to machine-hours of counterpart sweeps. Change gating and the graph simulators fit every commit; $I_{\mathrm{dyn}}$ takes seconds per fault and suits screening. `hybrid-verify` probed 8 of 39 screened candidate faults on `atm` in Docker in 107.4 min (two probe types, three repetitions), about five times fewer counterpart runs than probing all 39; its shortlisted crash ranking agreed with the counterpart ($\rho = 1.000$ over the 5 primary targets) and 5 host-level omissions it could not execute were logged as caveats. Exhaustive counterpart sweeps (Study 2: 17.95 h; Study 1: about 56 h) suit periodic validation only.

**Table 10** Measured cost of twin services and counterpart: [P] except the last row [S1, S2]. Timings are single-machine and indicative of order of magnitude only

| Artefact                                    | Workload                                                                                      | Cost                                                  |
|:--------------------------------------------|:----------------------------------------------------------------------------------------------|:------------------------------------------------------|
| Change gate (analysis + checks)             | ATM scale family, 29 / 74 / 148 / 296 / 444 components                                        | 0.01–1.01 s                                           |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152)                                            | 0.06–0.45 s                                           |
| Queue-flow simulator ($I_{\mathrm{dyn}}$)   | per fault (`atm`/`av`); 5-seed whole corpus                                                   | 1.5–4.3 s (12.7 CPU-h)                                |
| Hybrid verification (in process)            | `tiny_system`: baseline + 17 screened $\times$ 2 seeds + 2 probes                             | 54.2 s                                                |
| Hybrid verification (Docker + DDS)          | `atm`: baseline + 39 screened $\times$ 3 seeds + 8 targets $\times$ 3 reps $\times$ 2 probes  | 107.4 min                                             |
| Counterpart (Docker + DDS)                  | single run; Study 2 (14 scenarios, 853 runs) [S2]; Study 1 (8 scenarios, 2,738 runs) [S1] | $\approx$<!-- -->71 s; 17.95 h; $\approx$<!-- -->56 h |

**Answer to RQ4.** Matching each service to a delivery stage keeps routine verification cheap: graph checks per commit, $I_{\mathrm{dyn}}$ screening per change set, shortlisted counterpart probes at milestones, and exhaustive sweeps only for periodic validation.

---

← [sec5_fidelity](sec5_fidelity.md) | [Index](../draft.md) | [sec7_discussion](sec7_discussion.md) →
