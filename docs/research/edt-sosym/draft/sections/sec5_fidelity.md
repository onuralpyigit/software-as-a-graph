## 5. Fidelity Assessment and Registered Studies

Fidelity is among the least operationalised characteristics of digital twins [10, 13]. We operationalise it in three comparison dimensions (§5.1), separate independent runtime evidence from shared construction (§5.2), and fix the confirmatory analyses in two registered studies (§5.3).

### 5.1 Fidelity dimensions

Every fidelity report compares one simulated trace ($I_{\mathrm{dyn}}$) with one observed trace in the shared schema of §4.2; reports are advisory and never gate a build (R6):

-   **Steady state:** per-element relative errors against declared tolerances (5% topic publication rate, 10% reader delivery rate, 25% p50 and 35% p95 latency, 0.05 absolute deadline-miss share; Online Resource 1, Table S4).

-   **Fault response:** the observed impact $I_{\mathrm{obs}}(v)$ applies $I_{\mathrm{dyn}}$’s delivery-loss definition (lost deliveries over surviving readers) to an observed trace. Applied to a simulated trace, the estimator reproduces the engine’s own $I_{\mathrm{dyn}}$ to within 0.0002 on ATM, so it adds no error of its own. Rankings are compared by Spearman’s $\rho$ and per-fault stall sets by Jaccard similarity $J$; a component *stalls* when it published before the fault and stays silent until the end of the run.

-   **Middleware status:** compares the entities with non-zero DDS status counters (liveliness, offered and requested deadline misses, lost, rejected and cache-replaced samples), excluding broker-relay endpoints.

### 5.2 Independence analysis: what the counterpart can show

Because the counterpart is generated from the same model as the simulators, reporting agreement that holds by construction as fidelity would be circular [42]. Table 5 classifies the parts of the counterpart before any comparison and, in its last column, the hypotheses of §5.3 that each part bears on. A generated counterpart remains useful before deployment because it runs software the simulator does not model—Cyclone DDS discovery and delivery, kernel networking and OS scheduling—and can therefore contradict it, as the post-partition rediscovery delay of §6.3 shows. The strongest conclusion it can support concerns timing, middleware and transport behaviour of an emulated system under declared application behaviour; every `hybrid-verify` report repeats this bound as a machine-readable caveat.

**Table 5** Independence analysis of the generated counterpart. Only agreement on the independent row counts as fidelity evidence; the last column names the hypotheses whose outcome each part determines

| Counterpart part                                                                                            | Independent?         | Consequence                                             | Hypotheses           |
|:------------------------------------------------------------------------------------------------------------|:---------------------|:--------------------------------------------------------|:---------------------|
| DDS delivery, discovery and liveliness; OS scheduling; elapsed time; container kills and network partitions | yes                  | what fidelity results can speak to                      | H2.1; jitter in H2.3 |
| Topic rates, mean service times, queue bounds, failover rule, placement                                     | no (same plan)       | agreement is not evidence                               | H2.2a/b, H2.3, H1    |
| Trigger policies (reactive behaviour)                                                                       | no (shared function) | reactive simulator vs. reactive counterpart is circular | O-react              |
| Late-sample handling                                                                                        | no (configured rule) | engine late-drop mode is never treated as truth         | –                    |
| Application logic                                                                                           | no (stubs)           | no result covers real application behaviour             | all                  |

### 5.3 Two registered fidelity studies

For each study we committed a protocol to the public repository before running any simulator–counterpart comparison (exclusion, rerun and amendment rules and the claim tables are in Online Resource 1, Table S5). The registrations are git commits in our own repository, not entries in an external registry; the frozen protocol files will be archived with a persistent identifier on release. In both studies the unit of analysis is the *scenario* (avoiding pseudo-replication across components or seeds), and a fixed claim table maps each statistical decision to the conclusions it licenses.

Scenarios run at a rate scale $\kappa \le 1$: every topic rate is multiplied by $\kappa$ so that the busiest host stays within the pilot capacity of $B_h = 3{,}033$ messages/s, and latency is compared only at $\kappa = 1$. The simulator configurations ("arms") are **S0**, the published $I_{\mathrm{dyn}}$ engine; **S2**, S0 plus DDS deadline semantics, per-host processing stations (CPU contention), per-process random streams and replica awareness; and **S3**, S2 calibrated from a disjoint counterpart run. Study 1 also scored an intermediate arm, a reactive arm, a closed-form reference **R** (topic rate $\times$ readership of the failed publisher) and a shuffled-label instrument check (Online Resource 1, §S4).

**Study 1 (frozen 16 November 2026; $n = 8$).** Of twelve candidate scenarios (eleven generated domains and ATM), nine passed a fault-free capacity gate at $\kappa = 1$; one more was withdrawn for compute cost by a blinded amendment, leaving $n = 8$. Under periodic open-loop behaviour, the primary hypothesis **H1** tested whether S2 ranks publisher-crash impact better than S0 (one-sided exact Wilcoxon signed-rank test [46], $\alpha = 0.05$, Hodges–Lehmann (HL) estimate with 95% CI, equivalence by two one-sided tests against $\delta = 0.05$), with Holm-corrected secondary tests H2–H5.

**Study 2 (frozen 24 November 2026; $n = 14$).** Study 2 was designed after Study 1’s results were known, to test the parts that Study 1 had not isolated. It reuses Study 1’s eight scenarios, restores the withdrawn one, and adds five hand-curated topologies inspired by open-source systems (§6); one of these runs at $\kappa = 0.74$ and is excluded from latency. The primary hypothesis **H2.1** tests whether S2 has lower steady-state p50 latency error than S0 ($n = 13$, one-sided exact Wilcoxon). Four Holm-corrected secondary hypotheses use two-sided tests, as in Study 1’s protocol, so that an effect in the unexpected direction would also be detected: **H2.2a/b**, broker and host crash ranking $\rho$ and stall-set $J$ against a fixed threshold of 0.85; **H2.3**, delivery error of S2 vs. S3 on a counterpart whose rates and service times were deliberately misspecified; and **H2.4**, error on probabilistic message omission ($p = 0.5$) at the top three publishers vs. an unscaled crash reference. As Table 5 shows, only H2.1 targets an independent row; H2.2 and H2.3 are determined mainly by shared construction, which §6.3 tests against closed-form references.

**Deviations.** Study 2 departed from its protocol in four ways (Table 6). Most seriously, its runner implemented neither the registered validity checks with reruns nor the registered blinding: it computed each scenario’s simulator–counterpart comparison as soon as that scenario finished, although analysis code and hypotheses were frozen beforehand. Separately, its protocol discloses that the stall rule was changed before the freeze, after Study 1’s `healthcare` result had shown a false stall (a slow publisher whose normal gap exceeded the silence window): the silence window now also covers $1.5\times$ each publisher’s largest pre-fault gap. The change was informed by an outcome, so §6.3 reports its effect on Study 1’s data. The study ran all brokers and hosts as fault targets, which raised the cost well above the budget. Three pre-registered descriptive analyses were not executed, and per-run traces were not archived, which limits post-hoc analysis to Study 1’s data and Study 2’s simulated side.

**Table 6** Study 2: registered plan vs. execution

| Item                           | Registered                                                                                    | Executed                                                                                                 |
|:-------------------------------|:----------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------|
| Counterpart runs; machine time | 300–360 runs; 5–7 h                                                                           | 853 runs (42 latency, 741 infrastructure = 247 targets $\times$ 3, 28 calibration, 42 omission); 17.95 h |
| Descriptive analyses           | multi-scenario partition rediscovery lag; drift TP/FP on H2.3 runs; S0 p95 attainment         | not executed (drift TP/FP computed post hoc, §6.2)                                                       |
| Trace archiving                | as in Study 1                                                                                 | not done; only per-scenario medians were stored                                                          |
| Run order, validity, blinding  | seeded random order; validity checks with up to 2 reruns; no comparison before the sweep ends | fixed order; no validity checks; comparisons computed per scenario as it finished                        |

---

← [sec4_transformations](sec4_transformations.md) | [Index](../draft.md) | [sec6_evaluation](sec6_evaluation.md) →
