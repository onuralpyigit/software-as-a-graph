# Fidelity Assessment and Registered Studies

Fidelity is among the least operationalised characteristics of digital twins . We operationalise it in three comparison dimensions (§<a href="#sec:dimensions" data-reference-type="ref" data-reference="sec:dimensions">1.1</a>), separate independent runtime evidence from shared construction (§<a href="#sec:independence" data-reference-type="ref" data-reference="sec:independence">1.2</a>), and fix the confirmatory analyses in Study 1 (a registered study), Study 2 (a registered study executed with protocol deviations), and a faithful blinded replication of Study 2’s primary latency hypothesis (§<a href="#sec:protocol" data-reference-type="ref" data-reference="sec:protocol">1.3</a>).

## Fidelity dimensions

Every fidelity report compares one simulated trace ($\\Idyn$) with one observed trace in the shared schema of §<a href="#sec:s2m" data-reference-type="ref" data-reference="sec:s2m">[sec:s2m]</a>; reports are advisory and never gate a build (R6):

-   **Steady state:** per-element relative errors against declared tolerances (5% topic publication rate, 10% reader delivery rate, 25% p50 and 35% p95 latency, 0.05 absolute deadline-miss share; Online Resource 1, Table S4).

-   **Fault response:** the observed impact $\\Iobs(v)$ applies $\\Idyn$’s delivery-loss definition (lost deliveries over surviving readers) to an observed trace. Applied to a simulated trace, the estimator reproduces the engine’s own $\\Idyn$ to within 0.0002 on ATM, so it adds no error of its own. Rankings are compared by Spearman’s *ρ* and per-fault stall sets by Jaccard similarity *J*; a component *stalls* when it published before the fault and stays silent until the end of the run.

-   **Middleware status:** compares the entities with non-zero DDS status counters (liveliness, offered and requested deadline misses, lost, rejected and cache-replaced samples), excluding broker-relay endpoints.

## Independence analysis: what the counterpart can show

Because the counterpart is generated from the same model as the simulators, reporting agreement that holds by construction as fidelity would be circular . Table <a href="#tab:independence" data-reference-type="ref" data-reference="tab:independence">[tab:independence]</a> classifies the parts of the counterpart before any comparison and, in its last column, the hypotheses of §<a href="#sec:protocol" data-reference-type="ref" data-reference="sec:protocol">1.3</a> that each part bears on. A generated counterpart remains useful before deployment because it runs software the simulator does not model—Cyclone DDS discovery and delivery, kernel networking and OS scheduling—and can therefore contradict it, as the post-partition rediscovery delay of §<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a> shows. The strongest conclusion it can support concerns timing, middleware and transport behaviour of an emulated system under declared application behaviour; every `hybrid-verify` report repeats this bound as a machine-readable caveat.

<div class="tabularx">

@Y l Y l@ Counterpart part & Independent? & Consequence & Hypotheses  
DDS delivery, discovery and liveliness; OS scheduling; elapsed time; container kills and network partitions & yes & what fidelity results can speak to & H2.1, H2.1-rep; jitter in H2.3  
Topic rates, mean service times, queue bounds, failover rule, placement & no (same plan) & agreement is not evidence & H2.2a/b, H2.3, H1  
Trigger policies (reactive behaviour) & no (shared function) & reactive simulator vs. reactive counterpart is circular & O-react  
Late-sample handling & no (configured rule) & engine late-drop mode is never treated as truth & –  
Application logic & no (stubs) & no result covers real application behaviour & all  

</div>

## Registered fidelity studies and faithful H2.1 replication

For each study we committed a protocol to the public repository before running any simulator–counterpart comparison (exclusion, rerun and amendment rules and the claim tables are in Online Resource 1, Table S5). The registrations are git commits in our own repository, not entries in an external registry; the frozen protocol files will be archived with a persistent identifier on release. In all studies the unit of analysis is the *scenario* (avoiding pseudo-replication across components or seeds), and a fixed claim table maps each statistical decision to the conclusions it licenses.

Scenarios run at a rate scale *κ* ≤ 1: every topic rate is multiplied by *κ* so that the busiest host stays within the pilot capacity of *B*<sub>*h*</sub> = 3, 033 messages/s, and latency is compared only at *κ* = 1. The simulator configurations ("arms") are **S0**, the published $\\Idyn$ engine; **S2**, S0 plus DDS deadline semantics, per-host processing stations (CPU contention), per-process random streams and replica awareness; and **S3**, S2 calibrated from a disjoint counterpart run. Study 1 also scored an intermediate arm, a reactive arm, a closed-form reference **R** (topic rate × readership of the failed publisher) and a shuffled-label instrument check (Online Resource 1, §S4).

#### Study 1 (registered study, frozen 16 November 2026; *n* = 8).

Of twelve candidate scenarios (eleven generated domains and ATM), nine passed a fault-free capacity gate at *κ* = 1; one more was withdrawn for compute cost by a blinded amendment, leaving *n* = 8. Under periodic open-loop behaviour, the primary hypothesis **H1** tested whether S2 ranks publisher-crash impact better than S0 (one-sided exact Wilcoxon signed-rank test , *α* = 0.05, Hodges–Lehmann (HL) estimate with 95% CI, equivalence by two one-sided tests against *δ* = 0.05), with Holm-corrected secondary tests H2–H5.

#### Study 2 (registered study executed with protocol deviations, frozen 24 November 2026; *n* = 14).

Study 2 was designed after Study 1’s results were known, to test the parts that Study 1 had not isolated. It reuses Study 1’s eight scenarios, restores the withdrawn one, and adds five hand-curated topologies inspired by open-source systems (§<a href="#sec:evaluation" data-reference-type="ref" data-reference="sec:evaluation">[sec:evaluation]</a>); one of these runs at *κ* = 0.74 and is excluded from latency. The primary hypothesis **H2.1** tests whether S2 has lower steady-state p50 latency error than S0 (*n* = 13, one-sided exact Wilcoxon). Four Holm-corrected secondary hypotheses use two-sided tests, as in Study 1’s protocol, so that an effect in the unexpected direction would also be detected: **H2.2a/b**, broker and host crash ranking *ρ* and stall-set *J* against a fixed threshold of 0.85; **H2.3**, delivery error of S2 vs. S3 on a counterpart whose rates and service times were deliberately misspecified; and **H2.4**, error on probabilistic message omission (*p* = 0.5) at the top three publishers vs. an unscaled crash reference. As Table <a href="#tab:independence" data-reference-type="ref" data-reference="tab:independence">[tab:independence]</a> shows, only H2.1 targets an independent row; H2.2 and H2.3 are determined mainly by shared construction, which §<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a> tests against closed-form references.

#### Deviations in Study 2.

Study 2 departed from its registered protocol in four ways (Table <a href="#tab:deviations" data-reference-type="ref" data-reference="tab:deviations">[tab:deviations]</a>). Most seriously, its runner implemented neither the registered validity checks with reruns nor the registered blinding: it ran scenarios in fixed order, archived no per-run traces, and computed each scenario’s simulator–counterpart comparison as soon as that scenario finished, although analysis code and hypotheses were frozen beforehand. Accordingly, we frame Study 2 throughout as a *registered study executed with protocol deviations* and qualify its positive outcomes in Table <a href="#tab:study" data-reference-type="ref" data-reference="tab:study">[tab:study]</a> rather than reporting them as unaffected registered decisions. Separately, its protocol discloses that the stall rule was changed before the freeze, after Study 1’s `healthcare` result had shown a false stall (a slow publisher whose normal gap exceeded the silence window): the silence window now also covers 1.5× each publisher’s largest pre-fault gap. The change was informed by an outcome, so §<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a> reports its effect on Study 1’s data. The study ran all brokers and hosts as fault targets, raising machine time above budget, and omitted three pre-registered descriptive analyses.

#### Faithful H2.1 replication (**H2.1-rep**, frozen 1 December 2026; *n* = 13).

Because H2.1 is the sole positive independent statistical outcome from Study 2, we re-executed it under full protocol fidelity before revising claims (commit `b8143b02`, committed on a clean tree prior to any Docker run). All 13 × 3 = 39 full-rate (*κ* = 1) fault-free runs were globally shuffled in a single seeded random order (`seed=20261201`), interleaving scenarios across wall-clock time. Each run underwent Study 1’s §10 and Amendment 1 validity checks (container liveness for standby-only hosts, non-standby host telemetry completeness, median publication-rate error  ≤ 10%, and 1 Hz peak CPU p95 logging) with up to two deterministic reruns, and every valid run’s raw telemetry was gzip-archived with SHA-256 checksums. Blinding was enforced structurally across two decoupled CLI phases: `sweep` imports no simulator, comparison or statistical modules and prints no accuracy metrics, while `analyze` refuses to execute until `manifest.json` is sealed with all 39 jobs finalized. To remove single-seed simulator variance, the frozen primary analysis aggregates S0 and S2 over Study 1’s five simulator seeds (`42, 123, 456, 789, 2024`), logs single-seed `seed=42` parity as a descriptive check, and evaluates S0 vs. S2 p95 tolerance attainment (closing Study 2’s final skipped descriptive analysis).

<div class="tabularx">

@l Y Y@ Item & Registered & Executed (Study 2) and subsequent closure  
Counterpart runs; machine time & 300–360 runs; 5–7 h & 853 runs (42 latency, 741 infrastructure = 247 targets × 3, 28 calibration, 42 omission); 17.95 h  
Descriptive analyses & multi-scenario partition rediscovery lag; drift TP/FP on H2.3 runs; S0 p95 attainment & not executed during Study 2; subsequently closed via post-hoc + held-out drift (§<a href="#sec:rq2" data-reference-type="ref" data-reference="sec:rq2">[sec:rq2]</a>), multi-scenario partition lag (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>), and S0 vs. S2 p95 attainment in H2.1-rep (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>)  
Trace archiving & as in Study 1 & not done in Study 2 (per-scenario medians only); restored with SHA-256 gzip archives for H2.1-rep  
Run order, validity, blinding & seeded random order; validity checks with up to 2 reruns; no comparison before the sweep ends & fixed order, no validity checks, per-scenario unblinded comparisons in Study 2; all safeguards restored in H2.1-rep (39/39 valid runs, 0 reruns)  

</div>
