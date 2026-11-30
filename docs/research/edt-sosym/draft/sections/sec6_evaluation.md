# Evaluation

We answer RQ1–RQ4 of §<a href="#sec:intro" data-reference-type="ref" data-reference="sec:intro">[sec:intro]</a>. Each number carries a provenance tag: **\[P\]** (prototype runs, regenerable from committed artefacts), **\[S1\]** or **\[S2\]** (the registered studies), **\[PH\]** (post-hoc analyses of saved study artefacts; Online Resource 1, Tables S11–S12), or **\[F\]** (post-Study-2 follow-up Docker evaluations added during revision to close specific review gaps; Tables S13–S15).

#### Subjects.

All subjects are architecture models in our byte-reproducible corpus : a synthetic 74-component ATM scenario, a two-tier network variant with four <span class="sans-serif">NetworkDevice</span> switches/routers (`atm_two_tier`), and a five-member ATM scale family (29–444 components), all generated from ATM templates; eleven scenarios generated from other domain templates; two pilots excluded from the studies (`tiny_system`: 4 hosts, 12 applications, 2 brokers; and an integration-hub pilot); five hand-curated topologies inspired by open-source systems (Autoware.universe, EdgeX Foundry, Home Assistant, Train-Ticket and a cloud microservices benchmark; 22–41 applications, 6–8 hosts); and one independently authored four-container Cyclone DDS robotics pipeline (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">1.3</a>) that imports no SaG code. For the five open-source-inspired topologies, component and topic names follow the projects’ documentation, while rates, QoS, placement and brokers were chosen by us and request–response interactions were mapped to topics; they are not extracted from the running systems.

## RQ1: Consistency across twin artefacts

Consistency is *tested*, not verified: 116 executable tests run in continuous integration \[P\]. They cover WF1 edge-typing and WF2 identity enforcement across all 49 committed scenario and network JSON files (40,164 structural edges) plus negative malformed-graph checks (9 tests), rule-by-rule <span class="smallcaps">depends\_on</span> parity between the simulator’s re-derivation and the repository (15 tests, at least one per rule), in-memory vs. graph-database repository parity (3), the absence of derived-edge reads in simulation code (1), separation of the labelling and validation simulators (8), byte-identical scenario regeneration (21), the M2S properties P1–P4 (34), `hybrid-verify` contracts (21), and the post-Study-2 rediscovery-lag and noise-calibrated drift contracts (4; Online Resource 1, Table S6). On `atm`, `microservices`, `hub_and_spoke`, `av` and `atm_two_tier`, the simulator’s derivation agrees with the repository’s arc for arc and weight for weight; Rule 7 is exercised by unit tests and by the `atm_two_tier` switch-crash evaluation (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">1.3</a>).

The tests found two real defects. The simulator’s original re-derivation implemented one rule of seven and silently set *I*<sub>*M*</sub> to zero for every scored component; and the in-memory repository counted a topic twice under Rule 1 when it was reachable both directly and through a library (up to *Δ**w* = 0.374 on `av`). Both are fixed, and the parity tests above now pin the corrected behaviour \[P\].

**Answer to RQ1.** Import-time well-formedness checks (WF1–WF2) and executable parity tests keep the metamodel and derivation rules consistent across the simulator, the two repositories and the generated counterpart’s plan; they found and now guard against two silent defects. They give evidence of consistency on the tested scenarios, not a proof.

## RQ2: Calibration identifiability, recovery and drift

#### Identifiability.

Table <a href="#tab:identifiability" data-reference-type="ref" data-reference="tab:identifiability">[tab:identifiability]</a> shows that on the synthetic ATM scenario calibration recovers topic rates to within 3%, application service means and CVs to within 1%, and observable trigger policies with 100% accuracy, while staleness windows and periodic burstiness are not identifiable \[P\]. On Study 1’s unperturbed counterparts, S2 already had zero delivery error in 7 of 8 scenarios, so calibration had nothing to correct (H5 not significant) \[S1\].

#### Recovery under misspecification.

We perturbed the counterpart’s plan ( + 50%/ − 35% on 40% of topic rates and 2× service time on the busiest host), calibrated *I*<sub>*d**y**n*</sub> on one run and evaluated on a disjoint run. On three Docker counterparts \[P\], batch calibration cut median delivery error by 77% on `tiny_system` (0.277 → 0.064), 96% on `atm` (0.053 → 0.002) and 87% on `autoware_ros2` (0.284 → 0.036), and p50/p95 latency error by 10–63%; three rolling EMA windows lowered delivery error monotonically on all three (Online Resource 1, Table S8). In Study 2 \[S2\], S3 had lower delivery error than S2 on all 14 topologies (median 0.082 → 0.018; H2.3). Because the perturbation acts on rates and service times—rows of Table <a href="#tab:independence" data-reference-type="ref" data-reference="tab:independence">[tab:independence]</a> that the counterpart reproduces by construction—these results show that the calibrator recovers known parameter shifts through real middleware, with DDS and scheduling jitter as the only independent ingredient. They are evidence that S2M works as a parameter-recovery round trip, not independent fidelity evidence.

#### Drift detection \[P, PH, F\].

At the declared tolerances, `detect_drift` (i.e. ¬*C**o**n**s*) flagged every perturbed run but also every unperturbed baseline (FP rate 1.00 on three scenarios) \[P\], so as configured it does not discriminate. A post-hoc split by metric family over 43 unperturbed and 17 perturbed runs \[PH\] shows why: the delivery-family conditions (topic rate, delivery rate, deadline misses) flag 12% of unperturbed runs (all five in one scenario, `iot_smart_city`) and 100% of perturbed runs, while the latency conditions flag 100% of both, because single-machine p50 latency error routinely exceeds the 25% tolerance even without drift (7 of 13 Study 2 topologies under S2).

To test whether baseline-calibrated tolerances fix the detector without overfitting, we ran a strict out-of-sample follow-up \[F\] (Online Resource 1, Table S14). Using `calibrate_tolerances` (1.25× the 85th percentile of nominal baseline error, floored at declared defaults) dropped held-out false positives from 100% to **0% (0/28)** while retaining **100% recall (24/24)**: across Study 1’s eight scenarios (calibrated on reps 0–2, tested on held-out reps 3–4 and Study 2 perturbed traces), FP fell from 16/16 to 0/16 with 8/8 TP; across four fresh Docker topologies (`tiny_system`, `atm`, `autoware_ros2`, `edgex`; calibrated on 3 nominal baselines), FP fell from 12/12 to 0/12 while detecting 8/8 rate+service shifts and **8/8 latency-only 3× slowdowns** (zero rate shift, 100% latency-family TP). Under a behavioural shift (*periodic* → *all-of*), the residual diagnostic correctly inferred *all-of* on two of three topologies and *any-of* on `atm` \[P\].

**Answer to RQ2.** Rates, service times and observable trigger policies are recoverable; staleness windows and periodic burstiness are not. Calibration recovers injected parameter shifts on every topology tested, which validates the S2M round trip rather than the simulator’s fidelity. Drift detection fails at the declared latency tolerances (FP 1.00), but noise-calibrated tolerances fitted from nominal baselines eliminate false positives out of sample (0/28) while detecting both rate shifts and latency-only slowdowns (24/24).

## RQ3: Agreement and divergence on independent behaviour

#### Smoke test, multi-scenario partition rediscovery and closed-loop update \[P, F\].

On `tiny_system` in Docker (4 containers, 1 Hz; Online Resource 1, Table S7), fault-free, host-crash and broker-failover runs agreed on stalled readers (*J* = 1.0) and on DDS `liveliness_alive_count` for all 15 readers, with per-reader delivery within 5.9%. An initial 10 s switch-crash partition on a two-host chain exposed a  ≈ 6 s post-heal silence where *I*<sub>*d**y**n*</sub> reconnected instantly \[P\].

To generalise that single observation and close the loop in *I*<sub>*d**y**n*</sub>, we ran a multi-scenario partition evaluation across seven Docker topologies with archived traces \[F\] (10 s `tc` partition isolating the busiest host, plus a 10 s `SW0` switch crash on `atm_two_tier` exercising Rule 7 and <span class="sans-serif">NetworkDevice</span> gating; Online Resource 1, Table S13). The data revealed *two* competing Cyclone DDS mechanisms omitted by *I*<sub>*d**y**n*</sub>: (1) *multi-second peer rediscovery lag* (per-scenario medians 0.21–4.39 s, overall median 0.98 s, per-stream maxima up to 6.63 s on `atm_two_tier` and 5.27–5.67 s on `autoware_ros2`/`edgex`), which extends effective outage past the 10 s cut on high-rate, `BEST_EFFORT`-heavy topologies (12.73 s on `autoware_ros2`, 11.78 s on `edgex`); and (2) *RTPS reliable writer-cache retransmission on heal*, which replays samples buffered during the cut and shortens effective outage below 10 s on `RELIABLE`-dominated topologies (8.90–9.07 s on `homeassistant`/`atm`/`atm_two_tier`, 5.74 s on `tiny_system`, 1.00 s on `healthcare`, and zero net loss on `tiny_system`’s 3 s cut under a 10 s lease). Extending *I*<sub>*d**y**n*</sub> with a single calibrated scalar *τ̂*<sub>*r**e**d**i**s**c*</sub> = 0.59 s (fitted strictly on `tiny_system` and `atm`) improved overall *I*<sub>*d**y**n*</sub> impact error on 3 of 5 held-out topologies (`atm_two_tier` 0.015 → 0.002, `autoware_ros2` 0.019 → 0.011, `edgex` 0.062 → 0.054) and cross-partition loss error on 2 of 5 (median 0.051 → 0.049), while slightly increasing error on retransmission-dominated topologies (`healthcare`, `homeassistant`). Full partition fidelity therefore requires modelling both SPDP participant expiry and RTPS reliable writer retransmission.

#### Steady-state latency \[S1, S2\].

Modelling per-host processing stations (S2) lowered p50 latency error relative to S0 on 11 of 13 full-rate topologies in Study 2 (median 0.376 → 0.258; HL  + 0.135 \[ + 0.071,  + 0.225\]; H2.1), consistent with Study 1’s descriptive 0.41 → 0.25. This is the clearest independent result, but it is an improvement, not attainment: under S2, 7 of 13 topologies remain above the 25% p50 tolerance and two (`iot_smart_city`, `healthcare`) became slightly worse; p95 error is within the 35% tolerance on all 13. Figure <a href="#fig:latency" data-reference-type="ref" data-reference="fig:latency">[fig:latency]</a> shows the change per topology.

![image](../../figures/fig4_latency.png)

**Fig. 4** Steady-state p50 latency error per topology in Study 2 \[S2\], from the published engine S0 (open circle) to S2 with per-host processing stations (filled circle). Dashed line: the declared 25% tolerance; seven of 13 topologies remain above it under S2. <sup>†</sup>Hand-curated topologies inspired by open-source systems. `cloud_microservices` runs at *κ* = 0.74 and is excluded from latency

#### Publisher crashes \[S1\].

Study 1’s primary contrast was inconclusive (HL  + 0.014 \[ − 0.002,  + 0.094\]; 25/256 for both superiority and equivalence): all arms and the closed-form reference R sat at the counterpart’s noise ceiling (median *ρ* ≈ 0.92 vs. a leave-one-repetition-out ceiling of 0.93). Under open-loop behaviour a publisher crash removes only its direct readers’ deliveries, which R computes from the shared plan; the contrast therefore exercised shared construction, not independent behaviour.

#### Infrastructure crashes against a structural reference \[S1, S2, PH\].

In Study 2, S2 ranked broker and host crash impact at median *ρ* = 0.979 (range 0.916–1.000) and matched observed stall sets exactly (*J* = 1.000) on all 14 topologies (H2.2a/b). To test whether this agreement needs the simulator, we compare it with a closed-form reference R<sub>*i**n**f**r**a*</sub> computed from the deployment plan alone: a crash stalls exactly the publishing components it removes (a host’s single-hosted residents) and loses their deliveries plus those of topics routed only by failed brokers. Study 2 did not store per-target observations, so the observed comparison uses Study 1’s eight scenarios (Figure <a href="#fig:infra" data-reference-type="ref" data-reference="fig:infra">[fig:infra]</a>; values in Online Resource 1, Table S11). There, R<sub>*i**n**f**r**a*</sub> ranks infrastructure impact as well as S2 (median *ρ* 0.993 vs. 0.984; at least as high in 6 of 8) and matches observed stall sets at least as well (median *J* 1.000 vs. 0.939). No broker crash stalled any reader in any scenario (42 broker targets), so broker stall agreement is agreement on the empty set. On Study 2’s 14 topologies, S2 and R<sub>*i**n**f**r**a*</sub> agree with each other at median *ρ* 0.993 and *J* 0.964 on the simulated side \[PH\]. We therefore read H2.2 as evidence that the simulator and the counterpart implement the same crash semantics, i.e. consistency of shared construction, not as independent fidelity evidence.

![image](../../figures/fig5_infra.png)

**Fig. 5** Infrastructure (broker and host) crashes on Study 1’s eight scenarios \[S1, PH\]: the simulator S2 (filled circle) and the closed-form structural reference R<sub>*i**n**f**r**a*</sub> computed from the deployment plan alone (open diamond), both scored against the observed counterpart. Left: rank correlation of crash impact; right: stall-set agreement under the current stall rule. The reference matches or exceeds S2 on stall sets in every scenario and on impact ranking in six of eight

#### Effect of the stall-rule change \[PH\].

Recomputing Study 1’s observed and simulated stall sets with the rule changed before Study 2’s freeze raises S2’s stall agreement on `healthcare` from 0.28 to 0.90 and leaves the other seven scenarios unchanged (Online Resource 1, Table S11); the change removed a false stall and did not otherwise alter Study 1’s infrastructure results. Study 2’s *J* = 1.000 also uses a different aggregation: the union of observed stall sets over three repetitions, where Study 1 used the first repetition.

#### Grey failure \[S2\].

For probabilistic omissions (*p* = 0.5 over 10 s) at the three highest fan-out publishers, both S2 and an unscaled crash reference stayed within 0.001–0.028 of the observed impact, and neither was better (HL  + 0.0003 \[ − 0.0006,  + 0.0021\]; H2.4 not significant): the impacts were too small to discriminate.

#### Independent non-stub Cyclone DDS pipeline \[F\].

To test the twin against application code not generated by M2S, we authored a standalone four-container Cyclone DDS robotics pipeline (`sensor` → `perception` → `planner` → `monitor`; four topics at 10–20 Hz; real IDL structs, SHA-256 CPU work instead of sleep, and event-driven fusion callbacks, with zero SaG imports; Online Resource 1, Table S15). Modelling only its architecture and QoS contracts, S2M calibration from one 35 s fault-free trace recovered all four topic rates exactly and measured real sub-2 ms CPU service times (0.47–1.39 ms). On three disjoint steady-state runs, calibration (S2 → S3) cut delivery error from 0.0025 to 0.0000, p50 latency error from 15.30 to 0.50 ( − 97%, still above 25% because DDS/OS floor noise dominates 1–2 ms work), and p95 latency error from 26.82 to 0.186 ( − 99.3%, within the 35% tolerance). Under host crashes (`docker kill` of `H_sensor`, `H_perception` and `H_planner`; 2 reps each), calibrated reactive *I*<sub>*d**y**n*</sub> matched the crash ranking exactly (*ρ* = 1.000, median stall *J* = 1.000), while `H_perception` exposed a real reactive-cascade divergence (`planner` stalled in the independent app but not in *I*<sub>*d**y**n*</sub>, *J* = 0.50, impact error 0.097). Under a 10 s `tc` partition isolating `H_perception`, the independent app showed a 2.91 s rediscovery lag (12.70 s effective outage); transferring the out-of-sample *τ̂*<sub>*r**e**d**i**s**c*</sub> = 0.59 s calibrated on `tiny_system`/`atm` (no refitting) reduced cross-partition loss error from 0.091 to 0.071 (2.72 s to 2.12 s outage error).

<div class="tabularx">

@&gt;p0.27 c &gt;Y l &gt;p0.17@ Hypothesis & Wins & Effect: HL \[95% CI\] & Decision & Evidence type  
H1: S2 vs. S0, publisher ranking \[S1\] & 6/8 &  + 0.014 \[ − 0.002,  + 0.094\] & inconclusive & shared construction  
H2.1: p50 latency error S0 − S2 \[S2\] & 11/13 &  + 0.135 \[ + 0.071,  + 0.225\] & better & independent  
H2.2a: infrastructure *ρ* − 0.85 \[S2\] & 14/14 &  + 0.124 \[ + 0.108,  + 0.139\] & significant & consistency  
H2.2b: infrastructure *J* − 0.85 \[S2\] & 14/14 &  + 0.150 \[ + 0.150,  + 0.150\] & significant & consistency  
H2.3: delivery error S2 − S3, perturbed \[S2\] & 14/14 &  + 0.096 \[ + 0.034,  + 0.182\] & significant & parameter recovery  
H2.4: omission error vs. crash reference \[S2\] & – &  + 0.0003 \[ − 0.0006,  + 0.0021\] & not significant & independent  

</div>

**Answer to RQ3.** Against behaviour that is independent of the model, *I*<sub>*d**y**n*</sub> improves with host-contention modelling (11/13) but misses its declared p50 latency tolerance on 7/13 topologies and cannot be distinguished from a crash reference on small grey failures. Across seven topologies, network partitions expose two omitted Cyclone DDS mechanisms—multi-second rediscovery lag and reliable writer retransmission—which a calibrated scalar delay only partially closes. Against an independently written four-container DDS pipeline, S2M calibration reduces p95 latency error within tolerance (0.186) and ranks crashes accurately (*ρ* = 1.000), while exposing a reactive-cascade discrepancy (*J* = 0.50) and a 2.91 s partition lag. Agreement on Study 1–2 infrastructure and publisher crashes is matched by closed-form references and reflects shared construction. All counterpart evidence concerns *I*<sub>*d**y**n*</sub> only.

## RQ4: Cost of the twin’s services and counterpart

Table <a href="#tab:cost" data-reference-type="ref" data-reference="tab:cost">[tab:cost]</a> spans sub-second graph checks to machine-hours of counterpart sweeps. Change gating and the graph simulators fit every commit; *I*<sub>*d**y**n*</sub> takes seconds per fault and suits screening. `hybrid-verify` probed 8 of 39 screened candidate faults on `atm` in Docker in 107.4 min (two probe types, three repetitions), about five times fewer counterpart runs than probing all 39; its shortlisted crash ranking agreed with the counterpart (*ρ* = 1.000 over the 5 primary targets) and 5 host-level omissions it could not execute were logged as caveats. Exhaustive counterpart sweeps (Study 2: 17.95 h; Study 1: about 56 h) suit periodic validation only.

<div class="tabularx">

@l Y l@ Artefact & Workload & Cost  
Change gate (analysis + checks) & ATM scale family, 29 / 74 / 148 / 296 / 444 components & 0.01–1.01 s  
Graph simulators (*I*<sup>\*</sup>, *I*<sub>*c**o**m**p*</sub>) & 5-seed / exhaustive sweep, `atm` (74) / `av` (152) & 0.06–0.45 s  
Queue-flow simulator (*I*<sub>*d**y**n*</sub>) & per fault (`atm`/`av`); 5-seed whole corpus & 1.5–4.3 s (12.7 CPU-h)  
Hybrid verification (in process) & `tiny_system`: baseline + 17 screened × 2 seeds + 2 probes & 54.2 s  
Hybrid verification (Docker + DDS) & `atm`: baseline + 39 screened × 3 seeds + 8 targets × 3 reps × 2 probes & 107.4 min  
Counterpart (Docker + DDS) & single run; Study 2 (14 scenarios, 853 runs) \[S2\]; Study 1 (8 scenarios, 2,738 runs) \[S1\] & ≈<!-- -->71 s; 17.95 h; ≈<!-- -->56 h  

</div>

**Answer to RQ4.** Matching each service to a delivery stage keeps routine verification cheap: graph checks per commit, *I*<sub>*d**y**n*</sub> screening per change set, shortlisted counterpart probes at milestones, and exhaustive sweeps only for periodic validation.

---

← [sec5_fidelity](sec5_fidelity.md) | [Index](../draft.md) | [sec7_discussion](sec7_discussion.md) →
