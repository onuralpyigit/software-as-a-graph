# Response to the Review

**Manuscript:** *Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Container Counterpart* (formerly *Engineering an Architectural Digital Twin for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation, and an Executable Container Testbed*)
**Review addressed:** [PEER_REVIEW.md](PEER_REVIEW.md) (recommendation: Major Revision)

We thank the reviewer for a careful and demanding report. The main consequence of the review is a change in what the paper claims. We added a closed-form structural reference for infrastructure crashes, as the reviewer asked. It matches the simulator's infrastructure results. We therefore no longer present Study 2's H2.2 as fidelity evidence, and we present H2.3 as a parameter-recovery round trip. The abstract, Section 6 and the conclusion now separate three kinds of result: independent evidence, consistency of shared construction, and parameter recovery.

## Summary of changes

| Area | Change | Where |
|---|---|---|
| Framing | Repositioned as a pre-deployment **digital twin prototype** (Grieves & Vickers' DTP/DTI/DTA); title revised; maturity graded against the generated counterpart only | Title, §1, §2.1, §3.3, Table 3 |
| Formalisation | Metamodel abstract syntax and well-formedness (Fig. 2); the seven rules as graph patterns (Table 2); aggregation assumptions; M2S correctness properties P1–P4; S2M consistency relation (Eq. 1); "bidirectional transformation" replaced by "round-trip engineering" with BX literature | §3.2, §4, Fig. 2 and Fig. 2 |
| Evidence | Post-hoc structural reference for infrastructure crashes (Fig. 5); stall-rule sensitivity; drift detection split by metric family; H2.2 and H2.3 reclassified; latency tolerance miss stated | §6.2–6.3, Fig. 5 and Table 6, Online Resource 1 Tables S11–S12 |
| Registration | Disclosure that registrations are git commits; Study 2 designed after Study 1; deviation table; unexecuted descriptive analyses | §5.3, Table 6 |
| Subjects | "Real-world OSS topologies" relabelled as hand-curated, OSS-inspired models, with their construction; ATM scenario stated as synthetic; industrial programme reduced to one sentence | §3.1, §6 (Subjects), §7.3 |
| Compliance | Numbered citations; unpublished work removed from the reference list; abstract ≤ 250 words with abbreviations defined; Statements and Declarations; Fig. 1 without colour; "Online Resource 1" | Throughout |

All post-hoc numbers come from `reproduce/edt_revision_analyses.py`, which reads the saved study artefacts and needs no new counterpart runs. They are tagged **[PH]** in the paper and are not part of either registration.

---

## Major comments

### M1. Under-formalised modelling contribution; "bidirectional transformation"

- **Metamodel.** Definition 1 is restated with typed edges $E \subseteq V \times V \times \mathcal{T}_E$, which resolves the multigraph ambiguity. The weight floor ($w_{\min} = 0.01$) is justified: it keeps products and harmonic means defined. **Fig. 2** is a new class diagram of the abstract syntax, showing each vertex type's attributes and the source and target types of every structural relation. It replaces the earlier attribute table. §3.2 states two well-formedness constraints. We are explicit that only WF2 (identifiers, edge endpoints) is enforced at import. WF1 (the typing signature) is respected by all 20,741 structural edges in the corpus but has no validator, so it is stated as an assumption (§3.2).
- **Rules.** **Table 2** states Rules 1–7 as graph patterns, each with its derived edge and weight. §3.2 adds the aggregation semantics: the independence assumption behind the probabilistic union, why host-level lifting uses the maximum, and the 2-cycle created by Rule 6.
- **M2S.** §4.1 now states four correctness properties (P1 plan preservation, P2 QoS mapping, P3 fault compilation, P4 in-process behavioural parity). Each is checked by the 34 M2S tests. We do not claim a proof. Fig. 3 was redrawn to match: one band per M2S stage of §4.1, the property checked in each, the broker-to-relay and replica-to-standby emulation, trace links into telemetry, caveats for unsupported faults, and a dotted link showing that the plan and the simulators share the same resolution functions (the source of the dependent rows of Table 5).
- **S2M.** §4 opens by stating that M2S is a one-way generator and S2M a statistical estimator. Neither is a BX lens, and no round-trip laws are claimed (citing Czarnecki et al. 2009 and Stevens 2010). §4.2 defines the consistency relation $\mathrm{Cons}(\theta, \tau)$ (Eq. 1). It is exactly the condition the drift detector negates. The section title is now "Round-Trip Engineering".
- **"103 invariants".** These are now described as *tested, not verified*, with per-rule coverage (§6.1).
- **Rule 1 divergence.** We fixed it before this revision. The simulator's derivation now agrees with the repository arc for arc and weight for weight on `atm`, `microservices`, `hub_and_spoke`, `av` and a network ATM variant (`tests/test_simulation_dependency_derivation.py`, re-run for this revision). §6.1 reports the defect and its fix; the "documented debt" text is removed.

### M2. Digital-twin framing

We adopted the reviewer's suggestion.
- §1 and §2.1 introduce Grieves & Vickers' DTP/DTI/DTA distinction and ISO 23247. The system is positioned as a pre-deployment DTP whose physical role is played by a generated emulation.
- **Table 3** grades only the data flow between the model and that emulation. The twin rung refers to a deployed instance (DTI) and remains "designed".
- The title now says "Digital Twin Prototype" and "Generated Container Counterpart".
- The batch-shadow row is marked "built, partly", because the drift detector does not work at its declared tolerances (see M7).

### M3. Independence analysis applied to the paper's own hypotheses

- **Table 5** has a new column that maps each counterpart part to the hypotheses it determines. §5.3 states that only H2.1 targets an independent row.
- **H2.2.** We computed the requested closed-form reference R_infra from the deployment plan alone [PH]. A crash stalls the publishing components it removes and loses their deliveries plus those of topics routed only by failed brokers. Study 2 stored no per-target observations, so the observed comparison uses Study 1's eight scenarios (Fig. 5):
  - R_infra ranks infrastructure impact as well as S2: median $\rho$ 0.993 vs. 0.984.
  - It matches observed stall sets at least as well: median $J$ 1.000 vs. 0.939.
  - No broker crash stalled any reader (42 broker targets).
  - On Study 2's 14 topologies, S2 and R_infra agree on the simulated side (median $\rho$ 0.993, $J$ 0.964).
  
  H2.2 is therefore reported as consistency of shared construction (§6.3, Table 7, L3). The per-scenario comparison is plotted in a new figure (Fig. 5); the exact values moved to Online Resource 1, Table S11.
- **H2.3.** Reframed as a parameter-recovery round trip through real middleware (§6.2). It is not independent fidelity evidence.
- **H2.1.** §6.3 states that 7 of 13 topologies stay above the 25% p50 tolerance under S2 and that two got slightly worse. A new figure (Fig. 4) shows S0 and S2 per topology against the tolerance line. The abstract and conclusion carry this.
- **Rediscovery gap.** Softened. It is documented DDS behaviour that $I_{\mathrm{dyn}}$ omits, observed once, with a 1 s lease that we chose. The registered multi-scenario measurement was not executed, and $I_{\mathrm{dyn}}$ has not yet been extended (§6.3, Table 6). The sentence "invisible to any self-consistent simulator" was removed.

### M4. Registration and confirmatory status

- §5.3 now states that:
  - the registrations are git commits in our own repository, to be archived with a persistent identifier on release;
  - Study 2 was designed after Study 1's results were known and reuses eight of its scenarios;
  - the stall-rule change was informed by an outcome.
- **Table 6** lists the deviations: 853 runs and 17.95 h against 300–360 runs and 5–7 h planned (741 infrastructure runs from 247 targets × 3); three unexecuted descriptive analyses; no trace archiving. In preparing this response we also found that the Study 2 runner implemented neither the registered validity checks with reruns nor the registered blinding: it computed each scenario's comparison as soon as that scenario finished. The hypotheses and analysis code were frozen before the runs, but we report this as the most serious deviation.
- **Stall-rule sensitivity** [PH, Online Resource 1 Table S11]. Under the changed rule, S2's agreement on Study 1's `healthcare` rises from 0.28 to 0.90; the other seven scenarios are unchanged. We also note that Study 2's $J$ aggregates observed stall sets over three repetitions.
- **Statistics.**
  - Table 7 leads with sign counts and effect sizes. Its caption notes that $n$-of-$n$ wins give the minimum attainable exact Wilcoxon $p$.
  - $p$-values were removed from the abstract.
  - §5.3 explains the sidedness: the registered secondary tests are two-sided by protocol.
  - §7.3 states that the scenarios are not a random sample.
- **Study 1.** Condensed to one paragraph (§5.3), with arm details moved to Online Resource 1. H1 is treated as a design-validity lesson (§6.3, §7.3).

### M5. "Real-world" subjects and ATM provenance

- The five topologies are now described everywhere as "hand-curated topologies inspired by open-source systems". §6 (Subjects) and §7.3 say how they were built: names from project documentation; rates, QoS, placement and brokers chosen by us; request–response interactions mapped to topics. The adapter docstrings in `saag/adapters/realworld_adapter.py` were corrected to match. The generated datasets are unchanged.
- The ATM scenario is described as synthetic, generated from an ATM domain template (§4.2, §6).
- The industrial programme is reduced to one sentence, which says its requirements are not publicly available (§3.1).
- **Not done:** extracting topologies from running systems, for example by ROS 2 graph introspection. It is listed as future work.

### M6. External validity

§7.3 now names the single-host bridge network (no propagation delay, physical network interface or cross-host clocks), the Python stubs, relay-emulated brokers in brokerless DDS, and the fact that Rule 7 is not exercised by any study scenario. §1 states that the counterpart cannot test multi-host production latency. The generalisation claim for Kafka, MQTT and service meshes was removed from the lessons. **Not done:** a multi-host experiment and validation against an independently written DDS/ROS 2 application. These are the first items of future work (§7.3, §8). We agree they are the decisive missing evidence, and the revised claims are bounded accordingly.

### M7. Drift evaluation

Reported as a failure at the declared tolerances (§6.2). A post-hoc split [PH] over 43 unperturbed and 17 perturbed runs shows:
- the delivery-family conditions flag 12% of unperturbed and 100% of perturbed runs;
- the latency conditions flag 100% and 100%.

Latency tolerances must therefore come from measured counterpart noise. We did not re-tune thresholds on these data, to avoid fitting on the evaluation set. The maturity table marks the shadow level as "built, partly" (Table 3, §7.2).

### M8. Related work; self-scored comparison table

- **Added:**
  - Rathfelder et al. (SoSyM 2014): event-based communication in Palladio
  - Czarnecki et al. (ICMT 2009) and Stevens (SoSyM 2010): BX
  - OMG MARTE
  - HAROS (Santos et al., RoSE 2021)
  - Feng et al. (ANNSIM 2021): introduction to digital-twin engineering through an incubator case study. Its arXiv-only case-study report is not cited, because SoSyM lists only published works.
- **Kennedy & O'Hagan.** The connection is now explicit: we fit no discrepancy model (§2.2).
- **Table 1.** The columns have neutral definitions, the caption and text state that we chose them, and this work now receives partial marks for Faults and Fidelity, with footnotes. We did not adopt an external classification scheme, because none we know of covers model-generated counterparts. We acknowledge this as a limitation of the comparison.
- All new bibliographic details were checked against publisher or DOI records.

### M9. Writing and presentation

- **RQ1–RQ4** are stated in §1.
- **Repetition cut.** The repeated boundary sentence now appears once in §5.2, in machine-readable caveats, and in the threats.
- **Overlap percentages** moved to the cover letter. Commit hashes were removed from the prose and kept in the Declarations and Online Resource 1.
- **Lessons L1–L6** were rewritten to claim only what was shown.
- **Study 1 notation** is mostly moved to Online Resource 1.
- **Length:** the manuscript is 23 pages (the previous version was 20). The rule table, the metamodel diagram and the three new figures account for the difference, partly offset by condensing Study 1 and moving the infrastructure table to Online Resource 1.

---

## Minor comments

| # | Comment | Response |
|---|---|---|
| 1 | Definition 1: weight floor, multigraph weights, $\tau_E$ notation, Rule 6 cycles | All addressed in §3.2 (see M1) |
| 2 | Is Rule 7 exercised? | No study scenario declares network devices; stated in §3.2, §6.1 and §7.3 |
| 3 | κ undefined | Defined in §5.3 (topic rates scaled so the busiest host stays within the pilot capacity $B_h$; latency compared only at κ = 1) |
| 4 | Unclear $I_{\mathrm{obs}}$ sentence | Rewritten in §5.1: applied to a simulated trace, the estimator reproduces the engine's $I_{\mathrm{dyn}}$ to within 0.0002 |
| 5 | ISO/IEC 25019 health indices unexplained | Removed from the method; `hybrid-verify` health output is described only as agreement of health states |
| 6 | "≈3,600 runs across 14 topologies" | Removed; Table 6 and Table 8 give the per-study counts |
| 7 | Baseline of the "4–6× speedup" | §6.4: probing 8 of 39 screened candidates needs about five times fewer counterpart runs than probing all 39 |
| 8 | R6 vs. change gating | R6 and §3.3 now say fidelity reports never decide a build; change gating blocks only on newly introduced structural defects |
| 9 | Table 5 caption two-sided vs. directional | The study table (now Table 7) no longer carries this; sidedness is explained in §5.3 |
| 10 | Fig. 1 S2M arrow label | Fig. 1 was redrawn. Two labelled lanes separate the generated counterpart (physical role) from the virtual side. The four simulators are grouped as reading $G_{\mathrm{struct}}$ only, with $I_{\mathrm{dyn}}$ drawn separately: the calibrated profile $\hat\theta$ overrides $I_{\mathrm{dyn}}$ alone (dashed arrow), and only its simulated trace feeds the fidelity report. The figure now also shows drift-triggered re-calibration (dotted), Tier-2 probes of the counterpart by hybrid verification, and section pointers. It prints at full size with 8 pt lettering |
| 11 | `team2020simpy` key/year; DOIs | Key renamed to `simpy2023`; every journal and proceedings entry carries a DOI except the NetDB 2011 Kafka paper, which has none |

---

## SoSyM guideline compliance

| Requirement | Status after revision |
|---|---|
| Abstract 150–250 words, no undefined abbreviations | 245 words, unstructured; DDS defined; no other abbreviations |
| Numbered citations | `natbib` numbers, square brackets, `unsrtnat` |
| Only published or accepted works in references | The JSS manuscript under review was removed from `refs.bib` and is mentioned in the text only |
| Statements and Declarations | Funding (no funding received) and Competing interests enabled; prior work, data and code availability, ethics. **Placeholders remain** for author contributions, generative-AI statement, release tag, archive URL and DOI |
| Title page | **Placeholders remain** for affiliation, e-mail and ORCIDs |
| Springer Nature template | Not used for review; the preamble documents the switch to `\documentclass[iicol,sn-mathphys-num]{sn-jnl}` for production. The template is not installed on our build machine |
| Figures not relying on colour | Figs. 1 and 3 use border styles (double, dashed, thick), Fig. 2 is a grey-scale class diagram, and Figs. 4–5 distinguish series by marker shape (open/filled circle, diamond). Captions describe styles, not colours, and carry no final period. All five fit the text width at about 8 pt sans-serif lettering |
| Online Resource | Cited as "Online Resource 1" with the title, journal and author header the guidelines require |
| LLM disclosure | Placeholder statement in the Declarations for the authors to complete |

---

## Update (Follow-Up Revision Pass: Code & Docker Experiments E1–E3)

In a second revision pass addressing the remaining items originally listed under *"What was not changed"*, we implemented WF1 import enforcement and executed three targeted Docker follow-up evaluations (tagged **`[F]`** in the manuscript, Online Resource 1 Tables S13–S15) while leaving the frozen Study 1 and Study 2 results untouched:

- **WF1 enforced at import (M1):** Added `validate_well_formedness` (`WF1` edge-typing + `WF2` identity) in `saag/core/graph_io.py`, verified by 9 new pytest checks (`tests/test_wf1_typing.py`) across all 49 committed scenario and network JSON files (40,164 structural edges), upgrading CI coverage from 103 to **116** executable checks (Table S6).
- **Industrial ATM provenance removed (§3.1, M5):** Replaced the unverifiable confidential industrial ATM sentence with literature-grounded requirements R1–R7.
- **Multi-scenario partition rediscovery & closed-loop `I_dyn` update (E1, M3, Table S13):** Executed 10 s `tc` partitions across 7 Docker topologies with archived traces (including a 10 s `SW0` switch crash on `atm_two_tier`, exercising Rule 7 and `NetworkDevice` gating), plus a 3 s / 10 s lease check. The experiment exposed *two* competing Cyclone DDS mechanisms omitted by `I_dyn`: multi-second peer rediscovery lag (`0.21–4.39 s` median; pushing effective outage to `11.78–12.73 s` on `edgex`/`autoware_ros2`) and RTPS reliable writer-cache retransmission on heal (shortening effective outage below 10 s on `atm`/`atm_two_tier`/`homeassistant`/`tiny_system`/`healthcare`). Extending `I_dyn` with a single calibrated scalar $\hat\tau_{\mathrm{redisc}} = 0.592\text{ s}$ (fitted strictly on `tiny_system` + `atm`) improved overall `I_dyn` error on 3/5 held-out topologies and cross-loss error on 2/5, establishing that full partition fidelity requires modelling both mechanisms jointly.
- **Out-of-sample noise-calibrated R7 drift detection (E2, M7, Table S14):** Implemented `calibrate_tolerances` ($1.25 \times$ 85th percentile of nominal baseline error, floored at defaults) with delivery/latency family splits in `saag/validation/fidelity.py`. Evaluated strictly out of sample without refitting on the test set: held-out false positives dropped from **100% to 0% (0/28)**—0/16 on held-out Study 1 baselines (calibrated on reps 0–2, tested on reps 3–4) and 0/12 on fresh Docker baselines across 4 topologies—while preserving **100% recall (24/24)** across rate+service shifts (16/16) and latency-only $3\times$ slowdowns with zero rate shift (8/8, 100% latency-family TP).
- **Independent non-stub Cyclone DDS pipeline (E3, M6, Table S15):** Authored a standalone 4-container Cyclone DDS robotics pipeline (`examples/independent_dds_pipeline/`: `sensor`, `perception`, `planner`, `monitor`; real IDL structs, SHA-256 CPU work, event-driven callbacks, zero `saag` imports). S2M calibration recovered all 4 rates exactly and cut p50 error `15.30 → 0.50` and p95 error `26.82 → 0.186` (within 35% tolerance); host crashes ranked identically ($\rho = 1.000$, median stall $J = 1.000$) while exposing a reactive-cascade gap on `H_perception` ($J = 0.50$); and a 10 s `tc` partition showed a `2.91 s` rediscovery lag (outage error cut `2.72 s → 2.12 s` with E1's out-of-sample $\hat\tau$).
- **Table S10 & companion-doc synchronization:** Fixed the mislabeled Omission Err median row in `RESULTS_V2.md` and `SUPPLEMENT.md` Table S10 (`0.011 vs. 0.013` means $\to$ `0.009 vs. 0.011` medians) and synchronized `README.md`, `overview.md`, `outline.md`, `presentation.md`, `cover_letter.md`, and the Markdown mirror (`draft/`).

## What remains future work

- **Multi-host physical network & production-scale C++/ROS 2 or broker-based (Kafka/MQTT) deployment:** All containers still run on one host over a Linux bridge, and E3 is a small 4-container Python+Cyclone DDS pipeline.
- **Joint SPDP-expiry + RTPS reliable-retransmission partition model:** E1 showed that a single scalar rediscovery delay captures only half of Cyclone DDS's post-partition behaviour.
- **Study 2 per-target trace archiving:** Study 2 was left frozen rather than re-run (~18 h); all deviations remain disclosed in Table 6.
- **Submission metadata placeholders:** Author affiliation, e-mail, ORCIDs, Zenodo DOI, release tag, CRediT, and generative-AI statement remain marked `[TBD]` for final author completion.

---

## Update (Second Peer-Review Revision Pass: Addressing M1–M5 & Minor #1–12)

In this comprehensive revision pass, we resolved every major and minor comment raised in the second Q1 *Software and Systems Modeling* (SoSyM) peer review, fixing two real code/validation defects, executing four new experimental studies/ablations, expanding Sections 2–4 for full SoSyM MDE depth and self-containedness, and bringing the submission into compliance with Springer 10270 guidelines:

| Comment | Root Cause & Concrete Resolution | Artefacts / Manuscript Location |
|---|---|---|
| **M1 (H2.1 mechanistic confound)** | Extended `DEPLOYMENT_MODELS` in `saag/simulation/runtime/faults.py` with `"brokers"` (broker stations without `_share_host_cpu()`). Ran a zero-Docker **5-arm ablation** (`S0 → S1 → S1_rng → S2_brokers → S2_full`) on all 39 archived `H2.1-rep` traces, proving broker-relay stations drove 97% of the sleep-stub p50 drop (`HL +0.1453`, $p = 0.00171$; `S2_brokers` `0.2009` vs. `S2_full` `0.2265`, $p = 0.632$) and `S1` drove 13/13 p95 attainment. Executed a **12-run Docker `service_work="cpu"` control** with explicit `cpu_cores=1` caps across 4 topologies: under real CPU contention, `S2_full` beats `S2_brokers` on p95 in 3/4 topologies (`tiny_system` `0.308 → 0.118`, `edgex` `0.801 → 0.661`, `trainticket` `0.972 → 0.889`) and on p50 in the 2 most contended (`edgex` `0.516 → 0.227`, `trainticket` `0.881 → 0.758`), exposing a non-preemptive SimPy vs. Linux CFS residual on moderate load. | `saag/simulation/runtime/faults.py`, `reproduce/h2_1_ablation_and_cpu_control.py`, `results/fidelity_controls_and_audits/h21_ablation_and_cpu.json`; Abstract, §5.2–5.3, §6.3, Table 9, §7.1, §8, Table S21 |
| **M2 (E3 `trigger_policy` bug & $n=3$ $\rho$)** | Fixed `policy_for` in `saag/simulation/runtime/behavior.py` to accept both `trigger` and `trigger_policy` and enforced strict WF3 attribute validation in `saag/core/graph_io.py`. Re-ran Experiment E3: `H_perception` impact error dropped `0.097 → 0.000` (`0.498 vs. 0.498`), all 3 crashes match at $J = 1.0$, calibrated p95 dropped to `0.096` (9.6%), and S2M policy inference (`infer_policies=True`) independently recovered `planner → all_of` from the crash trace. Corrected wording to WaitSet polling + manual JSONL instrumentation, dropped the vacuous $n = 3$ Spearman $\rho = 1.000$ headline, and logged the schema-key defect honestly as a third consistency bug caught under RQ1. | `saag/simulation/runtime/behavior.py`, `saag/core/graph_io.py`, `reproduce/independent_dds_eval.py`, `results/independent_dds_eval/results.json`, `tests/test_wf1_typing.py`; §6.1, §6.3, §7.1, §7.3, Table S15 |
| **M3 (Drift tolerance inflation, $3\times$ confound & pseudoreplication)** | Disclosed exact per-scenario calibrated tolerances (`latency_p50`: `57.0%–104.8%`, median `71.9%`; `latency_p95`: `44.8%–85.8%`, median `65.1%`). Replaced run-level binomial CIs with **deduplicated scenario-level Clopper–Pearson 95% CIs** (`0/11` unique topologies FP `[0.0%, 28.5%]`, `11/11` rate+service TP `[71.5%, 100.0%]`, latency-family TP `5/8` and `3/4` on $2\times$ shifts). Executed a **36-run Docker service-slowdown dose-response sweep** (`1.25×–3.00×`, zero rate shift): pure latency-only detection without delivery collapse activates at `1.25×` ($u=0.81$) on 2/4 topologies (`atm`, `autoware_ros2`) via `latency_p95`, reaches 4/4 latency recall by `1.50×`, and enters 4/4 delivery collapse at `3.00×`. | `reproduce/drift_sensitivity_and_cis.py`, `results/fidelity_controls_and_audits/drift_sensitivity_and_cis.json`; §4.2, §6.2, Table 8, §7.3, Tables S14b & S19 |
| **M4 (MDE depth & self-containedness)** | Expanded Sections 3–4 substantially: tightened import-time validation to **WF1–WF3** (rejecting unrecognized edge/vertex types, stray `DEPENDS_ON`, cyclic `USES`, malformed trigger policies; 132 CI tests total); added `*` multiplicities to Fig. 2; defined weight semantics $w(t)$ and justified all three Table 2 aggregation operators, $U^{\le 3}$, Rule 6 vs. dynamic app contention, static lifting vs. replica failover, and $(h_1,h_2)$-vertex-separator Rule 7; added self-contained definitions of all four simulators ($I^*, I_{\mathrm{comp}}, I_M, I_{\mathrm{dyn}}$ Eq. (1)), closed-form references $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ (Eq. (2)), M2S summary Table 4, S2M estimators, and Eq. (3)–(4) for $s_m$ and zero-denominator handling; clarified R3 and dual-loader fingerprint contract. | `saag/core/graph_io.py`, `sec3_architecture.tex`, `sec4_transformations.tex`, Fig. 2, Tables 2 & 4, Eq. (1)–(4) |
| **M5 (`H2.3-rep` & literature positioning)** | Froze `docs/research/fidelity/PREREGISTRATION_H2_3.md` and executed a **faithful blinded, randomized, validity-checked, SHA-256-archived replication `H2.3-rep`** across all 14 topologies (28/28 valid runs, 0 reruns, 34.9 min), confirming 14/14 wins (`0.0622 → 0.0179`, HL `+0.0775` `[+0.0209, +0.1741]`, $p = 0.000122$). Expanded Section 2 with 8 DOI-verified SoSyM/EDTConf DT engineering, co-simulation, uncertainty, and ROS 2/DDS timing references (`mertens2025dartwin`, `bibow2020mdd`, `gomes2018cosim`, `zhang2019uncertainty`, `casini2019ros2`, `teper2022ros2`, `kronauer2021ros2`, `maruyama2016ros2`) and rebalanced Table 1 with a *Deployed* column. | `docs/research/fidelity/PREREGISTRATION_H2_3.md`, `RESULTS_H2_3.md`, `reproduce/h2_3_faithful_replication.py`, `sec2_background.tex`, Table 1, `refs.bib`, Table S20 |
| **Minor #1–12** | Trimmed Abstract cleanly below 250 words with zero undefined abbreviations or unintroduced `Study 2` references and uniform percentage formatting; removed uncited `iso25019` and listed all 30 authors of `michael2025mde`; updated `sag-software` URL; fixed `SUPPLEMENT.md` table-range typo (`S1–S15` $\to$ `S1–S21`) and deduplicated Table S12 vs. Table 6; eliminated all LaTeX overfull hboxes; retained only the author-deferred title-page and Declarations metadata tokens per author instruction. | `abstract.tex`, `refs.bib`, `SUPPLEMENT.md`, `cover_letter.md`, `manuscript.pdf` |
