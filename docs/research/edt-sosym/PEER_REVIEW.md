# Referee Report: *Engineering an Architectural Digital Twin for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation, and an Executable Container Testbed*

**Journal:** Software and Systems Modeling (SoSyM), Rolling Theme Section on Engineering Digital Twins (EDTConf journal-first track)
**Reviewed version:** [latex/manuscript.pdf](latex/manuscript.pdf) (20 pp.), with the cited GitHub supplement and the study artefacts in the public repository
**Review date:** 2026-11-30 (internal mock review, written in the role of a SoSyM referee)

---

## 1. Summary

The paper proposes a model-driven way to build an "architectural digital twin" of a publish–subscribe system. One typed graph model is the source of a structural view (used by four failure simulators), a derived dependency view (used by analysis), and an executable Docker + Cyclone DDS emulation that stands in for the physical system. A model-to-system (M2S) generator produces the emulation. A system-to-model (S2M) calibrator turns OpenTelemetry-shaped traces back into simulator parameters. Fidelity is assessed through an "independence analysis" and two studies pre-registered by the authors (n = 8 and n = 14 scenarios). The main contribution claimed is an auditable, bounded engineering method that reaches the "batch digital shadow" level, with fidelity treated as a measured property rather than assumed.

## 2. Overall Impression and Assessment

**Originality.** Moderate to good. Generating the stand-in counterpart from the architecture model, combined with an explicit table of which counterpart behaviours are independent of the model, is new and useful for the EDT community. The parts on their own (container emulation, chaos injection, calibration from logs, multi-view graphs) are known. The novelty lies in putting them together and in the validation discipline.

**Significance.** Potentially high. The paper's point that agreement between a model and a counterpart generated from that same model is mostly circular is one the digital-twin literature needs to hear.

**Methodological soundness.** Mixed. The authors are unusually open about the limits of their evidence: negative results are reported, unidentifiable parameters are disclosed, and the maturity claims are honest. However, (i) the independence analysis is not applied consistently to Study 2's own hypotheses, (ii) the "real-world" subjects and the ATM provenance are overstated, and (iii) the core modelling contribution is not formalised to the level SoSyM expects.

**Suitability for a Q1 modelling journal.** Not yet. In its current form this reads more like a well-validated tooling and experimentation paper than a modelling paper. The metamodel, the dependency rules and the transformations are described in prose and Python-level detail. Their formal content (abstract syntax, well-formedness, transformation specification, consistency relation) is either missing or pushed to a GitHub supplement. The writing is also very dense, and the manuscript does not yet meet several of SoSyM's formal submission requirements (Section 5 below).

---

## 3. Major Comments

### M1. The modelling contribution is under-formalised for SoSyM, and "bidirectional transformation" is a misnomer

- **Metamodel.** Definition 1 gives the metamodel as a set-theoretic tuple. There is no metamodel diagram, no well-formedness constraints (for example, whether a `Topic` must have at least one publisher, or which edge types each pair of vertex types may carry) and no static semantics. The abstract-syntax table (S1) and the QoS mapping (S2) are the paper's modelling core, yet both live only in a GitHub file. They belong in the manuscript.
- **The seven derivation rules.** These are stated in prose only. Please formalise them, for example as graph-transformation rules, Datalog clauses or graph patterns, so that the claim "all dependency consumers apply identical rules" (R2) has a specification to be checked against. At present the "103 CI invariants" are the de facto specification. Tests are not verification: the paper should say what coverage of the rule space they achieve, rather than offering a count as evidence.
- **M2S.** M2S is a hand-written compiler with no correctness criterion. What does it mean for M2S to be correct, for example preservation of QoS semantics or of reachability under faults? How is that argued?
- **S2M is statistical estimation, not a model transformation in the BX sense.** "Bidirectional transformations" (section title, conclusion) invokes a body of theory: consistency relations, well-behavedness (GetPut/PutGet) and synchronisation (Czarnecki et al., ICMT 2009; Stevens, SoSyM 2010; Diskin's delta lenses). None of it is engaged with. The authors should either define a consistency relation between model and trace and discuss well-behavedness, or reframe the contribution as round-trip engineering via generation and calibration.
- **Unresolved Rule 1 divergence.** The remaining Rule 1 divergence (in-memory repository double-counting; 64 pairs on `microservices`, 139 on `av`, Δw up to 0.374) undermines C1, "one model, consistent views". In a paper whose first contribution is semantic consistency, an open disagreement between two implementations of the same rule needs fixing or a principled justification. Calling it "documented debt" is not enough.
- **Aggregation semantics.** Eq. (1) uses a probabilistic union over topics, which assumes topic failures are independent; that assumption is not stated. It then uses a max-lift for hosts. Why do the two levels use different semantics?

### M2. The digital-twin framing needs firmer conceptual grounding

The "physical counterpart" is generated from the model itself. Kritzinger et al.'s *shadow* and *twin* levels presuppose a physical object that exists independently and supplies data to the model. The new "generated counterpart" rung in Table 2 is introduced without support from the literature. The system as built never connects to a deployed system: continuous ingestion, topology-drift repair and actuation (R7) are design only.

This is closer to model-based V&V with an emulator in the loop (comparable to software-in-the-loop testing or virtual commissioning) than to a twin. The authors already cite Grieves & Vickers (2017), whose distinction between Digital Twin *Prototype*, *Instance* and *Aggregate* fits this work naturally: what is built is a pre-deployment DTP. Please reposition using that vocabulary (and ISO 23247), and temper the title and abstract accordingly.

### M3. The independence analysis, the paper's best idea, is not applied to Study 2's own hypotheses

Table 4 says that agreement on topic rates, service times, queue bounds, failover rules and placement "is not evidence". Yet:

- **H2.3 (perturbed calibration).** The perturbation acts on topic rates and service times, which Table 4 marks "no (same plan)". The counterpart's publisher threads emit at the perturbed rates by construction, and the calibrator reads them back. The only independent ingredient is DDS/OS jitter. A 14/14 improvement is therefore expected by construction, and the confirmatory p-value adds little. At minimum, report a trivial estimator as a baseline (message count divided by duration) and state that H2.3 is a parameter-recovery round trip, not fidelity evidence.
- **H2.2a/b (infrastructure crash ranking and stall sets).** Which readers stall when a host or broker dies is set by placement, routing and the failover rule, all of which are dependent rows. J = 1.000 on 14/14, with an HL interval of [+0.150, +0.150] (zero spread), is the signature of agreement by construction. Study 1's own lesson, stated in the Conclusion, is that "order-k references are required alongside any simulator". Study 2 does not apply it: H2.2 is tested against a fixed 0.85 threshold, which is not justified, instead of against a closed-form reachability reference. Please add that reference arm, or reclassify H2.2 as a consistency check rather than fidelity evidence.
- **H2.1 (p50 latency).** This is the only clearly independent confirmatory result. However, even after the improvement, the median p50 error (0.258) exceeds the authors' own 25% p50 tolerance (§5.1). By the per-scenario table, 7 of 13 scenarios stay above 0.25 under S2, and two (`iot_smart_city`, `healthcare`) get slightly worse. "Better than S0" is not "faithful", and the paper should say plainly that the twin misses its declared latency tolerance on most scenarios.
- **The ≈6 s rediscovery gap.** This is the most interesting independent finding, but it rests on n = 1, a two-host chain and an author-chosen 1 s lease. The Study 2 pre-registration ([PREREGISTRATION_V2.md](../fidelity/PREREGISTRATION_V2.md), "Descriptive Analyses") commits to measuring this lag across 13+ topologies; that analysis appears in neither the paper nor [RESULTS_V2.md](../fidelity/RESULTS_V2.md). Also, "invisible to any self-consistent simulator" overstates the case. Participant expiry and rediscovery is documented DDS discovery behaviour that a simulator could model. What the result shows is that I_dyn omits a known mechanism. Was I_dyn then updated? A twin paper should close that loop.

### M4. Pre-registration and confirmatory status

- **Study 2 was designed after Study 1's results and the [P] perturbation results.** It reuses 8 of its 14 scenarios, and its "confirmed" effects reproduce numbers already observed descriptively: broker/host ρ = 0.98 in Study 1 versus 0.979 in Study 2; 77–96% calibration gains in [P]. This is confirmation of known descriptive findings on an overlapping, largely deterministic data-generating process, not independent confirmation. Say so explicitly.
- **Pre-freeze code fix.** The `stalled_in_trace` fix made before the freeze was motivated by a Study 1 outcome (`healthcare` A4). That is legitimate but outcome-informed. Report the sensitivity of H2.2b under the old rule.
- **Undisclosed deviations.** The pre-registration budgets about 5–7 h and 300–360 runs; the actual study took about 18 h and about 853 runs. The pre-registered descriptive analyses (multi-scenario partition lag; drift TP/FP on the H2.3 runs) are missing. Every deviation needs a deviation table.
- **Registration venue.** Commits in the authors' own repository are not an external, tamper-evident registry. Deposit the frozen protocols with OSF or Zenodo (with a DOI).
- **What the p-values mean.** The scenarios are not a sample from any defined population: 11 come from the authors' own generator templates, and the "real-world" ones are hand-authored (see M5). With 14/14 in the same direction, p = 0.00049 is simply the minimum attainable exact-Wilcoxon value after Holm, so it carries no information beyond the sign count. Lead with sign counts and effect sizes, and drop the p-values from the abstract.
- **Test sidedness.** Directional threshold hypotheses (H2.2a/b) are evaluated with two-sided Holm tests, while H2.1 is one-sided. Justify this.
- **Study 1.** A primary hypothesis whose arms are, "in hindsight… likely by design", indistinguishable is a design-validity failure, not just an "inconclusive" result. Present it as such, and consider shrinking Study 1 to a short paragraph with its details in the supplement. Its notation (arms S0–S4, R and N; O-open and O-react; κ; C_s; B_h; amendments) takes up a lot of space without supporting the main contribution.

### M5. "Real-world OSS topologies" and the ATM provenance are overstated

In the public repository, the five "real-world OSS topologies" are hand-authored in [`saag/adapters/realworld_adapter.py`](../../../saag/adapters/realworld_adapter.py). Component and topic names are borrowed from the projects, but rates, QoS, deadlines, host placement (for example AWS `c6i.8xlarge` nodes) and brokers are chosen by the authors. For TrainTicket, Spring Eureka is modelled as an "HTTP-Discovery" broker. TrainTicket and Online Boutique (`cloud_microservices`) are predominantly synchronous request–response systems, and they are mapped onto pub–sub topics without a documented method. Autoware runs on brokerless DDS but is modelled with three "brokers".

These subjects must be relabelled (for example "OSS-inspired hand-curated models") and their construction procedure described. Better still, replace them with topologies extracted from the running systems, for example by introspecting Autoware's ROS 2 graph.

Similarly, §3.1 grounds the requirements in "an industrial ATM programme" with a 112-requirement baseline, but the 74-component `atm` scenario is generator output ([`scenario_10_atm_system.yaml`](../../../data/scenarios/scenario_10_atm_system.yaml), seed 42) from a domain template. State that it is synthetic. Either provide a traceability table from the requirements to R1–R7, or remove the industrial claim, since it cannot be verified and contributes no evidence.

### M6. External validity of the counterpart

All containers run on one machine over one Linux bridge. There is no propagation delay, no physical NIC and no cross-host clock behaviour, and faults are limited to `tc` ingress drops. Python stubs (with CPU burn) stand in for C++ ROS 2 nodes. The "independent" rows for OS scheduling and real elapsed time are therefore properties of the *testbed*, not of any target deployment. Agreement with the counterpart does not transfer to production latency behaviour.

For a paper whose title promises a digital twin, an evaluation on at least one multi-host deployment, or against an independently written DDS/ROS 2 application, is the central missing evidence, not optional future work. Lessons L1–L6 also claim to "generalise broadly across… Kafka, MQTT, service meshes", none of which were built. Remove or qualify that claim.

### M7. The drift evaluation is a negative result presented as a design insight

`detect_drift` has a false-positive rate of 1.00 on unperturbed baselines. With FP = 1.00, the TP = 1.00 figure is meaningless: as configured, the detector does not work. The text recasts this as "delivery and latency drift require separate thresholds". Report it as a failed detector. Downgrade Table 2's "batch drift detection… built" accordingly, or re-run it with separate thresholds and evaluate those on held-out data. The evaluation is also small (3 topologies, 3 repetitions, 40 s runs).

### M8. Related-work gaps and a self-scored comparison table

- **Missing literature:**
  - Bidirectional-transformation theory (see M1).
  - Model-driven performance prediction for event-based communication, notably Rathfelder et al. (SoSyM 2014) on event-based communication in Palladio, which is very close to this work's scope.
  - The UML/MARTE and DDS profiles.
  - Model-driven robotics/ROS work beyond ROSDiscover (e.g., HAROS, RobMoSys).
  - EDT case-study literature (e.g., the Incubator DT by Feng et al.).
  - Validation of network emulators' fidelity.
- **Kennedy & O'Hagan.** The paper cites this work but uses no discrepancy model. Either use one or drop the implied connection.
- **Table 1.** The comparison dimensions are the paper's own contributions, so "this work" scores ● on every column by construction. Use the dimensions of an external framework instead (for example, the classification scheme of Lehner et al.'s 2025 mapping study).

*(Citations suggested in this section are from reviewer memory; verify bibliographic details before adding them.)*

### M9. Writing and presentation

- **Density.** Nearly every sentence carries several numbers, provenance tags, commit hashes or code identifiers. The core message gets lost.
- **Repetition.** The boundary sentence about fidelity limited to "middleware, timing and transport behaviour under declared application behaviour" appears about six times, and "103 CI invariants" about five times.
- **Self-overlap disclosures.** The 8-gram overlap percentages in the Introduction belong in the cover letter.
- **Unsupported lessons.** Several lessons are assertions rather than findings. For example, L2's "cheapest early, most expensive to retrofit" has no supporting evidence in the paper.
- **Undeclared RQs.** RQ1–RQ4 are said to follow "the order of §1", but §1 never states them.

---

## 4. Minor Comments

1. **Definition 1.**
   - Why do weights have a lower bound of 0.01?
   - In a *multigraph*, the edge weight function is ambiguous for parallel edges.
   - Writing τ_E(E_d) = {DEPENDS_ON} uses image-of-a-set notation loosely.
   - Rule 6 ("brokers… share fate"): is the derived edge symmetric, and how are the resulting cycles handled?
2. **Rule 7** fires only when the topology declares `NetworkDevice`s. State whether any study scenario declares them. If none does, Rule 7 is untested in the evaluation.
3. **κ** ("rate-scaling κ ≥ 0.2 from pilot limit B_h") is introduced without a definition a reader can follow.
4. "I_obs… matching engine I_dyn within 0.0002 on ATM" (§5.1) is unclear. What is being compared with what?
5. The **ISO/IEC 25019 "health" indices** come with no explanation of how entity states map to quality-in-use characteristics. Explain or remove.
6. **"≈3,600 destructive runs across 14 topologies" (§5.2)** appears to add Study 1 (8 topologies) and Study 2 (14) together. Make the arithmetic explicit.
7. The **"4–6× speedup over exhaustive sweeps"** (RQ4) does not name the exhaustive baseline it is measured against.
8. **R6** says fidelity is reported "without gating builds", while the change-gating service blocks builds. Clarify how the two relate.
9. The **Table 5 caption** says the Holm tests are two-sided, but the hypotheses are stated directionally (see M4).
10. **Fig. 1:** the TikZ arrows S2M → Calibrated → Simulators are labelled only "I_dyn". Name the parameter flow.
11. **Bibliography:** the key `team2020simpy` has year 2023, and DOIs are missing throughout.

---

## 5. Compliance with SoSyM Submission Guidelines

Checked against the live Springer guidelines page for journal 10270 (<https://link.springer.com/journal/10270/submission-guidelines>), read on 2026-11-30:

| Requirement | Status |
|---|---|
| Abstract of 150–250 words, with no undefined abbreviations | **Non-compliant.** About 420 words. Undefined in the abstract: HL, CI, OSS, EMA, p50, ρ, J, ATM, ROS |
| Numbered citations in square brackets | **Non-compliant.** Uses author–year (`natbib`, `plainnat`) |
| Reference list may contain only published or accepted works | **Non-compliant.** `yigit2026jss` (under review) is in `refs.bib`; mention it in the text only |
| "Statements and Declarations" section: Funding and Competing Interests are mandatory, and submissions without them are returned as incomplete | **Non-compliant.** Both are commented out; Author Contributions is a placeholder |
| Data availability statement, with a persistent identifier encouraged | **Incomplete.** Release tag and Zenodo DOI are still `[TBD]`, rendered in red |
| Title page: affiliation, corresponding author's email, ORCID | **Placeholders.** `[INSTITUTION]`, `[CORRESPONDING-AUTHOR-EMAIL]`, ORCIDs |
| Springer Nature LaTeX template (`[iicol]` recommended) | Not used (`article` class); acceptable for review, but must be switched |
| Figures must not rely on colour; captions should not refer to colour | **Non-compliant.** Fig. 1's caption is "Blue… Orange… Green…" |
| Supplementary material cited as "Online Resource n" and archived | Cited instead as a GitHub `SUPPLEMENT.md` |
| Generative (non-copy-editing) LLM use documented in the Methods | No statement. Add one if applicable |
| No more than three heading levels; abbreviations defined at first use | Headings OK; abbreviation discipline weak (see M9) |

---

## 6. Recommendation: **Major Revision**

**Justification.** The work is substantial, honestly reported and relevant to the EDTConf theme. The independence table and the disclosure of unidentifiable parameters are contributions the community should see. But in its present form:

- (a) the central modelling artefacts (metamodel, rules, transformations, consistency relation) are not formalised to SoSyM's standard (M1);
- (b) the headline confirmatory results in Study 2 largely measure agreement that the authors' own independence analysis classifies as non-evidential, and no closed-form reference is included (M3, M4);
- (c) "real-world" subjects and an industrial ATM provenance are claimed for what are author-constructed models (M5);
- (d) the twin framing outruns a system that never touches a deployed counterpart (M2, M6);
- (e) the manuscript fails several mandatory formatting and declaration requirements (Section 5).

None of these is necessarily fatal. Addressing M1, M3, M5 and the compliance items, reframing per M2, and cutting the text by roughly a third could make this a strong theme-section paper. If the revision cannot add an order-k reference arm for H2.2 and an honest relabelling of the OSS subjects, I would lean towards rejection on resubmission.

---

## Appendix: Repository checks behind this review

These claims were checked against the repository rather than taken from the manuscript:

- **The OSS topologies are hand-written.** They are authored in [`saag/adapters/realworld_adapter.py`](../../../saag/adapters/realworld_adapter.py). Their scenario YAMLs (`data/scenarios/scenario_1[1-5]_realworld_*.yaml`) are only 10 lines each (seed plus counts).
- **The ATM scenario is generator output** (seed 42), produced from [`scenario_10_atm_system.yaml`](../../../data/scenarios/scenario_10_atm_system.yaml).
- **The pre-registered partition analysis is missing.** [PREREGISTRATION_V2.md](../fidelity/PREREGISTRATION_V2.md) promises a multi-scenario partition-lag analysis that [RESULTS_V2.md](../fidelity/RESULTS_V2.md) does not report.
- **Run count and runtime differ from the plan:** about 18 h and 853 runs, against the planned 5–7 h and 300–360 runs.
- **Most S2 p50 errors are above the paper's own 25% tolerance:** 7 of 13 scenarios (`RESULTS_V2.md` §1).
- **The reported p-values are consistent with the sign counts.** For example, 25/256 for H1, 5/8192 for H2.1, and 2⁻¹⁴ × 2 × 4 ≈ 0.00049 for the Holm-adjusted results.
- **The abstract is about 420 words** (counted from [draft/sections/abstract.md](draft/sections/abstract.md)).

**The fixes most likely to change a reviewer's verdict:** add a closed-form reachability reference arm for H2.2, and relabel the OSS subjects.
