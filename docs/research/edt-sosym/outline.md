# Paper Outline: Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems

- **Full Title:** *Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Container Counterpart*
- **Authors:** Ibrahim Onuralp Yigit, Feza Buzluca
- **Target Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins* (EDTConf journal-first track; Theme Section Paper)
- **Manuscript Files:** 8 sections + Declarations, **21 pages** (11pt Times New Roman, 1.5 spacing, PDF 1.5; 5 vector figures, 8 tables, 46 numbered references + Online Resource 1 Tables S1–S18): [manuscript.pdf](latex/manuscript.pdf) | [manuscript.tex](latex/manuscript.tex) | [SUPPLEMENT.md](SUPPLEMENT.md) | [cover_letter.md](cover_letter.md) | [RESULTS.md](../fidelity/RESULTS.md) | [RESULTS_V2.md](../fidelity/RESULTS_V2.md) | [RESULTS_H2_1.md](../fidelity/RESULTS_H2_1.md) | [REVISION_ANALYSES.md](../fidelity/REVISION_ANALYSES.md)

---

## 1. Core Contributions & Research Questions

- **C1 — Multi-view graph metamodel with enforced well-formedness & formalised derivation (§3):** Definition 1, Fig. 2 (metamodel class diagram with WF1 edge typing and WF2 identity enforced at import across 49 JSON files / 40,164 structural edges), Table 2 (7 `depends_on` graph-pattern rules + aggregation semantics), and 125 CI consistency checks.
- **C2 — Model-to-system (M2S) generator with stated correctness properties (§4.1):** Fig. 3 compiles $\mathcal{G}$ into `deployment.json`, pinned Docker + Cyclone DDS 11.0.1 containers, unified `FaultSpec` chaos actions (explicit caveats for unsupported modes), trace links, and properties P1–P4 (34 tests).
- **C3 — System-to-model (S2M) calibration, identifiability & noise-calibrated drift (§4.2):** Shared OpenTelemetry-shaped trace schema, explicit consistency relation $\mathrm{Cons}(\theta, \tau)$ (Eq. 1), baseline noise-calibrated tolerances (`calibrate_tolerances`), and abstention on unidentifiable parameters (staleness windows, periodic burstiness, rediscovery lag without partition traces).
- **C4 — Independence-bounded validation (§5):** Table 5 classifies counterpart behaviours as independent vs. shared construction and maps each to study hypotheses; closed-form structural references check shared construction; Study 1 (registered study), Study 2 (registered study executed with protocol deviations), the faithful blinded H2.1 replication (`H2.1-rep`), and post-Study-2 follow-ups E1–E3 separate independent evidence, consistency, and parameter recovery.

**Research questions (§1, §6):**
- **RQ1:** Do the twin's artefacts apply the model's semantics consistently?
- **RQ2:** Which simulator parameters can be recovered from counterpart traces, and do calibration and drift detection work under misspecification?
- **RQ3:** Where does $I_{\mathrm{dyn}}$ agree with the counterpart (and an independent DDS pipeline) on independent behaviour, and where does it diverge?
- **RQ4:** What does each twin service cost, and which delivery stage can afford it?

---

## 2. Eight-Section Manuscript Structure

| § | Section | Key Tables / Figures | Core Content |
|---|---|---|---|
| **1** | Introduction | — | Non-local pub–sub failures; DTP framing (Grieves & Vickers); C1–C4; RQ1–RQ4; generated counterpart rationale + independent DDS pipeline complement; Online Resource 1 pointer (Tables S1–S16). |
| **2** | Background and Related Work | Table 1 (11 approaches × 5 criteria) | DTP/DTI/DTA & Kritzinger ladder; ISO 23247-1; MDE-for-DT & BX literature (Czarnecki, Stevens); Palladio events (Rathfelder), CIPM, MARTE, AADL EMV2, ROSDiscover/HAROS, Feng et al.; Containernet, Filibuster, Sargent, Kennedy & O'Hagan (no discrepancy model fitted). |
| **3** | Requirements, Metamodel and Twin Architecture | Fig. 1 (twin architecture); Fig. 2 (metamodel class diagram); Table 2 (7 rules); Table 3 (maturity) | R1–R7 distilled from pub–sub & MDE-for-DT literature + 4 architectural tensions; Definition 1, enforced WF1/WF2, 7 rules & aggregation semantics; 4 twin services; batch digital-shadow maturity. |
| **4** | Round-Trip Engineering: M2S and S2M | Fig. 3 (M2S pipeline); Table 4 (parameter recovery & identifiability) | Asymmetric round-trip (not BX); 3-stage M2S + P1–P4; S2M 6 parameter groups (incl. `rediscovery_delay_s`), Eq. (1) $\mathrm{Cons}(\theta, \tau)$ + `calibrate_tolerances`, ATM & unit recovery + abstention. |
| **5** | Fidelity Assessment and Registered Studies | Table 5 (independence); Table 6 (Study 2 deviations & closures) | 3 fidelity dimensions; independence classification mapped to hypotheses; Study 1 (`9f84aad9`, $n = 8$), Study 2 (`0bbe06af`, $n = 14$, executed with protocol deviations), and faithful blinded H2.1 replication (`b8143b02`, $n = 13$, 39/39 valid archived runs). |
| **6** | Evaluation | Fig. 4 (H2.1-rep p50 latency); Fig. 5 ($R_{\mathrm{infra}}$ vs. S2); Table 7 (hypotheses with deviated-execution qualifiers + H2.1-rep); Table 8 (cost ladder) | Provenance tags `[P]`, `[S1]`, `[S2]`, `[S2-rep]`, `[PH]`, `[F]`; RQ1 (122 tests, WF1/WF2, 2 fixed defects); RQ2 (identifiability, 14/14 recovery, E2 held-out drift 0/28 FP & 24/24 TP); RQ3 (H2.1-rep `Better` 11/13 / 4/13 >25% & S0/S2 p95 11/13 → 13/13, E1 7-topology partition lag & Reliable retransmission + Rule 7 on `atm_two_tier`, Fig. 5 $R_{\mathrm{infra}}$, E3 independent 4-container DDS pipeline); RQ4 (cost ladder). |
| **7** | Discussion and Threats to Validity | — | Lessons L1–L6 (bounded to Cyclone DDS); live-twin design (§7.2); construct, internal (incl. Study 2 deviations & H2.1-rep mitigation, peak CPU logging), external, and conclusion validity. |
| **8** | Conclusion & Declarations | — | Three separated result classes; next steps (multi-host, joint SPDP + RTPS model, production C++/ROS 2, live twin); self-funded declaration, Competing Interests, Prior Work, Data Availability, CRediT & GenAI placeholders. |

---

## 3. Online Resource 1 Index ([SUPPLEMENT.md](SUPPLEMENT.md))

- **Tables S1–S3:** Metamodel abstract syntax, QoS → Cyclone DDS mapping, `FaultSpec` → chaos mapping.
- **Tables S4–S5:** Declared steady-state tolerances, frozen registered claim table (with revision note).
- **Tables S6–S8:** 125 CI consistency checks, `tiny_system` smoke test, perturbed Docker EMA calibration.
- **Tables S9–S10:** Study 1 per-scenario Spearman $\rho$ ($n = 8$) and Study 2 deviated-execution per-scenario metrics ($n = 14$, corrected omission median `0.009 vs. 0.011`).
- **Tables S11–S12:** Post-hoc $R_{\mathrm{infra}}$ reference, drift family split, Study 2 plan-vs-execution deviations & closures.
- **Tables S13–S15:** Post-Study-2 follow-up Docker evaluations — E1 partition rediscovery & closed-loop update (`atm_two_tier` Rule 7), E2 out-of-sample noise-calibrated drift detection (re-executed & archived H2.3 Docker runs + Clopper–Pearson 95% CIs + `q0.85` pooling), and E3 independent non-stub Cyclone DDS pipeline.
- **Table S16:** Faithful blinded H2.1 replication (`[S2-rep]`, commit `b8143b02`, 39/39 valid archived runs, 0 reruns, S0/S2 p50 & p95 latency, hardware spec, Peak CPU p95 definition, and pre-specified $n=10$ unsaturated exclusion analysis).
- **Table S17:** Automated code diff & bit-exact `git worktree` numerical invariance audit (`0bbe06af → b8143b02`).
- **Table S18:** Dedicated physical P-core pinning control (`cpuset` 0,2,4,6,8,10) and near-zero service-time middleware-only control (`[F]`).
