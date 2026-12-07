**Submission for Theme Section: Engineering of Digital Twins**

Dear Editors of the EDTConf Theme Section,

We submit the manuscript *"Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Container Counterpart"* for consideration as a Theme Section Paper in *Software and Systems Modeling*.

**Contribution.** Publish–subscribe systems (DDS, ROS 2, Kafka, MQTT) fail through dependencies that appear only in the assembled deployment. The manuscript presents a model-driven round-trip engineering method that builds a pre-deployment architectural digital twin prototype around one typed graph metamodel:
- **Multi-view metamodel (C1):** one model instance with import-time well-formedness enforcement (WF1 edge typing and WF2 identity) yields a structural view, consumed by four failure simulators (always reported alongside closed-form structural references), and a dependency view derived by seven rules stated as graph patterns. 125 executable tests check semantic consistency and replication safeguards across artefacts.
- **Model-to-system generation (C2):** the model compiles into a runnable Docker + Cyclone DDS counterpart with trace links and one fault vocabulary. Four correctness properties (P1–P4) are stated and tested.
- **System-to-model calibration and drift detection (C3):** a shared OpenTelemetry-shaped trace schema is mapped back to simulator parameters under an explicit, tolerance-based consistency relation, with noise-calibrated drift tolerances and abstention on unidentifiable parameters.
- **Independence-bounded validation (C4):** each behaviour of the generated counterpart is classified as independent of or shared with the model, and results are checked against closed-form structural references. Only independent agreement counts as fidelity evidence.

**What the evaluation shows.** The paper separates three kinds of result across Study 1 (a registered study, 2,738 counterpart runs), Study 2 (a registered study executed with protocol deviations, 853 runs, with all deviations disclosed and decisions qualified), a faithful blinded, randomised, validity-checked, trace-archived replication of Study 2's primary latency hypothesis (`H2.1-rep`, 39/39 valid runs), and three post-Study-2 Docker follow-up evaluations:
- *Independent evidence.* In the faithful blinded replication (`H2.1-rep`, confirming Study 2's deviated execution), modelling host contention lowers median-latency error on 11 of 13 topologies (`0.358 → 0.226`, HL `+0.150`, $p = 0.00122$) and brings all 13 within the 35% p95 tolerance, yet 4 of 13 stay above the 25% p50 tolerance. Across seven topologies (including a switch-crash topology exercising Rule 7), 10 s partitions reveal two omitted Cyclone DDS mechanisms—multi-second rediscovery lag (0.21–4.39 s) and reliable writer retransmission—which a single calibrated scalar delay only partially closes. Against an independently written four-container Cyclone DDS pipeline (real IDL structs and CPU work, zero framework imports), calibration cuts p95 latency error from 26.8 to 0.19 and ranks crashes accurately ($\rho = 1.000$), while exposing a reactive-cascade gap ($J = 0.50$) and a 2.91 s partition lag.
- *Consistency of shared construction.* Study 1–2 infrastructure crash rankings and stall sets agree, but a closed-form structural reference agrees equally well.
- *Parameter recovery and drift detection.* Calibration recovers injected parameter shifts on all 14 topologies, and noise-calibrated tolerances reduce held-out drift false positives from 100% to 0% (0/28) at 100% recall (24/24), including latency-only slowdowns.

**Fit to the theme section.**
- The multi-view metamodel, WF1/WF2 enforcement, and parity tests address *modelling methods for digital twins* and *model consistency*.
- Model-to-system generation and the cost ladder per delivery stage address *DT modelling and simulation* and *DevOps for digital twins*.
- Calibration, noise-calibrated drift detection, and identifiability address *combining models and data* and *uncertainty*.
- Independence-bounded validation and closed-form reference checks address *quality assurance and evaluation of digital twins* and *fidelity*.

**Originality and prior work.** This manuscript is original and is not under consideration elsewhere. Verbatim 8-gram overlap measured on the revised manuscript (11,115 8-grams):
- *Published conference paper:* Yigit & Buzluca (IEEE RASSE 2025) introduced a reduced dependency-derivation subset, which §3.2 cites and extends. Overlap: **0.00%**.
- *Companion manuscript under review* (Journal of Systems and Software): uses the four failure simulators as ranking oracles for learned criticality prediction. No results are reused. Overlap: **0.00%**.
- *Tool paper in preparation:* covers the framework's modelling language, quality diagnosis and refactoring and shares none of the twin method or results. Overlap: **0.09%**.

**Formatting and reproducibility.** One-column review PDF (21 pages; 8 tables, 5 vector figures, 46 numbered references) with line numbers. Online Resource 1 (Tables S1–S18) gives the mappings, thresholds, per-scenario matrices, post-hoc analyses, post-Study-2 follow-ups, faithful H2.1 replication, code-invariance audit, CPU/middleware controls, and reproduction commands. Code, protocols, independent pipeline, and results are in the public repository.

Sincerely,  
Ibrahim Onuralp Yigit and Feza Buzluca  
[Affiliation, address, e-mail]
