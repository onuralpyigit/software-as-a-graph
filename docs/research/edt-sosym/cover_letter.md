**Submission for Theme Section: Engineering of Digital Twins**

Dear Editors of the EDTConf Theme Section,

We submit the manuscript *"Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Container Counterpart"* for consideration as a Theme Section Paper in *Software and Systems Modeling*.

**Contribution.** Publish–subscribe systems (DDS, ROS 2, Kafka, MQTT) fail through dependencies that appear only in the assembled deployment. The manuscript presents a model-driven method that builds a pre-deployment architectural digital twin prototype around one typed graph metamodel:
- **Multi-view metamodel (C1):** one model instance yields a structural view, consumed by four failure simulators, and a dependency view derived by seven rules stated as graph patterns. Executable parity tests check that every consumer applies the same rules.
- **Model-to-system generation (C2):** the model compiles into a runnable Docker + Cyclone DDS counterpart with trace links and one fault vocabulary. Four correctness properties are stated and tested.
- **System-to-model calibration (C3):** a shared trace schema is mapped back to simulator parameters under an explicit, tolerance-based consistency relation. The calibrator abstains on parameters the traces cannot identify.
- **Independence-bounded validation (C4):** each behaviour of the generated counterpart is classified as independent of or shared with the model, and results are checked against closed-form structural references. Only independent agreement counts as fidelity evidence.

**What the evaluation shows.** The paper separates three kinds of result.
- *Independent evidence.* Modelling host contention lowers the simulator's median-latency error on 11 of 13 topologies, yet the error stays above the declared tolerance on 7 of 13. The counterpart also exposes a DDS rediscovery delay that the simulator omits.
- *Consistency of shared construction.* Infrastructure crash results agree, but a closed-form structural reference agrees equally well.
- *Parameter recovery.* Calibration recovers injected parameter shifts on all 14 topologies.

Two registered studies (2,738 and 853 counterpart runs) support these findings. Their deviations from protocol are reported in full.

**Fit to the theme section.**
- The multi-view metamodel and parity tests address *modelling methods for digital twins* and *model consistency*.
- Model-to-system generation and the cost of each service per delivery stage address *DT modelling and simulation* and *DevOps for digital twins*.
- Calibration and identifiability address *combining models and data* and *uncertainty*.
- Independence-bounded validation addresses *quality assurance and evaluation of digital twins* and *fidelity*.

**Originality and prior work.** This manuscript is original and is not under consideration elsewhere.
- *Published conference paper:* Yigit & Buzluca (IEEE RASSE 2025) introduced a reduced dependency-derivation subset, which §3.2 cites and extends. Verbatim 8-gram overlap with the pre-revision draft: 0.00%.
- *Companion manuscript under review* (Journal of Systems and Software): it uses the four failure simulators as ranking oracles for learned criticality prediction. No results are reused. Overlap with the pre-revision draft: 0.04%.
- *Tool paper in preparation:* it covers the framework's modelling language, quality diagnosis and refactoring and shares none of the twin method or results. Overlap with the pre-revision draft: 0.42%.

The overlap figures were measured on the pre-revision draft and will be re-measured on the final text before submission.

**Formatting and reproducibility.** One-column review PDF (22 pages; 10 tables, 2 figures, 46 numbered references) with line numbers. Online Resource 1 (Tables S1–S12) gives the mappings, thresholds, per-scenario matrices, post-hoc analyses and reproduction commands. Code, protocols and results are in the public repository.

Sincerely,
Ibrahim Onuralp Yigit and Feza Buzluca
[Affiliation, address, e-mail]
