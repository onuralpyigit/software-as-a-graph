**Submission for Theme Section: Engineering of Digital Twins**

Dear Editors of the EDTConf Theme Section,

We submit the revised manuscript *"Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Container Counterpart"* for consideration as a Theme Section Paper in *Software and Systems Modeling*.

**Contribution.** Publish–subscribe systems (DDS, ROS 2, Kafka, MQTT) fail through dependencies that appear only in the assembled deployment. The manuscript presents a model-driven round-trip engineering method that builds a pre-deployment architectural digital twin prototype around one typed graph metamodel:
- **Multi-view metamodel (C1):** one model instance with import-time well-formedness enforcement (WF1 complete vertex/edge typing, WF2 identity, WF3 `uses` acyclicity and attribute-schema validation) yields a structural view—consumed by four self-contained failure and change simulators ($I^*, I_{\mathrm{comp}}, I_M, I_{\mathrm{dyn}}$) reported alongside closed-form structural references ($\mathbf{R}, \mathbf{R}_{\mathrm{infra}}$)—and a dependency view derived by seven formalised rules with explicit weight semantics. 132 executable tests check semantic consistency and replication safeguards across artefacts.
- **Model-to-system generation (C2):** the model compiles into a runnable Docker + Cyclone DDS counterpart (supporting both sleep-based and CPU-capped contention stubs) with trace links and one fault vocabulary. Four correctness properties (P1–P4) are stated and tested.
- **System-to-model calibration and drift detection (C3):** a shared OpenTelemetry-shaped trace schema is mapped back to simulator parameters under an explicit tolerance-based consistency relation, with identifiability abstention and dose-response-characterised baseline-calibrated drift tolerances.
- **Independence-bounded validation (C4):** each behaviour of the generated counterpart is classified as independent of or shared with the model, bundled simulator changes are causally ablated, and crash results are checked against closed-form structural references.

**What the evaluation shows.** The paper separates three classes of result across Study 1 (registered, 2,738 runs), Study 2 (executed with protocol deviations, 853 runs, with all unreplicated rows qualified), faithful blinded, randomised, validity-checked, SHA-256-archived replications of both positive Study 2 hypotheses (`H2.1-rep`, 39/39 valid runs; `H2.3-rep`, 28/28 valid runs), a five-arm causal ablation and 12-run CPU-bound contention control, a moderate-to-severe drift dose-response sweep, and a standalone four-container Cyclone DDS pipeline:
- *Independent and partially independent evidence.* In `H2.1-rep`, full stations reduce steady-state median-latency error on 11 of 13 full-rate topologies (`35.8% → 22.6%`, HL `+0.150`, $p = 0.00122$; 8/10 unsaturated) and attain the 35% p95 tolerance on 13/13, yet 4/13 stay above 25% p50. A five-arm ablation shows broker-relay stations and DDS deadline semantics drive 97% of that sleep-stub gain (`S2_brokers`: `20.1%`), whereas explicit 1-core CPU-burning caps isolate genuine host-CPU contention (cutting p95 error on 3/4 topologies and p50 on the 2 most contended). Across seven topologies (including a switch-crash topology exercising Rule 7), 10 s partitions expose competing SPDP rediscovery lag (`0.21–4.39 s`) and RTPS reliable retransmission only partly closed by a scalar delay. On the standalone four-container Cyclone DDS pipeline (real IDL structs, SHA-256 CPU work, WaitSet polling, zero framework imports), calibration cuts p95 latency error to `9.6%`, reactive $I_{\mathrm{dyn}}$ matches all three host-crash impacts within `0.004` and stall sets at $J = 1.0$, and S2M policy inference recovers `planner → all_of` directly from the crash trace.
- *Consistency of shared construction.* Study 1–2 infrastructure crash rankings and stall sets agree, but closed-form structural reference $\mathbf{R}_{\mathrm{infra}}$ agrees equally well.
- *Parameter recovery and drift detection.* Blinded `H2.3-rep` confirms calibration cuts delivery error on 14/14 perturbed topologies (`6.2% → 1.8%`, HL `+0.0775`, $p = 0.000122$). Noise-calibrated tolerances cut scenario-level held-out drift false positives to `0/11` unique topologies (95% CI `[0.0%, 28.5%]`) at `11/11` rate+service recall—explicitly trading widened p50 tolerances (`57%–105%`) for pure latency-only detection starting at $1.25\times$ slowdown (2/4 topologies; 4/4 latency recall by $1.50\times$).

**Fit to the theme section.**
- The multi-view metamodel, WF1–WF3 enforcement, weight semantics and 132 parity tests address *modelling methods for digital twins* and *model consistency*.
- Model-to-system generation and the cost ladder per delivery stage address *DT modelling and simulation* and *DevOps for digital twins*.
- Calibration, dose-response drift analysis and identifiability address *combining models and data* and *uncertainty*.
- Independence-bounded validation, causal ablation and closed-form reference checks address *quality assurance and evaluation of digital twins* and *fidelity*.

**Originality and prior work.** This manuscript is original and is not under consideration elsewhere:
- *Published conference paper:* Yigit & Buzluca (IEEE RASSE 2025) introduced a reduced dependency-derivation subset, which §3.2 cites and extends.
- *Companion manuscript under review* (Journal of Systems and Software): uses the failure simulators as ranking oracles for learned criticality prediction without sharing results.
- *Tool paper in preparation:* covers modelling, quality diagnosis and refactoring without sharing the twin method or results here.

**Formatting and reproducibility.** One-column review PDF (29 pages; 11 tables, 5 vector figures, 54 numbered references) with line numbers and an abstract strictly within Springer's 150–250 word limit. Online Resource 1 (Tables S1–S21) gives full mappings, thresholds, per-scenario matrices, ablations, controls, and exact reproduction commands. Code, frozen protocols, standalone pipeline, and archived traces are in the public repository.

Sincerely,  
Ibrahim Onuralp Yigit and Feza Buzluca  
[Affiliation, address, e-mail]
