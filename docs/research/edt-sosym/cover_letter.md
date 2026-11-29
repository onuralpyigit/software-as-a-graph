**Submission for Theme Section: Engineering of Digital Twins**

Dear Editors of the EDTConf Theme Section,

We submit the manuscript *"Engineering an Architectural Digital Twin for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation, and an Executable Container Testbed"* for consideration as a Theme Section Paper in *Software and Systems Modeling*.

**Primary modelling contribution.** Publish–subscribe systems (DDS, ROS 2, Kafka, MQTT) fail through non-local dependencies that appear only in the assembled deployment, yet architectural digital twins are still built ad hoc with rarely formalised transformations or measured fidelity. Rather than treating modelling as a secondary notation for a middleware experiment, this paper advances software and systems modelling across four interlocking areas:
- **Multi-view graph metamodelling and model consistency (C1):** One typed graph metamodel separates structural relations ($G_{\mathrm{struct}}$, consumed by four failure simulators) from derived dependency views ($G_{\mathrm{an}}(\ell)$, seven formal rules with probabilistic-union and worst-case-lift aggregation, consumed by analysis), guarded by 103 executable CI invariants.
- **Exogenous model-to-system (M2S) transformation with automatic traceability (C2):** Formal QoS-to-DDS and `FaultSpec`-to-chaos compilation rules generate a runnable Docker + Cyclone DDS deployment (emulating brokers and replica failover) with end-to-end trace links and a unified fault vocabulary.
- **System-to-model (S2M) calibration and parameter-identifiability analysis (C3):** An auditable reverse transformation over a shared OpenTelemetry-shaped trace schema that updates simulator parameters with provenance while explicitly reporting non-identifiable parameters.
- **Independence-bounded, pre-registered model validation (C4):** A general validation method—independence classification plus pre-registered claim tables—that prevents circularity when a twin's physical stand-in is generated from its own model.

We position the system honestly on Kritzinger et al.'s maturity ladder and claim only the levels that are built: a digital model, a generated counterpart, and a batch digital shadow. Crucially, the generated counterpart is an *executable real-middleware emulation* (running real Cyclone DDS 11.0.1 over Linux containers, kernel `tc` partitions, and `docker kill`, with only application business logic stubbed) rather than a second discrete-event simulator, making $\approx 3{,}600$ destructive fault runs feasible before deployment while bounding every fidelity claim strictly to middleware, timing and transport behaviour under declared application behaviour. Our self-contained evaluation combines two frozen pre-registered Docker + Cyclone DDS studies: Study 1 across eight emulated systems (2,738 counterpart runs, 10,950 simulator runs), transparently reporting an inconclusive open-loop publisher-ranking contrast saturated at the noise ceiling alongside a closed-form reference, and Study 2 across 14 topologies (including five real-world OSS architectures, $\approx 853$ runs, $\approx 18.0$ h), confirmatorily demonstrating significant p50 latency reduction ($n = 13$ at $\kappa = 1$, $p = 0.00061$), broker/host crash ranking ($\rho = 0.979$) and exact stall sets ($J = 1.000$ on all 14/14, Holm $p = 0.00049$), and perturbed-counterpart S2M calibration gains on all 14/14 topologies (Holm $p = 0.00049$), complemented by a $\approx 6$ s Cyclone DDS post-partition peer-rediscovery gap that no self-consistent simulator could expose alone.

**Fit to the theme section.** Each contribution addresses core topics of the EDTConf call:
- multi-view metamodelling with 103 executable CI invariants: *modelling methods for digital twins* and *model consistency*;
- M2S transformation, change gating, and the five-order-of-magnitude cost ladder: *DT modelling and simulation* and *DevOps for digital twins*;
- S2M calibration and identifiability analysis: *combining models and data* and *uncertainty*;
- independence-bounded fidelity assessment and pre-registered studies: *quality assurance and evaluation of digital twins* and *fidelity*.

**Originality, prior-work disclosure, and SoSyM policy compliance.** We attest that this manuscript is original work, contains no plagiarised material, and is **not simultaneously submitted** as is, extended, or shortened to any other journal or conference. In accordance with SoSyM's self-plagiarism and prior-work policies (strictly below the 75% non-journal and 40% journal thresholds):
- *Published conference paper:* Yigit & Buzluca (IEEE RASSE 2025) introduced a reduced dependency-derivation subset (**0.00%** verbatim 8-gram overlap with this manuscript). Section 4.1 cites it and significantly extends it into a multi-view digital-twin metamodel with seven rules, formal aggregation equations, enforced view separation, and 103 CI consistency invariants.
- *Companion manuscript under review:* A separate manuscript under review at the *Journal of Systems and Software* studies graph-learning criticality prediction using the failure simulators as ranking oracles (**0.02%** verbatim 8-gram overlap). This submission cites those simulators purely as behavioural models and reuses zero results or experiments from it.
- *Tool paper in preparation:* A separate tool paper covers the framework's modelling language, quality diagnosis and refactoring (**0.26%** verbatim 8-gram overlap), sharing no twin engineering method, text, or results.
- *Novel here:* The multi-view consistency invariants, M2S transformation and generated Docker + Cyclone DDS counterpart, S2M calibration and identifiability analysis, independence-bounded fidelity method and claim table, Study 1 and Study 2 pre-registered evaluations, perturbed-counterpart drift evaluation, maturity analysis, and requirements condensation are reported here for the first time.

**Formatting compliance.** The manuscript is prepared as a one-column review PDF (29 pages including 14 main tables, 2 vector figures, Appendix A per-scenario matrices, and 42 references) in 11pt Times New Roman with 1.5 line spacing, line numbers, embedded fonts, and PDF 1.5 compatibility per the SoSyM Author Information guidelines.

We would be glad to present the work at EDTConf if it is accepted.

Sincerely,  
Ibrahim Onuralp Yigit and Feza Buzluca  
[Affiliation, address, e-mail]
