**Submission for Theme Section: Engineering of Digital Twins**

Dear Editors of the EDTConf Theme Section,

We submit our manuscript, *"Independence-Aware Fidelity Assessment of Digital Twin Prototypes: A Model-Driven Approach for Publish–Subscribe Systems"*, for consideration as a Theme Section Paper in *Software and Systems Modeling*.

Before deployment, a digital twin prototype (DTP) has no physical system to be compared with. An executable counterpart can be generated from the same architecture model, but agreement between the two may then merely reflect shared assumptions. The manuscript calls this *agreement by shared construction* and presents a method that separates it from evidence of fidelity.

**Contributions.** The paper makes three contributions, all implemented in the open-source Software-as-a-Graph (SaG) framework. The third is the central one; the first two provide its basis.

- **C1: Unified model-based engineering of architectural DTPs.** One typed graph metamodel provides both the structural view used for simulation and the derived dependency view used for analysis.
- **C2: Model-to-System generation and System-to-Model calibration.** The model is compiled into executable DDS or MQTT counterparts. Their traces calibrate the simulator, with explicit abstention when a parameter is not identifiable, and feed a drift detector.
- **C3: Independence-aware fidelity assessment.** Counterpart mechanisms are classified as independent, shared or stubbed so that only agreement on independent mechanisms counts as fidelity evidence, and simulator results are tested against closed-form baselines to check whether simulation adds value.

**Main findings.** We applied the method in a blinded study of 124 container runs on 16 topologies, together with earlier crash experiments and exploratory tests. Two results that looked strong were qualified by the method. Crash agreement reflected the shared plan, and closed-form baselines predicted crash impact about as well as the simulator did, so it is not fidelity evidence. On DDS, the calibrated simulator reproduced tail latency (p95) within 35% on 7 of 8 topologies, but a formula using only service times did nearly as well, so simulation showed no clear added value over it.

Evidence of fidelity with added value from simulation is limited. For median latency, the simulator beat that formula on all 8 DDS topologies, but its error was within 25% on only 4 of them, and we count the agreement for those four only. On MQTT, the simulator beat a similar formula for tail latency, and we count the agreement for the 7 of 8 topologies within 35%. Both latency baselines were defined after the confirmatory results were known, and the paper says so.

Neither hypothesis about simulator timing was confirmed: shared host-CPU pools increased tail-latency error on single-core DDS hosts, and queueing-based broker calibration did not reliably reduce error on Mosquitto. The drift detector met its criteria, with no false alarm on 12 topologies and all 12 global 1.5× slowdowns detected, but this concerns monitoring, not simulator fidelity.

The negative and inconclusive results are reported in full. The study protocols are kept in our public repository, not in an external registry. The confirmatory protocol was committed only after the runs; the paper states this, and Table S5c of Online Resource 1 gives the timeline.

**Fit to the theme section.** The paper addresses modelling methods and model consistency for digital twins (C1), the combination of models with data (C2), and the fidelity and quality assurance of digital twins (C3).

**Relation to our manuscript under review at JSS.** This manuscript is original and is not under consideration elsewhere. We wish to disclose a companion manuscript under review at the *Journal of Systems and Software*: "Software-as-a-Graph: When Does Graph Learning Improve Cascade-Impact Ranking in Publish–Subscribe Systems?". Both papers build on the same framework, but they ask different questions and report no common experimental result.

| | JSS manuscript | This manuscript |
|---|---|---|
| Question | When does graph learning rank critical components better than simple formulas? | When is agreement between a pre-deployment digital twin and its generated counterpart evidence of fidelity? |
| Role of the simulators | Given reference labels for ranking; not compared with a running system | The object under test, compared with running containers |
| Method | Graph neural networks, hybrid and analytical rankers; a criterion for rankings that restate a simulator | Counterpart generation, trace calibration, drift detection and independence-aware fidelity assessment |
| Evidence | Ranking accuracy on simulator labels, including transfer to unseen models | Container experiments on Cyclone DDS and Mosquitto, and three standalone applications |
| Shared background | Graph model and its two views, dependency Rules 1–6, topic weights, basic versions of three simulators, one closed-form baseline, models from the same corpus | The same background, restated briefly and cited |

The paper cites the JSS manuscript and explains this relation in Section 1. We can provide a copy to the editors and reviewers on request.

**Other work.** The graph model extends Yigit and Buzluca (IEEE RASSE 2025), which is cited in the paper. A tool paper in preparation covers modelling, quality diagnosis and refactoring, and does not include the twin method or the evaluation presented here.

**Material.** The manuscript has 23 pages, 5 vector figures and 10 tables. Online Resource 1 (Tables S1–S32) contains the detailed results, protocol provenance and reproduction commands. Code, protocols, models and result summaries are in the public repository (release `edt-sosym-submission-v1`), and the sealed traces of Parts III–VI are archived on Zenodo (https://doi.org/10.5281/zenodo.25668453). The Study 1 traces are in a separate Zenodo archive (https://doi.org/10.5281/zenodo.25668455).

Sincerely,  
Ibrahim Onuralp Yigit (Corresponding author, `yigiti@itu.edu.tr`) and Feza Buzluca (`buzluca@itu.edu.tr`)  
Department of Computer Engineering, Istanbul Technical University, 34469 Istanbul, Turkey  
HAVELSAN, Command, Control and Defense Technologies, 34903 Istanbul, Turkey
