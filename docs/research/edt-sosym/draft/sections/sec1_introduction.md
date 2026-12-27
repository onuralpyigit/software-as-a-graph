## Introduction

Suppose that a simulator predicts which components stop when a host fails, and that a containerised copy of the system confirms the prediction. This looks like evidence that the simulator is faithful. If both were generated from the same deployment plan, however, they would agree on component placement whether or not the simulator captures runtime behaviour. The agreement is built in.

This situation is typical before deployment. Mission-critical systems in air traffic management (ATM), autonomous driving and industrial control rely on publish–subscribe middleware such as OMG DDS [1], ROS 2 [2], Kafka [3] and MQTT [4]. Decoupling producers from consumers eases system evolution [5], but it also hides failure cascades that surface only at runtime. Teams rarely maintain a full staging environment for every change [6], so architectural risk is often judged without executable evidence.

Digital twins address this gap by pairing a virtual model with a physical counterpart [7, 8]. Mapping studies report three recurring weaknesses: twin engineering remains ad hoc [9, 10], synchronisation between model and system is rarely formalised [11, 12], and fidelity claims are seldom bounded [13, 14]. This paper addresses the third weakness.

**The problem: agreement by shared construction.** Before deployment, a digital twin prototype (DTP) has no physical system to be compared with. An executable counterpart can be generated from the same architecture model, but their agreement may then merely reflect shared assumptions. We call this *agreement by shared construction* and distinguish it from *fidelity evidence*, that is, agreement on behaviour that the model does not prescribe, such as middleware delivery and operating-system scheduling. The distinction matters for model-driven engineering in particular, because generators make it easy to derive both sides of a comparison from one model.

**Scope.** We assess a pre-deployment architectural DTP against a generated, containerised counterpart that takes the physical role. We do not claim a deployed digital twin instance (DTI) [7, 15]. The counterpart runs on real middleware (Cyclone DDS and Eclipse Mosquitto) and a real operating system. This setup does not validate production business logic or wide-area network behaviour.

**Contributions.** The paper makes three contributions, all implemented in the open-source Software-as-a-Graph (SaG ) framework [16]. C3 is the central one; C1 and C2 provide the basis on which it is built and evaluated.

- **C1: Unified model-based engineering of architectural DTPs (§3).** One typed graph metamodel with well-formedness rules provides both the structural view used for simulation and the derived dependency view used for analysis. New here, compared with our earlier work [17, 18], are network devices, the well-formedness rules and dependency Rule 7.
- **C2: Model-to-System generation and System-to-Model calibration (§4).** The same model is compiled into executable DDS or MQTT counterparts. Simulator parameters are estimated from their traces, with explicit abstention when they are not identifiable. A drift detector compares new runs with nominal ones.
- **C3: Independence-aware fidelity assessment (§5).** The method classifies mechanisms as independent, shared or stubbed, accepts only agreement on independent mechanisms as fidelity evidence, and tests simulator results against closed-form baselines.

**Main findings.** We applied the method in a blinded study of 124 container runs, together with earlier crash experiments and exploratory tests.

- **Crashes:** closed-form baselines predicted them about as well as the simulator did, so crash agreement is not fidelity evidence here.
- **Tail latency:** on DDS, the calibrated simulator came within 35% on 7 of 8 topologies, but a formula that uses only service times did so as well. This is not fidelity evidence either. On MQTT, the simulator beat a similar formula. We count this as limited evidence, for the 7 of 8 topologies within the tolerance.
- **Median latency:** on DDS, the simulator beat that formula on all 8 topologies, but came within 25% on only 4. We count it as fidelity evidence only for those four. All latency baselines are post hoc.
- **Proposed improvements:** neither shared CPU pools on DDS nor broker calibration on MQTT was confirmed.
- **Monitoring:** the drift detector raised no false alarm on 12 topologies and detected all 12 tested slowdowns. This does not concern simulator fidelity.

**Relation to our other work.** A conference paper introduced the basic publish–subscribe graph and its first dependency rule [17]. A companion manuscript, under review at the Journal of Systems and Software, asks when graph learning ranks critical components better than simple formulas, and uses our simulators as given reference labels [18]. Here, the simulator itself is under test. The two manuscripts share background, which we restate only as far as needed: the graph model and its two views, dependency Rules 1–6, the topic weights, basic versions of three simulators, the publisher baseline $\mathbf{R}$, and models from the same corpus. No experimental result is reported in both, and no learned model is used here.

**Research questions and structure.** Section 7 answers four questions:

- **RQ1:** Are the generated twin artefacts consistent with the architecture model and with each other, as far as automated tests can check?
- **RQ2:** Which simulator parameters can be recovered from traces, and how accurately is drift detected?
- **RQ3:** Where does the simulator agree with, or diverge from, independent middleware and operating-system behaviour, and which agreement is explained by shared construction?
- **RQ4:** What do the twin services and the counterpart cost to run?

Section 2 reviews related work. Sections 3, 4 and 5 present C1, C2 and C3. Section 6 describes the study design. Section 8 discusses implications and threats to validity, and Section 9 concludes. Detailed tables, study protocols and reproduction commands are in Online Resource 1 (Tables S1–S32) and [16].
