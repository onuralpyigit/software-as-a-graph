## Introduction

Suppose that a simulator predicts which components stop when a host fails, and that a containerised copy of the system confirms the prediction. This looks like evidence that the simulator is faithful. If both were generated from the same deployment plan, however, they would agree on component placement whether or not the simulator captures runtime behaviour. The agreement is built in.

This situation is typical before deployment. Mission-critical systems in air traffic management (ATM), autonomous driving and industrial control rely on publish–subscribe middleware such as OMG DDS [1], ROS 2 [2], Kafka [3] and MQTT [4]. Decoupling producers from consumers eases system evolution [5], but it also hides failure cascades that surface only at runtime, and teams rarely maintain a full staging environment for every change [6]. Digital twins address this gap by pairing a virtual model with a physical counterpart [7, 8]. Yet mapping studies report that twin engineering remains ad hoc [9, 10], that synchronisation between model and system is rarely formalised [11, 12], and that fidelity claims are seldom bounded [13, 14]. This paper addresses the third weakness.

**Problem and scope.** A digital twin prototype (DTP) has no physical system to be compared with before deployment, and an executable counterpart generated from the same architecture model may agree with it merely because both share assumptions. We call this *agreement by shared construction* and distinguish it from *fidelity evidence*, that is, agreement on behaviour that the model does not prescribe, such as middleware delivery and operating-system scheduling. The distinction matters most in model-driven engineering, where generators make it easy to derive both sides of a comparison from one model.

The counterpart we assess runs on real middleware and a real operating system, but it does not validate production business logic or wide-area network behaviour, and we do not claim a deployed digital twin instance (DTI) [7, 15].

**Contributions.** The paper makes three contributions, all implemented in the open-source Software-as-a-Graph (SaG ) framework [16]. C3 is the central one; C1 and C2 provide its basis.

- **C1: Unified model-based engineering of architectural DTPs (§3).** One typed graph metamodel provides both the structural view used for simulation and the derived dependency view used for analysis. New here, compared with our earlier work [17, 18], are network devices, the well-formedness rules and dependency Rule 7.
- **C2: Model-to-System generation and System-to-Model calibration (§4).** The model is compiled into executable DDS or MQTT counterparts. Their traces calibrate the simulator, with explicit abstention when a parameter is not identifiable, and feed a drift detector.
- **C3: Independence-aware fidelity assessment (§5).** Mechanisms are classified as independent, shared or stubbed, only agreement on independent mechanisms is accepted as fidelity evidence, and simulator results are tested against closed-form baselines.

**Main findings.** In a blinded study of 124 container runs, earlier crash experiments and exploratory tests, closed-form baselines did about as well as the simulator for crashes and came close to it for tail latency on DDS, so neither counts as fidelity evidence. What remains is limited evidence from post hoc tests: for median latency on four of eight DDS topologies, and for tail latency on seven of eight MQTT topologies. Neither of two proposed improvements of simulator timing was confirmed. The drift detector met its criteria, but this concerns monitoring, not simulator fidelity.

**Relation to our other work.** A conference paper introduced the basic publish–subscribe graph and its first dependency rule [17]. A companion manuscript, under review at the Journal of Systems and Software, asks when graph learning ranks critical components better than simple formulas, and uses our simulators as given reference labels [18]. Here, the simulator itself is under test, and no learned model is used. The two manuscripts share the graph model and its two views, dependency Rules 1–6, the topic weights, basic versions of three simulators, the publisher baseline $\mathbf{R}$, and models from the same corpus, which we restate only as far as needed. No experimental result is reported in both.

**Research questions.** The evaluation (§7) answers four questions, with detailed tables and protocols in Online Resource 1 (Tables S1–S32) and [16]:

- **RQ1:** Are the generated twin artefacts consistent with the architecture model and with each other, as far as automated tests can check?
- **RQ2:** Which simulator parameters can be recovered from traces, and how accurately is drift detected?
- **RQ3:** Where does the simulator agree with, or diverge from, independent middleware and operating-system behaviour, and which agreement is explained by shared construction?
- **RQ4:** What do the twin services and the counterpart cost to run?
