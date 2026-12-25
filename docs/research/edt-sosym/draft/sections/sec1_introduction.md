## Introduction

Mission-critical systems in air traffic management (ATM), autonomous driving and industrial control rely on publish–subscribe middleware such as OMG DDS [1], ROS 2 [2], Kafka [3] and MQTT [4]. Decoupling producers from consumers in space, time and synchronisation eases system evolution [5], but it also hides failure cascades that surface only at runtime. Teams rarely maintain a full staging environment for every change [6], so architectural risk is often judged without executable evidence.

Digital twins address this gap by pairing a virtual model with a physical counterpart [7, 8]. Mapping studies nevertheless report three recurring weaknesses: twin engineering remains ad hoc [9, 10], synchronisation between model and system is rarely formalised [11, 12], and fidelity claims are seldom bounded [13, 14].

**The problem: agreement by shared construction.** Before deployment, no physical system is available against which a digital twin prototype (DTP) can be compared. An executable counterpart can be generated from the same architecture model, but agreement between the two may then merely reflect shared assumptions. For example, if both take component placement from the same deployment plan, they will largely agree on which components stop when a host fails, whether or not the simulator captures runtime behaviour. We refer to this as *agreement by shared construction*. To address this problem, we propose an *independence-aware method* for assessing the fidelity of DTPs. It distinguishes such agreement from *fidelity evidence*, that is, agreement on behaviour that the model does not prescribe, such as middleware delivery and operating-system scheduling.

**Scope.** A DTP precedes any deployed physical asset, which would be a digital twin *instance* (DTI) [7, 15]. In our work, a containerised counterpart takes the physical role. It runs on two real middleware stacks: peer-to-peer Cyclone DDS and native Eclipse Mosquitto (MQTT 5.0). In the terms of Kritzinger et al. [16], the implemented system is a *batch digital shadow* of this emulated counterpart; live actuation is designed but not implemented. The counterpart lets us test the simulator against real discovery, transport, broker forwarding, Linux scheduling, container kills and network partitions. It does not validate production business logic or wide-area networks.

**Contributions.** This paper makes three contributions, culminating in a method for judging how far agreement between a pre-deployment DTP and its generated counterpart can be trusted as evidence of fidelity:

- **C1: Unified model-based engineering of architectural DTPs (§3).** One typed graph metamodel with well-formedness rules provides both the structural view used for simulation and the derived dependency view used for analysis. Both views therefore stay traceable to a single architecture model.
- **C2: Model-to-System generation and System-to-Model calibration (§4).** The same model is compiled into executable DDS or MQTT counterparts. Simulator parameters are estimated from their traces, with explicit abstention when they are not identifiable, and a drift detector compares new runs with nominal ones. This provides an executable counterpart before any physical system exists.
- **C3: Independence-aware fidelity assessment (§5).** Because the counterpart is generated from the same model, agreement between the two may simply reflect shared assumptions. We propose an assessment method that makes this circularity explicit. It classifies mechanisms as independent, shared or stubbed, counts only agreement on independent mechanisms as fidelity evidence, and tests crash-related agreement against closed-form baselines. This is the central methodological contribution of the paper; C1 and C2 provide the basis on which it is built and evaluated.

All three are implemented in the open-source Software-as-a-Graph (SaG ) framework [17].

**Main findings.** We applied the method in a blinded study of 124 container runs on 16 topologies, together with earlier crash experiments and exploratory tests.

- **Crash agreement is not fidelity evidence here.** Closed-form baselines computed from the deployment plan predicted observed crash impact about as well as the simulator did.
- **Neither simulator timing hypothesis was confirmed.** Shared host-CPU pools did not reduce median latency error on single-core DDS hosts and increased tail error. Queueing-based broker calibration did not reliably reduce error on Mosquitto.
- **The drift detector met its criteria.** It raised no false alarm on 12 topologies and detected all 12 global $1.50\times$ slowdowns, with narrower tolerances than a detector based on simulator residuals. This result concerns monitoring, not simulator fidelity.

**Relation to our other work.** Two of our other papers use the same modelling framework. A conference paper introduced the basic publish–subscribe graph and its first dependency rule [18]. A companion manuscript, under review at the Journal of Systems and Software (JSS), asks a different question: when does graph learning rank critical components better than simple formulas? [19]. There, the simulators $I^*$, $I_{\mathrm{comp}}$ and $I_{\mathrm{dyn}}$ serve as given reference labels, and their agreement with a running system is not examined. That agreement is the subject of this paper. The two manuscripts share background: the graph model, dependency Rules 1–6, the topic weights, basic versions of these three simulators, the publisher baseline $\mathbf{R}$, and models from the same corpus. We restate this background only as far as needed. The generated DDS and MQTT counterparts, trace calibration, drift detection, the independence-aware assessment method and all container experiments appear only here. No learned model is used in this paper, and no experimental result is reported in both.

**Research questions and structure.** Section 6 answers four questions:

- **RQ1:** Are the twin artefacts consistent with each other?
- **RQ2:** Which simulator parameters can be recovered from traces, and how accurately is drift detected?
- **RQ3:** Where does the simulator agree with, or diverge from, independent middleware and operating-system behaviour, and which agreement is explained by shared construction?
- **RQ4:** What do the twin services and the counterpart cost to run?

Section 2 reviews related work. Sections 3, 4 and 5 present C1, C2 and C3. Section 7 discusses lessons and threats to validity, and Section 8 concludes. Detailed tables, study protocols and reproduction commands are in Online Resource 1 (Tables S1–S30) and [17].
