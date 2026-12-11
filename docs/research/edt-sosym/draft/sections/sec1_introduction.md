## Introduction

Publish–subscribe middleware—including OMG DDS [1], ROS 2 [2], Kafka [3] and MQTT [4]—underlies mission-critical systems such as air traffic management (ATM), autonomous vehicles and industrial control. Decoupling producers from consumers in space, time and synchronisation [5] simplifies system evolution, but hides non-local failure cascades that emerge only at runtime. Because continuous delivery rarely maintains a full staging environment for every change [6], engineers often assess architectural risk without executable evidence.

Digital twins couple a virtual model with a physical counterpart [7, 8]. Yet mapping studies report three persistent gaps: digital-twin engineering remains ad hoc [9, 10], model–system synchronisation is rarely formalised [11, 12], and fidelity is seldom bounded [13, 14].

**Problem and scope.** We present a model-driven method for a *pre-deployment architectural digital twin prototype* (DTP) in the open-source Software-as-a-Graph (SaG ) framework [15]. Following Grieves & Vickers [7], a DTP precedes any physical instance. Here, its physical role is played by a containerised emulated counterpart running on Docker and Cyclone DDS 11.0.1, complemented by two independently written Cyclone DDS applications—a four-container linear pipeline and a seven-container non-linear branching mesh (§6.3). On Kritzinger et al. [16]'s integration ladder, the built prototype reaches a *batch digital-shadow* level against this emulated counterpart. Live actuation on a deployed system is designed only (§3.2, §7.2).

**Contributions.** Our work makes four contributions:

- **C1: Formalised multi-view graph metamodel (§3).** One typed graph with import-time structural and semantic checks yields two separated views: a raw structural view ($G_{\mathrm{struct}}$) for four failure and change simulators, and a dependency view ($G_{\mathrm{an}}$) derived by seven formalised graph-pattern rules, backed by executable parity tests.
- **C2: Model-to-system (M2S) generator (§4.1).** A deterministic compiler turns architecture, Quality-of-Service (QoS) contracts and unified fault specifications into a containerised emulation with trace links by construction and four tested correctness properties.
- **C3: System-to-model (S2M) calibration and nominal-relative drift (§4.2).** A statistical calibrator maps a shared trace schema to discrete-event simulator parameters under a tolerance-based consistency relation. It abstains when parameters are unidentifiable and uses a nominal-relative drift detector (comparing new traces against nominal observed baselines) to bypass constant simulator bias in batch drift detection.
- **C4: Independence-bounded validation (§5).** Before comparing traces, we classify counterpart mechanisms as independent of or shared with the model and benchmark crash rankings against closed-form structural references. This separates independent fidelity, shared-construction consistency and parameter recovery across registered studies, blinded replications, causal ablations, brokerless controls and two standalone DDS applications.

**Research questions and roadmap.** Our evaluation (§6) addresses four research questions:

- **RQ1 (Consistency):** How effectively do formalised checks and automated tests maintain semantic consistency across twin artefacts?
- **RQ2 (Calibration and drift):** Which simulator parameters are identifiable from traces, how well does calibration recover perturbations, and how sensitive is nominal-relative drift detection?
- **RQ3 (Fidelity and divergence):** Where does queue-flow simulation agree with independent middleware and OS behaviour, and where does it diverge?
- **RQ4 (Cost):** What is the computational cost of each twin service across delivery stages?

The rest of the paper is organised as follows. Section 2 reviews related work. Section 3 defines the metamodel, derivation rules and twin services, and Section 4 presents M2S generation and S2M calibration. Section 5 details our fidelity framework and empirical design, Section 6 reports RQ1–RQ4, Section 7 discusses lessons, live-twin gaps and threats to validity, and Section 8 concludes. Dependency derivation extends a reduced subset in Yigit & Buzluca [17]; a companion manuscript under review uses the failure simulators as ranking oracles without sharing results. Full tables, protocol audits and reproduction scripts appear in Online Resource 1 (Tables S1–S25) and [15].
