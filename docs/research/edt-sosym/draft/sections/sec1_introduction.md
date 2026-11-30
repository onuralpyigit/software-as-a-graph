## 1. Introduction

Publish–subscribe middleware—including OMG DDS [1], ROS 2 [2], Kafka [3] and MQTT [4]—underlies many safety- and mission-critical systems, such as air traffic management (ATM), autonomous vehicles and industrial control. Decoupling producers from consumers in space, time and synchronisation [5] makes such systems easier to evolve, but it hides non-local failure modes: a publisher, broker or host going down can propagate failure against the data flow through dependencies that exist only in the deployed system. Because delivery pipelines cannot include a full staging environment for every change [6], architectural risk questions are often answered without executable evidence.

Digital twins couple a virtual representation with a physical system [7, 8]. Mapping studies report that digital-twin engineering remains largely ad hoc [9, 10], that synchronisation between model and system is rarely defined precisely [11, 12], and that fidelity is seldom measured or bounded [13, 14].

**Problem and contributions.** We address the model-driven engineering of a *pre-deployment architectural digital twin prototype* for distributed publish–subscribe systems, implemented in the open-source Software-as-a-Graph (SaG) framework [15]. Following Grieves and Vickers [7], a digital twin *prototype* (DTP) is the virtual counterpart that exists before any physical instance; our physical stand-in is therefore an executable emulation generated from the architecture model, not a deployed system. The contributions are:

C1: A multi-view graph metamodel with formalised view derivation (§3).

:   One typed graph yields a structural view ($G_{\mathrm{struct}}$, consumed by four failure simulators) and a dependency view ($G_{\mathrm{an}}$) derived by seven rules stated as graph patterns; executable parity tests check that every consumer applies the same rules.

C2: A model-to-system (M2S) generator with stated correctness properties (§4.1).

:   It compiles the architecture, its QoS contracts and a unified fault specification into a runnable Docker + Cyclone DDS deployment with trace links.

C3: System-to-model (S2M) calibration with an explicit consistency relation and identifiability limits (§4.2).

:   A shared OpenTelemetry-shaped trace schema is mapped into calibrated simulator parameters; the calibrator abstains on parameters the traces cannot identify.

C4: An independence-bounded validation method (§5).

:   Every behaviour of the generated counterpart is classified as independent of, or shared with, the model, and only independent agreement is counted as fidelity evidence; the method is applied in two author-registered studies and checked against closed-form structural references.

**Research questions.** We evaluate the method through four questions (§6): **RQ1**—do the twin’s artefacts apply the model’s semantics consistently? **RQ2**—which simulator parameters can be recovered from counterpart traces, and does calibration reduce error under misspecification? **RQ3**—where does the queue-flow simulator agree with the counterpart on behaviour that is independent of the shared model, and where does it diverge? **RQ4**—what does each twin service cost, and which delivery stage can afford it?

**Why a generated middleware counterpart?** In safety-critical domains the target deployment often does not exist at design time, or cannot be subjected to thousands of destructive crashes and partitions. Our counterpart is not a second discrete-event simulator: it runs Cyclone DDS 11.0.1 processes in Docker containers over Linux bridge networking, OS scheduling and wall-clock time, with `docker kill`/`pause` and `tc` faults; only application business logic is replaced by timing stubs. It runs on a single machine, so it can test the simulator’s middleware and transport assumptions, not the latency of a multi-host production network (§7.3).

**Maturity, prior work and supplementary material.** On Kritzinger et al. [16]’s ladder, the implemented system reaches a batch digital-shadow level *with respect to the generated counterpart* (§3.3); a digital twin of a deployed instance (continuous ingestion, topology-drift repair and engineer-in-the-loop actuation) is designed but not built (§7.2). The dependency derivation extends a reduced rule subset published in Yigit and Buzluca [17]. The four failure simulators are also used, as ranking oracles, in a companion manuscript on graph-learning criticality prediction that is currently under review; no results from it are reused here. Mapping tables, estimator thresholds, per-scenario matrices and reproduction commands are provided in Online Resource 1 (cited as Tables S1–S12).

---

← [abstract](abstract.md) | [Index](../draft.md) | [sec2_background](sec2_background.md) →
