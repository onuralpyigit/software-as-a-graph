# Introduction

Publish–subscribe middleware—including OMG DDS , ROS 2 , Kafka  and MQTT —underlies many safety- and mission-critical systems, such as air traffic management (ATM), autonomous vehicles and industrial control. Decoupling producers from consumers in space, time and synchronisation  makes such systems easier to evolve, but it hides non-local failure modes: a publisher, broker or host going down can propagate failure against the data flow through dependencies that exist only in the deployed system. Because delivery pipelines cannot include a full staging environment for every change , architectural risk questions are often answered without executable evidence.

Digital twins couple a virtual representation with a physical system . Mapping studies report that digital-twin engineering remains largely ad hoc , that synchronisation between model and system is rarely defined precisely , and that fidelity is seldom measured or bounded .

#### Problem and contributions.

We address the model-driven engineering of a *pre-deployment architectural digital twin prototype* for distributed publish–subscribe systems, implemented in the open-source Software-as-a-Graph () framework . Following , a digital twin *prototype* (DTP) is the virtual counterpart that exists before any physical instance; our physical stand-in is therefore an executable emulation generated from the architecture model, not a deployed system. The contributions are:

C1: A multi-view graph metamodel with formalised view derivation (§<a href="#sec:architecture" data-reference-type="ref" data-reference="sec:architecture">[sec:architecture]</a>).  
One typed graph yields a structural view ($\\Gs$, consumed by four failure simulators) and a dependency view ($\\Ga$) derived by seven rules stated as graph patterns; executable parity tests check that every consumer applies the same rules.

C2: A model-to-system (M2S) generator with stated correctness properties (§<a href="#sec:m2s" data-reference-type="ref" data-reference="sec:m2s">[sec:m2s]</a>).  
It compiles the architecture, its QoS contracts and a unified fault specification into a runnable Docker + Cyclone DDS deployment with trace links.

C3: System-to-model (S2M) calibration with an explicit consistency relation and identifiability limits (§<a href="#sec:s2m" data-reference-type="ref" data-reference="sec:s2m">[sec:s2m]</a>).  
A shared OpenTelemetry-shaped trace schema is mapped into calibrated simulator parameters; the calibrator abstains on parameters the traces cannot identify.

C4: An independence-bounded validation method (§<a href="#sec:fidelity" data-reference-type="ref" data-reference="sec:fidelity">[sec:fidelity]</a>).  
Every behaviour of the generated counterpart is classified as independent of, or shared with, the model, and only independent agreement is counted as fidelity evidence; the method is applied in a registered study, a follow-on registered study executed with protocol deviations, and a faithful blinded replication of its primary latency hypothesis, checked against closed-form structural references.

#### Research questions.

We evaluate the method through four questions (§<a href="#sec:evaluation" data-reference-type="ref" data-reference="sec:evaluation">[sec:evaluation]</a>): **RQ1**—do the twin’s artefacts apply the model’s semantics consistently? **RQ2**—which simulator parameters can be recovered from counterpart traces, and does calibration reduce error under misspecification? **RQ3**—where does the queue-flow simulator agree with the counterpart on behaviour that is independent of the shared model, and where does it diverge? **RQ4**—what does each twin service cost, and which delivery stage can afford it?

#### Why a generated middleware counterpart?

In safety-critical domains the target deployment often does not exist at design time, or cannot be subjected to thousands of destructive crashes and partitions. Our counterpart is not a second discrete-event simulator: it runs Cyclone DDS 11.0.1 processes in Docker containers over Linux bridge networking, OS scheduling and wall-clock time, with `docker kill`/`pause` and `tc` faults; only application business logic is replaced by timing stubs. It runs on a single machine, so it can test the simulator’s middleware and transport assumptions, not the latency of a multi-host production network (§<a href="#sec:threats" data-reference-type="ref" data-reference="sec:threats">[sec:threats]</a>); we complement it with one independently written, non-stub Cyclone DDS pipeline (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>).

#### Maturity, prior work and supplementary material.

On ’s ladder, the implemented system reaches a batch digital-shadow level *with respect to the generated counterpart* (§<a href="#sec:maturity" data-reference-type="ref" data-reference="sec:maturity">[sec:maturity]</a>); a digital twin of a deployed instance (continuous ingestion, topology-drift repair and engineer-in-the-loop actuation) is designed but not built (§<a href="#sec:livetwin" data-reference-type="ref" data-reference="sec:livetwin">[sec:livetwin]</a>). The dependency derivation extends a reduced rule subset published in . The four failure simulators are also used, as ranking oracles, in a companion manuscript on graph-learning criticality prediction that is currently under review; no results from it are reused here. Mapping tables, estimator thresholds, per-scenario matrices, code-invariance audits, control runs and reproduction commands are provided in Online Resource 1 (cited as Tables S1–S18).
