# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Container Counterpart


*Single-file Markdown mirror regenerated from `latex/sections/*.tex`.*


\#\# Abstract

Distributed publish–subscribe systems, such as those built on the Data Distribution Service (DDS), fail through cascades and outages that appear only in the assembled deployment. We present a model-driven method that builds a pre-deployment architectural digital twin prototype around one typed graph metamodel with enforced structural typing. One model instance yields a structural view for four failure simulators, a dependency view derived by seven formalised rules, and, via a model-to-system generator, an executable Docker and Cyclone DDS counterpart. A system-to-model calibrator maps a shared trace schema back to a discrete-event queue-flow simulator and abstains on unidentifiable parameters. Because the counterpart shares the model, we classify each behaviour as independent or shared and count only independent agreement as fidelity evidence. On 14 synthetic and open-source-inspired topologies emulated on one machine, modelling host contention lowered median-latency error on 11 of 13 topologies (0.38 to 0.26), yet 7 of 13 stayed above the 25% tolerance. Across seven topologies, 10-second partitions revealed two unmodelled Cyclone DDS mechanisms—multi-second rediscovery lag (0.21–4.39 s) and reliable writer retransmission—which a single scalar delay only partially closes. Infrastructure crash agreement is matched by a closed-form reference and shows consistency rather than fidelity. Calibration cut delivery error under parameter shifts on all 14 topologies, and noise-calibrated tolerances reduced held-out drift false positives to 0% (0/28) at 100% recall (24/24). Against an independent four-container DDS pipeline, calibration cut p95 latency error to 0.19 and ranked crashes accurately while exposing a reactive-cascade gap and a 2.9 s rediscovery lag.

\*\*Keywords:\*\* Digital twin engineering; Model-driven engineering; Multi-view modelling; Publish–subscribe middleware; Simulation fidelity; Calibration


# Introduction

Publish–subscribe middleware—including OMG DDS , ROS 2 , Kafka  and MQTT —underlies many safety- and mission-critical systems, such as air traffic management (ATM), autonomous vehicles and industrial control. Decoupling producers from consumers in space, time and synchronisation  makes such systems easier to evolve, but it hides non-local failure modes: a publisher, broker or host going down can propagate failure against the data flow through dependencies that exist only in the deployed system. Because delivery pipelines cannot include a full staging environment for every change , architectural risk questions are often answered without executable evidence.

Digital twins couple a virtual representation with a physical system . Mapping studies report that digital-twin engineering remains largely ad hoc , that synchronisation between model and system is rarely defined precisely , and that fidelity is seldom measured or bounded .

#### Problem and contributions.

We address the model-driven engineering of a *pre-deployment architectural digital twin prototype* for distributed publish–subscribe systems, implemented in the open-source Software-as-a-Graph (SaG) framework . Following , a digital twin *prototype* (DTP) is the virtual counterpart that exists before any physical instance; our physical stand-in is therefore an executable emulation generated from the architecture model, not a deployed system. The contributions are:

C1: A multi-view graph metamodel with formalised view derivation (§<a href="#sec:architecture" data-reference-type="ref" data-reference="sec:architecture">[sec:architecture]</a>).  
One typed graph yields a structural view (*G*<sub>*s**t**r**u**c**t*</sub>, consumed by four failure simulators) and a dependency view (*G*<sub>*a**n*</sub>) derived by seven rules stated as graph patterns; executable parity tests check that every consumer applies the same rules.

C2: A model-to-system (M2S) generator with stated correctness properties (§<a href="#sec:m2s" data-reference-type="ref" data-reference="sec:m2s">[sec:m2s]</a>).  
It compiles the architecture, its QoS contracts and a unified fault specification into a runnable Docker + Cyclone DDS deployment with trace links.

C3: System-to-model (S2M) calibration with an explicit consistency relation and identifiability limits (§<a href="#sec:s2m" data-reference-type="ref" data-reference="sec:s2m">[sec:s2m]</a>).  
A shared OpenTelemetry-shaped trace schema is mapped into calibrated simulator parameters; the calibrator abstains on parameters the traces cannot identify.

C4: An independence-bounded validation method (§<a href="#sec:fidelity" data-reference-type="ref" data-reference="sec:fidelity">[sec:fidelity]</a>).  
Every behaviour of the generated counterpart is classified as independent of, or shared with, the model, and only independent agreement is counted as fidelity evidence; the method is applied in two author-registered studies and checked against closed-form structural references.

#### Research questions.

We evaluate the method through four questions (§<a href="#sec:evaluation" data-reference-type="ref" data-reference="sec:evaluation">[sec:evaluation]</a>): **RQ1**—do the twin’s artefacts apply the model’s semantics consistently? **RQ2**—which simulator parameters can be recovered from counterpart traces, and does calibration reduce error under misspecification? **RQ3**—where does the queue-flow simulator agree with the counterpart on behaviour that is independent of the shared model, and where does it diverge? **RQ4**—what does each twin service cost, and which delivery stage can afford it?

#### Why a generated middleware counterpart?

In safety-critical domains the target deployment often does not exist at design time, or cannot be subjected to thousands of destructive crashes and partitions. Our counterpart is not a second discrete-event simulator: it runs Cyclone DDS 11.0.1 processes in Docker containers over Linux bridge networking, OS scheduling and wall-clock time, with `docker kill`/`pause` and `tc` faults; only application business logic is replaced by timing stubs. It runs on a single machine, so it can test the simulator’s middleware and transport assumptions, not the latency of a multi-host production network (§<a href="#sec:threats" data-reference-type="ref" data-reference="sec:threats">[sec:threats]</a>); we complement it with one independently written, non-stub Cyclone DDS pipeline (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>).

#### Maturity, prior work and supplementary material.

On ’s ladder, the implemented system reaches a batch digital-shadow level *with respect to the generated counterpart* (§<a href="#sec:maturity" data-reference-type="ref" data-reference="sec:maturity">[sec:maturity]</a>); a digital twin of a deployed instance (continuous ingestion, topology-drift repair and engineer-in-the-loop actuation) is designed but not built (§<a href="#sec:livetwin" data-reference-type="ref" data-reference="sec:livetwin">[sec:livetwin]</a>). The dependency derivation extends a reduced rule subset published in . The four failure simulators are also used, as ranking oracles, in a companion manuscript on graph-learning criticality prediction that is currently under review; no results from it are reused here. Mapping tables, estimator thresholds, per-scenario matrices and reproduction commands are provided in Online Resource 1 (cited as Tables S1–S15).


# Background and Related Work

## Digital twins: maturity and model-driven engineering

define the digital twin as a virtual representation of a physical asset throughout its life cycle and distinguish the digital twin *prototype* (DTP), which precedes any physical instance, from the digital twin *instance* (DTI) of a deployed asset and the *aggregate* (DTA) of many instances. identify fidelity as a central open issue. grade the data flow between model and object: *digital models* (manual both ways), *digital shadows* (automatic object-to-model) and *digital twins* (automatic both ways). argue that a twin needs a physical counterpart. ISO 23247-1 states equivalent requirements for manufacturing twins . We use Grieves’s vocabulary to place our work: before deployment we build a DTP whose physical role is played by a generated emulation, and we use Kritzinger’s ladder only to grade the data flow between the model and that emulation (§<a href="#sec:maturity" data-reference-type="ref" data-reference="sec:maturity">[sec:maturity]</a>).

Model-driven engineering (MDE) treats models as primary artefacts linked by automated transformations . and note the difficulty of managing heterogeneous models and of synchronising data and models, and report verification gaps in industrial twin platforms. (356 studies) found few systematic methods and evaluations; identified the quantification of fidelity and round-trip synchronisation as open issues for MDE of digital twins; and list traceability, uncertainty and consistency as grand challenges. introduce digital-twin engineering through an incubator case study. synthesise a twin’s information system from MontiArc and UML/P models, and TwinOps  combines AADL/Modelica with DevOps for an existing physical asset. We instead generate the twin’s physical stand-in from the architecture model.

Round-tripping between models is the subject of bidirectional transformation (BX) theory, which defines a consistency relation between two models and requires synchronisers to be well behaved . Our two directions are not a BX in that sense: M2S is a one-way generator and S2M is a statistical estimator. We therefore state a correctness property for M2S and a tolerance-based consistency relation for S2M (§<a href="#sec:transformations" data-reference-type="ref" data-reference="sec:transformations">[sec:transformations]</a>) rather than claiming BX laws.

## Runtime models, architectural analysis and emulation

*Models@run.time* keeps a causally connected self-representation for online adaptation ; our twin is used for offline pre-deployment verification and batch calibration. Architecture-level dependability and performance models include reliability modelling , the AADL Error-Model Annex , MARTE  and Palladio . Closest in scope, extend Palladio with a metamodel for event-based communication and a platform-aware model-to-model transformation for performance prediction of publish–subscribe architectures; they predict performance analytically and do not generate an executable counterpart. In robotics, ROSDiscover  and HAROS  recover ROS architecture models statically for checking. For calibration, extract performance models from logs and CIPM  continuously calibrates Palladio models from monitoring. Because our counterpart is generated from the model, our S2M path must also establish which parameters are identifiable (§<a href="#sec:s2m" data-reference-type="ref" data-reference="sec:s2m">[sec:s2m]</a>) and which agreement is independent (§<a href="#sec:independence" data-reference-type="ref" data-reference="sec:independence">[sec:independence]</a>).

On the execution side, Mininet  and Containernet  emulate distributed topologies on one machine, and chaos engineering  and Filibuster  inject faults into running services. We draw on simulation validation  for non-circular validation; unlike computer-model calibration in the sense of , we do not fit an explicit discrepancy model, but report residual divergence descriptively.

## Positioning against related work

Table <a href="#tab:related_work" data-reference-type="ref" data-reference="tab:related_work">[tab:related_work]</a> compares representative approaches on five capabilities. The columns were chosen by us to reflect this paper’s contributions, so the comparison shows where the approaches differ in scope rather than ranking them; for this work, partial marks record limits discussed in §<a href="#sec:threats" data-reference-type="ref" data-reference="sec:threats">[sec:threats]</a>.

<div class="tabularx">

@&gt;p0.27 Y c c c c c@ Approach & Primary focus & Views & M2S & Faults & S2M+Id & Fidelity  
& MontiArc + UML/P DT information-system synthesis & ∘ & – & – & – & –  
TwinOps  & AADL/Modelica + DevOps for CPS twins & ∘ & – & – & – & –  
& Conceptual MDE + data life-cycle framework & ∘ & – & – & ∘ & –  
& DT platform requirements & MDE mapping study & ∘ & – & – & ∘ & ∘  
Palladio events  & Performance models of event-based architectures & ∘ & – & – & – & –  
Palladio + CIPM  & Continuous calibration of architectural performance models & ∘ & – & – & ∘<sup>*a*</sup> & –  
AADL EMV2  & Architecture-level fault & error modelling & ∘ & – & ∘ & – & –  
ROSDiscover / HAROS  & Static recovery and checking of ROS architectures & ∘ & – & – & – & –  
Containernet  & Container-based network emulation testbed & – & • & – & – & –  
Filibuster  & Service-level fault injection in microservices & – & – & ∘ & – & –  
**This work (SaG)** & **Pre-deployment architectural DTP for pub–sub middleware** & • & • & ∘<sup>*b*</sup> & • & ∘<sup>*c*</sup>  
  

</div>


# Requirements, Metamodel and Twin Architecture

Figure <a href="#fig:architecture" data-reference-type="ref" data-reference="fig:architecture">[fig:architecture]</a> shows the twin’s artefacts and transformations around a single architecture model instance. We state the engineering requirements (§<a href="#sec:requirements" data-reference-type="ref" data-reference="sec:requirements">1.1</a>), define the multi-view metamodel and its derivation rules (§<a href="#sec:metamodel" data-reference-type="ref" data-reference="sec:metamodel">1.2</a>), and outline the services and maturity level (§<a href="#sec:services" data-reference-type="ref" data-reference="sec:services">1.3</a>).

![image](figures/fig1_architecture.png)

**Fig. 1** Artefacts and transformations of the architectural digital twin prototype. Left lane: artefacts of the generated counterpart, which plays the physical role (dashed borders); right lane: the virtual side. Double border: the single model instance; thick border: engineering services. Solid arrows: generation and data flow; dashed arrow: calibrated parameters overriding the declared ones; dotted arrow: batch, engineer-triggered re-calibration when drift is detected. Calibration and fidelity comparison involve only the queue-flow simulator *I*<sub>*d**y**n*</sub>; one fault vocabulary drives both sides, and hybrid verification probes the counterpart only for shortlisted faults

## Requirements and architectural tensions

We distil seven domain-independent engineering requirements from publish–subscribe dependability challenges  and open challenges in model-driven digital-twin engineering :

-   **R1 (Single source of truth):** every twin artefact is derived from one model instance by defined transformations (§<a href="#sec:metamodel" data-reference-type="ref" data-reference="sec:metamodel">1.2</a>, §<a href="#sec:m2s" data-reference-type="ref" data-reference="sec:m2s">[sec:m2s]</a>).

-   **R2 (Semantic consistency):** all consumers of derived dependencies apply the same rules, checked by executable tests (§<a href="#sec:consistency" data-reference-type="ref" data-reference="sec:consistency">[sec:consistency]</a>).

-   **R3 (Substrate separation):** simulators read raw structural relations only, never derived analysis edges, so simulation cannot restate analysis inputs (§<a href="#sec:metamodel" data-reference-type="ref" data-reference="sec:metamodel">1.2</a>).

-   **R4 (Executable counterpart):** when the real system is unavailable, the model compiles to a runnable middleware deployment under the same faults (§<a href="#sec:m2s" data-reference-type="ref" data-reference="sec:m2s">[sec:m2s]</a>).

-   **R5 (Calibration from telemetry):** pre-deployment guesses are re-estimated from traces, and non-identifiable parameters are disclosed (§<a href="#sec:s2m" data-reference-type="ref" data-reference="sec:s2m">[sec:s2m]</a>).

-   **R6 (Measured fidelity):** simulator–counterpart agreement is measured against declared tolerances and reported as advisory information; it never decides whether a build passes (§<a href="#sec:fidelity" data-reference-type="ref" data-reference="sec:fidelity">[sec:fidelity]</a>).

-   **R7 (Drift detection):** model–system divergence triggers batch re-calibration or an engineer-reviewed model repair (§<a href="#sec:livetwin" data-reference-type="ref" data-reference="sec:livetwin">[sec:livetwin]</a>; topology drift designed only).

These requirements create four tensions. **R1 vs. R3** requires a strict view boundary within one model instance. **R4 vs. R6**: a model-generated counterpart agrees with the model partly by construction, which requires an independence analysis (§<a href="#sec:independence" data-reference-type="ref" data-reference="sec:independence">[sec:independence]</a>). **R5 vs. R6** requires calibration and evaluation traces to be disjoint (§<a href="#sec:protocol" data-reference-type="ref" data-reference="sec:protocol">[sec:protocol]</a>). **R7 depends on R5 and R6**, because drift is a fidelity breach on new data against a calibrated baseline with known noise.

## Multi-view metamodel: one instance, two views

<div class="definition">

An architecture model is a tuple 𝒢 = (*V*, *E*, *τ*<sub>*V*</sub>, *τ*<sub>*E*</sub>, *w*<sub>*V*</sub>, *w*<sub>*E*</sub>) where *τ*<sub>*V*</sub> : *V* → 𝒯<sub>*V*</sub> = {Application, Library, Topic, Broker, Node, NetworkDevice} types the vertices and *E* ⊆ *V* × *V* × 𝒯<sub>*E*</sub> is a set of typed edges, with $\\mathcal{T}\_E = \\mathcal{T}\_s \\cup \\{\\textsc{depends\\\_on}\\}$ and $\\mathcal{T}\_s = \\{\\textsc{publishes\\\_to}, \\textsc{subscribes\\\_to}, \\textsc{routes}, \\textsc{runs\\\_on}, \\textsc{connects\\\_to}, \\textsc{uses}\\}$. Parallel edges between two vertices therefore differ in type (derived edges additionally carry a rule label), and *τ*<sub>*E*</sub>(*u*, *v*, *k*) = *k*. *E* is partitioned into structural edges *E*<sub>*s*</sub> = {*e* : *τ*<sub>*E*</sub>(*e*) ∈ 𝒯<sub>*s*</sub>} and derived edges $E\_d = \\{e : \\tau\_E(e) = \\textsc{depends\\\_on}\\}$. Weights *w*<sub>*V*</sub> : *V* → \[*w*<sub>min</sub>, 1\] and *w*<sub>*E*</sub> : *E* → \[*w*<sub>min</sub>, 1\] use a floor *w*<sub>min</sub> = 0.01, which keeps every weight positive so that the products and harmonic means below are always defined.

</div>

Figure <a href="#fig:metamodel" data-reference-type="ref" data-reference="fig:metamodel">[fig:metamodel]</a> shows the abstract syntax as a class diagram, with the attributes of each vertex type (full list in Online Resource 1, Table S1). Two well-formedness constraints apply. **WF1 (typing)**: every structural edge connects the vertex types shown in Figure <a href="#fig:metamodel" data-reference-type="ref" data-reference="fig:metamodel">[fig:metamodel]</a>. **WF2 (identity)**: every vertex has a non-empty identifier and every edge names both endpoints. Both WF1 and WF2 are enforced at import by `validate_well_formedness`; automated tests check that all 49 committed scenario and network JSON files (40,164 structural edges) satisfy both constraints and that malformed graphs are rejected (§<a href="#sec:consistency" data-reference-type="ref" data-reference="sec:consistency">[sec:consistency]</a>).

![image](figures/fig2_metamodel.png)

**Fig. 2** Abstract syntax of the architecture metamodel as a class diagram. Solid boxes: vertex types; dashed boxes: abstract groupings introduced only to state WF1 compactly (*SoftwareComponent* for applications and libraries, *NetworkElement* for nodes and network devices). Open triangles: generalisation; arrows: the six structural relation types of *E*<sub>*s*</sub>, from source type to target type; <span class="smallcaps">connects\_to</span> is undirected. Multiplicities are omitted: every relation is many-to-many. Every vertex and edge also carries a weight in \[*w*<sub>min</sub>, 1\]

Each instance gives rise to two views: the **structural view** *G*<sub>*s**t**r**u**c**t*</sub> = (*V*, *E*<sub>*s*</sub>) and the **analysis view** *G*<sub>*a**n*</sub>(ℓ), the derived edges *E*<sub>*d*</sub> projected onto a layer ℓ ∈ {app, infra, mw, system}. Table <a href="#tab:rules" data-reference-type="ref" data-reference="tab:rules">[tab:rules]</a> states the seven derivation rules as graph patterns; each match of a premise yields one <span class="smallcaps">depends\_on</span> edge from the dependent to its dependency, against the direction of data flow. Rules 1–5 extend the reduced subset of . Rule 7 fires only when the model declares <span class="sans-serif">NetworkDevice</span>s; none of the scenarios in Studies 1–2 does, while our post-Study-2 partition evaluation exercises Rule 7 and switch crashes on `atm_two_tier` (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>).

<div class="tabularx">

@l Y l l@ Rule & Premise & Derived edge & Weight  
& $s \\xrightarrow{U^{\\le 3}} s' \\xrightarrow{\\textsc{sub}} t \\xleftarrow{\\textsc{pub}} p' \\xleftarrow{U^{\\le 3}} p$, *s* ≠ *p* & *s* → *p* & 1 − ∏<sub>*t* ∈ *T*<sub>*s**p*</sub></sub>(1 − *w*(*t*))  
2 & $a \\xrightarrow{\\textsc{pub} \\mid \\textsc{sub}} t \\xleftarrow{\\textsc{routes}} b$ & *a* → *b* & 1 − ∏<sub>*t* ∈ *T*<sub>*a**b*</sub></sub>(1 − *w*(*t*))  
3 & $h\_1 \\xleftarrow{\\textsc{runs\\\_on}} a \\to x \\xrightarrow{\\textsc{runs\\\_on}} h\_2$ (by Rule 1 or 2), *h*<sub>1</sub> ≠ *h*<sub>2</sub> & *h*<sub>1</sub> → *h*<sub>2</sub> & max<sub>*d* ∈ *D*<sub>*h*<sub>1</sub>*h*<sub>2</sub></sub></sub>*w*<sub>*E*</sub>(*d*)  
4 & $h \\xleftarrow{\\textsc{runs\\\_on}} a \\to b$ (by Rule 2) & *h* → *b* & max<sub>*d* ∈ *D*<sub>*h**b*</sub></sub>*w*<sub>*E*</sub>(*d*)  
5 & $c \\xrightarrow{\\textsc{uses}} l$ & *c* → *l* & 2*w*(*c*)*w*(*l*)/(*w*(*c*) + *w*(*l*))  
6 & $b\_1 \\xrightarrow{\\textsc{runs\\\_on}} h \\xleftarrow{\\textsc{runs\\\_on}} b\_2$, *b*<sub>1</sub> ≠ *b*<sub>2</sub> & *b*<sub>1</sub> → *b*<sub>2</sub>, *b*<sub>2</sub> → *b*<sub>1</sub> & max<sub>*h*</sub>*w*(*h*)  
7 & *h*<sub>1</sub> → *h*<sub>2</sub> (by Rule 3), and every <span class="smallcaps">connects\_to</span> path from *h*<sub>1</sub> to *h*<sub>2</sub> crosses device *d* & *h*<sub>1</sub> → *d* & max<sub>*h*<sub>2</sub></sub>*w*<sub>*E*</sub>(*h*<sub>1</sub>, *h*<sub>2</sub>)  

</div>

#### Aggregation semantics.

Rules 1–2 combine the topics mediating a dependency by probabilistic union, which treats a failure of each topic as an independent event; adding a mediating topic can then only increase coupling. Rules 3, 4 and 7 lift application-level dependencies to hosts. There the independence assumption fails, because the lifted dependencies share hosted applications and topics, and the union saturates (91–100% of host–host edges reach  ≥ 0.95 on our corpus). We therefore use the worst case: a host is exposed to the most critical dependency it carries. Rule 6 makes co-hosted brokers share the fate of their host; the two opposite edges form a 2-cycle in *G*<sub>*a**n*</sub>.

Crucially, *analysis consumes *G*<sub>*a**n*</sub> while simulation consumes *G*<sub>*s**t**r**u**c**t*</sub> only* (R3). Simulators that need dependency arcs (*I*<sub>*M*</sub> and library-chain fault injection) re-derive them from *G*<sub>*s**t**r**u**c**t*</sub>; tests check that the re-derivation agrees with the analysis view arc for arc and weight for weight (§<a href="#sec:consistency" data-reference-type="ref" data-reference="sec:consistency">[sec:consistency]</a>).

## Twin services and maturity

<span id="sec:maturity" label="sec:maturity">\[sec:maturity\]</span>

The twin offers four engineering services: (1) **what-if failure analysis** through four simulators on *G*<sub>*s**t**r**u**c**t*</sub>—cascade reachability (*I*<sup>\*</sup>), multi-layer composite (*I*<sub>*c**o**m**p*</sub>), discrete-event SimPy  queue-flow delivery loss (*I*<sub>*d**y**n*</sub>; opt-in extensions in Online Resource 1, §S1) and upstream change ripple (*I*<sub>*M*</sub>); (2) **placement verification**, which re-scores optimiser placements by replica-aware failure simulation; (3) **change gating**, which blocks a build only on newly introduced structural defects and reports impact rankings as advisory information (fidelity results never gate, R6); and (4) **hybrid two-tier verification** (`saag-simulate hybrid-verify`): baseline calibration, calibrated *I*<sub>*d**y**n*</sub> screening of all candidate faults, a deterministic shortlist of top-*K* targets, disagreements and controls, and targeted counterpart probing of the shortlist, with machine-readable caveats.

Table <a href="#tab:maturity" data-reference-type="ref" data-reference="tab:maturity">[tab:maturity]</a> grades the data flow between the model and its counterpart on ’s ladder. Before deployment the counterpart is the generated emulation, so the implemented system is a DTP in ’s sense; the digital-twin rung refers to a deployed instance (a DTI) and is designed only. M2S and S2M are automated, but an engineer starts each run and acts on its report.

<div class="tabularx">

@&gt;p0.2 Y Y l@ Level & Model → counterpart & Counterpart → model & Status  
Digital model & Model authored or generated; analysis and simulation run on it & None & built  
Generated counterpart (DTP) & Model compiled automatically into a Docker + DDS deployment and chaos plan (§<a href="#sec:m2s" data-reference-type="ref" data-reference="sec:m2s">[sec:m2s]</a>) & None & built  
Digital shadow (batch, emulated counterpart) & As above & Automated trace calibration, fidelity reports and noise-calibrated batch drift detection evaluated on held-out runs (§<a href="#sec:s2m" data-reference-type="ref" data-reference="sec:s2m">[sec:s2m]</a>–§<a href="#sec:rq2" data-reference-type="ref" data-reference="sec:rq2">[sec:rq2]</a>); declared latency tolerances fail without baseline noise calibration & built  
Digital twin (deployed instance) & Engineer-approved decisions pushed to the deployed system & Continuous ingestion; topology-drift diffing and repair proposals (§<a href="#sec:livetwin" data-reference-type="ref" data-reference="sec:livetwin">[sec:livetwin]</a>) & designed  

</div>


# Round-Trip Engineering: Model-to-System Generation and System-to-Model Calibration

The two directions of the twin are deliberately asymmetric. M2S is a one-way generator from the model to an executable counterpart; S2M is a statistical estimator from counterpart traces to simulator parameters. Neither is a bidirectional transformation in the sense of BX theory : S2M does not update the architecture model and no round-trip laws are claimed. Instead, M2S has stated correctness properties and S2M has an explicit, tolerance-based consistency relation.

## Model to system (M2S): generating the executable counterpart

<span id="sec:tracelinks" label="sec:tracelinks">\[sec:tracelinks\]</span>

To satisfy R4 before deployment, M2S compiles one model instance into a Docker + Cyclone DDS deployment (one container per modelled host) in three stages (Figure <a href="#fig:m2s" data-reference-type="ref" data-reference="fig:m2s">[fig:m2s]</a>). Messages traverse real Cyclone DDS 11.0.1 wire protocols, Linux bridge networking, OS scheduling and kernel-level `tc`/`docker` faults; application business logic is replaced by timing stubs. QoS and chaos mapping tables are given in Online Resource 1 (Tables S2–S3).

![image](figures/fig3_m2s.png)

**Fig. 3** The model-to-system (M2S) transformation in its three stages (§<a href="#sec:m2s" data-reference-type="ref" data-reference="sec:m2s">1.1</a>) and where each correctness property P1–P4 is checked. Stage 1 resolves all runtime semantics once into `deployment.json`, using the functions that also configure the simulators (dotted arrow); this sharing is the source of the dependent rows of Table <a href="#tab:independence" data-reference-type="ref" data-reference="tab:independence">[tab:independence]</a>. Stage 2 maps the plan onto DDS: QoS policies, relay processes for brokers (DDS itself has no brokers), standby instances for replicas and timing stubs for application logic. Stage 3 emits the build context, compiles fault specifications into timed chaos actions and carries modelled element identifiers into telemetry. Double border: model; dashed border: running counterpart

1.  **Deployment plan:** resolves topic rates, QoS contracts, broker routes, host residents, replicas, trigger policies and mean service times (sized to a 0.65 target utilisation) once into `deployment.json`, using the same functions that configure the simulators. Disagreements between simulator and counterpart therefore cannot come from divergent readings of the model.

2.  **Middleware mapping and stub runtime:** maps each topic’s QoS contract (reliability, durability, history depth, deadline, priority, payload size, 1 s automatic liveliness lease) to Cyclone DDS policies. DDS has no brokers, so a modelled *broker* is emulated by a relay process bridging an ingress and an egress partition, with 1 s active/standby lease failover; relay endpoints are excluded from application DDS status. *Replicas* run one instance per host; the lowest identifier is active and warm standbys take over after 1 s. Each stub runs publisher threads, one worker thread servicing bounded queues, and a DDS WaitSet poller thread (listener callbacks on DDS receive threads would stall on the Python global interpreter lock).

3.  **Pinned build context, unified faults and trace links:** emits a Dockerfile, a Compose file (shared bridge with `NET_ADMIN`), pinned Cyclone DDS 11.0.1 and a snapshot of the framework code. One `FaultSpec` list drives both the simulators and chaos compilation: `docker kill`/`pause` for hosts, polled control files for application and broker faults, and `tc` ingress drops for link and device partitions. Faults the counterpart cannot execute (buffer leaks, redelivery storms, host-level omissions) are logged as machine-readable `caveats`. Containers, DDS topics, control files and telemetry carry the modelled element identifiers, which gives trace links by construction .

#### Correctness properties of M2S.

We do not prove M2S correct; we state four properties and check each with executable tests (34 tests, Online Resource 1, Table S6). **P1 (plan preservation):** every topic, route, host resident and replica of 𝒢 appears in the plan with the rate and service time the simulators use. **P2 (QoS mapping):** every topic QoS contract maps to the DDS policy set of Table S2. **P3 (fault compilation):** every supported `FaultSpec` compiles to a chaos action on the same modelled element, and every unsupported one to a caveat. **P4 (behavioural parity in process):** run in process without Docker, the generated runtime reproduces the simulator’s fault cascades (stall sets) and DDS-status counters on test topologies. P4 holds by design in process; whether it survives real middleware is exactly what the fidelity assessment of §<a href="#sec:fidelity" data-reference-type="ref" data-reference="sec:fidelity">[sec:fidelity]</a> measures.

## System to model (S2M): telemetry, calibration and identifiability

<span id="sec:identifiability" label="sec:identifiability">\[sec:identifiability\]</span>

The S2M transformation maps observed traces into a *calibrated profile* overriding declared values in *I*<sub>*d**y**n*</sub> (R5), recording provenance per fitted value and abstaining when telemetry cannot identify a parameter. Both *I*<sub>*d**y**n*</sub> and the counterpart emit the same OpenTelemetry-shaped JSON-lines schema (seven operational event types—`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`—plus `health` for operational summaries; specification and estimator thresholds in Online Resource 1, §S3), thereby eliminating dual-parser drift.

In the post-warm-up window, the calibrator fits six parameter groups: (1) *outage-robust topic rates* (active duration minus crash silence gaps); (2) *application and broker service times* (exponential or lognormal, fitted from `deliver`+`deadline_miss` and `forward` events respectively, with `deadline_miss` included to avoid the 45% survivor bias observed on ATM); (3) *workload burstiness* (periodic, Poisson or a Markov-modulated Poisson process, MMPP, chosen from the inter-arrival coefficient of variation, CV, and Fano-factor segmentation); (4) *trigger policies* (*periodic*, *any-of*, *all-of* or `k_of_n:K`) derived from emission rates across input-freshness states when discriminating outages occur, abstaining otherwise; (5) *post-partition rediscovery lag* (`rediscovery_delay_s`), estimated from cross-partition heal-to-resume deliveries when a partition trace is supplied and left unset otherwise; and (6) *incremental exponential-moving-average (EMA) updates* (`update_profile`, *α* = 0.5) for rolling re-calibration. Semantically mismatched slots used by other simulators (e.g. per-edge failure correlations) are intentionally left blank.

#### Consistency relation.

Let *θ* be a parameter profile, *σ*(𝒢, *θ*) the trace *I*<sub>*d**y**n*</sub> produces under it, and *τ* an observed trace in the shared schema. For each steady-state metric *m* (topic rate, delivery rate, p50 and p95 latency) with tolerance *ε*<sub>*m*</sub> (Online Resource 1, Table S4), let *s*<sub>*m*</sub>(*σ*, *τ*) be the share of entities whose relative error is within *ε*<sub>*m*</sub>. We define
*C**o**n**s*(*θ*, *τ*) ⇔ ∀*m*: *s*<sub>*m*</sub>(*σ*(𝒢, *θ*), *τ*) ≥ 0.8 ∧ \|*m**i**s**s*<sub>*σ*</sub> − *m**i**s**s*<sub>*τ*</sub>\| ≤ 0.05,
where *m**i**s**s* is the deadline-miss share. Calibration seeks a profile *θ̂* with *C**o**n**s*(*θ̂*, *τ*<sub>*c**a**l*</sub>) on a calibration trace and is evaluated on a disjoint trace *τ*<sub>*e**v**a**l*</sub>; batch drift detection (R7) reports ¬*C**o**n**s*(*θ̂*, *τ*<sub>*n**e**w*</sub>) on new data, with optional noise-calibrated tolerances *ε̂*<sub>*m*</sub> = max (*ε*<sub>*m*</sub><sup>*d**e**f*</sup>, 1.25 *q*<sub>0.85</sub>) fitted from nominal baseline runs (`calibrate_tolerances`) and separate delivery- and latency-family flags. Eq. <a href="#eq:cons" data-reference-type="eqref" data-reference="eq:cons">[eq:cons]</a> is a test, not an estimator objective: the estimators above fit each parameter group separately.

We verify parameter recovery as automated tests (Table <a href="#tab:identifiability" data-reference-type="ref" data-reference="tab:identifiability">[tab:identifiability]</a>) on the synthetic 74-component ATM scenario, generated from an ATM domain template (60 s fault-free and 200 s staggered-outage traces) plus small synthetic unit round trips (2–5 apps, one seed). The negative rows are a modelling result in their own right: periodic traces cannot narrow staleness windows or latent burstiness, so twin conclusions that depend on them must keep that uncertainty.

<div class="tabularx">

@l l Y@ Parameter & Recovered? & Evidence  
  
Topic rates & yes & median relative error 3% (outage-robust on fault traces)  
App service mean & CV & yes & median relative error 1%; all 30 apps within  ≤ 3.6 standard errors  
Trigger policy & yes, if observable & 16–17 of 17 apps with inputs/outputs answered, 100% correct across true staleness windows of 2, 3 or 6 periods  
Staleness window & no & no estimator; not determined by trace  
Workload burstiness & no, if periodic & periodic declared workload leaves burst ratio unobservable  
  
Broker service mean & CV & yes & from `forward` events of simulator and testbed relays  
`k_of_n:K` trigger policy & yes & *K* = 2 identified on 3-input app from partial-outage ramp  
Workload burstiness (MMPP) & yes, if bursty & burst ratio 4.0 recovered in 1.5–6.0; burst fraction 0.1 in 0.02–0.35; zero false positives on periodic/Poisson traces  
Rediscovery lag & yes, if partitioned & estimated from cross-partition heal-to-resume deliveries; abstains (`None`) on fault-free traces  

</div>


# Fidelity Assessment and Registered Studies

Fidelity is among the least operationalised characteristics of digital twins . We operationalise it in three comparison dimensions (§<a href="#sec:dimensions" data-reference-type="ref" data-reference="sec:dimensions">1.1</a>), separate independent runtime evidence from shared construction (§<a href="#sec:independence" data-reference-type="ref" data-reference="sec:independence">1.2</a>), and fix the confirmatory analyses in two registered studies (§<a href="#sec:protocol" data-reference-type="ref" data-reference="sec:protocol">1.3</a>).

## Fidelity dimensions

Every fidelity report compares one simulated trace (*I*<sub>*d**y**n*</sub>) with one observed trace in the shared schema of §<a href="#sec:s2m" data-reference-type="ref" data-reference="sec:s2m">[sec:s2m]</a>; reports are advisory and never gate a build (R6):

-   **Steady state:** per-element relative errors against declared tolerances (5% topic publication rate, 10% reader delivery rate, 25% p50 and 35% p95 latency, 0.05 absolute deadline-miss share; Online Resource 1, Table S4).

-   **Fault response:** the observed impact *I*<sub>*o**b**s*</sub>(*v*) applies *I*<sub>*d**y**n*</sub>’s delivery-loss definition (lost deliveries over surviving readers) to an observed trace. Applied to a simulated trace, the estimator reproduces the engine’s own *I*<sub>*d**y**n*</sub> to within 0.0002 on ATM, so it adds no error of its own. Rankings are compared by Spearman’s *ρ* and per-fault stall sets by Jaccard similarity *J*; a component *stalls* when it published before the fault and stays silent until the end of the run.

-   **Middleware status:** compares the entities with non-zero DDS status counters (liveliness, offered and requested deadline misses, lost, rejected and cache-replaced samples), excluding broker-relay endpoints.

## Independence analysis: what the counterpart can show

Because the counterpart is generated from the same model as the simulators, reporting agreement that holds by construction as fidelity would be circular . Table <a href="#tab:independence" data-reference-type="ref" data-reference="tab:independence">[tab:independence]</a> classifies the parts of the counterpart before any comparison and, in its last column, the hypotheses of §<a href="#sec:protocol" data-reference-type="ref" data-reference="sec:protocol">1.3</a> that each part bears on. A generated counterpart remains useful before deployment because it runs software the simulator does not model—Cyclone DDS discovery and delivery, kernel networking and OS scheduling—and can therefore contradict it, as the post-partition rediscovery delay of §<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a> shows. The strongest conclusion it can support concerns timing, middleware and transport behaviour of an emulated system under declared application behaviour; every `hybrid-verify` report repeats this bound as a machine-readable caveat.

<div class="tabularx">

@Y l Y l@ Counterpart part & Independent? & Consequence & Hypotheses  
DDS delivery, discovery and liveliness; OS scheduling; elapsed time; container kills and network partitions & yes & what fidelity results can speak to & H2.1; jitter in H2.3  
Topic rates, mean service times, queue bounds, failover rule, placement & no (same plan) & agreement is not evidence & H2.2a/b, H2.3, H1  
Trigger policies (reactive behaviour) & no (shared function) & reactive simulator vs. reactive counterpart is circular & O-react  
Late-sample handling & no (configured rule) & engine late-drop mode is never treated as truth & –  
Application logic & no (stubs) & no result covers real application behaviour & all  

</div>

## Two registered fidelity studies

For each study we committed a protocol to the public repository before running any simulator–counterpart comparison (exclusion, rerun and amendment rules and the claim tables are in Online Resource 1, Table S5). The registrations are git commits in our own repository, not entries in an external registry; the frozen protocol files will be archived with a persistent identifier on release. In both studies the unit of analysis is the *scenario* (avoiding pseudo-replication across components or seeds), and a fixed claim table maps each statistical decision to the conclusions it licenses.

Scenarios run at a rate scale *κ* ≤ 1: every topic rate is multiplied by *κ* so that the busiest host stays within the pilot capacity of *B*<sub>*h*</sub> = 3, 033 messages/s, and latency is compared only at *κ* = 1. The simulator configurations ("arms") are **S0**, the published *I*<sub>*d**y**n*</sub> engine; **S2**, S0 plus DDS deadline semantics, per-host processing stations (CPU contention), per-process random streams and replica awareness; and **S3**, S2 calibrated from a disjoint counterpart run. Study 1 also scored an intermediate arm, a reactive arm, a closed-form reference **R** (topic rate × readership of the failed publisher) and a shuffled-label instrument check (Online Resource 1, §S4).

#### Study 1 (frozen 16 November 2026; *n* = 8).

Of twelve candidate scenarios (eleven generated domains and ATM), nine passed a fault-free capacity gate at *κ* = 1; one more was withdrawn for compute cost by a blinded amendment, leaving *n* = 8. Under periodic open-loop behaviour, the primary hypothesis **H1** tested whether S2 ranks publisher-crash impact better than S0 (one-sided exact Wilcoxon signed-rank test , *α* = 0.05, Hodges–Lehmann (HL) estimate with 95% CI, equivalence by two one-sided tests against *δ* = 0.05), with Holm-corrected secondary tests H2–H5.

#### Study 2 (frozen 24 November 2026; *n* = 14).

Study 2 was designed after Study 1’s results were known, to test the parts that Study 1 had not isolated. It reuses Study 1’s eight scenarios, restores the withdrawn one, and adds five hand-curated topologies inspired by open-source systems (§<a href="#sec:evaluation" data-reference-type="ref" data-reference="sec:evaluation">[sec:evaluation]</a>); one of these runs at *κ* = 0.74 and is excluded from latency. The primary hypothesis **H2.1** tests whether S2 has lower steady-state p50 latency error than S0 (*n* = 13, one-sided exact Wilcoxon). Four Holm-corrected secondary hypotheses use two-sided tests, as in Study 1’s protocol, so that an effect in the unexpected direction would also be detected: **H2.2a/b**, broker and host crash ranking *ρ* and stall-set *J* against a fixed threshold of 0.85; **H2.3**, delivery error of S2 vs. S3 on a counterpart whose rates and service times were deliberately misspecified; and **H2.4**, error on probabilistic message omission (*p* = 0.5) at the top three publishers vs. an unscaled crash reference. As Table <a href="#tab:independence" data-reference-type="ref" data-reference="tab:independence">[tab:independence]</a> shows, only H2.1 targets an independent row; H2.2 and H2.3 are determined mainly by shared construction, which §<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a> tests against closed-form references.

#### Deviations.

Study 2 departed from its protocol in four ways (Table <a href="#tab:deviations" data-reference-type="ref" data-reference="tab:deviations">[tab:deviations]</a>). Most seriously, its runner implemented neither the registered validity checks with reruns nor the registered blinding: it computed each scenario’s simulator–counterpart comparison as soon as that scenario finished, although analysis code and hypotheses were frozen beforehand. Separately, its protocol discloses that the stall rule was changed before the freeze, after Study 1’s `healthcare` result had shown a false stall (a slow publisher whose normal gap exceeded the silence window): the silence window now also covers 1.5× each publisher’s largest pre-fault gap. The change was informed by an outcome, so §<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a> reports its effect on Study 1’s data. The study ran all brokers and hosts as fault targets, which raised the cost well above the budget. Three pre-registered descriptive analyses were not executed, and per-run traces were not archived, which limits post-hoc analysis to Study 1’s data and Study 2’s simulated side.

<div class="tabularx">

@l Y Y@ Item & Registered & Executed  
Counterpart runs; machine time & 300–360 runs; 5–7 h & 853 runs (42 latency, 741 infrastructure = 247 targets × 3, 28 calibration, 42 omission); 17.95 h  
Descriptive analyses & multi-scenario partition rediscovery lag; drift TP/FP on H2.3 runs; S0 p95 attainment & not executed during Study 2 (drift TP/FP computed post hoc, and multi-scenario partition lag + held-out drift evaluated in post-Study-2 follow-ups, §<a href="#sec:rq2" data-reference-type="ref" data-reference="sec:rq2">[sec:rq2]</a>–§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>)  
Trace archiving & as in Study 1 & not done; only per-scenario medians were stored  
Run order, validity, blinding & seeded random order; validity checks with up to 2 reruns; no comparison before the sweep ends & fixed order; no validity checks; comparisons computed per scenario as it finished  

</div>


# Evaluation

We answer RQ1–RQ4 of §<a href="#sec:intro" data-reference-type="ref" data-reference="sec:intro">[sec:intro]</a>. Each number carries a provenance tag: **\[P\]** (prototype runs, regenerable from committed artefacts), **\[S1\]** or **\[S2\]** (the registered studies), **\[PH\]** (post-hoc analyses of saved study artefacts; Online Resource 1, Tables S11–S12), or **\[F\]** (post-Study-2 follow-up Docker evaluations added during revision to close specific review gaps; Tables S13–S15).

#### Subjects.

All subjects are architecture models in our byte-reproducible corpus : a synthetic 74-component ATM scenario, a two-tier network variant with four <span class="sans-serif">NetworkDevice</span> switches/routers (`atm_two_tier`), and a five-member ATM scale family (29–444 components), all generated from ATM templates; eleven scenarios generated from other domain templates; two pilots excluded from the studies (`tiny_system`: 4 hosts, 12 applications, 2 brokers; and an integration-hub pilot); five hand-curated topologies inspired by open-source systems (Autoware.universe, EdgeX Foundry, Home Assistant, Train-Ticket and a cloud microservices benchmark; 22–41 applications, 6–8 hosts); and one independently authored four-container Cyclone DDS robotics pipeline (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">1.3</a>) that imports no SaG code. For the five open-source-inspired topologies, component and topic names follow the projects’ documentation, while rates, QoS, placement and brokers were chosen by us and request–response interactions were mapped to topics; they are not extracted from the running systems.

## RQ1: Consistency across twin artefacts

Consistency is *tested*, not verified: 116 executable tests run in continuous integration \[P\]. They cover WF1 edge-typing and WF2 identity enforcement across all 49 committed scenario and network JSON files (40,164 structural edges) plus negative malformed-graph checks (9 tests), rule-by-rule <span class="smallcaps">depends\_on</span> parity between the simulator’s re-derivation and the repository (15 tests, at least one per rule), in-memory vs. graph-database repository parity (3), the absence of derived-edge reads in simulation code (1), separation of the labelling and validation simulators (8), byte-identical scenario regeneration (21), the M2S properties P1–P4 (34), `hybrid-verify` contracts (21), and the post-Study-2 rediscovery-lag and noise-calibrated drift contracts (4; Online Resource 1, Table S6). On `atm`, `microservices`, `hub_and_spoke`, `av` and `atm_two_tier`, the simulator’s derivation agrees with the repository’s arc for arc and weight for weight; Rule 7 is exercised by unit tests and by the `atm_two_tier` switch-crash evaluation (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">1.3</a>).

The tests found two real defects. The simulator’s original re-derivation implemented one rule of seven and silently set *I*<sub>*M*</sub> to zero for every scored component; and the in-memory repository counted a topic twice under Rule 1 when it was reachable both directly and through a library (up to *Δ**w* = 0.374 on `av`). Both are fixed, and the parity tests above now pin the corrected behaviour \[P\].

**Answer to RQ1.** Import-time well-formedness checks (WF1–WF2) and executable parity tests keep the metamodel and derivation rules consistent across the simulator, the two repositories and the generated counterpart’s plan; they found and now guard against two silent defects. They give evidence of consistency on the tested scenarios, not a proof.

## RQ2: Calibration identifiability, recovery and drift

#### Identifiability.

Table <a href="#tab:identifiability" data-reference-type="ref" data-reference="tab:identifiability">[tab:identifiability]</a> shows that on the synthetic ATM scenario calibration recovers topic rates to within 3%, application service means and CVs to within 1%, and observable trigger policies with 100% accuracy, while staleness windows and periodic burstiness are not identifiable \[P\]. On Study 1’s unperturbed counterparts, S2 already had zero delivery error in 7 of 8 scenarios, so calibration had nothing to correct (H5 not significant) \[S1\].

#### Recovery under misspecification.

We perturbed the counterpart’s plan ( + 50%/ − 35% on 40% of topic rates and 2× service time on the busiest host), calibrated *I*<sub>*d**y**n*</sub> on one run and evaluated on a disjoint run. On three Docker counterparts \[P\], batch calibration cut median delivery error by 77% on `tiny_system` (0.277 → 0.064), 96% on `atm` (0.053 → 0.002) and 87% on `autoware_ros2` (0.284 → 0.036), and p50/p95 latency error by 10–63%; three rolling EMA windows lowered delivery error monotonically on all three (Online Resource 1, Table S8). In Study 2 \[S2\], S3 had lower delivery error than S2 on all 14 topologies (median 0.082 → 0.018; H2.3). Because the perturbation acts on rates and service times—rows of Table <a href="#tab:independence" data-reference-type="ref" data-reference="tab:independence">[tab:independence]</a> that the counterpart reproduces by construction—these results show that the calibrator recovers known parameter shifts through real middleware, with DDS and scheduling jitter as the only independent ingredient. They are evidence that S2M works as a parameter-recovery round trip, not independent fidelity evidence.

#### Drift detection \[P, PH, F\].

At the declared tolerances, `detect_drift` (i.e. ¬*C**o**n**s*) flagged every perturbed run but also every unperturbed baseline (FP rate 1.00 on three scenarios) \[P\], so as configured it does not discriminate. A post-hoc split by metric family over 43 unperturbed and 17 perturbed runs \[PH\] shows why: the delivery-family conditions (topic rate, delivery rate, deadline misses) flag 12% of unperturbed runs (all five in one scenario, `iot_smart_city`) and 100% of perturbed runs, while the latency conditions flag 100% of both, because single-machine p50 latency error routinely exceeds the 25% tolerance even without drift (7 of 13 Study 2 topologies under S2).

To test whether baseline-calibrated tolerances fix the detector without overfitting, we ran a strict out-of-sample follow-up \[F\] (Online Resource 1, Table S14). Using `calibrate_tolerances` (1.25× the 85th percentile of nominal baseline error, floored at declared defaults) dropped held-out false positives from 100% to **0% (0/28)** while retaining **100% recall (24/24)**: across Study 1’s eight scenarios (calibrated on reps 0–2, tested on held-out reps 3–4 and Study 2 perturbed traces), FP fell from 16/16 to 0/16 with 8/8 TP; across four fresh Docker topologies (`tiny_system`, `atm`, `autoware_ros2`, `edgex`; calibrated on 3 nominal baselines), FP fell from 12/12 to 0/12 while detecting 8/8 rate+service shifts and **8/8 latency-only 3× slowdowns** (zero rate shift, 100% latency-family TP). Under a behavioural shift (*periodic* → *all-of*), the residual diagnostic correctly inferred *all-of* on two of three topologies and *any-of* on `atm` \[P\].

**Answer to RQ2.** Rates, service times and observable trigger policies are recoverable; staleness windows and periodic burstiness are not. Calibration recovers injected parameter shifts on every topology tested, which validates the S2M round trip rather than the simulator’s fidelity. Drift detection fails at the declared latency tolerances (FP 1.00), but noise-calibrated tolerances fitted from nominal baselines eliminate false positives out of sample (0/28) while detecting both rate shifts and latency-only slowdowns (24/24).

## RQ3: Agreement and divergence on independent behaviour

#### Smoke test, multi-scenario partition rediscovery and closed-loop update \[P, F\].

On `tiny_system` in Docker (4 containers, 1 Hz; Online Resource 1, Table S7), fault-free, host-crash and broker-failover runs agreed on stalled readers (*J* = 1.0) and on DDS `liveliness_alive_count` for all 15 readers, with per-reader delivery within 5.9%. An initial 10 s switch-crash partition on a two-host chain exposed a  ≈ 6 s post-heal silence where *I*<sub>*d**y**n*</sub> reconnected instantly \[P\].

To generalise that single observation and close the loop in *I*<sub>*d**y**n*</sub>, we ran a multi-scenario partition evaluation across seven Docker topologies with archived traces \[F\] (10 s `tc` partition isolating the busiest host, plus a 10 s `SW0` switch crash on `atm_two_tier` exercising Rule 7 and <span class="sans-serif">NetworkDevice</span> gating; Online Resource 1, Table S13). The data revealed *two* competing Cyclone DDS mechanisms omitted by *I*<sub>*d**y**n*</sub>: (1) *multi-second peer rediscovery lag* (per-scenario medians 0.21–4.39 s, overall median 0.98 s, per-stream maxima up to 6.63 s on `atm_two_tier` and 5.27–5.67 s on `autoware_ros2`/`edgex`), which extends effective outage past the 10 s cut on high-rate, `BEST_EFFORT`-heavy topologies (12.73 s on `autoware_ros2`, 11.78 s on `edgex`); and (2) *RTPS reliable writer-cache retransmission on heal*, which replays samples buffered during the cut and shortens effective outage below 10 s on `RELIABLE`-dominated topologies (8.90–9.07 s on `homeassistant`/`atm`/`atm_two_tier`, 5.74 s on `tiny_system`, 1.00 s on `healthcare`, and zero net loss on `tiny_system`’s 3 s cut under a 10 s lease). Extending *I*<sub>*d**y**n*</sub> with a single calibrated scalar *τ̂*<sub>*r**e**d**i**s**c*</sub> = 0.59 s (fitted strictly on `tiny_system` and `atm`) improved overall *I*<sub>*d**y**n*</sub> impact error on 3 of 5 held-out topologies (`atm_two_tier` 0.015 → 0.002, `autoware_ros2` 0.019 → 0.011, `edgex` 0.062 → 0.054) and cross-partition loss error on 2 of 5 (median 0.051 → 0.049), while slightly increasing error on retransmission-dominated topologies (`healthcare`, `homeassistant`). Full partition fidelity therefore requires modelling both SPDP participant expiry and RTPS reliable writer retransmission.

#### Steady-state latency \[S1, S2\].

Modelling per-host processing stations (S2) lowered p50 latency error relative to S0 on 11 of 13 full-rate topologies in Study 2 (median 0.376 → 0.258; HL  + 0.135 \[ + 0.071,  + 0.225\]; H2.1), consistent with Study 1’s descriptive 0.41 → 0.25. This is the clearest independent result, but it is an improvement, not attainment: under S2, 7 of 13 topologies remain above the 25% p50 tolerance and two (`iot_smart_city`, `healthcare`) became slightly worse; p95 error is within the 35% tolerance on all 13. Figure <a href="#fig:latency" data-reference-type="ref" data-reference="fig:latency">[fig:latency]</a> shows the change per topology.

![image](figures/fig4_latency.png)

**Fig. 4** Steady-state p50 latency error per topology in Study 2 \[S2\], from the published engine S0 (open circle) to S2 with per-host processing stations (filled circle). Dashed line: the declared 25% tolerance; seven of 13 topologies remain above it under S2. <sup>†</sup>Hand-curated topologies inspired by open-source systems. `cloud_microservices` runs at *κ* = 0.74 and is excluded from latency

#### Publisher crashes \[S1\].

Study 1’s primary contrast was inconclusive (HL  + 0.014 \[ − 0.002,  + 0.094\]; 25/256 for both superiority and equivalence): all arms and the closed-form reference R sat at the counterpart’s noise ceiling (median *ρ* ≈ 0.92 vs. a leave-one-repetition-out ceiling of 0.93). Under open-loop behaviour a publisher crash removes only its direct readers’ deliveries, which R computes from the shared plan; the contrast therefore exercised shared construction, not independent behaviour.

#### Infrastructure crashes against a structural reference \[S1, S2, PH\].

In Study 2, S2 ranked broker and host crash impact at median *ρ* = 0.979 (range 0.916–1.000) and matched observed stall sets exactly (*J* = 1.000) on all 14 topologies (H2.2a/b). To test whether this agreement needs the simulator, we compare it with a closed-form reference R<sub>*i**n**f**r**a*</sub> computed from the deployment plan alone: a crash stalls exactly the publishing components it removes (a host’s single-hosted residents) and loses their deliveries plus those of topics routed only by failed brokers. Study 2 did not store per-target observations, so the observed comparison uses Study 1’s eight scenarios (Figure <a href="#fig:infra" data-reference-type="ref" data-reference="fig:infra">[fig:infra]</a>; values in Online Resource 1, Table S11). There, R<sub>*i**n**f**r**a*</sub> ranks infrastructure impact as well as S2 (median *ρ* 0.993 vs. 0.984; at least as high in 6 of 8) and matches observed stall sets at least as well (median *J* 1.000 vs. 0.939). No broker crash stalled any reader in any scenario (42 broker targets), so broker stall agreement is agreement on the empty set. On Study 2’s 14 topologies, S2 and R<sub>*i**n**f**r**a*</sub> agree with each other at median *ρ* 0.993 and *J* 0.964 on the simulated side \[PH\]. We therefore read H2.2 as evidence that the simulator and the counterpart implement the same crash semantics, i.e. consistency of shared construction, not as independent fidelity evidence.

![image](figures/fig5_infra.png)

**Fig. 5** Infrastructure (broker and host) crashes on Study 1’s eight scenarios \[S1, PH\]: the simulator S2 (filled circle) and the closed-form structural reference R<sub>*i**n**f**r**a*</sub> computed from the deployment plan alone (open diamond), both scored against the observed counterpart. Left: rank correlation of crash impact; right: stall-set agreement under the current stall rule. The reference matches or exceeds S2 on stall sets in every scenario and on impact ranking in six of eight

#### Effect of the stall-rule change \[PH\].

Recomputing Study 1’s observed and simulated stall sets with the rule changed before Study 2’s freeze raises S2’s stall agreement on `healthcare` from 0.28 to 0.90 and leaves the other seven scenarios unchanged (Online Resource 1, Table S11); the change removed a false stall and did not otherwise alter Study 1’s infrastructure results. Study 2’s *J* = 1.000 also uses a different aggregation: the union of observed stall sets over three repetitions, where Study 1 used the first repetition.

#### Grey failure \[S2\].

For probabilistic omissions (*p* = 0.5 over 10 s) at the three highest fan-out publishers, both S2 and an unscaled crash reference stayed within 0.001–0.028 of the observed impact, and neither was better (HL  + 0.0003 \[ − 0.0006,  + 0.0021\]; H2.4 not significant): the impacts were too small to discriminate.

#### Independent non-stub Cyclone DDS pipeline \[F\].

To test the twin against application code not generated by M2S, we authored a standalone four-container Cyclone DDS robotics pipeline (`sensor` → `perception` → `planner` → `monitor`; four topics at 10–20 Hz; real IDL structs, SHA-256 CPU work instead of sleep, and event-driven fusion callbacks, with zero SaG imports; Online Resource 1, Table S15). Modelling only its architecture and QoS contracts, S2M calibration from one 35 s fault-free trace recovered all four topic rates exactly and measured real sub-2 ms CPU service times (0.47–1.39 ms). On three disjoint steady-state runs, calibration (S2 → S3) cut delivery error from 0.0025 to 0.0000, p50 latency error from 15.30 to 0.50 ( − 97%, still above 25% because DDS/OS floor noise dominates 1–2 ms work), and p95 latency error from 26.82 to 0.186 ( − 99.3%, within the 35% tolerance). Under host crashes (`docker kill` of `H_sensor`, `H_perception` and `H_planner`; 2 reps each), calibrated reactive *I*<sub>*d**y**n*</sub> matched the crash ranking exactly (*ρ* = 1.000, median stall *J* = 1.000), while `H_perception` exposed a real reactive-cascade divergence (`planner` stalled in the independent app but not in *I*<sub>*d**y**n*</sub>, *J* = 0.50, impact error 0.097). Under a 10 s `tc` partition isolating `H_perception`, the independent app showed a 2.91 s rediscovery lag (12.70 s effective outage); transferring the out-of-sample *τ̂*<sub>*r**e**d**i**s**c*</sub> = 0.59 s calibrated on `tiny_system`/`atm` (no refitting) reduced cross-partition loss error from 0.091 to 0.071 (2.72 s to 2.12 s outage error).

<div class="tabularx">

@&gt;p0.27 c &gt;Y l &gt;p0.17@ Hypothesis & Wins & Effect: HL \[95% CI\] & Decision & Evidence type  
H1: S2 vs. S0, publisher ranking \[S1\] & 6/8 &  + 0.014 \[ − 0.002,  + 0.094\] & inconclusive & shared construction  
H2.1: p50 latency error S0 − S2 \[S2\] & 11/13 &  + 0.135 \[ + 0.071,  + 0.225\] & better & independent  
H2.2a: infrastructure *ρ* − 0.85 \[S2\] & 14/14 &  + 0.124 \[ + 0.108,  + 0.139\] & significant & consistency  
H2.2b: infrastructure *J* − 0.85 \[S2\] & 14/14 &  + 0.150 \[ + 0.150,  + 0.150\] & significant & consistency  
H2.3: delivery error S2 − S3, perturbed \[S2\] & 14/14 &  + 0.096 \[ + 0.034,  + 0.182\] & significant & parameter recovery  
H2.4: omission error vs. crash reference \[S2\] & – &  + 0.0003 \[ − 0.0006,  + 0.0021\] & not significant & independent  

</div>

**Answer to RQ3.** Against behaviour that is independent of the model, *I*<sub>*d**y**n*</sub> improves with host-contention modelling (11/13) but misses its declared p50 latency tolerance on 7/13 topologies and cannot be distinguished from a crash reference on small grey failures. Across seven topologies, network partitions expose two omitted Cyclone DDS mechanisms—multi-second rediscovery lag and reliable writer retransmission—which a calibrated scalar delay only partially closes. Against an independently written four-container DDS pipeline, S2M calibration reduces p95 latency error within tolerance (0.186) and ranks crashes accurately (*ρ* = 1.000), while exposing a reactive-cascade discrepancy (*J* = 0.50) and a 2.91 s partition lag. Agreement on Study 1–2 infrastructure and publisher crashes is matched by closed-form references and reflects shared construction. All counterpart evidence concerns *I*<sub>*d**y**n*</sub> only.

## RQ4: Cost of the twin’s services and counterpart

Table <a href="#tab:cost" data-reference-type="ref" data-reference="tab:cost">[tab:cost]</a> spans sub-second graph checks to machine-hours of counterpart sweeps. Change gating and the graph simulators fit every commit; *I*<sub>*d**y**n*</sub> takes seconds per fault and suits screening. `hybrid-verify` probed 8 of 39 screened candidate faults on `atm` in Docker in 107.4 min (two probe types, three repetitions), about five times fewer counterpart runs than probing all 39; its shortlisted crash ranking agreed with the counterpart (*ρ* = 1.000 over the 5 primary targets) and 5 host-level omissions it could not execute were logged as caveats. Exhaustive counterpart sweeps (Study 2: 17.95 h; Study 1: about 56 h) suit periodic validation only.

<div class="tabularx">

@l Y l@ Artefact & Workload & Cost  
Change gate (analysis + checks) & ATM scale family, 29 / 74 / 148 / 296 / 444 components & 0.01–1.01 s  
Graph simulators (*I*<sup>\*</sup>, *I*<sub>*c**o**m**p*</sub>) & 5-seed / exhaustive sweep, `atm` (74) / `av` (152) & 0.06–0.45 s  
Queue-flow simulator (*I*<sub>*d**y**n*</sub>) & per fault (`atm`/`av`); 5-seed whole corpus & 1.5–4.3 s (12.7 CPU-h)  
Hybrid verification (in process) & `tiny_system`: baseline + 17 screened × 2 seeds + 2 probes & 54.2 s  
Hybrid verification (Docker + DDS) & `atm`: baseline + 39 screened × 3 seeds + 8 targets × 3 reps × 2 probes & 107.4 min  
Counterpart (Docker + DDS) & single run; Study 2 (14 scenarios, 853 runs) \[S2\]; Study 1 (8 scenarios, 2,738 runs) \[S1\] & ≈<!-- -->71 s; 17.95 h; ≈<!-- -->56 h  

</div>

**Answer to RQ4.** Matching each service to a delivery stage keeps routine verification cheap: graph checks per commit, *I*<sub>*d**y**n*</sub> screening per change set, shortlisted counterpart probes at milestones, and exhaustive sweeps only for periodic validation.


# Discussion and Threats to Validity

## Lessons for engineering architectural digital twins

The lessons below are drawn from a Cyclone DDS counterpart; whether they carry over to broker-based middleware such as Kafka or MQTT is untested.

-   **L1: Generate the physical stand-in; do not build it by hand.** Generating the counterpart from 𝒢 gave trace links by construction (§<a href="#sec:tracelinks" data-reference-type="ref" data-reference="sec:tracelinks">[sec:tracelinks]</a>) and made the shared assumptions enumerable (Table <a href="#tab:independence" data-reference-type="ref" data-reference="tab:independence">[tab:independence]</a>).

-   **L2: Share one trace schema across simulation and observation.** Calibration and fidelity code is written once for both sides, so simulator–counterpart differences cannot come from two parsers.

-   **L3: Classify agreement before counting it, and compare against closed-form references.** Without the independence table and the structural references, Study 2’s infrastructure results (*J* = 1.000 on 14/14) would read as strong fidelity evidence; with them, they read as consistency of shared construction (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>).

-   **L4: Calibrators must abstain and report unidentifiable parameters.** Staleness windows and periodic burstiness cannot be recovered from periodic traces (Table <a href="#tab:identifiability" data-reference-type="ref" data-reference="tab:identifiability">[tab:identifiability]</a>); reporting them as calibrated would hide uncertainty.

-   **L5: Consistency checks pay off only if they compare implementations.** The parity tests between the simulator, the in-memory and the graph-database derivations found a re-derivation that implemented one rule of seven and a Rule 1 double count, both now fixed (§<a href="#sec:consistency" data-reference-type="ref" data-reference="sec:consistency">[sec:consistency]</a>).

-   **L6: Match each service to the delivery stage that can afford it.** Measured costs span sub-second graph checks to machine-hours of counterpart sweeps (Table <a href="#tab:cost" data-reference-type="ref" data-reference="tab:cost">[tab:cost]</a>).

## From digital shadow to live digital twin (R7)

The prototype reaches the batch-shadow level against its generated counterpart (Table <a href="#tab:maturity" data-reference-type="ref" data-reference="tab:maturity">[tab:maturity]</a>). Batch drift detection is implemented as ¬*C**o**n**s* (Eq. <a href="#eq:cons" data-reference-type="ref" data-reference="eq:cons">[eq:cons]</a>); while declared latency tolerances flag unperturbed single-host runs as drifted, noise-calibrated tolerances fitted from nominal baselines achieved 0/28 false positives and 24/24 true positives out of sample (§<a href="#sec:rq2" data-reference-type="ref" data-reference="sec:rq2">[sec:rq2]</a>). Three capabilities of a live twin of a deployed instance remain designed only: (1) *continuous ingestion* of OpenTelemetry-shaped telemetry tagged with project, platform and version; (2) *topology drift*, where observed (application, topic) relations that differ from *G*<sub>*s**t**r**u**c**t*</sub> produce a graph difference and an engineer-reviewed model-repair proposal, never an automatic rewrite; and (3) *engineer-in-the-loop actuation*, where accepted re-placements or configuration changes are applied only by engineers. Calibration (R5) and measured fidelity against known noise (R6) must come before live drift detection (R7), because drift is a fidelity breach on new data.

## Threats to validity

#### Construct validity.

*I*<sub>*o**b**s*</sub> adopts *I*<sub>*d**y**n*</sub>’s delivery-loss definition rather than latency; stall-set Jaccard ignores partial loss; only *I*<sub>*d**y**n*</sub> (not *I*<sup>\*</sup>, *I*<sub>*c**o**m**p*</sub> or *I*<sub>*M*</sub>) was compared with the counterpart. The five topologies inspired by open-source systems use component and topic names from the projects’ documentation, but their rates, QoS, placement and brokers were chosen by us, and request–response interactions were mapped to topics; they are not extracted from the running systems. The ATM scenario is synthetic.

#### Internal validity.

Shared plan parameters, trigger functions and late-sample rules are bounded by Table <a href="#tab:independence" data-reference-type="ref" data-reference="tab:independence">[tab:independence]</a>. Single-machine Python emulation adds scheduling noise, guarded by the capacity gate, CPU logging and WaitSet polling; large topologies reach single-machine discovery limits. The Study 2 stall-rule change was informed by a Study 1 outcome (§<a href="#sec:protocol" data-reference-type="ref" data-reference="sec:protocol">[sec:protocol]</a>).

#### External validity.

All containers run on one machine over one Linux bridge: there is no propagation delay, no physical network interface and no cross-host clock behaviour, and faults are limited to process kills, pauses and `tc` ingress drops. In Studies 1–2, Python stubs stand in for application code, so latency fidelity is fidelity to the emulation’s own scheduling, not to a production network; our post-Study-2 evaluation against an independently written four-container Cyclone DDS pipeline (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>) demonstrates calibration and crash/partition testing on real CPU work and callbacks, but remains small and single-host. Brokers are emulated by relays in brokerless DDS, Kafka/MQTT/ROS 2 back-ends are not built, and Rule 7 is exercised only on `atm_two_tier` rather than across Studies 1–2. The decisive next step is a multi-host deployment and validation against a production-scale C++/ROS 2 or broker-based system under the same fault vocabulary.

#### Conclusion validity.

The scenarios are not a random sample from a defined population: eleven come from our generator’s domain templates and five were curated by us, so *p*-values describe these topologies only. With all 14 differences in one direction, the exact Wilcoxon test returns its smallest attainable value, so these *p*-values carry no information beyond the sign count; we therefore lead with sign counts and effect sizes. Study 1’s primary hypothesis could not separate the arms because, under open-loop behaviour, a publisher crash removes only its direct readers’ deliveries, which every arm and R compute from the shared plan; we read this as a design-validity lesson rather than as evidence about fidelity. Study 2 was designed with Study 1’s results known and reuses eight of its scenarios.


# Conclusion

We engineered a pre-deployment architectural digital twin prototype for distributed publish–subscribe systems around one multi-view typed graph metamodel: two views with import-time well-formedness enforcement (WF1–WF2), linked by seven formalised derivation rules and checked by parity tests (C1); an M2S generator for a Docker + Cyclone DDS counterpart with stated correctness properties, trace links and one fault vocabulary (C2); an S2M calibrator with an explicit consistency relation, noise-calibrated drift tolerances and identifiability limits (C3); and an independence-bounded validation method (C4). Claimed at its built level—a digital model, a generated counterpart and a batch digital shadow of that counterpart—the prototype recovers rates, service times, observable trigger policies and post-partition rediscovery lags from traces while abstaining on staleness windows and periodic burstiness.

The validation separates three kinds of result. Independent evidence: modelling host contention lowered steady-state p50 latency error on 11 of 13 topologies, yet 7 of 13 stay above the declared 25% tolerance; across seven topologies, 10 s partitions revealed two omitted Cyclone DDS mechanisms (multi-second rediscovery lag of 0.21–4.39 s and reliable writer-cache retransmission), which a calibrated scalar delay only partially closes; and on an independently written four-container DDS pipeline, S2M calibration cut p95 latency error from 26.8 to 0.19 and ranked crashes accurately (*ρ* = 1.000) while exposing a reactive-cascade gap (*J* = 0.50) and a 2.91 s partition lag. Consistency of shared construction: Study 1–2 infrastructure crash rankings and stall sets agree, but a closed-form structural reference agrees as well. Parameter recovery and drift: calibration reduces delivery error under injected shifts on all 14 topologies (median 0.082 → 0.018), and noise-calibrated tolerances eliminate held-out drift false positives (0/28) at 100% recall (24/24). Separating these kinds of result, rather than pooling them, is the central methodological point for digital-twin fidelity claims. The next steps are a multi-host physical deployment, joint SPDP-expiry and RTPS-retransmission modelling, validation on a production-scale C++/ROS 2 or broker-based system, and the live-twin capabilities of §<a href="#sec:livetwin" data-reference-type="ref" data-reference="sec:livetwin">[sec:livetwin]</a>.


# Statements and Declarations

#### Funding.

This work was supported in part by the Scientific and Technological Research Council of Türkiye (TÜBİTAK) under grant number \*\*\[TBD: grant number; confirm funder\]\*\*.

#### Competing interests.

The authors have no competing interests to declare that are relevant to the content of this article.

#### Prior and concurrent work.

The dependency derivation extends a reduced rule subset published in . A companion manuscript under review at the Journal of Systems and Software uses the four failure simulators as ranking oracles for learned criticality prediction; this article reuses none of its results. A separate tool paper in preparation describes the framework’s modelling language, quality diagnosis and refactoring and shares none of the twin method or results reported here.

#### Data and code availability.

The SaG framework, Online Resource 1 (`docs/research/edt-sosym/SUPPLEMENT.md`), both frozen study protocols (Study 1: commit `9f84aad9`, tag `fidelity-study-arms-code`; Study 2: commit `0bbe06af`), their results, the post-hoc analysis script (`reproduce/edt_revision_analyses.py`), and the post-Study-2 follow-up scripts (`reproduce/partition_rediscovery_eval.py`, `reproduce/drift_calibrated_eval.py`, `reproduce/independent_dds_eval.py`, and `examples/independent_dds_pipeline/`) are available at , release \*\*\[TBD: paper-release tag\]\*\*. Scenarios, traces and result artefacts will be archived at \*\*\[TBD: repository URL\]\*\* with persistent identifier \*\*\[TBD: Zenodo DOI\]\*\*.

#### Author contributions.

\*\*\[TBD: CRediT statement, also entered in the submission system\]\*\*.

#### Use of generative AI.

\*\*\[TBD: Declare any generative-AI assistance beyond copy editing, as required by Springer Nature policy\]\*\*.

#### Ethics approval.

Not applicable.



---

## References

1. Object Management Group. Data Distribution Service (DDS). Technical Report formal/2015-04-10, version 1.4, Object Management Group, 2015.
2. Steven Macenski, Tully Foote, Brian Gerkey, Chris Lalancette, and William Woodall. Robot operating system 2: Design, architecture, and uses in the wild. *Science Robotics*, 7(66):eabm6074, 2022. https://doi.org/10.1126/scirobotics.abm6074.
3. Jay Kreps, Neha Narkhede, and Jun Rao. Kafka: A distributed messaging system for log processing. In *Proc. 6th Int. Workshop on Networking Meets Databases (NetDB)*, 2011.
4. OASIS. MQTT version 5.0. OASIS Standard, https://docs.oasis-open.org/mqtt/mqtt/v5.0/mqtt-v5.0.html (accessed 9 September 2026), 2019.
5. Patrick T. Eugster, Pascal A. Felber, Rachid Guerraoui, and Anne-Marie Kermarrec. The many faces of publish/subscribe. *ACM Computing Surveys*, 35(2):114–131, 2003. https://doi.org/10.1145/857076.857078.
6. Jez Humble and David Farley. *Continuous Delivery: Reliable Software Releases through Build, Test, and Deployment Automation*. Addison-Wesley, 2010.
7. Michael Grieves and John Vickers. Digital twin: Mitigating unpredictable, undesirable emergent behavior in complex systems. In Franz-Josef Kahlen, Shannon Flumerfelt, and Anabela Alves, editors, *Transdisciplinary Perspectives on Complex Systems: New Findings and Approaches*, pages 85–113. Springer, 2017. https://doi.org/10.1007/978-3-319-38756-7_4.
8. Fei Tao, He Zhang, Ang Liu, and Andrew Y. C. Nee. Digital twin in industry: State-of-the-art. *IEEE Transactions on Industrial Informatics*, 15(4):2405–2415, 2019. https://doi.org/10.1109/TII.2018.2873186.
9. Manuela Dalibor, Nico Jansen, Bernhard Rumpe, David Schmalzing, Louis Wachtmeister, Manuel Wimmer, and Andreas Wortmann. A cross-domain systematic mapping study on software engineering for digital twins. *Journal of Systems and Software*, 193:111361, 2022. https://doi.org/10.1016/j.jss.2022.111361.
10. Daniel Lehner, Jingxi Zhang, J\'er\^ome Pfeiffer, Sabine Sint, Ann-Kathrin Splettst\"oer, Manuel Wimmer, and Andreas Wortmann. Model-driven engineering for digital twins: a systematic mapping study. *Software and Systems Modeling*, 24(5):1339–1377, 2025. https://doi.org/10.1007/s10270-025-01264-7.
11. Francis Bordeleau, Benoit Combemale, Romina Eramo, Mark van den Brand, and Manuel Wimmer. Towards model-driven digital twin engineering: Current opportunities and future challenges. In *Systems Modelling and Management (ICSMM 2020)*, volume 1262 of *Communications in Computer and Information Science*, pages 43–54. Springer, 2020. https://doi.org/10.1007/978-3-030-58167-1_4.
12. Judith Michael, Loek Cleophas, Steffen Zschaler, Tony Clark, Benoit Combemale, Thomas Godfrey, Djamel Eddine Khelladi, Vinay Kulkarni, Daniel Lehner, Bernhard Rumpe, Manuel Wimmer, Andreas Wortmann, et al. Model-driven engineering for digital twins: Opportunities and challenges. *Systems Engineering*, 28(5):659–670, 2025. https://doi.org/10.1002/sys.21815.
13. David Jones, Chris Snider, Aydin Nassehi, Jason Yon, and Ben Hicks. Characterising the digital twin: A systematic literature review. *CIRP Journal of Manufacturing Science and Technology*, 29:36–52, 2020. https://doi.org/10.1016/j.cirpj.2020.02.002.
14. Louise Wright and Stuart Davidson. How to tell the difference between a model and a digital twin. *Advanced Modeling and Simulation in Engineering Sciences*, 7:13, 2020. https://doi.org/10.1186/s40323-020-00147-4.
15. Ibrahim Onuralp Yigit and Feza Buzluca. Software-as-a-Graph [software]. GitHub, https://github.com/onuralpyigit/software-as-a-graph/tree/9f84aad92330fd576081daa771ae1ef3258fb928 (accessed 28 November 2026), 2026. Study 1 protocol freeze commit 9f84aad9 (study code tag fidelity-study-arms-code); Study 2 protocol freeze commit 0bbe06af; release [TBD: paper-release tag].
16. Werner Kritzinger, Matthias Karner, Georg Traar, Jan Henjes, and Wilfried Sihn. Digital twin in manufacturing: A categorical literature review and classification. *IFAC-PapersOnLine*, 51(11):1016–1022, 2018. https://doi.org/10.1016/j.ifacol.2018.08.474.
17. Ibrahim Onuralp Yigit and Feza Buzluca. A graph-based dependency analysis method for identifying critical components in distributed publish–subscribe systems. In *Proc. IEEE Int. Conf. on Recent Advances in Systems Science and Engineering (RASSE)*, pages 1–9, 2025. https://doi.org/10.1109/RASSE64831.2025.11315354.
18. ISO. ISO 23247-1:2021 automation systems and integration –- digital twin framework for manufacturing –- part 1: Overview and general principles. Technical report, International Organization for Standardization, 2021.
19. Douglas C. Schmidt. Model-driven engineering. *IEEE Computer*, 39(2):25–31, 2006. https://doi.org/10.1109/MC.2006.58.
20. Romina Eramo, Francis Bordeleau, Benoit Combemale, Mark van den Brand, Manuel Wimmer, and Andreas Wortmann. Conceptualizing digital twins. *IEEE Software*, 39(2):39–46, 2022. https://doi.org/10.1109/MS.2021.3130755.
21. Daniel Lehner, J\'er\^ome Pfeiffer, Erik-Felix Tinsel, Matthias Milan Strljic, Sabine Sint, Michael Vierhauser, Andreas Wortmann, and Manuel Wimmer. Digital twin platforms: Requirements, capabilities, and future prospects. *IEEE Software*, 39(2):53–61, 2022. https://doi.org/10.1109/MS.2021.3133795.
22. Hao Feng, Cl\'audio Gomes, Casper Thule, Kenneth Lausdahl, Alexandros Iosifidis, and Peter Gorm Larsen. Introduction to digital twin engineering. In *Proc.\ Annual Modeling and Simulation Conference (ANNSIM)*, pages 1–12. IEEE, 2021. https://doi.org/10.23919/ANNSIM52504.2021.9552135.
23. J\"org Christian Kirchhof, Judith Michael, Bernhard Rumpe, Simon Varga, and Andreas Wortmann. Model-driven digital twin construction: Synthesizing the integration of cyber-physical systems with their information systems. In *Proc.\ ACM/IEEE 23rd Int.\ Conf.\ on Model Driven Engineering Languages and Systems (MODELS)*, pages 90–101. ACM, 2020. https://doi.org/10.1145/3365438.3410941.
24. J\'er\^ome Hugues, Anton Hristozov, John Hudak, and Joe Yankel. TwinOps: DevOps meets model-based engineering and digital twins for the engineering of CPS. In *Proc.\ 23rd ACM/IEEE Int.\ Conf.\ on Model Driven Engineering Languages and Systems: Companion Proceedings (MODELS-C)*, pages 94:1–94:5. ACM, 2020. https://doi.org/10.1145/3417990.3421446.
25. Krzysztof Czarnecki, J. Nathan Foster, Zhenjiang Hu, Ralf L\"ammel, Andy Sch\"urr, and James F. Terwilliger. Bidirectional transformations: A cross-discipline perspective. In *Theory and Practice of Model Transformations (ICMT 2009)*, volume 5563 of *LNCS*, pages 260–283. Springer, 2009. https://doi.org/10.1007/978-3-642-02408-5_19.
26. Perdita Stevens. Bidirectional model transformations in QVT: semantic issues and open questions. *Software and Systems Modeling*, 9(1):7–20, 2010. https://doi.org/10.1007/s10270-008-0109-9.
27. Gordon Blair, Nelly Bencomo, and Robert B. France. Models@run.time. *IEEE Computer*, 42(10):22–27, 2009. https://doi.org/10.1109/MC.2009.326.
28. Nelly Bencomo, Sebastian G\"otz, and Hui Song. Models@run.time: a guided tour of the state of the art and research challenges. *Software and Systems Modeling*, 18(5):3049–3082, 2019. https://doi.org/10.1007/s10270-018-00712-x.
29. Katerina Goseva-Popstojanova and Kishor S. Trivedi. Architecture-based approach to reliability assessment of software systems. *Performance Evaluation*, 45(2–3):179–204, 2001. https://doi.org/10.1016/S0166-5316(01)00034-7.
30. Julien Delange and Peter Feiler. Architecture fault modeling with the AADL Error-Model Annex. In *Proc. 40th EUROMICRO Conf. on Software Engineering and Advanced Applications (SEAA)*, pages 361–368, 2014. https://doi.org/10.1109/SEAA.2014.20.
31. Object Management Group. UML profile for MARTE: Modeling and analysis of real-time embedded systems, version 1.2. Technical Report formal/19-04-01, Object Management Group, 2019.
32. Steffen Becker, Heiko Koziolek, and Ralf Reussner. The Palladio component model for model-driven performance prediction. *Journal of Systems and Software*, 82(1):3–22, 2009. https://doi.org/10.1016/j.jss.2008.03.066.
33. Christoph Rathfelder, Benjamin Klatt, Kai Sachs, and Samuel Kounev. Modeling event-based communication in component-based software architectures for performance predictions. *Software and Systems Modeling*, 13(4):1291–1317, 2014. https://doi.org/10.1007/s10270-013-0316-x.
34. Christopher S. Timperley, Tobias D\"urschmid, Bradley Schmerl, David Garlan, and Claire Le Goues. ROSDiscover: Statically detecting run-time architecture misconfigurations in robotics systems. In *2022 IEEE 19th International Conference on Software Architecture (ICSA)*, pages 112–123, 2022. https://doi.org/10.1109/ICSA53651.2022.00019.
35. Andr\'e Santos, Alcino Cunha, and Nuno Macedo. The high-assurance ROS framework. In *Proc.\ IEEE/ACM 3rd Int.\ Workshop on Robotics Software Engineering (RoSE)*. IEEE, 2021. https://doi.org/10.1109/RoSE52553.2021.00013.
36. J\"urgen Walter, Christian Stier, Heiko Koziolek, and Samuel Kounev. An expandable extraction framework for architectural performance models. In *Companion Proc. 8th ACM/SPEC International Conference on Performance Engineering (ICPE)*, pages 165–170. ACM, 2017. https://doi.org/10.1145/3053600.3053634.
37. Manar Mazkatli, Martin Armbruster, David Monschein, Robert Heinrich, and Anne Koziolek. Continuous integration of architectural performance models with parametric dependencies – the CIPM approach. *Automated Software Engineering*, 32(2):54, 2025. https://doi.org/10.1007/s10515-025-00521-9.
38. Bob Lantz, Brandon Heller, and Nick McKeown. A network in a laptop: rapid prototyping for software-defined networks. In *Proc.\ ACM SIGCOMM Workshop on Hot Topics in Networks (HotNets 2010)*. ACM, 2010. https://doi.org/10.1145/1868447.1868466.
39. Manuel Peuster, Holger Karl, and Steven van Rossem. MeDICINE: Rapid prototyping of production-ready network services in multi-PoP environments. In *Proc. IEEE Conference on Network Function Virtualization and Software Defined Networks (NFV-SDN)*, pages 148–153. IEEE, 2016. https://doi.org/10.1109/NFV-SDN.2016.7919490.
40. Ali Basiri, Niosha Behnam, Ruud de Rooij, Lorin Hochstein, Luke Kosewski, Justin Reynolds, and Casey Rosenthal. Chaos engineering. *IEEE Software*, 33(3):35–41, 2016. https://doi.org/10.1109/MS.2016.60.
41. Christopher S. Meiklejohn, Andrea Estrada, Yiwen Song, Heather Miller, and Rohan Padhye. Service-level fault injection testing. In *Proc. ACM Symposium on Cloud Computing (SoCC)*, pages 388–402. ACM, 2021. https://doi.org/10.1145/3472883.3487005.
42. Robert G. Sargent. Verification and validation of simulation models. *Journal of Simulation*, 7(1):12–24, 2013. https://doi.org/10.1057/jos.2012.20.
43. Jack P. C. Kleijnen. *Design and Analysis of Simulation Experiments*. Springer, 2nd edition, 2015. https://doi.org/10.1007/978-3-319-18087-8.
44. Marc C. Kennedy and Anthony O'Hagan. Bayesian calibration of computer models. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 63(3):425–464, 2001. https://doi.org/10.1111/1467-9868.00294.
45. Team SimPy. Simpy: Discrete event simulation for Python [software]. Version 4.1.1, https://pypi.org/project/simpy/4.1.1/ (accessed 9 September 2026), 2023.
46. Frank Wilcoxon. Individual comparisons by ranking methods. *Biometrics Bulletin*, 1(6):80–83, 1945. https://doi.org/10.2307/3001968.

---

← [declarations](sections/declarations.md) | [Index](../draft.md)
