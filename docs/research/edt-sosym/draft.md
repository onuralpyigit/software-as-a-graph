# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Container Counterpart

**Authors:**
- Ibrahim Onuralp Yigit\* (Corresponding author. E-mail: `[CORRESPONDING-AUTHOR-EMAIL]`. ORCID: `[0000-0000-0000-0000]`.)
- Feza Buzluca (ORCID: `[0000-0000-0000-0000]`.)

**Affiliation:** `[DEPARTMENT]`, `[INSTITUTION]`, `[STREET ADDRESS]`, `[CITY]`, `[POSTAL CODE]`, `[COUNTRY]`

> *Markdown mirror of the revised SoSyM submission ([manuscript.pdf](latex/manuscript.pdf): 22 pages, 8 sections, 2 figures, 10 tables, 46 numbered references), generated from the LaTeX sources. Online Resource 1 (Tables S1–S12) is [SUPPLEMENT.md](SUPPLEMENT.md); the response to the review is [RESPONSE_TO_REVIEWERS.md](RESPONSE_TO_REVIEWERS.md).*

---

## Abstract

Distributed publish–subscribe systems, such as those built on the Data Distribution Service (DDS), fail through cascades and outages that appear only in the assembled deployment. We present a model-driven method that builds a pre-deployment architectural digital twin prototype around one typed graph metamodel. A single model instance yields a structural view for four failure simulators, a dependency view derived by seven formalised rules, and, via a model-to-system generator, an executable counterpart that runs Cyclone DDS middleware in Docker containers. A system-to-model calibrator maps a shared trace schema back to the parameters of a discrete-event queue-flow simulator and abstains on parameters the traces cannot identify. Because the counterpart is generated from the same model, we classify each of its behaviours as independent of or shared with the model, and count only independent agreement as fidelity evidence. On 14 synthetic and open-source-inspired topologies emulated on one machine, modelling host contention lowered the simulator’s median-latency error on 11 of 13 topologies (median 0.38 to 0.26), but the error stayed above the declared 25% tolerance on 7 of 13. The counterpart also exposed a six-second DDS rediscovery delay after network partitions that the simulator omits. Infrastructure crash rankings and stall sets agreed, but a closed-form structural reference agrees as well, so these results show consistency of shared construction rather than fidelity. Calibration reduced delivery error under injected parameter shifts on all 14 topologies. The prototype reaches a batch digital-shadow level against its generated counterpart; a live twin of a deployed system is designed only.

**Keywords:** Digital twin engineering; Model-driven engineering; Multi-view modelling; Publish–subscribe middleware; Simulation fidelity; Calibration

---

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

## 2. Background and Related Work

### 2.1 Digital twins: maturity and model-driven engineering

Grieves and Vickers [7] define the digital twin as a virtual representation of a physical asset throughout its life cycle and distinguish the digital twin *prototype* (DTP), which precedes any physical instance, from the digital twin *instance* (DTI) of a deployed asset and the *aggregate* (DTA) of many instances. Jones et al. [13] identify fidelity as a central open issue. Kritzinger et al. [16] grade the data flow between model and object: *digital models* (manual both ways), *digital shadows* (automatic object-to-model) and *digital twins* (automatic both ways). Wright and Davidson [14] argue that a twin needs a physical counterpart. ISO 23247-1 states equivalent requirements for manufacturing twins [18]. We use Grieves’s vocabulary to place our work: before deployment we build a DTP whose physical role is played by a generated emulation, and we use Kritzinger’s ladder only to grade the data flow between the model and that emulation (§3.3).

Model-driven engineering (MDE) treats models as primary artefacts linked by automated transformations [19]. Bordeleau et al. [11] and Eramo et al. [20] note the difficulty of managing heterogeneous models and of synchronising data and models, and Lehner et al. [21] report verification gaps in industrial twin platforms. Dalibor et al. [9] (356 studies) found few systematic methods and evaluations; Lehner et al. [10] identified the quantification of fidelity and round-trip synchronisation as open issues for MDE of digital twins; and Michael et al. [12] list traceability, uncertainty and consistency as grand challenges. Feng et al. [22] introduce digital-twin engineering through an incubator case study. Kirchhof et al. [23] synthesise a twin’s information system from MontiArc and UML/P models, and TwinOps [24] combines AADL/Modelica with DevOps for an existing physical asset. We instead generate the twin’s physical stand-in from the architecture model.

Round-tripping between models is the subject of bidirectional transformation (BX) theory, which defines a consistency relation between two models and requires synchronisers to be well behaved [25, 26]. Our two directions are not a BX in that sense: M2S is a one-way generator and S2M is a statistical estimator. We therefore state a correctness property for M2S and a tolerance-based consistency relation for S2M (§4) rather than claiming BX laws.

### 2.2 Runtime models, architectural analysis and emulation

*Models\@run.time* keeps a causally connected self-representation for online adaptation [27, 28]; our twin is used for offline pre-deployment verification and batch calibration. Architecture-level dependability and performance models include reliability modelling [29], the AADL Error-Model Annex [30], MARTE [31] and Palladio [32]. Closest in scope, Rathfelder et al. [33] extend Palladio with a metamodel for event-based communication and a platform-aware model-to-model transformation for performance prediction of publish–subscribe architectures; they predict performance analytically and do not generate an executable counterpart. In robotics, ROSDiscover [34] and HAROS [35] recover ROS architecture models statically for checking. For calibration, Walter et al. [36] extract performance models from logs and CIPM [37] continuously calibrates Palladio models from monitoring. Because our counterpart is generated from the model, our S2M path must also establish which parameters are identifiable (§4.2) and which agreement is independent (§5.2).

On the execution side, Mininet [38] and Containernet [39] emulate distributed topologies on one machine, and chaos engineering [40] and Filibuster [41] inject faults into running services. We draw on simulation validation [42, 43] for non-circular validation; unlike computer-model calibration in the sense of Kennedy and O’Hagan [44], we do not fit an explicit discrepancy model, but report residual divergence descriptively.

### 2.3 Positioning against related work

Table 1 compares representative approaches on five capabilities. The columns were chosen by us to reflect this paper’s contributions, so the comparison shows where the approaches differ in scope rather than ranking them; for this work, partial marks record limits discussed in §7.3.

**Table 1** Scope comparison with representative MDE-for-DT, architectural analysis and emulation/fault-injection work. *Views*: several model views derived from one source with checked consistency. *M2S*: executable middleware counterpart generated from the model. *Faults*: one fault vocabulary for analysis and execution. *S2M+Id*: calibration from observations with stated identifiability limits. *Fidelity*: validation that separates independent from shared-construction agreement. $\bullet$ supported; $\circ$ partial; – not addressed

| Approach                                                                                                                                                                                                                                                                                                                                                      | Primary focus                                               | Views     | M2S       | Faults      | S2M+Id      | Fidelity    |     |
|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------|:----------|:----------|:------------|:------------|:------------|:----|
| Kirchhof et al. [23]                                                                                                                                                                                                                                                                                                                                        | MontiArc + UML/P DT information-system synthesis            | $\circ$   | –         | –           | –           | –           |     |
| TwinOps [24]                                                                                                                                                                                                                                                                                                                                                | AADL/Modelica + DevOps for CPS twins                        | $\circ$   | –         | –           | –           | –           |     |
| Eramo et al. [20]                                                                                                                                                                                                                                                                                                                                           | Conceptual MDE + data life-cycle framework                  | $\circ$   | –         | –           | $\circ$     | –           |     |
| Lehner et al. [21] and Lehner et al. [10]                                                                                                                                                                                                                                                                                                                 | DT platform requirements & MDE mapping study                | $\circ$   | –         | –           | $\circ$     | $\circ$     |     |
| Palladio events [33]                                                                                                                                                                                                                                                                                                                                        | Performance models of event-based architectures             | $\circ$   | –         | –           | –           | –           |     |
| Palladio + CIPM [32, 37]                                                                                                                                                                                                                                                                                                                                    | Continuous calibration of architectural performance models  | $\circ$   | –         | –           | $\circ^{a}$ | –           |     |
| AADL EMV2 [30]                                                                                                                                                                                                                                                                                                                                              | Architecture-level fault & error modelling                  | $\circ$   | –         | $\circ$     | –           | –           |     |
| ROSDiscover / HAROS [34, 35]                                                                                                                                                                                                                                                                                                                                | Static recovery and checking of ROS architectures           | $\circ$   | –         | –           | –           | –           |     |
| Containernet [39]                                                                                                                                                                                                                                                                                                                                           | Container-based network emulation testbed                   | –         | $\bullet$ | –           | –           | –           |     |
| Filibuster [41]                                                                                                                                                                                                                                                                                                                                             | Service-level fault injection in microservices              | –         | –         | $\circ$     | –           | –           |     |
| **This work (SaG)**                                                                                                                                                                                                                                                                                                                                           | **Pre-deployment architectural DTP for pub–sub middleware** | $\bullet$ | $\bullet$ | $\circ^{b}$ | $\bullet$   | $\circ^{c}$ |     |
| $^{a}$Calibrates parametric performance models from live monitoring without stating identifiability limits. $^{b}$Some faults (buffer leaks, redelivery storms, host-level omissions) cannot be executed on the counterpart and are reported as caveats. $^{c}$Fidelity is established only against a generated single-host emulation, not a deployed system. |                                                             |           |           |             |             |             |     |

---

## 3. Requirements, Metamodel and Twin Architecture

Figure 1 shows the twin’s artefacts and transformations around a single architecture model instance. We state the engineering requirements (§3.1), define the multi-view metamodel and its derivation rules (§3.2), and outline the services and maturity level (§3.3).

![figure](figures/fig1_architecture.png)

**Fig. 1** Artefacts and transformations of the architectural digital twin prototype. Double border: the single model instance. Dashed border: artefacts of the executable counterpart, which plays the physical role. Thick solid border: engineering services. Dashed arrow: the calibrated profile $\hat\theta$, whose parameters override the declared ones in $I_{\mathrm{dyn}}$. Calibration and fidelity comparison apply to $I_{\mathrm{dyn}}$ only; one fault vocabulary drives both the simulators and the counterpart

### 3.1 Requirements and architectural tensions

The requirements were distilled from the pre-deployment verification requirements of an industrial ATM publish–subscribe programme (not publicly available) into seven domain-independent ones:

-   **R1 (Single source of truth):** every twin artefact is derived from one model instance by defined transformations (§3.2, §4.1).

-   **R2 (Semantic consistency):** all consumers of derived dependencies apply the same rules, checked by executable tests (§6.1).

-   **R3 (Substrate separation):** simulators read raw structural relations only, never derived analysis edges, so simulation cannot restate analysis inputs (§3.2).

-   **R4 (Executable counterpart):** when the real system is unavailable, the model compiles to a runnable middleware deployment under the same faults (§4.1).

-   **R5 (Calibration from telemetry):** pre-deployment guesses are re-estimated from traces, and non-identifiable parameters are disclosed (§4.2).

-   **R6 (Measured fidelity):** simulator–counterpart agreement is measured against declared tolerances and reported as advisory information; it never decides whether a build passes (§5).

-   **R7 (Drift detection):** model–system divergence triggers batch re-calibration or an engineer-reviewed model repair (§7.2; topology drift designed only).

These requirements create four tensions. **R1 vs. R3** requires a strict view boundary within one model instance. **R4 vs. R6**: a model-generated counterpart agrees with the model partly by construction, which requires an independence analysis (§5.2). **R5 vs. R6** requires calibration and evaluation traces to be disjoint (§5.3). **R7 depends on R5 and R6**, because drift is a fidelity breach on new data against a calibrated baseline with known noise.

### 3.2 Multi-view metamodel: one instance, two views

**Definition 1 (Architecture model).** An architecture model is a tuple $\mathcal{G} = (V, E, \tau_V, \tau_E, w_V, w_E)$ where $\tau_V : V \to \mathcal{T}_V = \{\textsf{Application}, \textsf{Library}, \textsf{Topic}, \textsf{Broker}, \textsf{Node}, \textsf{NetworkDevice}\}$ types the vertices and $E \subseteq V \times V \times \mathcal{T}_E$ is a set of typed edges, with $\mathcal{T}_E = \mathcal{T}_s \cup \{\textsc{depends\_on}\}$ and $\mathcal{T}_s = \{\textsc{publishes\_to}, \textsc{subscribes\_to}, \textsc{routes}, \textsc{runs\_on}, \textsc{connects\_to}, \textsc{uses}\}$. Parallel edges between two vertices therefore differ in type (derived edges additionally carry a rule label), and $\tau_E(u,v,k) = k$. $E$ is partitioned into structural edges $E_s = \{e : \tau_E(e) \in \mathcal{T}_s\}$ and derived edges $E_d = \{e : \tau_E(e) = \textsc{depends\_on}\}$. Weights $w_V : V \to [w_{\min}, 1]$ and $w_E : E \to [w_{\min}, 1]$ use a floor $w_{\min} = 0.01$, which keeps every weight positive so that the products and harmonic means below are always defined.

Table 2 gives the attributes and the well-formedness constraints. Only identifier presence and edge endpoints are checked at import; the typing signature (WF1) holds for all 20,741 structural edges of the scenarios in our corpus but is not yet enforced by a validator, so we state it as an assumption of the derivation rules.

**Table 2** Abstract syntax and well-formedness of the metamodel (full attribute list in Online Resource 1, Table S1). WF1 is assumed by the rules of Table 3; WF2 is enforced at import

| Element              | Attributes / constraint                                                                                                                                                                                                                                                                                                                                                   |
|:---------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Topic                | QoS contract: reliability, durability, history depth, deadline, transport priority; payload size; publication rate                                                                                                                                                                                                                                                        |
| Node, Broker         | capacity; brokers route topics and run on nodes                                                                                                                                                                                                                                                                                                                           |
| Application, Library | code-quality metrics; replicas run one instance per host                                                                                                                                                                                                                                                                                                                  |
| `CONNECTS_TO`        | undirected (stored as symmetric pairs); capacity, latency, optional interfaces                                                                                                                                                                                                                                                                                            |
| WF1 (typing)         | `PUBLISHES_TO`, `SUBSCRIBES_TO`: $\{\textsf{Application}, \textsf{Library}\} \to \textsf{Topic}$; `ROUTES`: $\textsf{Broker} \to \textsf{Topic}$; `RUNS_ON`: $\{\textsf{Application}, \textsf{Broker}\} \to \textsf{Node}$; `USES`: $\{\textsf{Application}, \textsf{Library}\} \to \textsf{Library}$; `CONNECTS_TO`: between $\{\textsf{Node}, \textsf{NetworkDevice}\}$ |
| WF2 (identity)       | every vertex has a non-empty identifier; every edge names both endpoints                                                                                                                                                                                                                                                                                                  |

Each instance gives rise to two views: the **structural view** $G_{\mathrm{struct}} = (V, E_s)$ and the **analysis view** $G_{\mathrm{an}}(\ell)$, the derived edges $E_d$ projected onto a layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$. Table 3 states the seven derivation rules as graph patterns; each match of a premise yields one `DEPENDS_ON` edge from the dependent to its dependency, against the direction of data flow. Rules 1–5 extend the reduced subset of Yigit and Buzluca [17]. Rule 7 fires only when the model declares NetworkDevices; none of the scenarios in our studies does, so Rule 7 is covered by unit tests but not by the evaluation.

**Table 3** The seven `DEPENDS_ON` derivation rules as graph patterns. $\xrightarrow{U^{\le 3}}$ is a possibly empty chain of at most three `USES` edges; $T_{uv}$ is the set of topics mediating $(u,v)$; $D_{xy}$ is the set of lower-level dependencies carried by a lifted edge

| Rule | Premise                                                                                                                      | Derived edge                 | Weight                                |
|:-----|:-----------------------------------------------------------------------------------------------------------------------------|:-----------------------------|:--------------------------------------|
| 1    | $s \xrightarrow{U^{\le 3}} s' \xrightarrow{\textsc{sub}} t \xleftarrow{\textsc{pub}} p' \xleftarrow{U^{\le 3}} p$, $s \ne p$ | $s \to p$                    | $1 - \prod_{t \in T_{sp}} (1 - w(t))$ |
| 2    | $a \xrightarrow{\textsc{pub} \mid \textsc{sub}} t \xleftarrow{\textsc{routes}} b$                                            | $a \to b$                    | $1 - \prod_{t \in T_{ab}} (1 - w(t))$ |
| 3    | $h_1 \xleftarrow{\textsc{runs\_on}} a \to x \xrightarrow{\textsc{runs\_on}} h_2$ (by Rule 1 or 2), $h_1 \ne h_2$             | $h_1 \to h_2$                | $\max_{d \in D_{h_1 h_2}} w_E(d)$     |
| 4    | $h \xleftarrow{\textsc{runs\_on}} a \to b$ (by Rule 2)                                                                       | $h \to b$                    | $\max_{d \in D_{hb}} w_E(d)$          |
| 5    | $c \xrightarrow{\textsc{uses}} l$                                                                                            | $c \to l$                    | $2 w(c) w(l) / (w(c) + w(l))$         |
| 6    | $b_1 \xrightarrow{\textsc{runs\_on}} h \xleftarrow{\textsc{runs\_on}} b_2$, $b_1 \ne b_2$                                    | $b_1 \to b_2$, $b_2 \to b_1$ | $\max_h w(h)$                         |
| 7    | $h_1 \to h_2$ (by Rule 3), and every `CONNECTS_TO` path from $h_1$ to $h_2$ crosses device $d$                               | $h_1 \to d$                  | $\max_{h_2} w_E(h_1, h_2)$            |

**Aggregation semantics.** Rules 1–2 combine the topics mediating a dependency by probabilistic union, which treats a failure of each topic as an independent event; adding a mediating topic can then only increase coupling. Rules 3, 4 and 7 lift application-level dependencies to hosts. There the independence assumption fails, because the lifted dependencies share hosted applications and topics, and the union saturates (91–100% of host–host edges reach $\ge 0.95$ on our corpus). We therefore use the worst case: a host is exposed to the most critical dependency it carries. Rule 6 makes co-hosted brokers share the fate of their host; the two opposite edges form a 2-cycle in $G_{\mathrm{an}}$.

Crucially, *analysis consumes $G_{\mathrm{an}}$ while simulation consumes $G_{\mathrm{struct}}$ only* (R3). Simulators that need dependency arcs ($I_M$ and library-chain fault injection) re-derive them from $G_{\mathrm{struct}}$; tests check that the re-derivation agrees with the analysis view arc for arc and weight for weight (§6.1).

### 3.3 Twin services and maturity

<span id="sec:maturity" label="sec:maturity">[sec:maturity]</span>

The twin offers four engineering services: (1) **what-if failure analysis** through four simulators on $G_{\mathrm{struct}}$—cascade reachability ($I^*$), multi-layer composite ($I_{\mathrm{comp}}$), discrete-event SimPy [45] queue-flow delivery loss ($I_{\mathrm{dyn}}$; opt-in extensions in Online Resource 1, §S1) and upstream change ripple ($I_M$); (2) **placement verification**, which re-scores optimiser placements by replica-aware failure simulation; (3) **change gating**, which blocks a build only on newly introduced structural defects and reports impact rankings as advisory information (fidelity results never gate, R6); and (4) **hybrid two-tier verification** (`saag-simulate hybrid-verify`): baseline calibration, calibrated $I_{\mathrm{dyn}}$ screening of all candidate faults, a deterministic shortlist of top-$K$ targets, disagreements and controls, and targeted counterpart probing of the shortlist, with machine-readable caveats.

Table 4 grades the data flow between the model and its counterpart on Kritzinger et al. [16]’s ladder. Before deployment the counterpart is the generated emulation, so the implemented system is a DTP in Grieves and Vickers [7]’s sense; the digital-twin rung refers to a deployed instance (a DTI) and is designed only. M2S and S2M are automated, but an engineer starts each run and acts on its report.

**Table 4** Maturity on the ladder of Kritzinger et al. [16]. Up to the shadow level the counterpart is the generated emulation of §4.1; the twin level requires a deployed system

| Level                                        | Model $\to$ counterpart                                                           | Counterpart $\to$ model                                                                                                                                                 | Status        |     |
|:---------------------------------------------|:----------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------|:----|
| Digital model                                | Model authored or generated; analysis and simulation run on it                    | None                                                                                                                                                                    | built         |     |
| Generated counterpart (DTP)                  | Model compiled automatically into a Docker + DDS deployment and chaos plan (§4.1) | None                                                                                                                                                                    | built         |     |
| Digital shadow (batch, emulated counterpart) | As above                                                                          | Automated trace calibration and fidelity reports, invoked per run (§4.2–§5); batch drift detection implemented but not usable at its declared latency tolerances (§6.2) | built, partly |     |
| Digital twin (deployed instance)             | Engineer-approved decisions pushed to the deployed system                         | Continuous ingestion; topology-drift diffing and repair proposals (§7.2)                                                                                                | designed      |     |

---

## 4. Round-Trip Engineering: Model-to-System Generation and System-to-Model Calibration

The two directions of the twin are deliberately asymmetric. M2S is a one-way generator from the model to an executable counterpart; S2M is a statistical estimator from counterpart traces to simulator parameters. Neither is a bidirectional transformation in the sense of BX theory [25, 26]: S2M does not update the architecture model and no round-trip laws are claimed. Instead, M2S has stated correctness properties and S2M has an explicit, tolerance-based consistency relation.

### 4.1 Model to system (M2S): generating the executable counterpart

<span id="sec:tracelinks" label="sec:tracelinks">[sec:tracelinks]</span>

To satisfy R4 before deployment, M2S compiles one model instance into a Docker + Cyclone DDS deployment (one container per modelled host) in three stages (Figure 2). Messages traverse real Cyclone DDS 11.0.1 wire protocols, Linux bridge networking, OS scheduling and kernel-level `tc`/`docker` faults; application business logic is replaced by timing stubs. QoS and chaos mapping tables are given in Online Resource 1 (Tables S2–S3).

![figure](figures/fig2_m2s.png)

**Fig. 2** The model-to-system transformation. All runtime semantics are resolved once into `deployment.json`; the chaos plan compiles from the same fault specifications that the simulators consume. Double border: model; dashed border: running counterpart

1.  **Deployment plan:** resolves topic rates, QoS contracts, broker routes, host residents, replicas, trigger policies and mean service times (sized to a 0.65 target utilisation) once into `deployment.json`, using the same functions that configure the simulators. Disagreements between simulator and counterpart therefore cannot come from divergent readings of the model.

2.  **Middleware mapping and stub runtime:** maps each topic’s QoS contract (reliability, durability, history depth, deadline, priority, payload size, 1 s automatic liveliness lease) to Cyclone DDS policies. DDS has no brokers, so a modelled *broker* is emulated by a relay process bridging an ingress and an egress partition, with 1 s active/standby lease failover; relay endpoints are excluded from application DDS status. *Replicas* run one instance per host; the lowest identifier is active and warm standbys take over after 1 s. Each stub runs publisher threads, one worker thread servicing bounded queues, and a DDS WaitSet poller thread (listener callbacks on DDS receive threads would stall on the Python global interpreter lock).

3.  **Pinned build context, unified faults and trace links:** emits a Dockerfile, a Compose file (shared bridge with `NET_ADMIN`), pinned Cyclone DDS 11.0.1 and a snapshot of the framework code. One `FaultSpec` list drives both the simulators and chaos compilation: `docker kill`/`pause` for hosts, polled control files for application and broker faults, and `tc` ingress drops for link and device partitions. Faults the counterpart cannot execute (buffer leaks, redelivery storms, host-level omissions) are logged as machine-readable `caveats`. Containers, DDS topics, control files and telemetry carry the modelled element identifiers, which gives trace links by construction [11, 12].

**Correctness properties of M2S.** We do not prove M2S correct; we state four properties and check each with executable tests (34 tests, Online Resource 1, Table S6). **P1 (plan preservation):** every topic, route, host resident and replica of $\mathcal{G}$ appears in the plan with the rate and service time the simulators use. **P2 (QoS mapping):** every topic QoS contract maps to the DDS policy set of Table S2. **P3 (fault compilation):** every supported `FaultSpec` compiles to a chaos action on the same modelled element, and every unsupported one to a caveat. **P4 (behavioural parity in process):** run in process without Docker, the generated runtime reproduces the simulator’s fault cascades (stall sets) and DDS-status counters on test topologies. P4 holds by design in process; whether it survives real middleware is exactly what the fidelity assessment of §5 measures.

### 4.2 System to model (S2M): telemetry, calibration and identifiability

<span id="sec:identifiability" label="sec:identifiability">[sec:identifiability]</span>

The S2M transformation maps observed traces into a *calibrated profile* overriding declared values in $I_{\mathrm{dyn}}$ (R5), recording provenance per fitted value and abstaining when telemetry cannot identify a parameter. Both $I_{\mathrm{dyn}}$ and the counterpart emit the same OpenTelemetry-shaped JSON-lines schema (seven operational event types—`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`—plus `health` for operational summaries; specification and estimator thresholds in Online Resource 1, §S3), thereby eliminating dual-parser drift.

In the post-warm-up window, the calibrator fits five parameter groups: (1) *outage-robust topic rates* (active duration minus crash silence gaps); (2) *application and broker service times* (exponential or lognormal, fitted from `deliver`+`deadline_miss` and `forward` events respectively, with `deadline_miss` included to avoid the 45% survivor bias observed on ATM); (3) *workload burstiness* (periodic, Poisson or a Markov-modulated Poisson process, MMPP, chosen from the inter-arrival coefficient of variation, CV, and Fano-factor segmentation); (4) *trigger policies* (*periodic*, *any-of*, *all-of* or `k_of_n:K`) derived from emission rates across input-freshness states when discriminating outages occur, abstaining otherwise; and (5) *incremental exponential-moving-average (EMA) updates* (`update_profile`, $\alpha = 0.5$) for rolling re-calibration. Semantically mismatched slots used by other simulators (e.g. per-edge failure correlations) are intentionally left blank.

**Consistency relation.** Let $\theta$ be a parameter profile, $\sigma(\mathcal{G}, \theta)$ the trace $I_{\mathrm{dyn}}$ produces under it, and $\tau$ an observed trace in the shared schema. For each steady-state metric $m$ (topic rate, delivery rate, p50 and p95 latency) with tolerance $\varepsilon_m$ (Online Resource 1, Table S4), let $s_m(\sigma, \tau)$ be the share of entities whose relative error is within $\varepsilon_m$. We define $$\mathrm{Cons}(\theta, \tau) \iff \forall m:\ s_m\bigl(\sigma(\mathcal{G}, \theta), \tau\bigr) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le 0.05,
  \label{eq:cons}$$ where $\mathrm{miss}$ is the deadline-miss share. Calibration seeks a profile $\hat\theta$ with $\mathrm{Cons}(\hat\theta, \tau_{\mathrm{cal}})$ on a calibration trace and is evaluated on a disjoint trace $\tau_{\mathrm{eval}}$; batch drift detection (R7) reports $\neg\mathrm{Cons}(\hat\theta, \tau_{\mathrm{new}})$ on new data. Eq. (1) is a test, not an estimator objective: the estimators below fit each parameter group separately.

We verify parameter recovery as automated tests (Table 5) on the synthetic 74-component ATM scenario, generated from an ATM domain template (60 s fault-free and 200 s staggered-outage traces) plus small synthetic unit round trips (2–5 apps, one seed). The negative rows are a modelling result in their own right: periodic traces cannot narrow staleness windows or latent burstiness, so twin conclusions that depend on them must keep that uncertainty.

**Table 5** Parameter recovery: simulate with known parameters, calibrate the trace and compare [P]. (a) ATM identifiability experiment. (b) Unit round trips on small synthetic systems (one seed)

<div class="tabular">

lll Parameter & Recovered? & Evidence\
\
Topic rates & yes & median relative error 3% (outage-robust on fault traces)\
App service mean & CV & yes & median relative error 1%; all 30 apps within $\le 3.6$ standard errors\
Trigger policy & yes, if observable & 16–17 of 17 apps with inputs/outputs answered, 100% correct across true staleness windows of 2, 3 or 6 periods\
Staleness window & no & no estimator; not determined by trace\
Workload burstiness & no, if periodic & periodic declared workload leaves burst ratio unobservable\
\
Broker service mean & CV & yes & from `forward` events of simulator and testbed relays\
`k_of_n:K` trigger policy & yes & $K = 2$ identified on 3-input app from partial-outage ramp\
Workload burstiness (MMPP) & yes, if bursty & burst ratio 4.0 recovered in 1.5–6.0; burst fraction 0.1 in 0.02–0.35; zero false positives on periodic/Poisson traces\

</div>

---

## 5. Fidelity Assessment and Registered Studies

Fidelity is among the least operationalised characteristics of digital twins [10, 13]. We operationalise it in three comparison dimensions (§5.1), separate independent runtime evidence from shared construction (§5.2), and fix the confirmatory analyses in two registered studies (§5.3).

### 5.1 Fidelity dimensions

Every fidelity report compares one simulated trace ($I_{\mathrm{dyn}}$) with one observed trace in the shared schema of §4.2; reports are advisory and never gate a build (R6):

-   **Steady state:** per-element relative errors against declared tolerances (5% topic publication rate, 10% reader delivery rate, 25% p50 and 35% p95 latency, 0.05 absolute deadline-miss share; Online Resource 1, Table S4).

-   **Fault response:** the observed impact $I_{\mathrm{obs}}(v)$ applies $I_{\mathrm{dyn}}$’s delivery-loss definition (lost deliveries over surviving readers) to an observed trace. Applied to a simulated trace, the estimator reproduces the engine’s own $I_{\mathrm{dyn}}$ to within 0.0002 on ATM, so it adds no error of its own. Rankings are compared by Spearman’s $\rho$ and per-fault stall sets by Jaccard similarity $J$; a component *stalls* when it published before the fault and stays silent until the end of the run.

-   **Middleware status:** compares the entities with non-zero DDS status counters (liveliness, offered and requested deadline misses, lost, rejected and cache-replaced samples), excluding broker-relay endpoints.

### 5.2 Independence analysis: what the counterpart can show

Because the counterpart is generated from the same model as the simulators, reporting agreement that holds by construction as fidelity would be circular [42]. Table 6 classifies the parts of the counterpart before any comparison and, in its last column, the hypotheses of §5.3 that each part bears on. A generated counterpart remains useful before deployment because it runs software the simulator does not model—Cyclone DDS discovery and delivery, kernel networking and OS scheduling—and can therefore contradict it, as the post-partition rediscovery delay of §6.3 shows. The strongest conclusion it can support concerns timing, middleware and transport behaviour of an emulated system under declared application behaviour; every `hybrid-verify` report repeats this bound as a machine-readable caveat.

**Table 6** Independence analysis of the generated counterpart. Only agreement on the independent row counts as fidelity evidence; the last column names the hypotheses whose outcome each part determines

| Counterpart part                                                                                            | Independent?         | Consequence                                             | Hypotheses           |
|:------------------------------------------------------------------------------------------------------------|:---------------------|:--------------------------------------------------------|:---------------------|
| DDS delivery, discovery and liveliness; OS scheduling; elapsed time; container kills and network partitions | yes                  | what fidelity results can speak to                      | H2.1; jitter in H2.3 |
| Topic rates, mean service times, queue bounds, failover rule, placement                                     | no (same plan)       | agreement is not evidence                               | H2.2a/b, H2.3, H1    |
| Trigger policies (reactive behaviour)                                                                       | no (shared function) | reactive simulator vs. reactive counterpart is circular | O-react              |
| Late-sample handling                                                                                        | no (configured rule) | engine late-drop mode is never treated as truth         | –                    |
| Application logic                                                                                           | no (stubs)           | no result covers real application behaviour             | all                  |

### 5.3 Two registered fidelity studies

For each study we committed a protocol to the public repository before running any simulator–counterpart comparison (exclusion, rerun and amendment rules and the claim tables are in Online Resource 1, Table S5). The registrations are git commits in our own repository, not entries in an external registry; the frozen protocol files will be archived with a persistent identifier on release. In both studies the unit of analysis is the *scenario* (avoiding pseudo-replication across components or seeds), and a fixed claim table maps each statistical decision to the conclusions it licenses.

Scenarios run at a rate scale $\kappa \le 1$: every topic rate is multiplied by $\kappa$ so that the busiest host stays within the pilot capacity of $B_h = 3{,}033$ messages/s, and latency is compared only at $\kappa = 1$. The simulator configurations ("arms") are **S0**, the published $I_{\mathrm{dyn}}$ engine; **S2**, S0 plus DDS deadline semantics, per-host processing stations (CPU contention), per-process random streams and replica awareness; and **S3**, S2 calibrated from a disjoint counterpart run. Study 1 also scored an intermediate arm, a reactive arm, a closed-form reference **R** (topic rate $\times$ readership of the failed publisher) and a shuffled-label instrument check (Online Resource 1, §S4).

**Study 1 (frozen 16 November 2026; $n = 8$).** Of twelve candidate scenarios (eleven generated domains and ATM), nine passed a fault-free capacity gate at $\kappa = 1$; one more was withdrawn for compute cost by a blinded amendment, leaving $n = 8$. Under periodic open-loop behaviour, the primary hypothesis **H1** tested whether S2 ranks publisher-crash impact better than S0 (one-sided exact Wilcoxon signed-rank test [46], $\alpha = 0.05$, Hodges–Lehmann (HL) estimate with 95% CI, equivalence by two one-sided tests against $\delta = 0.05$), with Holm-corrected secondary tests H2–H5.

**Study 2 (frozen 24 November 2026; $n = 14$).** Study 2 was designed after Study 1’s results were known, to test the parts that Study 1 had not isolated. It reuses Study 1’s eight scenarios, restores the withdrawn one, and adds five hand-curated topologies inspired by open-source systems (§6); one of these runs at $\kappa = 0.74$ and is excluded from latency. The primary hypothesis **H2.1** tests whether S2 has lower steady-state p50 latency error than S0 ($n = 13$, one-sided exact Wilcoxon). Four Holm-corrected secondary hypotheses use two-sided tests, as in Study 1’s protocol, so that an effect in the unexpected direction would also be detected: **H2.2a/b**, broker and host crash ranking $\rho$ and stall-set $J$ against a fixed threshold of 0.85; **H2.3**, delivery error of S2 vs. S3 on a counterpart whose rates and service times were deliberately misspecified; and **H2.4**, error on probabilistic message omission ($p = 0.5$) at the top three publishers vs. an unscaled crash reference. As Table 6 shows, only H2.1 targets an independent row; H2.2 and H2.3 are determined mainly by shared construction, which §6.3 tests against closed-form references.

**Deviations.** Study 2 departed from its protocol in four ways (Table 7). Most seriously, its runner implemented neither the registered validity checks with reruns nor the registered blinding: it computed each scenario’s simulator–counterpart comparison as soon as that scenario finished, although analysis code and hypotheses were frozen beforehand. Separately, its protocol discloses that the stall rule was changed before the freeze, after Study 1’s `healthcare` result had shown a false stall (a slow publisher whose normal gap exceeded the silence window): the silence window now also covers $1.5\times$ each publisher’s largest pre-fault gap. The change was informed by an outcome, so §6.3 reports its effect on Study 1’s data. The study ran all brokers and hosts as fault targets, which raised the cost well above the budget. Three pre-registered descriptive analyses were not executed, and per-run traces were not archived, which limits post-hoc analysis to Study 1’s data and Study 2’s simulated side.

**Table 7** Study 2: registered plan vs. execution

| Item                           | Registered                                                                                    | Executed                                                                                                 |
|:-------------------------------|:----------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------|
| Counterpart runs; machine time | 300–360 runs; 5–7 h                                                                           | 853 runs (42 latency, 741 infrastructure = 247 targets $\times$ 3, 28 calibration, 42 omission); 17.95 h |
| Descriptive analyses           | multi-scenario partition rediscovery lag; drift TP/FP on H2.3 runs; S0 p95 attainment         | not executed (drift TP/FP computed post hoc, §6.2)                                                       |
| Trace archiving                | as in Study 1                                                                                 | not done; only per-scenario medians were stored                                                          |
| Run order, validity, blinding  | seeded random order; validity checks with up to 2 reruns; no comparison before the sweep ends | fixed order; no validity checks; comparisons computed per scenario as it finished                        |

---

## 6. Evaluation

We answer RQ1–RQ4 of §1. Each number carries a provenance tag: **[P]** (prototype runs, regenerable from committed artefacts), **[S1]** or **[S2]** (the registered studies), or **[PH]** (post-hoc analyses added for this revision, not part of either registration; Online Resource 1, Tables S11–S12).

**Subjects.** All subjects are architecture models in our byte-reproducible corpus [15]: a synthetic 74-component ATM scenario and a five-member ATM scale family (29–444 components), all generated from an ATM domain template; eleven scenarios generated from other domain templates; two pilots excluded from the studies (`tiny_system`: 4 hosts, 12 applications, 2 brokers; and an integration-hub pilot); and five hand-curated topologies inspired by open-source systems (Autoware.universe, EdgeX Foundry, Home Assistant, Train-Ticket and a cloud microservices benchmark; 22–41 applications, 6–8 hosts). For the latter, component and topic names follow the projects’ documentation, while rates, QoS, placement and brokers were chosen by us and request–response interactions were mapped to topics; they are not extracted from the running systems.

### 6.1 RQ1: Consistency across twin artefacts

Consistency is *tested*, not verified: 103 executable tests run in continuous integration [P]. They cover rule-by-rule `DEPENDS_ON` parity between the simulator’s re-derivation and the repository (15 tests, at least one per rule), in-memory vs. graph-database repository parity (3), the absence of derived-edge reads in simulation code (1), separation of the labelling and validation simulators (8), byte-identical scenario regeneration (21), the M2S properties P1–P4 (34) and `hybrid-verify` contracts (21; Online Resource 1, Table S6). On `atm`, `microservices`, `hub_and_spoke`, `av` and a network variant of ATM, the simulator’s derivation agrees with the repository’s arc for arc and weight for weight; Rule 7 is exercised only by the network variant and unit tests.

The tests found two real defects. The simulator’s original re-derivation implemented one rule of seven and silently set $I_M$ to zero for every scored component; and the in-memory repository counted a topic twice under Rule 1 when it was reachable both directly and through a library (up to $\Delta w = 0.374$ on `av`). Both are fixed, and the parity tests above now pin the corrected behaviour [P].

**Answer to RQ1.** Executable parity tests keep the derivation rules consistent across the simulator, the two repositories and the generated counterpart’s plan; they found and now guard against two silent defects. They give evidence of consistency on the tested scenarios, not a proof.

### 6.2 RQ2: Calibration identifiability, recovery and drift

**Identifiability.** Table 5 shows that on the synthetic ATM scenario calibration recovers topic rates to within 3%, application service means and CVs to within 1%, and observable trigger policies with 100% accuracy, while staleness windows and periodic burstiness are not identifiable [P]. On Study 1’s unperturbed counterparts, S2 already had zero delivery error in 7 of 8 scenarios, so calibration had nothing to correct (H5 not significant) [S1].

**Recovery under misspecification.** We perturbed the counterpart’s plan ($+50\%/-35\%$ on 40% of topic rates and $2\times$ service time on the busiest host), calibrated $I_{\mathrm{dyn}}$ on one run and evaluated on a disjoint run. On three Docker counterparts [P], batch calibration cut median delivery error by 77% on `tiny_system` ($0.277 \to 0.064$), 96% on `atm` ($0.053 \to 0.002$) and 87% on `autoware_ros2` ($0.284 \to 0.036$), and p50/p95 latency error by 10–63%; three rolling EMA windows lowered delivery error monotonically on all three (Online Resource 1, Table S8). In Study 2 [S2], S3 had lower delivery error than S2 on all 14 topologies (median $0.082 \to 0.018$; H2.3). Because the perturbation acts on rates and service times—rows of Table 6 that the counterpart reproduces by construction—these results show that the calibrator recovers known parameter shifts through real middleware, with DDS and scheduling jitter as the only independent ingredient. They are evidence that S2M works as a parameter-recovery round trip, not independent fidelity evidence.

**Drift detection.** At the declared tolerances, `detect_drift` (i.e. $\neg\mathrm{Cons}$) flagged every perturbed run but also every unperturbed baseline (FP rate 1.00 on three scenarios) [P], so as configured it does not discriminate. A post-hoc split by metric family over 43 unperturbed and 17 perturbed runs [PH] shows why: the delivery-family conditions (topic rate, delivery rate, deadline misses) flag 12% of unperturbed runs (all five in one scenario, `iot_smart_city`) and 100% of perturbed runs, while the latency conditions flag 100% of both. On a single-machine counterpart, p50 latency error routinely exceeds the 25% tolerance even without drift (7 of 13 Study 2 topologies under S2), so latency tolerances must be derived from measured counterpart noise before drift detection can be used. Under a behavioural shift (*periodic* $\to$ *all-of*), the residual diagnostic correctly inferred *all-of* on two of three topologies and *any-of* on `atm` [P].

**Answer to RQ2.** Rates, service times and observable trigger policies are recoverable; staleness windows and periodic burstiness are not. Calibration recovers injected parameter shifts on every topology tested, which validates the S2M round trip rather than the simulator’s fidelity. Drift detection does not work at the declared latency tolerances.

### 6.3 RQ3: Agreement and divergence on independent behaviour

**Smoke test and a middleware divergence [P].** On `tiny_system` in Docker (4 containers, 1 Hz; Online Resource 1, Table S7), fault-free, host-crash and broker-failover runs agreed on stalled readers ($J = 1.0$) and on DDS `liveliness_alive_count` for all 15 readers, with per-reader delivery within 5.9%. In a 10 s switch-crash partition on a two-host chain, deliveries stopped within 0.2 s as simulated, but resumed about 6 s after the partition healed, whereas $I_{\mathrm{dyn}}$ reconnects instantly: with partitions longer than the 1 s liveliness lease we configured, Cyclone DDS expires the remote participants and must rediscover them. This is documented DDS discovery behaviour that $I_{\mathrm{dyn}}$ omits, observed once on one topology and one lease setting; the multi-scenario measurement registered for Study 2 was not executed (Table 7), and $I_{\mathrm{dyn}}$ has not yet been extended to model it.

**Steady-state latency [S1, S2].** Modelling per-host processing stations (S2) lowered p50 latency error relative to S0 on 11 of 13 full-rate topologies in Study 2 (median $0.376 \to 0.258$; HL $+0.135$ [$+0.071$, $+0.225$]; H2.1), consistent with Study 1’s descriptive $0.41 \to 0.25$. This is the clearest independent result, but it is an improvement, not attainment: under S2, 7 of 13 topologies remain above the 25% p50 tolerance and two (`iot_smart_city`, `healthcare`) became slightly worse; p95 error is within the 35% tolerance on all 13.

**Publisher crashes [S1].** Study 1’s primary contrast was inconclusive (HL $+0.014$ [$-0.002$, $+0.094$]; 25/256 for both superiority and equivalence): all arms and the closed-form reference R sat at the counterpart’s noise ceiling (median $\rho \approx 0.92$ vs. a leave-one-repetition-out ceiling of 0.93). Under open-loop behaviour a publisher crash removes only its direct readers’ deliveries, which R computes from the shared plan; the contrast therefore exercised shared construction, not independent behaviour.

**Infrastructure crashes against a structural reference [S1, S2, PH].** In Study 2, S2 ranked broker and host crash impact at median $\rho = 0.979$ (range 0.916–1.000) and matched observed stall sets exactly ($J = 1.000$) on all 14 topologies (H2.2a/b). To test whether this agreement needs the simulator, we compare it with a closed-form reference R$_{\mathrm{infra}}$ computed from the deployment plan alone: a crash stalls exactly the publishing components it removes (a host’s single-hosted residents) and loses their deliveries plus those of topics routed only by failed brokers. Study 2 did not store per-target observations, so the observed comparison uses Study 1’s eight scenarios (Table 8). There, R$_{\mathrm{infra}}$ ranks infrastructure impact as well as S2 (median $\rho$ 0.993 vs. 0.984; at least as high in 6 of 8) and matches observed stall sets at least as well (median $J$ 1.000 vs. 0.939). No broker crash stalled any reader in any scenario (42 broker targets), so broker stall agreement is agreement on the empty set. On Study 2’s 14 topologies, S2 and R$_{\mathrm{infra}}$ agree with each other at median $\rho$ 0.993 and $J$ 0.964 on the simulated side [PH]. We therefore read H2.2 as evidence that the simulator and the counterpart implement the same crash semantics, i.e. consistency of shared construction, not as independent fidelity evidence.

**Table 8** Infrastructure (broker and host) crashes on Study 1’s eight scenarios [S1, PH]: S2 vs. the closed-form structural reference R$_{\mathrm{infra}}$, both scored against the observed counterpart. $J$ uses the current stall rule on both sides; values in parentheses use the rule in force during Study 1

| Scenario          | Targets | Brokers stalling none | $\rho$ S2 | $\rho$ R$_{\mathrm{infra}}$ |        $J$ S2 | $J$ R$_{\mathrm{infra}}$ |
|:------------------|--------:|----------------------:|----------:|----------------------------:|--------------:|-------------------------:|
| `iot_smart_city`  |      37 |                   6/6 |     0.993 |                       0.994 |         0.898 |                    0.965 |
| `healthcare`      |      12 |                   3/3 |     0.972 |                       0.993 | 0.905 (0.282) |                    0.988 |
| `hub_and_spoke`   |      15 |                   2/2 |     0.904 |                       0.921 |         0.933 |                    1.000 |
| `microservices`   |      22 |                   6/6 |     0.995 |                       0.997 |         0.955 |                    1.000 |
| `telecom_ran`     |      29 |                   8/8 |     0.953 |                       0.989 |         0.920 |                    0.982 |
| `realtime_gaming` |      18 |                   5/5 |     0.989 |                       0.993 |         0.944 |                    1.000 |
| `logistics_fleet` |      26 |                   7/7 |     0.997 |                       0.994 |         0.962 |                    1.000 |
| `atm`             |      13 |                   5/5 |     0.978 |                       0.901 |         1.000 |                    1.000 |
| Median            |         |                 42/42 |     0.984 |                       0.993 |         0.939 |                    1.000 |

**Effect of the stall-rule change [PH].** Recomputing Study 1’s observed and simulated stall sets with the rule changed before Study 2’s freeze raises S2’s stall agreement on `healthcare` from 0.28 to 0.90 and leaves the other seven scenarios unchanged (Table 8); the change removed a false stall and did not otherwise alter Study 1’s infrastructure results. Study 2’s $J = 1.000$ also uses a different aggregation: the union of observed stall sets over three repetitions, where Study 1 used the first repetition.

**Grey failure [S2].** For probabilistic omissions ($p = 0.5$ over 10 s) at the three highest fan-out publishers, both S2 and an unscaled crash reference stayed within 0.001–0.028 of the observed impact, and neither was better (HL $+0.0003$ [$-0.0006$, $+0.0021$]; H2.4 not significant): the impacts were too small to discriminate.

**Table 9** Registered hypotheses and outcomes [S1, S2]. “Wins”: topologies where the hypothesis direction held. With $n$ of $n$ wins, the exact Wilcoxon test returns its minimum attainable $p$ ($2^{-14}$ one-sided at $n = 14$), so $p$ adds no information beyond the sign count. “Evidence type” follows Table 6 and §6.3

| Hypothesis                                       | Wins  | Effect: HL [95% CI]              | Decision        | Evidence type       |     |     |     |
|:-------------------------------------------------|:------|:-----------------------------------|:----------------|:--------------------|:----|:----|:----|
| H1: S2 vs. S0, publisher ranking [S1]          | 6/8   | $+0.014$ [$-0.002$, $+0.094$]    | inconclusive    | shared construction |     |     |     |
| H2.1: p50 latency error S0 $-$ S2 [S2]         | 11/13 | $+0.135$ [$+0.071$, $+0.225$]    | better          | independent         |     |     |     |
| H2.2a: infrastructure $\rho - 0.85$ [S2]       | 14/14 | $+0.124$ [$+0.108$, $+0.139$]    | significant     | consistency         |     |     |     |
| H2.2b: infrastructure $J - 0.85$ [S2]          | 14/14 | $+0.150$ [$+0.150$, $+0.150$]    | significant     | consistency         |     |     |     |
| H2.3: delivery error S2 $-$ S3, perturbed [S2] | 14/14 | $+0.096$ [$+0.034$, $+0.182$]    | significant     | parameter recovery  |     |     |     |
| H2.4: omission error vs. crash reference [S2]  | –     | $+0.0003$ [$-0.0006$, $+0.0021$] | not significant | independent         |     |     |     |

**Answer to RQ3.** Against behaviour that is independent of the model, $I_{\mathrm{dyn}}$ improves with host-contention modelling but misses its declared p50 latency tolerance on most topologies, omits DDS participant rediscovery after partitions, and cannot be distinguished from a crash reference on small grey failures. Its agreement on infrastructure crashes and on publisher crashes is matched by closed-form references and reflects shared construction. All counterpart evidence concerns $I_{\mathrm{dyn}}$ only.

### 6.4 RQ4: Cost of the twin’s services and counterpart

Table 10 spans sub-second graph checks to machine-hours of counterpart sweeps. Change gating and the graph simulators fit every commit; $I_{\mathrm{dyn}}$ takes seconds per fault and suits screening. `hybrid-verify` probed 8 of 39 screened candidate faults on `atm` in Docker in 107.4 min (two probe types, three repetitions), about five times fewer counterpart runs than probing all 39; its shortlisted crash ranking agreed with the counterpart ($\rho = 1.000$ over the 5 primary targets) and 5 host-level omissions it could not execute were logged as caveats. Exhaustive counterpart sweeps (Study 2: 17.95 h; Study 1: about 56 h) suit periodic validation only.

**Table 10** Measured cost of twin services and counterpart: [P] except the last row [S1, S2]. Timings are single-machine and indicative of order of magnitude only

| Artefact                                    | Workload                                                                                      | Cost                                                  |
|:--------------------------------------------|:----------------------------------------------------------------------------------------------|:------------------------------------------------------|
| Change gate (analysis + checks)             | ATM scale family, 29 / 74 / 148 / 296 / 444 components                                        | 0.01–1.01 s                                           |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152)                                            | 0.06–0.45 s                                           |
| Queue-flow simulator ($I_{\mathrm{dyn}}$)   | per fault (`atm`/`av`); 5-seed whole corpus                                                   | 1.5–4.3 s (12.7 CPU-h)                                |
| Hybrid verification (in process)            | `tiny_system`: baseline + 17 screened $\times$ 2 seeds + 2 probes                             | 54.2 s                                                |
| Hybrid verification (Docker + DDS)          | `atm`: baseline + 39 screened $\times$ 3 seeds + 8 targets $\times$ 3 reps $\times$ 2 probes  | 107.4 min                                             |
| Counterpart (Docker + DDS)                  | single run; Study 2 (14 scenarios, 853 runs) [S2]; Study 1 (8 scenarios, 2,738 runs) [S1] | $\approx$<!-- -->71 s; 17.95 h; $\approx$<!-- -->56 h |

**Answer to RQ4.** Matching each service to a delivery stage keeps routine verification cheap: graph checks per commit, $I_{\mathrm{dyn}}$ screening per change set, shortlisted counterpart probes at milestones, and exhaustive sweeps only for periodic validation.

---

## 7. Discussion and Threats to Validity

### 7.1 Lessons for engineering architectural digital twins

The lessons below are drawn from a Cyclone DDS counterpart; whether they carry over to broker-based middleware such as Kafka or MQTT is untested.

-   **L1: Generate the physical stand-in; do not build it by hand.** Generating the counterpart from $\mathcal{G}$ gave trace links by construction (§4.1) and made the shared assumptions enumerable (Table 6).

-   **L2: Share one trace schema across simulation and observation.** Calibration and fidelity code is written once for both sides, so simulator–counterpart differences cannot come from two parsers.

-   **L3: Classify agreement before counting it, and compare against closed-form references.** Without the independence table and the structural references, Study 2’s infrastructure results ($J = 1.000$ on 14/14) would read as strong fidelity evidence; with them, they read as consistency of shared construction (§6.3).

-   **L4: Calibrators must abstain and report unidentifiable parameters.** Staleness windows and periodic burstiness cannot be recovered from periodic traces (Table 5); reporting them as calibrated would hide uncertainty.

-   **L5: Consistency checks pay off only if they compare implementations.** The parity tests between the simulator, the in-memory and the graph-database derivations found a re-derivation that implemented one rule of seven and a Rule 1 double count, both now fixed (§6.1).

-   **L6: Match each service to the delivery stage that can afford it.** Measured costs span sub-second graph checks to machine-hours of counterpart sweeps (Table 10).

### 7.2 From digital shadow to live digital twin (R7)

The prototype reaches the batch-shadow level against its generated counterpart (Table 4). Batch drift detection is implemented as $\neg\mathrm{Cons}$ (Eq. 1) but, at the declared latency tolerances, flags unperturbed single-host runs as drifted (§6.2); a usable detector needs latency tolerances derived from the counterpart’s measured noise, which we have not yet evaluated on held-out data. Three capabilities of a live twin of a deployed instance remain designed only: (1) *continuous ingestion* of OpenTelemetry-shaped telemetry tagged with project, platform and version; (2) *topology drift*, where observed (application, topic) relations that differ from $G_{\mathrm{struct}}$ produce a graph difference and an engineer-reviewed model-repair proposal, never an automatic rewrite; and (3) *engineer-in-the-loop actuation*, where accepted re-placements or configuration changes are applied only by engineers. Calibration (R5) and measured fidelity against known noise (R6) must come before live drift detection (R7), because drift is a fidelity breach on new data.

### 7.3 Threats to validity

**Construct validity.** $I_{\mathrm{obs}}$ adopts $I_{\mathrm{dyn}}$’s delivery-loss definition rather than latency; stall-set Jaccard ignores partial loss; only $I_{\mathrm{dyn}}$ (not $I^*$, $I_{\mathrm{comp}}$ or $I_M$) was compared with the counterpart. The five topologies inspired by open-source systems use component and topic names from the projects’ documentation, but their rates, QoS, placement and brokers were chosen by us, and request–response interactions were mapped to topics; they are not extracted from the running systems. The ATM scenario is synthetic.

**Internal validity.** Shared plan parameters, trigger functions and late-sample rules are bounded by Table 6. Single-machine Python emulation adds scheduling noise, guarded by the capacity gate, CPU logging and WaitSet polling; large topologies reach single-machine discovery limits. The Study 2 stall-rule change was informed by a Study 1 outcome (§5.3).

**External validity.** All containers run on one machine over one Linux bridge: there is no propagation delay, no physical network interface and no cross-host clock behaviour, and faults are limited to process kills, pauses and `tc` ingress drops. Python stubs stand in for application code, so latency fidelity is fidelity to the emulation’s own scheduling, not to a production network. Brokers are emulated by relays in brokerless DDS, Kafka/MQTT/ROS 2 back-ends are not built, and Rule 7 is not exercised by any study scenario. The decisive next step is a multi-host deployment and validation against an independently written DDS or ROS 2 application under the same fault vocabulary.

**Conclusion validity.** The scenarios are not a random sample from a defined population: eleven come from our generator’s domain templates and five were curated by us, so $p$-values describe these topologies only. With all 14 differences in one direction, the exact Wilcoxon test returns its smallest attainable value, so these $p$-values carry no information beyond the sign count; we therefore lead with sign counts and effect sizes. Study 1’s primary hypothesis could not separate the arms because, under open-loop behaviour, a publisher crash removes only its direct readers’ deliveries, which every arm and R compute from the shared plan; we read this as a design-validity lesson rather than as evidence about fidelity. Study 2 was designed with Study 1’s results known and reuses eight of its scenarios.

---

## 8. Conclusion

We engineered a pre-deployment architectural digital twin prototype for distributed publish–subscribe systems around one multi-view typed graph metamodel: two views linked by seven formalised derivation rules and checked by parity tests (C1); an M2S generator for a Docker + Cyclone DDS counterpart with stated correctness properties, trace links and one fault vocabulary (C2); an S2M calibrator with an explicit consistency relation and identifiability limits (C3); and an independence-bounded validation method (C4). Claimed at its built level—a digital model, a generated counterpart and a batch digital shadow of that counterpart—the prototype recovers rates, service times and observable trigger policies from traces and abstains on staleness windows and periodic burstiness.

The validation separates three kinds of result. Independent evidence: modelling host contention lowered steady-state p50 latency error on 11 of 13 topologies, yet 7 of 13 stay above the declared 25% tolerance, and the counterpart exposed a $\approx 6$ s DDS rediscovery delay that $I_{\mathrm{dyn}}$ omits. Consistency of shared construction: infrastructure crash rankings and stall sets agree, but a closed-form structural reference agrees as well. Parameter recovery: under injected rate and service-time shifts, calibration reduces delivery error on all 14 topologies (median $0.082 \to 0.018$). Separating these kinds of result, rather than pooling them, is the central methodological point for digital-twin fidelity claims. The next steps are a multi-host counterpart, validation against an independently built DDS/ROS 2 system, latency tolerances derived from measured noise, and the live-twin capabilities of §7.2.

---

## Statements and Declarations

**Funding.** This work was supported in part by the Scientific and Technological Research Council of Türkiye (TÜBİTAK) under grant number **[TBD: grant number; confirm funder]**.

**Competing interests.** The authors have no competing interests to declare that are relevant to the content of this article.

**Prior and concurrent work.** The dependency derivation extends a reduced rule subset published in Yigit and Buzluca [17]. A companion manuscript under review at the Journal of Systems and Software uses the four failure simulators as ranking oracles for learned criticality prediction; this article reuses none of its results. A separate tool paper in preparation describes the framework’s modelling language, quality diagnosis and refactoring and shares none of the twin method or results reported here.

**Data and code availability.** The SaG framework, Online Resource 1 (`docs/ research/ edt-sosym/ SUPPLEMENT.md`), both frozen study protocols (Study 1: commit `9f84aad9`, tag `fidelity- study- arms- code`; Study 2: commit `0bbe06af`), their results, and the post-hoc analysis script (`reproduce/ edt_revision_ analyses.py`) are available at [15], release **[TBD: paper-release tag]**. Scenarios, traces and result artefacts will be archived at **[TBD: repository URL]** with persistent identifier **[TBD: Zenodo DOI]**.

**Author contributions.** **[TBD: CRediT statement, also entered in the submission system]**.

**Use of generative AI.** **[TBD: Declare any generative-AI assistance beyond copy editing, as required by Springer Nature policy]**.

**Ethics approval.** Not applicable.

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
