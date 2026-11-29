# Engineering an Architectural Digital Twin for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation, and an Executable Container Testbed

**Authors:**
- Ibrahim Onuralp Yigit\* (Corresponding author. E-mail: `[CORRESPONDING-AUTHOR-EMAIL]`. ORCID: `[0000-0000-0000-0000]`.)
- Feza Buzluca (ORCID: `[0000-0000-0000-0000]`.)

**Affiliation:** `[DEPARTMENT]`, `[INSTITUTION]`, `[STREET ADDRESS]`, `[CITY]`, `[POSTAL CODE]`, `[COUNTRY]`

> *1:1 Markdown mirror of the streamlined 20-page SoSyM submission ([manuscript.pdf](latex/manuscript.pdf): 11pt Times New Roman, 1.5 line spacing, PDF 1.5; 8 sections, 2 figures, 6 core tables, 42 references). Detailed metamodel/QoS/chaos mappings, trace schema thresholds, pre-registered claim table, per-scenario matrices (Tables S1–S10), and CLI reproduction commands are hosted in [SUPPLEMENT.md](SUPPLEMENT.md).*

---

## Abstract

**Context.** Distributed publish–subscribe systems (DDS, ROS 2, Kafka) fail through non-local cascades, broker or host outages, and partitions that appear only in the assembled deployment. Architectural digital twins can answer pre-deployment what-if questions and check models against observed behaviour, yet they are still built ad hoc with rarely formalised transformations or measured fidelity.

**Objective.** We present a model-driven engineering method for architectural digital twins centred on one typed multi-view graph metamodel. One model instance generates every artefact: derived analysis views ($G_{\mathrm{an}}$), structural simulator inputs ($G_{\mathrm{struct}}$) for four failure simulators, and an executable Docker + Cyclone DDS counterpart. Calibration and fidelity comparison apply to the discrete-event queue-flow simulator ($I_{\mathrm{dyn}}$). The implemented system reaches a *batch digital shadow*, with all fidelity claims bounded to middleware, timing and transport behaviour under declared application behaviour.

**Method.** We contribute four modelling building blocks: (1) enforced structural/analysis view separation checked by 103 CI invariants; (2) an exogenous model-to-system (M2S) transformation generating a Docker + Cyclone DDS deployment with trace links and a unified fault vocabulary; (3) a system-to-model (S2M) calibrator over a shared OpenTelemetry-shaped trace schema with explicit identifiability limits; and (4) an independence-bounded validation method executed in two frozen pre-registered studies.

**Results.** Calibration on a 74-component ATM scenario recovers topic rates within 3%, service times within 1%, and observable trigger policies with 100% accuracy while disclosing unidentifiable parameters (staleness window; periodic burstiness). Under rate and service-time perturbations on three Docker counterparts, batch calibration cuts delivery error by 77–96% and latency error by 10–63% with monotonic EMA convergence. A partition test exposes a $\approx 6$ s Cyclone DDS peer-rediscovery delay absent from $I_{\mathrm{dyn}}$. In Study 1 ($n = 8$, 2,738 runs), open-loop publisher ranking is *inconclusive* (HL $+0.014$, CI $[-0.002, 0.094]$) because all arms and a closed-form reference saturate at the noise ceiling ($\rho \approx 0.92$ vs. $0.93$). In Study 2 ($n = 14$, including five real-world OSS topologies), targeting independent dimensions confirmatorily improves steady-state p50 latency ($n = 13$, $p = 0.00061$, median $0.376 \to 0.258$), reproduces broker/host crash rankings ($\rho = 0.979$) and stall sets ($J = 1.000$ on 14/14, Holm $p = 0.00049$), and validates perturbed S2M calibration (14/14 improved, Holm $p = 0.00049$), while gray-failure omission error is non-significant ($p = 0.542$).

**Conclusion.** Architectural digital twins can be engineered as auditable bidirectional transformations around one metamodel with fidelity treated as a measured, bounded property. Continuous ingestion, topology-drift repair and actuation remain designed for future live-twin operation.

**Keywords:** Digital twin engineering; Architectural models; Model-driven engineering; Multi-view modelling; Model transformations; Publish–subscribe middleware; DDS; Simulation fidelity; Calibration; Container-based testbed.

---

## 1. Introduction

Publish–subscribe middleware—including OMG DDS (OMG, 2015), ROS 2 (Macenski et al., 2022), Kafka (Kreps et al., 2011) and MQTT (OASIS, 2019)—underpins safety- and mission-critical systems such as air traffic management (ATM), autonomous vehicles and industrial control. Decoupling producers from consumers in space, time and synchronisation (Eugster et al., 2003) eases evolution but hides non-local failure modes: publisher, broker or host outages propagate against data flow through dependencies that exist only in the assembled deployment. Because delivery pipelines cannot hold full staging environments for every change (Humble and Farley, 2010), architectural risk questions are routinely answered without an executable counterpart.

Digital twins couple a virtual representation to its physical system (Grieves and Vickers, 2017; Tao et al., 2019), yet recent mapping studies show that digital-twin engineering remains largely ad hoc (Dalibor et al., 2022; Lehner et al., 2025), bidirectional synchronisation is rarely formalised (Bordeleau et al., 2020; Michael et al., 2025), and software-architecture twins seldom measure or bound their fidelity (Wright and Davidson, 2020).

**Problem and modelling contributions.** We address the model-driven engineering of an *architectural digital twin* for distributed publish–subscribe systems in the open-source Software-as-a-Graph (SaG) framework (Yigit and Buzluca, 2026a). Rather than treating modelling as a secondary notation for a middleware experiment, our primary contributions advance software and systems modelling across metamodelling, bidirectional transformations, consistency and validation:
- **C1: Multi-view graph metamodel with enforced view separation (§3).** One typed graph yields a structural view ($G_{\mathrm{struct}}$, consumed by four failure simulators) and a derived dependency view ($G_{\mathrm{an}}$, seven formal rules, consumed by analysis), kept consistent by 103 executable CI invariants.
- **C2: Exogenous model-to-system (M2S) transformation (§4.1).** Compiles architecture, QoS contracts and a unified fault specification into a runnable Docker + Cyclone DDS deployment (emulating brokers and replica failover) with automatic trace links.
- **C3: System-to-model (S2M) calibration and identifiability (§4.2).** Maps a shared OpenTelemetry-shaped trace schema into calibrated $I_{\mathrm{dyn}}$ parameter profiles while explicitly disclosing non-identifiable parameters.
- **C4: Independence-bounded, pre-registered validation (§5).** Evaluates $I_{\mathrm{dyn}}$ against the counterpart (the other three simulators are not compared) via an explicit independence analysis and two frozen pre-registered studies—Study 1 ($n = 8$, open-loop publisher ranking) and Study 2 ($n = 14$, including five real-world OSS topologies, independent latency, infrastructure and calibration dimensions).

**Why an emulated middleware counterpart?** In safety-critical domains, the target deployment either does not yet exist during architectural design or cannot safely endure thousands of destructive crashes and partitions in production. Crucially, our counterpart is *not* a second discrete-event simulator: it executes real Cyclone DDS 11.0.1 processes in Docker containers over real Linux networking (`tc` drops), OS scheduling, wall-clock time and `docker kill`/`pause` actions—only application business logic is stubbed. Pairing it with an independence analysis (§5.2) prevents circularity, allows the counterpart to *falsify* the simulator (e.g. a $\approx 6$ s post-partition DDS rediscovery delay), and bounds every claim strictly to middleware, timing and transport behaviour under declared application behaviour.

**Maturity, prior work and reproducibility.** On Kritzinger et al. (2018)'s ladder, the implemented system is a digital model, a generated counterpart and a *batch digital shadow* (§3.3); live-twin capabilities (continuous ingestion, topology-drift repair, engineer-in-the-loop actuation) are designed (§7.2). This manuscript is original work not under review elsewhere: it significantly extends a reduced dependency-derivation subset in Yigit and Buzluca (2025) (0.00% 8-gram overlap) and reuses zero results from companion work on graph-learning criticality (Yigit and Buzluca, 2026b) (0.04% overlap) or a modelling-language tool paper in preparation (0.42% overlap; full disclosure in Declarations). To keep this paper concise and reproducible, detailed mapping tables, estimator thresholds, per-scenario matrices and CLI scripts are archived in [SUPPLEMENT.md](SUPPLEMENT.md) (Tables S1–S10).

---

## 2. Background and Related Work

### 2.1 Digital twins: maturity and model-driven engineering

Grieves and Vickers (2017) framed the digital twin as a virtual representation linked to a physical asset across its life cycle to expose emergent behaviour before deployment (Tao et al., 2019), while Jones et al. (2020) identified *fidelity* as a primary open gap. Two frameworks govern our scope. Kritzinger et al. (2018) separate *digital models* (manual both ways), *digital shadows* (automatic physical-to-virtual) and *digital twins* (automatic both ways); Wright and Davidson (2020) insist that a twin requires an existing physical counterpart. We adopt Kritzinger's ladder (§3.3) and address Wright and Davidson before deployment by generating an *executable real-middleware emulation* while explicitly bounding what it can prove (§5). ISO 23247-1 defines analogous manufacturing twin requirements (ISO, 2021).

Model-driven engineering treats models as primary artefacts linked by automated transformations (Schmidt, 2006). Bordeleau et al. (2020) and Eramo et al. (2022) highlight heterogeneous model management and bidirectional data-model synchronisation, while Lehner et al. (2022) document verification gaps in industrial twin platforms. Recent surveys reinforce these deficits: Dalibor et al. (2022) (356 studies) found scarce systematic methods and evaluations, Lehner et al. (2025) mapped MDE for digital twins in *Software and Systems Modeling* and highlighted unaddressed fidelity quantification and round-trip synchronisation, and Michael et al. (2025) emphasised traceability, uncertainty and consistency as grand challenges. Whereas Kirchhof et al. (2020) synthesise a twin's *information system* (MontiArc + UML/P) and TwinOps (Hugues et al., 2020) integrates AADL/Modelica with DevOps assuming an existing physical asset, we generate the twin's *physical stand-in* directly from the architecture model via auditable M2S/S2M transformations.

### 2.2 Runtime models, architectural analysis and emulation

*Models@run.time* maintains a causally connected self-representation for online adaptation (Blair et al., 2009; Bencomo et al., 2019), whereas our twin targets offline pre-deployment verification and batch calibration. Dependability and performance models—reliability modelling (Goseva-Popstojanova and Trivedi, 2001), AADL Error-Model Annex (Delange and Feiler, 2014), Palladio (Becker et al., 2009) and static ROS recovery in ROSDiscover (Timperley et al., 2022)—provide analytical models without generating a fault-driven middleware counterpart. Closest on calibration, Walter et al. (2017) extract performance models from logs and CIPM (Mazkatli et al., 2025) continuously calibrates Palladio models with parametric dependencies from live monitoring. Because our counterpart is synthesised from the architecture model itself, our S2M path must additionally establish *parameter identifiability* (§4.2) and isolate independent middleware evidence (§5.2).

On the execution side, Mininet (Lantz et al., 2010) and Containernet (Peuster et al., 2016) emulate distributed topologies on one machine, while chaos engineering (Basiri et al., 2016) and Filibuster (Meiklejohn et al., 2021) inject faults into running services. We couple model-generated container emulation with a unified fault vocabulary so the emulator acts as an observed reference for simulation. Following simulation-validation theory (Sargent, 2013; Kleijnen, 2015) and computer-model calibration (Kennedy and O'Hagan, 2001), we transfer non-circular validation and discrepancy disclosure into an independence table and pre-registered studies (§5).

### 2.3 Positioning against related work

Table 1 positions our method against nine representative approaches. Existing MDE-for-DT frameworks lack executable middleware counterpart generation and non-circular fidelity bounds; architectural dependability/performance tools lack unified fault-driven middleware synthesis and identifiability disclosure; and emulation/chaos tools lack a multi-view metamodel, S2M calibration and pre-registered validation.

**Table 1:** Comparison with representative MDE-for-DT, architectural analysis, and emulation/fault-injection works. Columns: *Views* (multi-view semantic consistency), *M2S* (model-generated executable middleware counterpart), *Faults* (unified fault vocabulary), *S2M+Id* (calibration with identifiability analysis), *Fidelity* (independence-bounded, pre-registered validation). Symbols: ● supported; ○ partial/conceptual; — not addressed.

| Approach | Primary modelling / engineering focus | Views | M2S | Faults | S2M+Id | Fidelity |
|---|---|---|---|---|---|---|
| Kirchhof et al. (2020) | MontiArc + UML/P DT info-system synthesis | ○ | — | — | — | — |
| TwinOps (Hugues et al., 2020) | AADL/Modelica + DevOps for CPS twins | ○ | — | — | — | — |
| Eramo et al. (2022) | Conceptual MDE + data life-cycle framework | ○ | — | — | ○ | — |
| Lehner et al. (2022, 2025) | DT platform requirements & MDE mapping study | ○ | — | — | ○ | ○ |
| Palladio + CIPM (Becker et al., 2009; Mazkatli et al., 2025) | Continuous calibration of architectural perf. models | ○ | — | — | ○\* | — |
| AADL EMV2 (Delange & Feiler, 2014) | Architecture-level fault & error modelling | ○ | — | ○ | — | — |
| ROSDiscover (Timperley et al., 2022) | Static recovery of ROS runtime misconfigurations | — | — | — | — | — |
| Containernet (Peuster et al., 2016) | Container-based network emulation testbed | — | ● | — | — | — |
| Filibuster (Meiklejohn et al., 2021) | Service-level fault injection in microservices | — | — | ○ | — | — |
| **This work (SaG)** | **Architectural DT for pub–sub middleware** | **●** | **●** | **●** | **●** | **●** |

*\*CIPM incrementally calibrates parametric performance models from live monitoring data but does not formalise parameter-identifiability limits or validate against a model-generated middleware counterpart.*

---

## 3. Requirements, Metamodel and Twin Architecture

Figure 1 summarises the twin's artefacts and bidirectional transformations around one architecture model instance. Below we distil the engineering requirements (§3.1), formalise the multi-view metamodel (§3.2), outline twin services and state the maturity level (§3.3).

```mermaid
flowchart TD
    M["Architecture model instance G<br/>(scenario JSON, metamodel of §3.2)"]
    PLAN["Deployment plan<br/>hosts, QoS, policies"]
    FAULTS["Fault specs<br/>one vocabulary"]
    GS["Structural view G_struct<br/>raw relations"]
    GA["Analysis view G_an(l)<br/>derived depends_on"]
    TB["Executable counterpart<br/>Docker + Cyclone DDS"]
    CAL["Calibrated profile"]
    SIM["Simulators<br/>I*, I_comp, I_dyn, I_M"]
    SVC["Twin services<br/>what-if, placement, gating, hybrid verification"]
    TEL["Telemetry<br/>OTel-shaped traces"]
    FID["Fidelity report<br/>steady state, fault response, DDS status"]

    M -->|M2S| PLAN
    M -->|import| GS
    M -->|"derive (7 rules)"| GA
    PLAN -->|compose| TB
    FAULTS --> TB
    FAULTS --> SIM
    GS --> SIM
    GA --> SVC
    SIM --> SVC
    TB --> TEL
    TEL -->|S2M| CAL
    CAL -.->|I_dyn| SIM
    TEL --> FID
    SIM -->|I_dyn| FID
```

**Figure 1:** Artefacts and transformations of the architectural digital twin. The single model instance drives the executable counterpart (playing the physical role), the analysis and structural views, and the engineering services, including closed-batch hybrid verification. Calibration and fidelity comparison apply to $I_{\mathrm{dyn}}$; one fault vocabulary drives both simulation and the counterpart.

### 3.1 Requirements and architectural tensions

This work was motivated by an industrial ATM publish–subscribe programme whose 112-requirement baseline for pre-deployment verification spanned model extraction, scenario generation, field telemetry, analytical preparation, a node–relationship core model and verification. We condense that baseline into seven domain-independent MDE requirements:
- **R1 (Single source of truth):** every twin artefact derives from one model instance via defined transformations (§3.2, §4.1).
- **R2 (Semantic consistency):** all dependency consumers apply identical rules, verified mechanically in CI (§6.1).
- **R3 (Substrate separation):** simulators read raw structural relations only, never derived analysis edges, preventing tautological scoring (§3.2).
- **R4 (Executable counterpart):** when the real system is unavailable, the model compiles into a runnable middleware deployment under the same faults (§4.1).
- **R5 (Calibration from telemetry):** pre-deployment guesses are re-estimated from traces while disclosing non-identifiable parameters (§4.2).
- **R6 (Measured fidelity):** simulator–counterpart agreement is measured against declared tolerances and reported without gating builds (§5).
- **R7 (Drift detection):** model–system divergence triggers batch re-calibration or engineer-reviewed model repair (§7.2; topology drift designed).

Taken together, R1–R7 create four tensions that shape our design: **R1 vs. R3** demands a strict view boundary inside one model instance; **R4 vs. R6** means a model-generated counterpart guarantees partial agreement by construction, requiring an explicit independence analysis (§5.2); **R5 vs. R6** requires calibration and evaluation traces to be strictly disjoint (§5.3); and **R7 depends on R5–R6**, because drift is a fidelity breach on new data against a calibrated baseline with known noise.

### 3.2 Multi-view metamodel: one instance, two views

> **Definition 1 (Architecture model).** An architecture model is a typed, weighted, directed multigraph $\mathcal{G} = (V, E, \tau_V, \tau_E, w_V, w_E)$ with weights $w_V, w_E \in [0.01, 1]$, vertex types
> $$\tau_V : V \to \{\textsf{Application}, \textsf{Library}, \textsf{Topic}, \textsf{Broker}, \textsf{Node}, \textsf{NetworkDevice}\},$$
> and edges $E = E_s \cup E_d$ partitioned into derived edges $\tau_E(E_d) = \{\textsc{depends\_on}\}$ and structural relations
> $$\tau_E(E_s) \subseteq \{\textsc{publishes\_to}, \textsc{subscribes\_to}, \textsc{routes}, \textsc{runs\_on}, \textsc{connects\_to}, \textsc{uses}\}.$$
> Topics carry QoS contracts (reliability, durability, history depth, deadline, priority, payload size, rate); hosts carry capacities; undirected `connects_to` edges (modelled as symmetric pairs) carry link capacity and latency (full abstract-syntax table in [SUPPLEMENT.md](SUPPLEMENT.md) Table S1).

Each instance exposes two views: the **structural view** $G_{\mathrm{struct}} = (V, E_s)$ and the **analysis view** $G_{\mathrm{an}}(\ell)$, holding `depends_on` edges derived by seven rules (extending the reduced subset of Yigit and Buzluca, 2025) and projected by layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$: (1) a subscriber depends on its topics' publishers (including through library chains); (2) an application depends on the broker routing its topics; (3) a subscriber's host depends on the publisher's host (Rule 1 lifted); (4) an application's host depends on the routing broker's host (Rule 2 lifted); (5) an application depends on libraries it uses; (6) brokers on the same host share fate; and (7) a host depends on network devices separating it from a host it depends on.

When multiple topics $T_{uv}$ mediate a dependency $(u,v)$ under Rules 1–2, weights aggregate by probabilistic union; when application dependencies lift to hosting nodes $(h_1,h_2)$ under Rules 3–4, weights aggregate by worst-case lift over resident pairs $R(h_1,h_2)$:
$$w_E(u, v) = 1 - \prod_{t \in T_{uv}} \bigl(1 - w(t)\bigr), \qquad w_E(h_1, h_2) = \max_{(a,b) \in R(h_1, h_2)} w_E(a, b).$$
Crucially, *analysis consumes $G_{\mathrm{an}}$ while simulation consumes $G_{\mathrm{struct}}$ only* (R3). Simulators needing dependency arcs ($I_M$ and library-chain fault injection) re-derive them independently from $G_{\mathrm{struct}}$, guarded against drift by CI invariants (§6.1).

### 3.3 Twin services and maturity positioning

The twin offers four engineering services, each graded independently of the proposal generator: (1) **what-if failure analysis** via four simulators on $G_{\mathrm{struct}}$ (Yigit and Buzluca, 2026b)—cascade reachability ($I^*$), multi-layer composite ($I_{\mathrm{comp}}$), discrete-event SimPy queue-flow delivery loss ($I_{\mathrm{dyn}}$, Team SimPy, 2023; opt-in link-queue, SLA-degradation and LHS/Sobol uncertainty extensions in Supplement §S1) and upstream change ripple ($I_M$); (2) **placement verification**, re-scoring exact-optimiser placements on held-out replica-aware failure simulation above a measured noise bar; (3) **change gating**, blocking only on *newly introduced* structural defects while keeping impact rankings advisory; and (4) **hybrid two-tiered verification** (`saag-simulate hybrid-verify`), chaining baseline calibration (Step 0), calibrated Tier-1 $I_{\mathrm{dyn}}$ screening with order-$k$ references (Step 1), deterministic shortlisting of top-$K$ targets, disagreements and controls (Step 2), and targeted Tier-2 counterpart probing (Step 3) with machine-readable caveats and ISO/IEC 25019 health summaries.

Table 2 adapts Kritzinger et al. (2018) by adding a *generated counterpart* rung. Present tense describes built capabilities; designed live-twin capabilities appear in requirements voice in §7.2. Even though M2S and S2M are automated, an engineer closes the loop per run and the counterpart is an emulation, satisfying Wright and Davidson (2020) strictly for *middleware, timing and transport behaviour under declared application behaviour*.

**Table 2:** Maturity of the architectural twin on the ladder of Kritzinger et al. (2018). "Counterpart" is the emulated system (§4.1) or, at the twin level, a deployed system.

| Level | Model → counterpart | Counterpart → model | Status |
|---|---|---|---|
| Digital model | Model authored/extracted; analysis and simulation run on it. | None. | built |
| Generated counterpart | Model compiled automatically into Docker + DDS deployment and chaos plan (§4.1). | None. | built |
| Digital shadow (batch) | As above. | Automated trace calibration and fidelity reports (§§4.2–5) via standalone or `hybrid-verify` runs; batch drift detection, EMA re-calibration and residual feedback evaluated on perturbed Docker counterparts (§6). Invoked per run by an engineer. | built |
| Digital twin | Engineer-approved decisions pushed to deployed system. | Continuous ingestion; topology-drift graph diffing and repair proposals (§7.2). | designed |

---

## 4. Bidirectional Transformations: Model-to-System and System-to-Model

### 4.1 Model to system (M2S): generating the executable counterpart

To satisfy R4 before deployment, the exogenous M2S transformation compiles one model instance into a Docker + Cyclone DDS deployment (one container per modelled host) in three stages (Figure 2). Every message traverses real Cyclone DDS 11.0.1 wire protocols, Linux bridge networking, OS scheduling and kernel-level `tc`/`docker` faults, with only application business logic replaced by timing stubs. Complete QoS/chaos tables and harness notes (including opt-in CPU-bound service burn and payload carrying at $\approx 12$ ns/byte) are provided in [SUPPLEMENT.md](SUPPLEMENT.md) Tables S2–S3.

```mermaid
flowchart LR
    G["Model G<br/>scenario JSON"] -->|resolve| P["Deployment plan<br/>deployment.json"]
    P -->|emit| C["Build context<br/>Dockerfile, compose file,<br/>pinned framework copy"]
    C -->|up| R["Running system<br/>one container per host"]
    F["Fault specifications"] -->|compile| A["Chaos plan<br/>timed actions"]
    P --> A
    A --> R
```

**Figure 2:** The model-to-system transformation. All runtime semantics are resolved once into `deployment.json`; the chaos plan compiles from the same fault specifications consumed by the simulators.

1. **Deployment plan:** resolves topic rates, QoS contracts, broker routes, host residents, replicas, trigger policies and mean service times (sized to 0.65 default utilisation) once into `deployment.json` using the same functions that configure the simulators, so disagreements reflect timing and transport rather than divergent model readings.
2. **Middleware mapping and stub runtime:** maps topic QoS contracts (reliability, durability, history depth, deadline, priority, payload size, 1 s automatic liveliness lease) to Cyclone DDS policies as unit-testable plain data (Supplement Table S2). Two structural concepts are emulated explicitly: *brokers* compile to relay processes bridging ingress and egress partitions with 1 s active/standby lease failover (relay endpoints excluded from application DDS status); *replicas* run one instance per host with lowest-ID active and warm standbys taking over after 1 s. Each stub runs publisher threads, a single shared worker thread serving bounded queues, and a dedicated DDS *WaitSet poller thread* (avoiding Python GIL stalls caused by listener callbacks on DDS receive threads).
3. **Pinned build context, unified faults and trace links:** emits a Dockerfile, Compose file (shared bridge with `NET_ADMIN`), pinned Cyclone DDS 11.0.1 and a framework code snapshot. One `FaultSpec` list drives both simulators and chaos compilation (Supplement Table S3): `docker kill`/`pause` for hosts, 0.1 s-polled control files for application/broker faults, and `tc` ingress drops over the shared `connects_to` reachability module for link/device partitions. Unsupported faults (e.g. buffer leaks, redelivery storms, host-level omissions) are logged in machine-readable `caveats`, never silently skipped. Containers, DDS topics, control files and telemetry carry modelled element IDs, providing auditable traceability (Bordeleau et al., 2020; Michael et al., 2025) by construction.

### 4.2 System to model (S2M): telemetry, calibration and identifiability

The S2M transformation maps observed traces into a *calibrated profile* overriding declared values in $I_{\mathrm{dyn}}$ (R5), recording provenance per fitted value and abstaining when telemetry cannot identify a parameter. Both $I_{\mathrm{dyn}}$ and the counterpart emit the same OpenTelemetry-shaped JSON-lines schema (seven operational event kinds—`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`—plus `health` for operational summaries; full specification and exact estimator thresholds in Supplement §S3), eliminating dual-parser drift.

On the post-warm-up window, the calibrator fits five parameter groups: (1) *outage-robust topic rates*, subtracting crash silence gaps from active duration; (2) *application and broker service times* (exponential or lognormal from `deliver`+`deadline_miss` and `forward` events—including `deadline_miss` avoids a 45% survivor bias observed on ATM); (3) *workload burstiness* (periodic, Poisson or MMPP via inter-arrival CV and Fano-factor segmentation); (4) *trigger policies* (*periodic*, *any-of*, *all-of* or `k_of_n:K`) from emission rates across input-freshness states when discriminating outages occur, abstaining otherwise; and (5) *incremental EMA updates* (`update_profile`, $\alpha = 0.5$) for rolling re-calibration. Semantically mismatched slots used by other simulators (e.g. per-edge failure correlations) are deliberately left empty.

We verify parameter recovery as automated CI tests (Table 3) on the 74-component ATM scenario (60 s fault-free and 200 s staggered-outage traces) plus small synthetic unit round trips (2–5 apps, one seed). The negative rows are a first-class modelling result: post-deployment periodic traces cannot narrow staleness windows or latent burstiness, so twin conclusions sensitive to them must retain that uncertainty.

**Table 3:** Parameter recovery: simulate with known parameters, calibrate the trace, compare `[P]`. (a) ATM identifiability experiment. (b) Unit round trips on small synthetic systems (one seed).

| Parameter | Recovered? | Evidence |
|---|---|---|
| *(a) ATM scenario (74 components)* | | |
| Topic rates | yes | median relative error 3% (outage-robust on fault traces) |
| App service mean & CV | yes | median relative error 1%; all 30 apps within $\le 3.6$ SE |
| Trigger policy | yes, if observable | 16–17 of 17 apps with inputs/outputs answered, 100% correct across true staleness windows of 2, 3 or 6 periods |
| Staleness window | no | no estimator; not determined by trace |
| Workload burstiness | no, if periodic | periodic declared workload leaves burst ratio unobservable |
| *(b) Unit round trips* | | |
| Broker service mean & CV | yes | from `forward` events of simulator and testbed relays |
| `k_of_n:K` trigger policy | yes | $K = 2$ identified on 3-input app from partial-outage ramp |
| Workload burstiness (MMPP) | yes, if bursty | burst ratio 4.0 recovered in 1.5–6.0; burst fraction 0.1 in 0.02–0.35; zero false positives on periodic/Poisson traces |

---

## 5. Fidelity Assessment and Pre-Registered Studies

Fidelity is among the least operationalised characteristics of digital twins (Jones et al., 2020; Lehner et al., 2025). We define three comparison dimensions (§5.1), separate independent runtime evidence from shared construction (§5.2), and freeze our confirmatory analyses in two pre-registered studies (§5.3).

### 5.1 Fidelity dimensions and feedback diagnostics

Every fidelity report compares one simulated trace ($I_{\mathrm{dyn}}$) against one observed trace in the shared schema of §4.2, never gating builds (R6):
- **Steady state:** per-element errors against default tolerances (5% topic publication rate, 10% reader delivery rate, 25%/35% p50/p95 latency, 0.05 absolute deadline-miss share; Supplement Table S4).
- **Fault response:** observed impact $I_{\mathrm{obs}}(v)$ mirrors $I_{\mathrm{dyn}}$'s delivery-loss definition over surviving readers (matching engine $I_{\mathrm{dyn}}$ within 0.0002 on ATM), compared via Spearman's $\rho$ and per-fault stall-set Jaccard $J$.
- **Middleware status:** compares entities with non-zero DDS counters (liveliness alive/not-alive, offered/requested deadline misses, lost/rejected/cache-replaced samples), excluding broker-relay endpoints.

An operational health evaluator aggregates entity states into ISO/IEC 25019 quality-in-use indices (ISO/IEC, 2023), and two advisory diagnostics (`detect_drift`, `diagnose_fault_residuals`) feed breaches back to calibration (§6).

### 5.2 Independence analysis: what the counterpart can show

Because the counterpart is generated from the same model as the simulators, reporting shared-construction agreement as fidelity would be circular (Sargent, 2013). Table 4 classifies every counterpart element before comparison. Comparing against a generated counterpart is scientifically defensible before deployment for three reasons: (1) *pre-deployment necessity* ($\approx 3{,}600$ destructive runs across 14 topologies are infeasible in live safety-critical systems); (2) *genuine runtime independence* (real Cyclone DDS, Linux kernel networking and OS scheduling rather than a second simulator); and (3) *empirical falsifiability*, shown by the counterpart contradicting $I_{\mathrm{dyn}}$ on post-partition DDS rediscovery ($\approx 6$ s gap), baseline latency, Study 1's noise-ceiling tie and Study 2's non-significant H2.4. *The strongest attainable conclusion therefore concerns timing, middleware and transport fidelity on an emulated system under declared behaviour—never real production application logic.* Every `hybrid-verify` report emits machine-readable `caveats` flagging these boundaries.

**Table 4:** Independence analysis of the generated counterpart. Only agreement on the independent row counts as fidelity evidence.

| Counterpart part | Independent? | Consequence |
|---|---|---|
| DDS delivery, discovery and liveliness; OS scheduling; real elapsed time; container kills and network partitions | yes | what fidelity results can speak to |
| Topic rates, mean service times, queue bounds, failover rule, placement | no (same plan) | agreement is not evidence |
| Trigger policies (reactive behaviour) | no (shared function) | reactive simulator vs. reactive counterpart is circular |
| Late-sample handling | no (configured rule) | engine late-drop mode is never treated as truth |
| Application logic | no (stubs) | no result covers real application behaviour |

### 5.3 Two frozen pre-registered fidelity studies

To prevent post-hoc metric or scenario selection, we froze two protocols before running any simulator–counterpart comparisons (full exclusion, rerun, amendment rules and pre-registered claim tables in [SUPPLEMENT.md](SUPPLEMENT.md) Table S5). In both studies, the unit of analysis is the *scenario* (avoiding pseudo-replication across components or seeds), and every statistical decision maps via a pre-fixed claim table onto licensed vs. disallowed conclusions.

**Study 1 (frozen 16 November 2026, commit `9f84aad9`; code tag `fidelity-study-arms-code`).** Twelve candidates (11 generated domains + ATM) faced a fault-free capacity gate (rate error $\le 5\%$, CPU p95 $\le 80\%$, rate-scaling $\kappa \ge 0.2$ from pilot limit $B_h = 3{,}033$ msg/s). Nine passed at $\kappa = 1$ (`av`, `enterprise` and `financial_trading` excluded). Two blinded pre-comparison amendments judged standby-only hosts (`industrial_scada` `N4`) by container liveness and withdrew `industrial_scada` for compute cost, yielding $n = 8$. Under confirmatory periodic open-loop behaviour (**O-open**; **O-react** descriptive only), seven arms are scored against $I_{\mathrm{obs}}$ (3 repetitions): **S0** (published engine), **S1** (S0 + DDS deadlines), **S2** (S1 + host stations, per-process RNG, replica awareness), **S3** (S2 calibrated from a disjoint run), **S4** (reactive S2), **R** (closed-form first-order rate $\times$ readership reference) and **N** (shuffled-label instrument check, must lie in $\pm 0.10$). Primary **H1** tests S2 vs. S0 on publishers (one-sided exact Wilcoxon, Wilcoxon, 1945, $\alpha = 0.05$, HL + 95% CI, TOST against $\delta = 0.05$ from the noise pilot), paired with leave-one-repetition-out noise ceilings $C_s$; Holm-corrected secondary tests cover **H2** ($\rho(\mathrm{S0}) > 0.70$), **H3** (S2 vs. R), **H4** (S0 vs. R) and **H5** (S2 vs. S3 delivery error).

**Study 2 (frozen 24 November 2026, commit `0bbe06af`; Study 1 left unmodified).** Because Study 1's O-open publisher contrast exercised mainly dependent rows of Table 4 and had limited Holm power at $n = 8$, Study 2 targets the independent rows directly across $n = 14$ topologies ($\approx 853$ Docker runs): the 8 Study 1 scenarios, restored `industrial_scada`, four full-rate real-world OSS topologies (`autoware_ros2`, `edgex`, `homeassistant`, `trainticket`, $\kappa = 1$) and `cloud_microservices` ($\kappa = 0.74$, excluded from latency per the $\kappa = 1$ rule). Primary **H2.1** tests steady-state p50 latency error S0 $-$ S2 ($n = 13$, one-sided exact Wilcoxon); Holm-corrected secondary tests evaluate **H2.2a/b** (broker/host crash $\rho > 0.85$ and stall-set $J > 0.85$, $n = 14$), **H2.3** (perturbed-counterpart calibration delivery error S2 $-$ S3, $n = 14$) and **H2.4** (gray-failure `omission` $p = 0.5$ error on top-3 publishers vs. an unscaled crash reference, $n = 14$).

---

## 6. Evaluation

We evaluate four research questions—one per challenge of §1: **RQ1** (semantic consistency), **RQ2** (calibration and batch drift), **RQ3** (fidelity and divergences) and **RQ4** (service and counterpart cost). Every number carries a provenance tag: **`[P]`** (prototype, regenerable from committed artefacts), **`[S1]`** (Study 1, `9f84aad9`) or **`[S2]`** (Study 2, `0bbe06af`). Subjects come from our byte-reproducible corpus (Yigit and Buzluca, 2026a): the 74-component `atm` scenario, a five-member ATM scale family (29–444 components), eleven generated domain scenarios, two pilots excluded from the study populations (`tiny_system`: 4 hosts, 12 apps, 2 brokers; and an integration-hub pilot), and five real-world OSS topologies (`autoware_ros2`, `edgex`, `homeassistant`, `trainticket`, `cloud_microservices`). Detailed breakdown tables, per-scenario matrices and CLI commands are hosted in [SUPPLEMENT.md](SUPPLEMENT.md) (Tables S6–S10).

### 6.1 RQ1: Consistency across twin artefacts

Consistency is enforced mechanically by **103 automated pytest invariants** in CI `[P]` covering Rules 1–7 `depends_on` parity (15 checks), in-memory vs. graph-database repository parity (3), substrate-import isolation (1), oracle-role separation (8), byte-identical scenario regeneration (21), M2S/chaos/in-process parity (34) and `hybrid-verify` contracts (21; full breakdown in Supplement Table S6).

These invariants caught a real defect: simulator re-derivation originally implemented only 1 of 7 rules, silently zeroing $I_M$ for all scored components; the fix enforced full re-derivation and distinguished *not measured* from zero. Conversely, one residual divergence remains visible as documented consistency debt: when a topic is reachable both directly and via a library, the in-memory repository double-counts its Rule 1 weight while the graph-database repository (and simulator) do not (0 pairs on `atm`, 64 on `microservices` with $\Delta w \le 0.248$, 139 on `av` with $\Delta w \le 0.374$ `[P]`).

**Answer to RQ1.** Automated CI invariants enforce rule-by-rule semantic agreement across artefacts, caught a silent re-derivation bug, and keep residual edge-weight debt measured and visible.

### 6.2 RQ2: Calibration identifiability and perturbed-counterpart recovery

Table 3 (§4.2) shows that on ATM, calibration recovers topic rates within 3%, application service means/CVs within 1%, and observable trigger policies with 100% accuracy, while staleness windows and periodic burstiness remain non-identifiable; broker service times, `k_of_n:K` and bursty MMPP workloads are recovered in unit round trips `[P]`. On the unperturbed Study 1 counterpart, H5 is undecidable because uncalibrated S2 already achieves 0.000 delivery error in 7/8 scenarios (0.018 in the eighth; HL 0.000, Holm n.s.) `[S1]`.

**Perturbed-counterpart calibration and drift (Docker) `[P]`.** Injecting controlled shifts ($+50\%/-35\%$ on 40% of topic rates + $2\times$ service time on the busiest host; 40 s runs, 5 s warm-up, 3 repetitions, disjoint calibration trace; Supplement Table S8) across `tiny_system` (4 containers), `atm` (8 containers) and `realworld_autoware_ros2` (6 containers) yields:
- *Batch calibration (S2 → S3):* cuts median delivery error by 77% on `tiny_system` ($0.277 \to 0.064$), 96% on `atm` ($0.053 \to 0.002$) and 87% on `autoware_ros2` ($0.284 \to 0.036$), and lowers p50/p95 latency error by 10–63% across all three topologies.
- *Incremental EMA (`update_profile`, $\alpha = 0.5$):* converges monotonically across three rolling windows on every topology (`tiny_system`: $0.161 \to 0.091 \to 0.087$; `atm`: $0.059 \to 0.040 \to 0.029$; `autoware_ros2`: $0.118 \to 0.062 \to 0.038$).
- *Drift and residual diagnostics:* `detect_drift` achieves 1.00 TP (shifted-topic recall 0.73–1.00) but flags unperturbed baselines ($\text{FP} = 1.00$) despite 0.28% median baseline delivery error (0.28–2.86%) because single-machine p50 latency exceeds 25% on $>20\%$ of topics—showing that delivery and latency drift require separate thresholds. Under a behavioural shift (*periodic* → *all-of*), `diagnose_fault_residuals` correctly infers *all-of* on `tiny_system` (`A11`) and `autoware_ros2` (`A10`), and *any-of* on `atm` (`A1`).

**Answer to RQ2.** Telemetry recovers rates, service times and observable trigger policies; under misspecification, Docker batch/EMA calibration cuts delivery error by 77–96% `[P]` and Study 2 confirmatorily validates improvement on all 14/14 topologies (H2.3: median $0.082 \to 0.018$, Holm $p = 0.00049$) `[S2]`, whereas unperturbed Study 1 H5 has zero baseline error to reduce `[S1]`. Staleness windows and periodic burstiness remain unidentifiable.

### 6.3 RQ3: Fidelity of the simulators to the counterpart

**Smoke test and a real middleware fidelity gap `[P]`.** On `tiny_system` in Docker (4 containers, 1 Hz; Supplement Table S7), fault-free, host-crash (`docker kill`) and broker-failover runs agree exactly on stalled readers ($J = 1.0$), exact DDS `liveliness_alive_count` across all 15 readers, and per-reader delivery within 5.9% (p95 latency error 11–18%, within 35% tolerance; p50 14% fault-free, 34–40% under faults). Next, a 10 s switch-crash partition on a two-host chain (with network gating and CPU-bound service matching 21.3 ms vs. 22.5 ms exponential median) halted deliveries within 0.2 s as simulated, but resumed **$\approx 6$ s after the partition healed** whereas $I_{\mathrm{dyn}}$ reconnects instantaneously: during partitions exceeding the 1 s lease, Cyclone DDS expires remote participants and must rediscover them. This independent-row finding (Table 4) is invisible to any self-consistent simulator.

**Pre-registered studies `[S1]` and `[S2]`.** In Study 1 `[S1]`, all 2,738 counterpart runs ($n = 8$, $\kappa = 1$) passed validity on the first attempt (0.000 pre-fault rate error; peak CPU p95 38–62%), simulator arms ran 10,950 times, and arm N passed ($\rho = 0.001$). In Study 2 `[S2]`, all 14 topologies completed cleanly ($\approx 18.0$ h, $\approx 853$ Docker runs). Table 5 summarises both studies (per-scenario matrices and Study 1 descriptive checks in Supplement Tables S9–S10).

**Table 5:** Pre-registered fidelity study results: Study 1 `[S1]` ($n = 8$, $\kappa = 1$, $\delta = 0.05$) and Study 2 `[S2]` ($n = 13$–$14$, independent rows). HL: Hodges–Lehmann median [95% CI]. Holm-corrected secondary tests are two-sided.

| Quantity | Statistic | Value | Decision |
|---|---|---|---|
| *Study 1 `[S1]` (commit `9f84aad9`, $n = 8$, O-open publishers)* | | | |
| H1: S2 vs. S0 (publishers) | HL [CI]; rank-biserial; $p_{\mathrm{sup}}$; $p_{\mathrm{TOST}}$ | $+0.014$ $[-0.002, 0.094]$; 0.56; 0.098; 0.098\* | **inconclusive** |
| H2–H5 (secondary, Holm) | H2 S0 vs. 0.70 ($p = 0.016$); H3 S2 vs. R ($0.84$); H4 S0 vs. R ($0.078$); H5 cal ($0.50$) | all arms & R at ceiling ($\rho \approx 0.91$–$0.93$ vs. $C_s = 0.93$) | all n.s. (Holm) |
| Instrument check (arm N) | median $\rho_s(\mathrm{N})$ | 0.001 | within $\pm 0.10$ |
| *Study 2 `[S2]` (commit `0bbe06af`, $n = 13$–$14$, independent rows)* | | | |
| H2.1: p50 latency S0 $-$ S2 | $n = 13$ ($\kappa = 1$); HL [CI]; 1-sided $p$ | $+0.135$ $[+0.071, +0.225]$; $p = 0.00061$ | **better** |
| H2.2a: Infra $\rho - 0.85$ | $n = 14$; median $\rho$ (range); Holm $p$ | $0.979$ ($0.916$–$1.000$); $p_{\mathrm{H}} = 0.00049$ | **significant** |
| H2.2b: Infra stall $J - 0.85$ | $n = 14$; median $J$; Holm $p$ | $1.000$ (all 14/14); $p_{\mathrm{H}} = 0.00049$ | **significant** |
| H2.3: Perturbed cal S2 $-$ S3 | $n = 14$; HL [CI]; Holm $p$ | $+0.096$ $[+0.034, +0.182]$; $p_{\mathrm{H}} = 0.00049$ | **significant** |
| H2.4: Omission vs. crash ref | $n = 14$; HL [CI]; raw $p$ | $+0.0003$ $[-0.0006, +0.0021]$; $p = 0.542$ | n.s. (Holm) |

*\*Both $p$-values equal 25/256; a tie-aware permutation test gives $p_{\mathrm{sup}} = 0.078$ (same decision).*

**Interpreting Study 1 and Study 2 together.** In Study 1, six scenarios differ by $|d_s| \le 0.02$, `logistics_fleet` favours S0 by 0.020, and noisy `hub_and_spoke` ($C_s = 0.66$) favours S2 by 0.177, leaving H1 inconclusive. Every arm (S0–S3 and closed-form R) sits at the noise ceiling ($\rho \approx 0.91$–$0.93$ vs. $C_s = 0.93$): under O-open, a periodic publisher crash removes only direct-reader deliveries, which R computes directly from the shared plan (dependent rows of Table 4). H2 clears 0.70 in 7/8 scenarios, but one loss at $n = 8$ floors two-sided $p$ at $0.016 > 0.0125$.

Study 2 confirmatorily validates the independent rows across 14 topologies (including five real-world OSS architectures): (1) host stations (S2) lower steady-state p50 latency error from median 0.376 (S0) to 0.258 (11/13 wins; p95 $\le 0.30$ everywhere); (2) on broker and host crashes (247 targets), S2 ranks impact at median $\rho = 0.979$ (`autoware_ros2` $= 1.000$) and achieves exact stall sets ($J = 1.000$) on all 14/14 scenarios (after fixing Study 1's `healthcare` `A4` 59 s silence-window artefact on `main`, while Study 1's frozen 0.28 stands); (3) under parameter misspecification, S3 cuts delivery error on all 14/14 topologies (median $0.082 \to 0.018$, and $0.161$–$0.334 \to 0.003$–$0.047$ on the five OSS topologies); and (4) for top-3 publisher omissions ($p = 0.5$ over 10 s, H2.4), small impact magnitudes leave both S2 and the crash reference within 0.001–0.028 ($p = 0.542$). Study 1's descriptive DDS-status checks (40 faults: `liveliness_alive_count` and `offered_deadline_missed` $J = 0.98$; `requested_deadline_missed` 0.71; cache-replaced samples 0.50), sink controls ($I_{\mathrm{obs}} \in [0.002, 0.038]$) and O-react sensitivity ($\le 0.06$) are archived in Supplement §S5.

**Answer to RQ3.** The counterpart confirms smoke-test stall sets/liveliness and exposes a 6 s DDS post-partition rediscovery gap `[P]`. Study 1 shows open-loop publisher ranking saturates at the noise ceiling alongside closed-form R `[S1]`. Study 2 confirmatorily proves that added model detail lowers steady-state p50 latency error (H2.1), reproduces infrastructure crash rankings and exact stall sets (H2.2a/b), and makes S2M calibration effective under misspecification (H2.3), while gray-failure omission error vs. a crash reference is n.s. (H2.4) `[S2]`. All counterpart evidence concerns $I_{\mathrm{dyn}}$ alone.

### 6.4 RQ4: Cost of the twin's services and counterpart

Table 6 shows a five-order-of-magnitude cost ladder fitting CI/CD stages: sub-second graph gates and graph simulators per commit; seconds-per-fault $I_{\mathrm{dyn}}$ for screening; shortlisted `hybrid-verify` in 54.2 s in-process (`tiny_system`) and **107.4 min measured** in Docker + DDS on `atm` ($\approx 48$–54 min/probe, a 4–6× speedup over exhaustive sweeps, achieving 1.000 baseline health agreement across all 66 entities, Spearman $\rho = 1.000$ across the 5 primary `crash` targets [top-$K$ Jaccard 1.0], and exact rank agreement across the 3 non-host `omission` targets [`i_flow` MAE 0.0008, $J = 1.0$; primary-only $\rho$ omitted at $n = 2$] while logging 5 unsupported host omissions in `caveats`); and exhaustive counterpart sweeps ($\approx 18.0$ h Study 2; $\approx 56$ h Study 1; 10,950 simulator runs took 69 min on 16 cores) for periodic twin validation.

**Table 6:** Cost ladder of twin services and counterpart: `[P]` except the last row `[S1]`/`[S2]`. Treat timings as orders of magnitude.

| Artefact | Workload | Cost |
|---|---|---|
| Change gate (analysis + checks) | ATM scale family, 29 / 74 / 148 / 296 / 444 components | 0.01–1.01 s |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152) | 0.06–0.45 s |
| Queue-flow simulator ($I_{\mathrm{dyn}}$) | per fault (`atm`/`av`); 5-seed whole corpus | 1.5–4.3 s (12.7 CPU-h) |
| Hybrid verification (in-process) | `tiny_system`: baseline + 17 Tier-1 × 2 seeds + 2 probes | 54.2 s |
| Hybrid verification (Docker + DDS) | `atm`: baseline + 39 Tier-1 × 3 seeds + 8 targets × 3 reps × 2 probes | 107.4 min ($\approx$48–54 min/probe) |
| Counterpart (Docker + DDS) | single run; Study 2 (14 scenarios, $\approx 853$ runs) `[S2]`; Study 1 (8 scenarios, 2,738 runs) `[S1]` | $\approx$71 s; $\approx$18.0 h; $\approx$56 h |

**Answer to RQ4.** Matching each service to its rung on the five-order-of-magnitude cost ladder makes continuous architectural verification practical without exhaustive container sweeps per change.

---

## 7. Discussion and Threats to Validity

### 7.1 Lessons for engineering architectural digital twins

Although demonstrated on Cyclone DDS, six model-driven engineering lessons generalise across publish–subscribe and distributed middleware twins (ROS 2, Kafka, MQTT, service meshes):
- **L1: Generate the physical stand-in; do not build it by hand.** Generating the counterpart from $\mathcal{G}$ ensures traceability (§4.1), co-evolution and enumerable shared assumptions for Table 4.
- **L2: Share one trace schema across simulation and observation.** Writing S2M calibration and fidelity once for both sides eliminates dual-parser drift; it is cheapest early and costliest to retrofit.
- **L3: Fidelity evidence requires an independence analysis and claim table.** Table 4 and Supplement Table S5 prevent mistaking shared-plan agreement for validation; informative evidence lies strictly in independent rows (stall sets, liveliness, partition rediscovery, latency).
- **L4: Calibrators must abstain and disclose unidentifiable parameters.** Table 3 keeps realistic-scale evidence separate from unit round trips and prevents presenting unobservable staleness windows or periodic burstiness as calibrated.
- **L5: Make consistency debt visible.** One model instance is not enough; CI parity checks (§6.1) catch silent re-derivation bugs while an explicit debt register documents unfixed divergences.
- **L6: Match each service to its rung on the cost ladder.** Sub-second gates per commit, queue-flow screening, $\approx$48–54 min/probe Docker `hybrid-verify` for milestone triage, and machine-hour counterpart sweeps for periodic twin validation (Table 6) keep the twin viable in CI/CD.

### 7.2 From digital shadow to live digital twin (R7)

The twin reaches the batch-shadow level (Table 2), with batch parameter/behavioural drift detection (`detect_drift`, `diagnose_fault_residuals`) and incremental EMA re-calibration (`update_profile`) evaluated on perturbed Docker counterparts (§6). That evaluation showed that delivery drift and latency drift must be thresholded separately because single-machine latency can exceed 25% even when delivery agrees within 0.3% median error (0.3–2.9%). Three live-twin capabilities remain *designed* (stated in requirements voice): (1) *continuous ingestion* of OTel-shaped telemetry tagged with project, platform and version; (2) *topology drift*, where observed (application, topic) relations differing from $G_{\mathrm{struct}}$ produce a graph diff and an engineer-reviewed *model-repair proposal*, never an automatic rewrite; and (3) *engineer-in-the-loop actuation*, pushing accepted re-placements or configuration changes only through engineers rather than autonomous production actuation. Building calibration (R5) and measured fidelity with known noise (R6) before live drift detection (R7) is forced: drift is a fidelity breach on new data.

### 7.3 Threats to validity

**Construct validity.** $I_{\mathrm{obs}}$ adopts $I_{\mathrm{dyn}}$'s delivery-loss definition rather than latency; stall-set Jaccard ignores partial loss; and only $I_{\mathrm{dyn}}$ (not $I^*$, $I_{\mathrm{comp}}$ or $I_M$) was compared against the counterpart.

**Internal validity.** Shared plan parameters, trigger functions and late-sample rules are bounded by Table 4. Single-machine Python emulation adds scheduling noise, guarded by the capacity gate, CPU logging and WaitSet polling, though large topologies like `enterprise` hit single-machine discovery limits (§5.3).

**External validity.** All counterparts use generated timing stubs over real Cyclone DDS rather than a physical production system; broker semantics are relay-emulated, Kafka/MQTT/ROS 2 back-ends are not built, and real application business logic is untested. While this is an intentional, explicitly bounded pre-deployment trade-off (§5.2), validating against an independently written DDS or ROS 2 application under the same fault vocabulary is the key next external step.

**Conclusion validity.** In Study 1 ($n = 8$ after blinded Amendment 2), exact Wilcoxon floors prevented H2 from clearing Holm ($p = 0.016 > 0.0125$) and allowed noisy `hub_and_spoke` ($C_s = 0.66$) to decide H1; moreover, O-open publisher crashes exercised mainly dependent rows of Table 4, explaining the tie with R. Study 2 ($n = 13$–$14$) addressed both limitations on independent rows, reaching confirmatory significance on latency (H2.1), infrastructure crashes and stall sets (H2.2a/b) and perturbed calibration (H2.3), while gray-failure omission error (H2.4) remained non-significant because 10 s $p = 0.5$ omissions on open-loop publishers produce small impact magnitudes where both S2 and the crash reference sit within 0.001–0.028.

---

## 8. Conclusion

We engineered an architectural digital twin for distributed publish–subscribe systems around one multi-view typed graph metamodel: separated structural and analysis views guarded by 103 CI invariants (C1), an exogenous M2S transformation compiling a Docker + Cyclone DDS counterpart with trace links under a unified fault vocabulary (C2), an S2M calibrator over a shared OpenTelemetry-shaped trace schema with explicit identifiability limits (C3), and an independence-bounded fidelity method operationalised in two frozen pre-registered studies (C4). Claimed strictly at its built level—a digital model, generated counterpart and batch digital shadow—the twin recovers rates, service times and observable trigger policies, cuts delivery error by 77–96% under Docker perturbations with monotonic EMA convergence, matches smoke-test stall sets and DDS liveliness exactly, exposes a $\approx 6$ s Cyclone DDS post-partition rediscovery gap, and fits CI/CD via a five-order-of-magnitude cost ladder.

Our two pre-registered studies yield complementary lessons for model-driven digital-twin validation: Study 1 shows that open-loop publisher ranking saturates at the counterpart's noise ceiling and ties a closed-form reference, proving that order-$k$ references must accompany simulators and confirmatory contrasts must target independent rows. Study 2 then confirms across 14 topologies (including five real-world OSS architectures) that added model detail lowers steady-state p50 latency error (H2.1, $p = 0.00061$), reproduces broker/host crash rankings (H2.2a, $\rho = 0.979$) and exact stall sets (H2.2b, $J = 1.000$ on 14/14), and makes S2M calibration effective under parameter misspecification (H2.3, 14/14 improved, Holm $p = 0.00049$). Turning this batch shadow into an engineer-in-the-loop live twin—adding continuous ingestion, topology-drift repair and validation against an independently built DDS/ROS 2 system—is the natural next step.

---

## Declarations

**Originality, Related Work and Overlap Disclosure:** This manuscript is original work not under review elsewhere and complies with *Software and Systems Modeling*'s prior-work and self-plagiarism policies: (1) *Published:* Yigit and Buzluca (2025) (IEEE RASSE 2025, 0.00% 8-gram overlap) introduced a reduced dependency-derivation subset, extended here in §3.2 into a multi-view digital-twin metamodel with formal aggregation equations and 103 CI invariants. (2) *Under review:* Yigit and Buzluca (2026b) (JSS, 0.04% 8-gram overlap) studies graph-learning criticality prediction using the simulators as ranking oracles; this paper cites them purely as behavioural models and reuses zero results. (3) *In preparation:* A separate tool paper (0.42% 8-gram overlap) covers modelling language, quality diagnosis and refactoring, sharing none of the twin method or results. (4) *Novel here:* Multi-view consistency invariants, M2S Docker + DDS counterpart, unified fault compilation, S2M calibration and identifiability, independence-bounded fidelity, Study 1 and Study 2 pre-registered evaluations, perturbed-counterpart drift evaluation and maturity analysis appear here exclusively.

**Data Availability:** The open-source SaG framework, online reproducibility supplement (`docs/research/edt-sosym/SUPPLEMENT.md`, Tables S1–S10 and CLI scripts), frozen Study 1 protocol (commit `9f84aad9`, tag `fidelity-study-arms-code`), frozen Study 2 protocol (commit `0bbe06af`, `PREREGISTRATION_V2.md`, `RESULTS_V2.md`), and release **[TBD: paper-release tag]** are available at (Yigit and Buzluca, 2026a). Scenarios, traces and result artefacts will be archived at `[REPOSITORY-URL]`, persistent identifier **[TBD: mint Zenodo DOI for the fidelity-study archive]**.

**Author Contributions:** `[To be completed via the submission interface.]` **Ethics Approval:** Not applicable.

---

## References

- Basiri, A., Behnam, N., de Rooij, R., Hochstein, L., Kosewski, L., Reynolds, J., & Rosenthal, C. (2016). Chaos engineering. *IEEE Software*, 33(3), 35–41. https://doi.org/10.1109/MS.2016.60
- Becker, S., Koziolek, H., & Reussner, R. (2009). The Palladio component model for model-driven performance prediction. *Journal of Systems and Software*, 82(1), 3–22. https://doi.org/10.1016/j.jss.2008.03.066
- Bencomo, N., Götz, S., & Song, H. (2019). Models@run.time: a guided tour of the state of the art and research challenges. *Software and Systems Modeling*, 18(5), 3049–3082. https://doi.org/10.1007/s10270-018-00712-x
- Blair, G., Bencomo, N., & France, R. B. (2009). Models@run.time. *IEEE Computer*, 42(10), 22–27. https://doi.org/10.1109/MC.2009.326
- Bordeleau, F., Combemale, B., Eramo, R., van den Brand, M., & Wimmer, M. (2020). Towards Model-Driven Digital Twin Engineering: Current Opportunities and Future Challenges. In *Systems Modelling and Management (ICSMM 2020)*, CCIS 1262 (pp. 43–54). Springer. https://doi.org/10.1007/978-3-030-58167-1_4
- Dalibor, M., Jansen, N., Rumpe, B., Schmalzing, D., Wachtmeister, L., Wimmer, M., & Wortmann, A. (2022). A Cross-Domain Systematic Mapping Study on Software Engineering for Digital Twins. *Journal of Systems and Software*, 193, 111361. https://doi.org/10.1016/j.jss.2022.111361
- Delange, J., & Feiler, P. (2014). Architecture fault modeling with the AADL Error-Model Annex. In *Proc. 40th EUROMICRO Conf. on Software Engineering and Advanced Applications (SEAA)* (pp. 361–368). https://doi.org/10.1109/SEAA.2014.20
- Eramo, R., Bordeleau, F., Combemale, B., van den Brand, M., Wimmer, M., & Wortmann, A. (2022). Conceptualizing Digital Twins. *IEEE Software*, 39(2), 39–46. https://doi.org/10.1109/MS.2021.3130755
- Eugster, P. T., Felber, P. A., Guerraoui, R., & Kermarrec, A.-M. (2003). The many faces of publish/subscribe. *ACM Computing Surveys*, 35(2), 114–131. https://doi.org/10.1145/857076.857078
- Goseva-Popstojanova, K., & Trivedi, K. S. (2001). Architecture-based approach to reliability assessment of software systems. *Performance Evaluation*, 45(2–3), 179–204. https://doi.org/10.1016/S0166-5316(01)00034-7
- Grieves, M., & Vickers, J. (2017). Digital Twin: Mitigating Unpredictable, Undesirable Emergent Behavior in Complex Systems. In F.-J. Kahlen, S. Flumerfelt, & A. Alves (Eds.), *Transdisciplinary Perspectives on Complex Systems: New Findings and Approaches* (pp. 85–113). Springer. https://doi.org/10.1007/978-3-319-38756-7_4
- Hugues, J., Hristozov, A., Hudak, J., & Yankel, J. (2020). TwinOps: DevOps meets model-based engineering and digital twins for the engineering of CPS. In *Proc. 23rd ACM/IEEE Int. Conf. on Model Driven Engineering Languages and Systems: Companion Proceedings (MODELS-C)* (pp. 94:1–94:5). ACM. https://doi.org/10.1145/3417990.3421446
- Humble, J., & Farley, D. (2010). *Continuous Delivery: Reliable Software Releases through Build, Test, and Deployment Automation*. Addison-Wesley.
- ISO. (2021). *ISO 23247-1:2021 Automation systems and integration — Digital twin framework for manufacturing — Part 1: Overview and general principles*. International Organization for Standardization.
- ISO/IEC. (2023). *ISO/IEC 25019:2023 Systems and software engineering — Systems and software Quality Requirements and Evaluation (SQuaRE) — Quality-in-use model*. International Organization for Standardization.
- Jones, D., Snider, C., Nassehi, A., Yon, J., & Hicks, B. (2020). Characterising the Digital Twin: A systematic literature review. *CIRP Journal of Manufacturing Science and Technology*, 29, 36–52. https://doi.org/10.1016/j.cirpj.2020.02.002
- Kennedy, M. C., & O'Hagan, A. (2001). Bayesian calibration of computer models. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 63(3), 425–464. https://doi.org/10.1111/1467-9868.00294
- Kirchhof, J. C., Michael, J., Rumpe, B., Varga, S., & Wortmann, A. (2020). Model-driven Digital Twin Construction: Synthesizing the Integration of Cyber-Physical Systems with Their Information Systems. In *Proc. ACM/IEEE 23rd Int. Conf. on Model Driven Engineering Languages and Systems (MODELS)* (pp. 90–101). ACM. https://doi.org/10.1145/3365438.3410941
- Kleijnen, J. P. C. (2015). *Design and Analysis of Simulation Experiments* (2nd ed.). Springer. https://doi.org/10.1007/978-3-319-18087-8
- Kreps, J., Narkhede, N., & Rao, J. (2011). Kafka: A distributed messaging system for log processing. In *Proc. 6th Int. Workshop on Networking Meets Databases (NetDB)*.
- Kritzinger, W., Karner, M., Traar, G., Henjes, J., & Sihn, W. (2018). Digital Twin in manufacturing: A categorical literature review and classification. *IFAC-PapersOnLine*, 51(11), 1016–1022. https://doi.org/10.1016/j.ifacol.2018.08.474
- Lantz, B., Heller, B., & McKeown, N. (2010). A network in a laptop: rapid prototyping for software-defined networks. In *Proc. ACM SIGCOMM Workshop on Hot Topics in Networks (HotNets 2010)*. ACM. https://doi.org/10.1145/1868447.1868466
- Lehner, D., Pfeiffer, J., Tinsel, E.-F., Strljic, M. M., Sint, S., Vierhauser, M., Wortmann, A., & Wimmer, M. (2022). Digital Twin Platforms: Requirements, Capabilities, and Future Prospects. *IEEE Software*, 39(2), 53–61. https://doi.org/10.1109/MS.2021.3133795
- Lehner, D., Zhang, J., Pfeiffer, J., Sint, S., Splettstößer, A.-K., Wimmer, M., & Wortmann, A. (2025). Model-driven engineering for digital twins: a systematic mapping study. *Software and Systems Modeling*, 24(5), 1339–1377. https://doi.org/10.1007/s10270-025-01264-7
- Macenski, S., Foote, T., Gerkey, B., Lalancette, C., & Woodall, W. (2022). Robot Operating System 2: Design, architecture, and uses in the wild. *Science Robotics*, 7(66), eabm6074. https://doi.org/10.1126/scirobotics.abm6074
- Mazkatli, M., Armbruster, M., Monschein, D., Heinrich, R., & Koziolek, A. (2025). Continuous Integration of Architectural Performance Models with Parametric Dependencies – The CIPM Approach. *Automated Software Engineering*, 32(2), 54. https://doi.org/10.1007/s10515-025-00521-9
- Meiklejohn, C. S., Estrada, A., Song, Y., Miller, H., & Padhye, R. (2021). Service-level fault injection testing. In *Proc. ACM Symposium on Cloud Computing (SoCC '21)* (pp. 388–402). ACM. https://doi.org/10.1145/3472883.3487005
- Michael, J., Cleophas, L., Zschaler, S., Clark, T., Combemale, B., Godfrey, T., Khelladi, D. E., Kulkarni, V., Lehner, D., Rumpe, B., Wimmer, M., Wortmann, A., et al. (2025). Model-Driven Engineering for Digital Twins: Opportunities and Challenges. *Systems Engineering*, 28(5), 659–670. https://doi.org/10.1002/sys.21815
- OASIS. (2019). *MQTT Version 5.0*. OASIS Standard, https://docs.oasis-open.org/mqtt/mqtt/v5.0/mqtt-v5.0.html (accessed 9 September 2026).
- Object Management Group (OMG). (2015). *Data Distribution Service (DDS)* (formal/2015-04-10, version 1.4). Object Management Group.
- Peuster, M., Karl, H., & van Rossem, S. (2016). MeDICINE: Rapid prototyping of production-ready network services in multi-PoP environments. In *Proc. IEEE Conf. on Network Function Virtualization and Software Defined Networks (NFV-SDN)* (pp. 148–153). IEEE. https://doi.org/10.1109/NFV-SDN.2016.7919490
- Sargent, R. G. (2013). Verification and validation of simulation models. *Journal of Simulation*, 7(1), 12–24. https://doi.org/10.1057/jos.2012.20
- Schmidt, D. C. (2006). Model-Driven Engineering. *IEEE Computer*, 39(2), 25–31. https://doi.org/10.1109/MC.2006.58
- Tao, F., Zhang, H., Liu, A., & Nee, A. Y. C. (2019). Digital Twin in Industry: State-of-the-Art. *IEEE Transactions on Industrial Informatics*, 15(4), 2405–2415. https://doi.org/10.1109/TII.2018.2873186
- Team SimPy. (2023). *SimPy: Discrete event simulation for Python* [software], Version 4.1.1, https://pypi.org/project/simpy/4.1.1/ (accessed 9 September 2026).
- Timperley, C. S., Dürschmid, T., Schmerl, B., Garlan, D., & Le Goues, C. (2022). ROSDiscover: Statically Detecting Run-Time Architecture Misconfigurations in Robotics Systems. In *2022 IEEE 19th International Conference on Software Architecture (ICSA)* (pp. 112–123). https://doi.org/10.1109/ICSA53651.2022.00019
- Walter, J., Stier, C., Koziolek, H., & Kounev, S. (2017). An expandable extraction framework for architectural performance models. In *Companion Proc. 8th ACM/SPEC Int. Conf. on Performance Engineering (ICPE '17)* (pp. 165–170). ACM. https://doi.org/10.1145/3053600.3053634
- Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, 1(6), 80–83. https://doi.org/10.2307/3001968
- Wright, L., & Davidson, S. (2020). How to tell the difference between a model and a digital twin. *Advanced Modeling and Simulation in Engineering Sciences*, 7, 13. https://doi.org/10.1186/s40323-020-00147-4
- Yigit, I. O., & Buzluca, F. (2025). A Graph-Based Dependency Analysis Method for Identifying Critical Components in Distributed Publish–Subscribe Systems. In *Proc. IEEE Int. Conf. on Recent Advances in Systems Science and Engineering (RASSE)* (pp. 1–9). https://doi.org/10.1109/RASSE64831.2025.11315354
- Yigit, I. O., & Buzluca, F. (2026a). *Software-as-a-Graph* [software], Study 1 protocol freeze commit `9f84aad9` (study code tag `fidelity-study-arms-code`); Study 2 protocol freeze commit `0bbe06af`; release **[TBD: paper-release tag]**, GitHub, https://github.com/onuralpyigit/software-as-a-graph/tree/9f84aad92330fd576081daa771ae1ef3258fb928 (accessed 28 November 2026).
- Yigit, I. O., & Buzluca, F. (2026b). Software-as-a-Graph: When Does Graph Learning Improve Cascade-Impact Ranking in Publish–Subscribe Systems? Manuscript under review, *Journal of Systems and Software*.
