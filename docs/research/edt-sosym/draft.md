# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Container Counterpart

---

**Authors:** Ibrahim Onuralp Yigit and Feza Buzluca  
**Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins*  
*KaTeX-safe Markdown mirror generated directly from `latex/sections/*.tex` (21-page manuscript, 5 figures, 8 tables, 46 references).*

## Abstract

Distributed publish–subscribe systems, such as those built on the Data Distribution Service (DDS), fail through cascades and outages visible only in deployment. We present a model-driven method for a pre-deployment architectural digital twin prototype built around one typed graph metamodel with enforced structural typing. One model yields a structural view for four failure simulators, a dependency view derived by seven formalised rules, and, via a model-to-system generator, an executable Docker and Cyclone DDS counterpart. A system-to-model calibrator maps a shared trace schema back to a discrete-event queue-flow simulator and abstains on unidentifiable parameters. Because the counterpart shares the model, we classify each behaviour as independent or shared and count only independent agreement as fidelity evidence. Across 14 single-machine topologies, a faithful blinded, randomised, validity-checked replication on the 13 full-rate topologies confirmed that host-contention modelling lowered median-latency error on 11 of 13 (0.36 to 0.23; 8 of 10 unsaturated; 4 stayed above the 25% tolerance), whereas Study 2's broader suite ran with protocol deviations. Ten-second partitions across seven topologies exposed rediscovery lag (0.21–4.39 s) and reliable writer retransmission, only partly closed by a scalar delay. Infrastructure crash agreement matches a closed-form reference, showing consistency rather than fidelity. Calibration cut delivery error under shifts on all 14 topologies, and baseline-calibrated tolerances cut held-out drift false positives to 0% (0/28) at 100% recall (24/24). On an independent four-container DDS pipeline, calibration cut p95 latency error to 0.19 and ranked crashes accurately while exposing a reactive-cascade gap and a 2.9 s lag.

**Keywords:** Digital twin engineering; Model-driven engineering; Multi-view modelling; Publish–subscribe middleware; Simulation fidelity; Calibration

## Introduction

Publish–subscribe middleware—including OMG DDS [1], ROS 2 [2], Kafka [3] and MQTT [4]—underlies safety- and mission-critical systems such as air traffic management (ATM), autonomous vehicles and industrial control. Decoupling producers from consumers in space, time and synchronisation [5] aids evolution but hides non-local failure modes: a publisher, broker or host crash can propagate against data flow through dependencies that exist only in deployment. Because delivery pipelines rarely include a full staging environment for every change [6], architectural risk questions are often answered without executable evidence.

Digital twins couple a virtual representation with a physical system [7, 8]. Mapping studies report that digital-twin engineering remains largely ad hoc [9, 10], synchronisation between model and system is rarely defined precisely [11, 12], and fidelity is seldom measured or bounded [13, 14].

**Problem and contributions.** We address the model-driven engineering of a *pre-deployment architectural digital twin prototype* (DTP) for distributed publish–subscribe systems in the open-source Software-as-a-Graph (SaG ) framework [15]. Following Grieves & Vickers [7], a DTP precedes any physical instance; its physical stand-in is an executable Docker + Cyclone DDS 11.0.1 emulation generated from the model (complemented by one independently written, non-stub Cyclone DDS pipeline, §6.3). On Kritzinger et al. [16]'s ladder, the built system reaches a batch digital-shadow level *against that generated counterpart*; a live twin of a deployed instance is designed only (§3.3, §7.2). Our contributions are:

- **C1: Multi-view graph metamodel with formalised derivation (§3).** One typed graph yields a structural view ($G_{\mathrm{struct}}$, consumed by four failure simulators) and a dependency view ($G_{\mathrm{an}}$) derived by seven graph-pattern rules, checked by executable parity tests.
- **C2: Model-to-system (M2S) generator with stated properties (§4.1).** Compiles the architecture, QoS contracts and a unified fault specification into a Docker + Cyclone DDS counterpart with trace links.
- **C3: System-to-model (S2M) calibration with explicit consistency and identifiability (§4.2).** Maps a shared OpenTelemetry-shaped trace schema back to simulator parameters and abstains on unidentifiable ones.
- **C4: Independence-bounded validation (§5).** Classifies counterpart behaviours as independent or shared, checks crash results against closed-form references, and applies the method across Study 1 (registered), Study 2 (registered but executed with protocol deviations) and a faithful blinded replication of Study 2's latency hypothesis.

**Research questions and artefacts.** We evaluate four questions (§6): **RQ1**—do the twin's artefacts apply the model's semantics consistently? **RQ2**—which simulator parameters are recoverable from traces, and do calibration and drift detection work under shifts? **RQ3**—where does the queue-flow simulator agree with or diverge from the counterpart on independent behaviour? **RQ4**—what does each twin service cost per delivery stage? The dependency rules extend a reduced subset in Yigit & Buzluca [17]; a companion manuscript under review uses the simulators as ranking oracles without sharing results. Detailed mappings, per-scenario matrices, code-invariance audits, control runs and reproduction scripts are hosted in Online Resource 1 (Tables S1–S18) and the public repository [15].

## Background and Related Work

### Digital twins and model-driven engineering

Grieves & Vickers [7] distinguish the digital twin *prototype* (DTP, preceding any physical instance) from the *instance* (DTI) and *aggregate* (DTA), while Kritzinger et al. [16] grade model–object data flow from *digital model* (manual) through *digital shadow* (automated observation) to *digital twin* (automated actuation); Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [18] emphasise the need for a physical counterpart and bounded fidelity. We build a pre-deployment DTP whose physical role is played by a generated emulation and apply Kritzinger's ladder only to the data flow with that emulation (§3.3).

Model-driven engineering (MDE) links artefacts through automated transformations [19]. Surveys of MDE for digital twins identify heterogeneous-model consistency, data–model synchronisation, verification, uncertainty and quantified fidelity as persistent gaps [9–12, 20, 21]. Existing engineering efforts target an existing physical asset—such as Feng et al. [22]'s incubator case study, Kirchhof et al. [23]'s MontiArc/UML/P twin synthesis, or TwinOps [24] (AADL/Modelica + DevOps)—whereas we generate the physical stand-in from the architecture model. Unlike bidirectional transformation (BX) theory [25, 26], our M2S generator and S2M estimator are intentionally asymmetric: we state correctness properties for M2S and a tolerance-based consistency relation for S2M (§4) rather than claiming BX laws.

### Architectural analysis, runtime calibration and emulation

Unlike *models@run.time* for online adaptation [27, 28], our twin targets offline pre-deployment verification and batch calibration. Architectural dependability and performance approaches include reliability modelling [29], AADL EMV2 [30], MARTE [31], Palladio [32], and static ROS analysers (ROSDiscover [33], HAROS [34]). Closest in domain, Rathfelder et al. [35] extend Palladio for event-based publish–subscribe performance prediction analytically without generating an executable counterpart. For calibration, Walter et al. [36] extract performance models from logs and CIPM [37] continuously calibrates Palladio from monitoring; because our counterpart is generated from the model, our S2M path must additionally establish parameter identifiability (§4.2) and behavioural independence (§5.2).

On the execution side, Mininet [38] and Containernet [39] emulate topologies on one host, while chaos engineering [40] and Filibuster [41] inject faults into running services. We draw on simulation validation [42, 43] to avoid circular fidelity claims; unlike Bayesian discrepancy modelling [44], we report residual divergence descriptively.

Table 1 summarises scope differences across representative approaches on five capabilities chosen to reflect our contributions (partial marks for SaG record limits discussed in §7.3).

**Table 1.** Scope comparison with representative MDE-for-DT, architectural analysis and emulation/fault-injection work. *Views*: derived model views with checked consistency. *M2S*: generated executable middleware counterpart. *Faults*: unified fault vocabulary. *S2M+Id*: calibration with identifiability limits. *Fidelity*: separates independent from shared-construction agreement. $\bullet$ supported; $\circ$ partial; – not addressed

| Approach | Primary focus | Views | M2S | Faults | S2M+Id | Fidelity |
| --- | --- | --- | --- | --- | --- | --- |
| Kirchhof et al. [23] | MontiArc + UML/P DT information-system synthesis | $\circ$ | – | – | – | – |
| TwinOps [24] | AADL/Modelica + DevOps for CPS twins | $\circ$ | – | – | – | – |
| Eramo et al. [20] | Conceptual MDE + data life-cycle framework | $\circ$ | – | – | $\circ$ | – |
| Lehner et al. [10, 21] | DT platform requirements & MDE mapping study | $\circ$ | – | – | $\circ$ | $\circ$ |
| Palladio events [35] | Performance models of event-based architectures | $\circ$ | – | – | – | – |
| Palladio + CIPM [32, 37] | Continuous calibration of architectural performance models | $\circ$ | – | – | $\circ$<sup>a</sup> | – |
| AADL EMV2 [30] | Architecture-level fault & error modelling | $\circ$ | – | $\circ$ | – | – |
| ROSDiscover / HAROS [33, 34] | Static recovery and checking of ROS architectures | $\circ$ | – | – | – | – |
| Containernet [39] | Container-based network emulation testbed | – | $\bullet$ | – | – | – |
| Filibuster [41] | Service-level fault injection in microservices | – | – | $\circ$ | – | – |
| **This work (SaG )** | **Pre-deployment architectural DTP for pub–sub middleware** | $\bullet$ | $\bullet$ | $\circ$<sup>b</sup> | $\bullet$ | $\circ$<sup>c</sup> |

*<sup>a</sup>Calibrates from monitoring without stating identifiability limits. <sup>b</sup>Unsupported faults (buffer leaks, redelivery storms, host-level omissions) are logged as caveats. <sup>c</sup>Single-host emulation plus one small independent DDS pipeline, not a multi-host production deployment.*

## Requirements, Metamodel and Twin Architecture

Figure 1 shows the artefacts and transformations around one architecture model instance.

![Figure 1](figures/fig1_architecture.png)

**Figure 1.** Artefacts and transformations of the architectural digital twin prototype. Left lane: generated counterpart playing the physical role (dashed borders); right lane: virtual side. Double border: single model instance; thick border: engineering services. Calibration and fidelity comparison involve only $I_{\mathrm{dyn}}$; one fault vocabulary drives both sides, and hybrid verification probes only shortlisted faults

### Requirements and architectural tensions

From publish–subscribe dependability [5, 35] and MDE-for-DT challenges [10–12], we distil seven requirements: **R1 (Single source of truth)**—all artefacts derive from one model instance (§3.2, §4.1); **R2 (Semantic consistency)**—derived-dependency consumers share identical rules checked by tests (§6.1); **R3 (Substrate separation)**—simulators read raw structural edges only, never derived analysis edges; **R4 (Executable counterpart)**—the model compiles to a runnable middleware deployment under the same faults (§4.1); **R5 (Calibration)**—parameters are re-estimated from traces and non-identifiable ones disclosed (§4.2); **R6 (Measured fidelity)**—agreement is measured against declared tolerances and reported as advisory only (§5); and **R7 (Drift detection)**—divergence triggers batch re-calibration or engineer-reviewed repair (§7.2). These induce four tensions: R1 vs. R3 demands a strict view boundary; R4 vs. R6 requires an independence analysis (§5.2); R5 vs. R6 requires disjoint calibration and evaluation traces (§5.3); and R7 presupposes R5 and R6 because drift is a fidelity breach above known baseline noise.

### Multi-view metamodel: one instance, two views

> **Definition 1 (Architecture model).** An architecture model is a tuple $\mathcal{G} = (V, E, \tau_V, \tau_E, w_V, w_E)$ where $\tau_V : V \to \{\mathsf{Application}, \mathsf{Library}, \mathsf{Topic}, \mathsf{Broker}, \mathsf{Node}, \mathsf{NetworkDevice}\}$ types vertices and $E \subseteq V \times V \times \mathcal{T}_E$ is a set of typed edges partitioned into structural edges $E_s$ (types `publishes_to`, `subscribes_to`, `routes`, `runs_on`, `connects_to` and `uses`) and derived edges $E_d$ (`depends_on`, carrying a rule label). Weights $w_V, w_E \in [w_{\min}, 1]$ use $w_{\min} = 0.01$ so products and harmonic means stay well defined.

Figure 2 shows the abstract syntax (full attribute list in Online Resource 1, Table S1). Import-time validation (`validate_well_formedness`) enforces **WF1** (every structural edge connects the typed endpoints of Figure 2) and **WF2** (non-empty vertex IDs and valid edge endpoints), checked across all 49 committed JSON files (40,164 structural edges, §6.1).

![Figure 2](figures/fig2_metamodel.png)

**Figure 2.** Abstract syntax of the architecture metamodel. Solid boxes: concrete vertex types; dashed boxes: abstract groupings for WF1; arrows: the six structural edge types of $E_s$ (all many-to-many; `connects_to` is undirected). Every vertex and edge carries a weight in $[w_{\min}, 1]$

One instance yields two views: the **structural view** $G_{\mathrm{struct}} = (V, E_s)$ and the **analysis view** $G_{\mathrm{an}}(\ell)$ projecting derived `depends_on` edges onto layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$ via seven rules (Table 2; Rules 1–5 extend Yigit & Buzluca [17]; Rule 7 is exercised on `atm_two_tier`, §6.3). Rules 1–2 combine mediating topics by probabilistic union (treating topics as independent), whereas host-lifted Rules 3, 4 and 7 take the maximum because shared apps/topics saturate unions (91–100% reach $\ge 0.95$); Rule 6 creates a 2-cycle between co-hosted brokers. By R3, analysis consumes $G_{\mathrm{an}}$ while simulators read $G_{\mathrm{struct}}$ only (re-deriving dependencies where needed, checked arc-for-arc by parity tests, §6.1).

**Table 2.** The seven `depends_on` derivation rules as graph patterns. $\xrightarrow{U^{\le 3}}$ is a chain of at most three `uses` edges; $T_{uv}$ is the set of topics mediating $(u,v)$; $D_{xy}$ is the set of lower-level dependencies carried by a lifted edge

| Rule | Premise | Derived edge | Weight |
| --- | --- | --- | --- |
| 1 | $s \xrightarrow{U^{\le 3}} s' \xrightarrow{\text{SUB}} t \xleftarrow{\text{PUB}} p' \xleftarrow{U^{\le 3}} p$, $s \ne p$ | $s \to p$ | $1 - \prod_{t \in T_{sp}} (1 - w(t))$ |
| 2 | $a \xrightarrow{\text{PUB} \mid \text{SUB}} t \xleftarrow{\text{ROUTES}} b$ | $a \to b$ | $1 - \prod_{t \in T_{ab}} (1 - w(t))$ |
| 3 | $h_1 \xleftarrow{\text{RUNS\_ON}} a \to x \xrightarrow{\text{RUNS\_ON}} h_2$ (by Rule 1 or 2), $h_1 \ne h_2$ | $h_1 \to h_2$ | $\max_{d \in D_{h_1 h_2}} w_E(d)$ |
| 4 | $h \xleftarrow{\text{RUNS\_ON}} a \to b$ (by Rule 2) | $h \to b$ | $\max_{d \in D_{hb}} w_E(d)$ |
| 5 | $c \xrightarrow{\text{USES}} l$ | $c \to l$ | $2 w(c) w(l) / (w(c) + w(l))$ |
| 6 | $b_1 \xrightarrow{\text{RUNS\_ON}} h \xleftarrow{\text{RUNS\_ON}} b_2$, $b_1 \ne b_2$ | $b_1 \to b_2$, $b_2 \to b_1$ | $\max_h w(h)$ |
| 7 | $h_1 \to h_2$ (by Rule 3), and every `connects_to` path from $h_1$ to $h_2$ crosses device $d$ | $h_1 \to d$ | $\max_{h_2} w_E(h_1, h_2)$ |

### Twin services and maturity

The twin provides four services: (1) **what-if failure analysis** via four simulators on $G_{\mathrm{struct}}$—cascade reachability ($I^*$), multi-layer composite ($I_{\mathrm{comp}}$), discrete-event SimPy [45] queue-flow delivery loss ($I_{\mathrm{dyn}}$; extensions in Online Resource 1, §S1) and change ripple ($I_M$)—always reported alongside closed-form structural references (**R** for publisher crashes and **$R_{\mathrm{infra}}$** for infrastructure crashes, §5.3) so dynamic effects are separated from static plan structure; (2) **placement verification** by replica-aware simulation; (3) **change gating**, blocking builds only on new structural defects while reporting rankings and fidelity as advisory (R6); and (4) **hybrid two-tier verification** (`hybrid-verify`), which calibrates $I_{\mathrm{dyn}}$, screens all candidate faults, shortlists top-$K$/disagreement/control targets, and probes only the shortlist on the counterpart with machine-readable caveats. Table 3 grades maturity on Kritzinger et al. [16]'s ladder against the generated emulation; M2S and S2M are automated, but an engineer triggers runs and acts on reports.

**Table 3.** Maturity on Kritzinger et al. [16]'s ladder. Up to the shadow level the counterpart is the generated emulation (§4.1); the twin level requires a deployed system

| Level | Model $\to$ counterpart | Counterpart $\to$ model | Status |
| --- | --- | --- | --- |
| Digital model | Analysis and simulation on $\mathcal{G}$ | None | built |
| Generated counterpart (DTP) | Compiled into Docker + DDS deployment and chaos plan (§4.1) | None | built |
| Digital shadow (batch, emulated) | As above | Calibration, fidelity reports and baseline-calibrated batch drift (§4.2–§6.2) | built |
| Digital twin (deployed DTI) | Engineer-approved actuation pushed to deployment | Continuous ingestion; topology-drift diff and repair proposals (§7.2) | designed |

## Round-Trip Engineering: M2S Generation and S2M Calibration

M2S and S2M are deliberately asymmetric: M2S is a one-way generator to an executable counterpart, while S2M is a statistical estimator from traces to $I_{\mathrm{dyn}}$ parameters. Neither is a BX lens [25, 26] and S2M does not rewrite $\mathcal{G}$; instead we state correctness properties for M2S and a tolerance-based consistency relation for S2M.

### Model to system (M2S): generating the executable counterpart

M2S compiles $\mathcal{G}$ into a Docker + Cyclone DDS 11.0.1 deployment (one container per modelled host) in three stages (Figure 3; QoS and chaos mappings in Online Resource 1, Tables S2–S3). **(1) Plan:** resolves rates, QoS, routes, replicas, trigger policies and mean service times (at 0.65 target utilisation) once into `deployment.json` using the same functions as the simulators, preventing divergent model readings. **(2) Middleware mapping and stub runtime:** maps topic QoS (including a 1 s automatic liveliness lease) to Cyclone DDS, emulates modelled brokers as ingress/egress relay processes (DDS itself is brokerless) with 1 s active/standby failover, runs lowest-ID active replicas with 1 s warm-standby takeover, and replaces business logic with publisher, worker and WaitSet-poller timing stubs (avoiding Python GIL stalls on DDS receive callbacks). **(3) Build context, faults and trace links:** emits a pinned Dockerfile/Compose bundle and compiles one shared `FaultSpec` list into `docker kill`/`pause` (hosts), control files (apps/brokers) and `tc` ingress drops (partitions), logging unexecutable fault modes (buffer leaks, redelivery storms, host-level omissions) as machine-readable `caveats`. Carrying modelled element IDs into containers, topics and telemetry yields trace links by construction [11, 12].

![Figure 3](figures/fig3_m2s.png)

**Figure 3.** The three-stage M2S transformation (§4.1) and checked properties P1–P4. Stage 1 resolves runtime semantics once into `deployment.json` via the same functions used by the simulators (dotted arrow), creating the shared-construction rows of Table 5. Double border: model; dashed border: running counterpart

**Correctness properties.** Rather than proving M2S correct, we test four properties (34 tests, Online Resource 1, Table S6): **P1 (plan preservation)**—all topics, routes, residents and replicas match simulator parameters; **P2 (QoS mapping)**—contracts match Table S2; **P3 (fault compilation)**—supported `FaultSpec`s target the same elements and unsupported ones emit caveats; and **P4 (in-process parity)**—without Docker, the runtime reproduces simulator stall sets and DDS-status counters (whether P4 survives real middleware is tested in §5).

### System to model (S2M): telemetry, calibration and identifiability

Both $I_{\mathrm{dyn}}$ and the counterpart emit the same OpenTelemetry-shaped JSONL trace schema (eight event types; full schema and estimator thresholds in Online Resource 1, §S3), eliminating dual-parser drift. From the post-warm-up window, S2M fits six parameter groups into a calibrated profile $\hat\theta$ for $I_{\mathrm{dyn}}$ (R5) and abstains when traces cannot identify a parameter: (1) outage-robust topic rates; (2) application and broker service-time distributions (including late `deadline_miss` samples to avoid survivor bias); (3) workload burstiness (periodic, Poisson or MMPP); (4) observable trigger policies (*periodic*, *any-of*, *all-of*, `k_of_n:$K$`) when discriminating outages occur; (5) post-partition rediscovery lag (`rediscovery_delay_s`) when partition traces are present; and (6) incremental EMA updates for rolling re-calibration.

**Consistency relation.** Let $\sigma(\mathcal{G}, \theta)$ be the simulated trace under profile $\theta$, $\tau$ an observed trace, and $s_m(\sigma, \tau)$ the share of entities within tolerance $\varepsilon_m$ (Table S4) for each steady-state metric $m$ (topic rate, delivery rate, p50 and p95 latency). We define

$$
\mathrm{Cons}(\theta, \tau) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le 0.05, \tag{1}
$$

where $\mathrm{miss}$ is the deadline-miss share. Calibration fits $\hat\theta$ on $\tau_{\mathrm{cal}}$ and is evaluated on a disjoint $\tau_{\mathrm{eval}}$; batch drift detection (R7) flags $\neg\mathrm{Cons}(\hat\theta, \tau_{\mathrm{new}})$, optionally using baseline-calibrated tolerances $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$ (`calibrate_tolerances`) with separate delivery- and latency-family flags. Automated tests verify recovery and abstention on the synthetic 74-component ATM scenario and small unit round trips (Table 4): periodic traces cannot identify staleness windows or latent burstiness, so twin outputs retain that uncertainty.

**Table 4.** Parameter recovery and identifiability tests [P]: simulate with known parameters, calibrate and compare on (a) synthetic ATM (74 components) and (b) unit round trips

| Parameter | Recovered? | Evidence |
| --- | --- | --- |
| Topic rates (ATM) | yes | median rel. error 3% (outage-robust) |
| App / broker service mean & CV | yes | 1% median rel. error on ATM ($\le 3.6$ SE); broker via `forward` |
| Trigger policy (*any/all/k_of_n*) | if observable | 16–17/17 answered on ATM (100% correct); $K=2$ in unit ramp |
| Workload burstiness (MMPP) | if bursty | burst ratio/fraction recovered; abstains on periodic traces |
| Rediscovery lag | if partitioned | from heal-to-resume deliveries; abstains on fault-free traces |
| Staleness window | no | unidentifiable from periodic traces (abstains) |

## Fidelity Assessment and Registered Studies

We operationalise fidelity across three comparison dimensions (§5.1), separate independent runtime evidence from shared construction (§5.2), and evaluate $I_{\mathrm{dyn}}$ across Study 1 (registered), Study 2 (registered but executed with protocol deviations) and a faithful blinded replication of Study 2's latency hypothesis (§5.3).

### Fidelity dimensions

Each advisory fidelity report (R6) compares one simulated trace ($I_{\mathrm{dyn}}$) with one observed trace in the shared schema (§4.2):

- **Steady state:** per-entity relative errors against declared tolerances (5% topic rate, 10% delivery rate, 25% p50 and 35% p95 latency, 0.05 absolute deadline-miss share; Online Resource 1, Table S4).
- **Fault response:** observed impact $I_{\mathrm{obs}}(v)$ applies $I_{\mathrm{dyn}}$'s delivery-loss definition to an observed trace (reproducing $I_{\mathrm{dyn}}$ within 0.0002 on simulated ATM traces). Rankings use Spearman's $\rho$ and stall sets use Jaccard $J$ (a component *stalls* if it published pre-fault and stays silent until run end).
- **Middleware status:** compares entities with non-zero DDS status counters (liveliness, deadlines, lost/rejected/replaced samples), excluding broker-relay endpoints.

### Independence analysis: what the counterpart can show

Because the counterpart is generated from $\mathcal{G}$, reporting agreement that holds by construction as fidelity would be circular [42]. Table 5 classifies each counterpart part before comparison; only the independent row can count as fidelity evidence, and every `hybrid-verify` report repeats this scope bound as a caveat.

**Partial independence of H2.1 and H2.1-rep.** Steady-state latency is only *partially* independent: topic rates, mean service times, queue bounds and target utilisation come from the shared plan (setting the baseline latency scale), whereas Cyclone DDS serialisation/delivery, Linux bridge networking, OS scheduling and real wall-clock contention are independent. Section 6.3 separates these two parts via a near-zero service-time control run.

**Table 5.** Independence analysis of the generated counterpart. Only agreement on the independent row counts as fidelity evidence; the last column maps each part to hypotheses

| Counterpart part | Independent? | Consequence | Hypotheses |
| --- | --- | --- | --- |
| DDS delivery, discovery and liveliness; OS scheduling; elapsed time; container kills and partitions | yes | what fidelity results can speak to | H2.1, H2.1-rep (partially); jitter in H2.3 |
| Topic rates, mean service times, queue bounds, failover rule, placement | no (same plan) | agreement is not evidence | H2.2a/b, H2.3, H1; baseline scale of H2.1/H2.1-rep |
| Trigger policies (reactive behaviour) | no (shared function) | reactive simulator vs. counterpart is circular | O-react |
| Late-sample handling | no (configured rule) | engine late-drop mode is never truth | – |
| Application logic | no (stubs) | no result covers real application logic | all |

### Registered fidelity studies and faithful H2.1 replication

Protocols were frozen as git commits in our public repository [15] (not an external registry) before running simulator comparisons; claim tables, amendments and arms are detailed in Online Resource 1 (§S4, Table S5). The unit of analysis is the *scenario*. Topic rates are scaled by $\kappa \le 1$ so the busiest host stays within the pilot limit $B_h = 3{,}033$ msg/s, and latency is compared only at $\kappa = 1$. Core simulator arms are **S0** (published $I_{\mathrm{dyn}}$), **S2** (S0 + DDS deadline semantics, per-host processing stations, per-process RNG streams, replica awareness) and **S3** (S2 calibrated from a disjoint run), alongside closed-form references **R** and **$R_{\mathrm{infra}}$**.

**Study 1 (registered study, commit `9f84aad9**, $n = 8$).` Eight scenarios passed the capacity gate at $\kappa = 1$ (one withdrawn by a blinded amendment for compute cost; Online Resource 1, §S4). Under open-loop behaviour, primary **H1** tested whether S2 ranks publisher-crash impact better than S0 (one-sided exact Wilcoxon signed-rank test [46], $\alpha = 0.05$, Hodges–Lehmann (HL) shift with 95% CI, TOST equivalence against $\delta = 0.05$), with Holm-corrected secondary tests H2–H5.

**Study 2 (registered study executed with protocol deviations, commit `0bbe06af**, $n = 14$).` Designed after Study 1's results were known, Study 2 reuses Study 1's eight scenarios, restores `industrial_scada`, and adds five hand-curated topologies inspired by open-source systems (one runs at $\kappa = 0.74$ and is excluded from latency). Primary **H2.1** tests whether S2 lowers steady-state p50 latency error vs. S0 ($n = 13$, one-sided exact Wilcoxon); Holm-corrected two-sided secondary tests cover infrastructure crash ranking and stall sets against 0.85 (**H2.2a/b**), perturbed calibration delivery error (**H2.3**) and top-3 publisher omission error vs. a crash reference (**H2.4**). Crucially, Study 2's runner departed from its frozen protocol in four ways (Table 6): fixed run order, no validity checks with reruns, unblinded per-scenario comparisons, and no per-run trace archiving (plus an outcome-informed pre-freeze stall-rule adjustment for slow publishers and three skipped descriptive analyses). We therefore qualify all positive Study 2 outcomes in Table 7 as *deviated execution*.

**Faithful H2.1 replication (**H2.1-rep**, commit `b8143b02`, $n = 13$).** Because H2.1 is Study 2's sole positive (partially) independent outcome, we re-executed it under full safeguards on a clean tree prior to any Docker run: all $13 \times 3 = 39$ $\kappa = 1$ fault-free runs were globally shuffled (`seed=20261201`), validity-checked under Study 1's §10 and Amendment 1 (host/container liveness, median rate error $\le 10\%$, up to two deterministic reruns), gzip-archived with SHA-256 digests, and strictly blinded across two decoupled CLI phases (`sweep` imports zero simulator/statistical modules; `analyze` refuses unsealed manifests). Primary analysis aggregates S0 and S2 over five simulator seeds (`42, 123, 456, 789, 2024`), logs `seed=42` sensitivity, and evaluates S0 vs. S2 p95 attainment (closing Study 2's final skipped descriptive analysis).

**Environment, CPU instrumentation and code invariance.** All Docker runs used one workstation—Intel Core i7-1370P (14 physical cores: 6 P-cores with SMT + 8 E-cores; 20 logical CPUs), 30 GiB RAM, Ubuntu Linux kernel `7.0.0-44-generic`, Docker `29.1.3`—with no container CPU pinning/caps (except the P-core control in §6.3) and sleep-based stubs (`service_work="sleep"`). *Peak CPU p95* polls `docker stats` at 1 Hz over $[5\,\text{s}, 60\,\text{s}]$ (100% = one logical core), computes the linear-interpolated 95th percentile per container, and takes the max across containers and repetitions. Study 1 used an 80% CPU limit only in its pilot ramp setting $B_h$, whereas §10 `run_validity` checked liveness and $\le 10\%$ rate error while logging CPU descriptively; Study 2 assigned $\kappa = 1$ to `autoware_ros2`, `edgex` and `homeassistant` analytically (1,700–2,369 msg/s $< B_h$), and H2.1-rep kept that exact population and §10 gate to avoid post-hoc filtering (§6.3 tests saturation via a pre-specified exclusion rule and P-core pinning). Finally, an automated diff and `git worktree` regression between `0bbe06af` and `b8143b02` confirms that only eight files under `saag/` changed—all docstrings or inert additive follow-ups—with zero bytes changed in core testbed files and bit-exact (0.000 ms difference) S0/S2 steady-state latency (Online Resource 1, Table S17).

**Table 6.** Study 2: registered plan vs. execution (deviated execution) and subsequent closures

| Item | Registered | Executed (Study 2) and subsequent closure |
| --- | --- | --- |
| Runs; machine time | 300–360 runs; 5–7 h | 853 runs (247 infra targets $\times$ 3); 17.95 h |
| Descriptive analyses | partition lag; H2.3 drift TP/FP; S0 p95 | skipped in Study 2; closed via calibrated drift (§6.2), 7-topology partitions and H2.1-rep p95 (§6.3) |
| Trace archiving | as in Study 1 | not done (medians only); SHA-256 gzip archives restored in H2.1-rep |
| Order, validity, blinding | seeded random; $\le 2$ reruns; blinded sweep | fixed order, no validity checks, unblinded per scenario; all restored in H2.1-rep (39/39 valid, 0 reruns) |

## Evaluation

We answer RQ1–RQ4 using provenance tags: **[P]** (prototype tests/runs), **[S1]** (registered Study 1), **[S2]** (Study 2, executed with protocol deviations; Table 6), **[S2-rep]** (faithful blinded H2.1 replication; Online Resource 1, Table S16), **[PH]** (post-hoc analyses of saved artefacts; Tables S11–S12) and **[F]** (post-Study-2 Docker follow-ups and controls; Tables S13–S15, S17–S18).

**Subjects.** Our byte-reproducible corpus [15] comprises a synthetic 74-component ATM model, a two-tier switch variant (`atm_two_tier`), a 5-member ATM scale family (29–444 components), eleven generated domain topologies, two excluded pilots (`tiny_system` and an integration hub), five hand-curated topologies inspired by open-source systems (Autoware.universe, EdgeX Foundry, Home Assistant, Train-Ticket and a cloud microservices benchmark; names from documentation, rates/QoS/placement author-chosen, request–response mapped to topics—not extracted from live systems), and one independently authored four-container Cyclone DDS robotics pipeline with zero SaG imports (§6.3).

### RQ1: Consistency across twin artefacts

Consistency is *tested*, not proved: **125 executable CI tests** [P] (itemised in Online Resource 1, Table S6) cover import-time WF1/WF2 enforcement across all 49 committed JSON files (40,164 edges), rule-by-rule `depends_on` parity across simulator and repositories, substrate separation, byte-identical scenario regeneration, M2S P1–P4 (34 tests), `hybrid-verify` contracts, and the post-Study-2 follow-up and replication guards. These tests caught and now pin two real defects: a simulator re-derivation that implemented only one rule of seven (silently zeroing $I_M$) and an in-memory Rule 1 double count on topics reachable both directly and via a library ($\Delta w = 0.374$ on `av`). **Answer to RQ1:** WF1/WF2 checks and 125 parity tests keep semantics consistent across artefacts on the tested corpus and prevented two silent defects, without constituting a formal proof.

### RQ2: Calibration identifiability, recovery and drift

**Identifiability and parameter recovery [P, S1, S2].** On synthetic ATM (Table 4), calibration recovers topic rates within 3%, service means/CVs within 1% and observable trigger policies at 100%, while abstaining on staleness windows and periodic burstiness [P]; on Study 1's unperturbed runs S2 already had zero delivery error on 7/8 scenarios (H5 n.s.) [S1]. Under injected misspecification ($+50\%/-35\%$ on 40% of topic rates, $2\times$ busiest-host service time), batch calibration on three Docker counterparts cut delivery error by 77–96% with monotonic three-window EMA convergence (Online Resource 1, Table S8) [P]. In Study 2 [S2], S3 lowered delivery error on all 14 topologies (median $0.082 \to 0.018$; H2.3). Because perturbations act on shared-construction rates and service times (Table 5), this validates S2M as a parameter-recovery round trip through real middleware, not as independent fidelity evidence.

**Drift detection [P, PH, F].** At declared tolerances, `detect_drift` ($\neg\mathrm{Cons}$) flagged every unperturbed baseline (100% FP) because single-machine p50 latency error routinely exceeds 25% (post-hoc family split in Table S11c [PH]). To fix this without overfitting, `calibrate_tolerances` fits per-metric tolerances as $1.25\,q_{0.85}$ (floored at defaults) from three nominal baseline runs: for rates and latencies, $q_{0.85}$ is the linear-interpolated 85th percentile at index $0.85(N-1)$ over all per-entity errors *pooled across the three runs* ($N = 3 \times |E| = 60\text{--}852$ observations per metric), whereas scalar `deadline_miss_share` interpolates $0.30\,s_{(1)} + 0.70\,s_{(2)}$ ($N = 3$). Because Study 2 archived no per-run traces (Table 6), we re-executed and gzip-archived Study 1's eight topologies in Docker under Study 2's H2.3 misspecification (disjoint from calibration) [F]. Out of sample (Table S14), calibrated tolerances dropped FP from 100% to **0% (0/28; exact Clopper–Pearson 95% CI [0.0%, 12.3%])** at **100% recall (24/24; 95% CI [85.8%, 100.0%])**: 0/16 FP ([0.0%, 20.6%]) and 8/8 TP ([63.1%, 100.0%]) on Study 1's eight topologies, plus 0/12 FP ([0.0%, 26.5%]), 8/8 rate+service TP and **8/8 latency-only $3\times$ slowdown TP** (zero rate shift) across four fresh Docker topologies. Under a *periodic* $\to$ *all-of* shift, the residual diagnostic inferred *all-of* on 2/3 topologies and *any-of* on `atm` [P]. **Answer to RQ2:** Rates, service times and observable policies are recovered (others abstained); calibration reliably recovers parameter shifts, and baseline-calibrated tolerances eliminate out-of-sample drift FPs (0/28) while detecting both rate and latency-only shifts (24/24).

### RQ3: Agreement and divergence on independent behaviour

**Steady-state latency and saturation/middleware controls [S1, S2, S2-rep, F].** Study 2's deviated execution [S2] lowered p50 error from S0 to S2 on 11/13 full-rate topologies (median $0.376 \to 0.258$; HL $+0.135$ [$+0.071$, $+0.225$]), consistent with Study 1's descriptive $0.41 \to 0.25$. Our faithful blinded replication **H2.1-rep** [S2-rep] (39/39 valid archived runs, 0 reruns; Table S16) confirms the outcome on the exact same **11 of 13** topologies (5-seed median $0.358 \to 0.226$; HL $+0.150$ [$+0.071$, $+0.228$], exact one-sided Wilcoxon $p = 0.00122$, rank-biserial $+0.890$; single-seed `seed=42` sensitivity identical at 11/13, HL $+0.156$). Still, **4 of 13** topologies remain above the 25% p50 tolerance (7/13 in Study 2) and the same two (`iot_smart_city`, `healthcare`) worsened slightly (Figure 4). Closing Study 2's skipped p95 analysis, S0 met the 35% p95 tolerance on 11/13 (median 0.291) and S2 on all **13/13** (median 0.241, improving on 11/13).

Because `autoware_ros2` (101.1%), `edgex` (101.5%) and `homeassistant` (102.3%) reached single-core Peak CPU p95 saturation (despite 0.000 median rate error), we locked a narrowing rule before inspecting subset stats: narrow H2.1 to CPU-saturated single-host emulation if, excluding Peak CPU p95 $> 80\%$, any of $p_{\mathrm{sup}} \ge 0.05$, wins $< 8/10$ or $\text{HL} < 0.05$ held. On the **$n = 10$ unsaturated topologies** (Peak CPU p95 $\le 58.8\%$; Table S16), S2 still won on **8 of 10** (median $0.379 \to 0.237$; HL $+0.141$ [$+0.040$, $+0.227$], $p = 0.00684$), retaining H2.1 while revealing that S0's two p95 misses occurred solely on saturated topologies (both S0 and S2 met 35% p95 on 10/10 unsaturated). Pinning the three 6-host saturated topologies 1:1 to dedicated physical P-cores (CPUs 0, 2, 4, 6, 8, 10; 9 runs [F], Table S18a) kept Peak CPU p95 at 101.1–101.2% (proving intra-container Python/DDS GIL load) with S2 still beating S0 on 3/3 (though `homeassistant`'s gain narrowed from $+0.193$ to $+0.079$). Finally, a near-zero service-time control (`target_utilization` $= 10^{-6}$ on `tiny_system`, `atm` and `autoware_ros2`; 9 runs [F], Table S18b) measured an unmodelled DDS+OS floor of 3.36 ms, 1.43 ms and 0.65 ms p50 (0.69%, 15.2% and 3.3% of nominal S2 p50, vs. $< 0.001$ ms predicted; `autoware_ros2` still hit 101.3% CPU at zero sleep work), quantifying H2.1's partial independence.

![Figure 4](figures/fig4_latency.png)

**Figure 4.** Steady-state p50 latency error per topology in faithful blinded replication H2.1-rep [S2-rep] (39/39 valid archived runs, 5-seed median), S0 (open) to S2 (filled). Dashed line: 25% tolerance (4/13 remain above it vs. 7/13 in Study 2, Table S10). †OSS-inspired topologies; `cloud_microservices` ($\kappa = 0.74$) excluded

**Multi-scenario partition rediscovery and closed-loop update [P, F].** Smoke tests on `tiny_system` matched stall sets ($J = 1.0$) and DDS liveliness counts (Table S7), while an initial 10 s partition exposed a $\approx 6$ s post-heal silence [P]. A seven-topology Docker follow-up (10 s `tc` host cuts plus a 10 s `SW0` switch crash on `atm_two_tier` exercising Rule 7; Table S13) [F] revealed *two* competing unmodelled Cyclone DDS mechanisms: (1) *multi-second SPDP peer rediscovery lag* (medians 0.21–4.39 s, overall 0.98 s, maxima up to 6.63 s), extending effective outage past 10 s on `BEST_EFFORT`-heavy topologies (11.78–12.73 s on `edgex`/`autoware_ros2`); and (2) *RTPS reliable writer-cache retransmission on heal*, shortening effective outage below 10 s on `RELIABLE`-dominated topologies (1.00–9.07 s, and zero net loss on a 3 s cut under a 10 s lease). Adding one calibrated scalar $\hat\tau_{\mathrm{redisc}} = 0.59$ s (fitted on `tiny_system`/`atm`) improved held-out $I_{\mathrm{dyn}}$ impact error on 3/5 topologies and cross-partition loss error on 2/5, showing that full partition fidelity requires modelling both mechanisms jointly.

**Crashes against closed-form references and grey failure [S1, S2, PH].** Study 1's primary publisher-crash contrast (H1) was inconclusive (HL $+0.014$ [$-0.002$, $+0.094$]): all arms and closed-form reference **R** sat at the noise ceiling ($\rho \approx 0.92$ vs. 0.93), reflecting shared construction [S1]. In Study 2 [S2], S2 ranked broker and host crashes at median $\rho = 0.979$ and matched stall sets ($J = 1.000$ on 14/14, H2.2a/b; union over 3 reps). Comparing against closed-form **$R_{\mathrm{infra}}$** (derived from the plan alone) on Study 1's archived observations (Figure 5, Table S11) [PH] shows $R_{\mathrm{infra}}$ matching or exceeding S2 on impact ranking (median $\rho$ 0.993 vs. 0.984, $\ge$ S2 in 6/8) and stall sets (median $J$ 1.000 vs. 0.939; 42/42 brokers stalled no reader); S2 and $R_{\mathrm{infra}}$ also agree on Study 2's simulated side ($\rho = 0.993$, $J = 0.964$). Thus H2.2 demonstrates shared-construction consistency, not independent fidelity. Recomputing Study 1 under Study 2's pre-freeze stall rule raises `healthcare` $J$ from 0.28 to 0.90 and leaves all other topologies unchanged (Table S11) [PH]. On top-3 publisher omissions ($p = 0.5$, H2.4), impacts were too small to separate S2 from a crash reference (HL $+0.0003$, n.s.) [S2].

![Figure 5](figures/fig5_infra.png)

**Figure 5.** Infrastructure crashes on Study 1's eight scenarios [S1, PH]: S2 (filled circle) vs. closed-form reference $R_{\mathrm{infra}}$ (open diamond) against observed counterpart. $R_{\mathrm{infra}}$ matches or exceeds S2 on stall sets in all 8 scenarios and on impact ranking in 6 of 8

**Independent non-stub Cyclone DDS pipeline [F].** Against a standalone four-container Cyclone DDS robotics pipeline (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`; real IDL structs, SHA-256 CPU work, event-driven callbacks, zero SaG imports; Table S15), S2M calibration from one 35 s trace recovered all four rates and sub-2 ms CPU times (0.47–1.39 ms). On three disjoint runs, calibration cut delivery error $0.0025 \to 0.0000$, p50 error $15.30 \to 0.50$ (still $> 25\%$ because DDS/OS floor dominates 1–2 ms work) and p95 error $26.82 \to 0.186$ (within 35%). Host crashes ranked accurately ($\rho = 1.000$, median $J = 1.000$) while `H_perception` exposed a reactive-cascade gap (`planner` stalled in the app but not in $I_{\mathrm{dyn}}$, $J = 0.50$). A 10 s `tc` partition showed a 2.91 s rediscovery lag; transferring out-of-sample $\hat\tau_{\mathrm{redisc}} = 0.59$ s cut outage error $2.72 \to 2.12$ s.

**Table 7.** Registered hypotheses and outcomes [S1, S2, S2-rep]. “Wins”: topologies where the direction held. With $n/n$ wins, exact Wilcoxon returns its minimum attainable $p$, adding no information beyond the sign count. “Evidence type” follows Table 5 and §6.3

| Hypothesis | Wins | Effect: HL [95% CI] | Decision | Evidence type |
| --- | --- | --- | --- | --- |
| H1: S2 vs. S0, publisher ranking [S1] | 6/8 | $+0.014$ [$-0.002$, $+0.094$] | inconclusive | shared construction |
| H2.1: p50 latency error S0 $-$ S2 [S2] | 11/13 | $+0.135$ [$+0.071$, $+0.225$] | favourable (deviated execution)* | partially independent |
| **H2.1-rep**: p50 latency error S0 $-$ S2 [S2-rep] | 11/13 | $+0.150$ [$+0.071$, $+0.228$] | **better** | partially independent |
| H2.2a: infrastructure $\rho - 0.85$ [S2] | 14/14 | $+0.124$ [$+0.108$, $+0.139$] | favourable (deviated execution)* | consistency |
| H2.2b: infrastructure $J - 0.85$ [S2] | 14/14 | $+0.150$ [$+0.150$, $+0.150$] | favourable (deviated execution)* | consistency |
| H2.3: delivery error S2 $-$ S3, perturbed [S2] | 14/14 | $+0.096$ [$+0.034$, $+0.182$] | favourable (deviated execution)* | parameter recovery |
| H2.4: omission error vs. crash reference [S2] | – | $+0.0003$ [$-0.0006$, $+0.0021$] | not significant | independent |

*\*Study 2 ran with protocol deviations (Table 6); its positive outcomes are qualified accordingly. H2.1-rep re-executes H2.1 under all registered safeguards (commit `b8143b02`, 39/39 valid archived runs, 0 reruns); excluding Peak CPU p95 $> 80\%$ yields 8/10 wins, HL $+0.141$ [$+0.040$, $+0.227$], $p = 0.00684$.*

**Answer to RQ3.** On (partially) independent behaviour, host-station modelling lowers p50 error in H2.1-rep on 11/13 topologies (8/10 unsaturated) and attains 35% p95 on 13/13, yet misses 25% p50 on 4/13 and sits above an unmodelled 0.65–3.36 ms DDS/OS floor; partitions expose SPDP lag and RTPS retransmission only partly closed by a scalar delay; and the independent DDS pipeline confirms calibrated p95 (0.186) and crash ranking ($\rho=1.000$) while exposing a reactive-cascade gap ($J=0.50$). Study 1–2 crash rankings match closed-form references and show shared-construction consistency.

### RQ4: Cost of the twin's services and counterpart

Table 8 spans sub-second commit checks to machine-hours of sweeps. On `atm`, `hybrid-verify` probed 8 of 39 screened targets in 107.4 min ($\approx 5\times$ cheaper than exhaustive probing; $\rho = 1.000$ on primary crash targets, logging 5 unexecutable host-omission caveats). **Answer to RQ4:** Matching service to stage keeps verification tractable: graph checks per commit, $I_{\mathrm{dyn}}$ screening per change set, shortlisted counterpart probes at milestones, and exhaustive sweeps only periodically.

**Table 8.** Measured single-machine cost of twin services and counterpart ([P], last row [S1, S2, S2-rep])

| Artefact | Workload | Cost |
| --- | --- | --- |
| Change gate (analysis + checks) | ATM scale family, 29–444 components | 0.01–1.01 s |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152) | 0.06–0.45 s |
| Queue-flow simulator ($I_{\mathrm{dyn}}$) | per fault (`atm`/`av`); 5-seed whole corpus | 1.5–4.3 s (12.7 CPU-h) |
| Hybrid verification (in process / Docker) | `tiny_system` (17 screened); `atm` (39 screened, 8 probed $\times$ 3 reps) | 54.2 s; 107.4 min |
| Counterpart sweeps (Docker + DDS) | 1 run; H2.1-rep (39) [S2-rep]; Study 2 (853) [S2]; Study 1 (2,738) [S1] | $\approx$71 s; 47.4 min; 17.95 h; $\approx$56 h |

## Discussion and Threats to Validity

### Lessons and scope of queue-flow simulation

Drawn from Cyclone DDS (broker-based Kafka/MQTT transfer is untested):

- **L1–L2 (Generate the counterpart; share one trace schema):** Generating from $\mathcal{G}$ yields trace links by construction (§4.1) and enumerable shared assumptions (Table 5); one trace schema eliminates dual-parser drift.
- **L3 (Classify independence and compare against closed-form references):** Without Table 5 and $R_{\mathrm{infra}}$, Study 2's $J = 1.000$ would read as fidelity rather than shared-construction consistency (§6.3).
- **L4–L6 (Abstain on unidentifiable parameters; test across implementations; match cost to stage):** Abstention avoids hiding uncertainty (Table 4); cross-implementation parity tests caught two real derivation bugs (§6.1); cost spans milliseconds to hours (Table 8).

**Where $I_{\mathrm{dyn}}$ adds information beyond closed-form references.** Because **R** and **$R_{\mathrm{infra}}$** match $I_{\mathrm{dyn}}$ on open-loop crash-impact ranking (§6.3), discrete-event simulation adds value only on dynamic questions—with four distinct evidence levels in this study:

1. *Steady-state latency under host contention:* **demonstrated** (S2 improves p50 on 11/13 and 8/10 unsaturated topologies and meets 35% p95 on 13/13, while missing 25% p50 on 4/13).
2. *Network partition and recovery behaviour:* **partially demonstrated** (partitions across 7 topologies and the independent pipeline exposed SPDP rediscovery lag and RTPS reliable retransmission; a scalar lag improves 3/5 held-out topologies overall and 2/5 on cross-partition loss, leaving joint SPDP+RTPS modelling open).
3. *Reactive failure cascades:* **observed only as a single divergence** on the independent pipeline (`H_perception` crash stalled `planner` in the app but not in $I_{\mathrm{dyn}}$, $J = 0.50$; Study 1's `O-react` shares trigger code by construction).
4. *Queue overflow and back-pressure saturation:* **not demonstrated** (all full-rate runs operated below emission saturation at 0.000 median rate error).

### From digital shadow to live digital twin (R7)

The built prototype reaches a batch-shadow level against its generated counterpart (Table 3), with noise-calibrated batch drift achieving 0/28 FP and 24/24 TP out of sample (§6.2). Extending to a live twin of a deployed instance requires three designed-only capabilities: (1) *continuous telemetry ingestion*; (2) *topology-drift diffing* producing engineer-reviewed repair proposals rather than automatic rewrites; and (3) *engineer-in-the-loop actuation*. Calibration (R5) and measured baseline noise (R6) must precede live drift detection (R7).

### Threats to validity

**Construct validity.** $I_{\mathrm{obs}}$ adopts $I_{\mathrm{dyn}}$'s delivery-loss definition; stall-set Jaccard ignores partial loss; only $I_{\mathrm{dyn}}$ was compared with the counterpart. The five OSS-inspired topologies use documented names with author-chosen rates, QoS and placement (not live extractions), and ATM is synthetic.

**Internal validity.** Shared assumptions are bounded by Table 5. H2.1 and H2.1-rep are only *partially* independent: shared service times set 85–99% of nominal latency scale above the 0.65–3.36 ms DDS/OS floor (§6.3). On three OSS-inspired topologies, Peak CPU p95 reached 101–102% of one core; dedicated P-core pinning confirmed intra-container Python/DDS GIL load, while the pre-specified $n = 10$ exclusion confirmed S2's p50 gain persists without saturation (8/10, HL $+0.141$, $p = 0.00684$; S0's two p95 misses occurred only on saturated topologies). Study 2's execution deviations (Table 6) are mitigated by qualifying Table 7 and replicating H2.1 under bit-exact S0/S2 code invariance (`0bbe06af` $\to$ `b8143b02`, Table S17); Study 2's pre-freeze stall-rule adjustment is audited in §6.3.

**External validity.** All containers share one machine and Linux bridge (no physical propagation delay or cross-host clock skew; faults limited to kills, pauses and `tc` drops). Studies 1–2 use Python stubs; the independently authored four-container Cyclone DDS pipeline adds real CPU work and callbacks but remains small and single-host. Brokers are emulated as relays in brokerless DDS, Kafka/MQTT/ROS 2 back-ends are unbuilt, and Rule 7 is exercised only on `atm_two_tier`. Multi-host deployment and a production-scale C++/ROS 2 or brokered system remain the key next steps.

**Conclusion validity.** Topologies are generated or author-curated rather than randomly sampled, so $p$-values describe this corpus only; at $n/n$ wins, exact Wilcoxon returns its minimum attainable $p$, so we lead with sign counts and HL intervals. Study 2 was designed after Study 1, reuses eight topologies and ran with protocol deviations (Table 6); H2.1-rep restores full safeguards on the 13 full-rate topologies.

## Conclusion

We presented a model-driven method for a pre-deployment architectural digital twin prototype of distributed publish–subscribe systems built around one typed graph metamodel: import-time WF1/WF2 validation, seven formalised derivation rules and 125 parity tests (C1); an M2S generator to a Docker + Cyclone DDS counterpart with tested properties P1–P4 and unified faults (C2); an S2M calibrator with explicit consistency, noise-calibrated drift tolerances and identifiability abstention (C3); and an independence-bounded validation method (C4).

Our evaluation demonstrates the methodological value of separating three result classes rather than pooling them as “fidelity”. *(Partially) independent evidence:* faithful blinded replication (H2.1-rep) confirmed that host-station modelling reduces p50 latency error on 11/13 topologies (8/10 unsaturated) and attains 35% p95 on 13/13, while missing 25% p50 on 4/13 above an unmodelled 0.65–3.36 ms DDS/OS floor; multi-scenario partitions exposed SPDP rediscovery lag and RTPS reliable retransmission only partly closed by a scalar delay; and an independent four-container DDS pipeline confirmed calibrated p95 (0.19) and crash ranking ($\rho=1.000$) while revealing a reactive-cascade gap ($J=0.50$). *Shared-construction consistency:* Study 1–2 crash rankings and stall sets are matched by closed-form structural references (**R**, **$R_{\mathrm{infra}}$**), clarifying that $I_{\mathrm{dyn}}$ adds value only on dynamic questions (latency, partitions, reactive cascades and overflow). *Parameter recovery and drift:* calibration recovers injected parameter shifts on 14/14 topologies (deviated Study 2 execution), and baseline-calibrated tolerances cut held-out drift false positives to 0/28 (95% CI [0.0%, 12.3%]) at 24/24 recall ([85.8%, 100.0%]). Next steps are multi-host deployment, joint SPDP+RTPS partition modelling, validation on production-scale C++/ROS 2 or brokered systems, and the live-twin capabilities of §7.2.

## Statements and Declarations

**Funding.** No funds, grants, or other support was received.

**Competing interests.** The authors have no competing interests to declare.

**Prior and concurrent work.** Dependency derivation extends a reduced subset in Yigit & Buzluca [17]. A companion manuscript under review at the Journal of Systems and Software uses the failure simulators as ranking oracles for learned criticality prediction (no results reused). A separate tool paper in preparation covers modelling, quality diagnosis and refactoring without sharing the twin method or results here.

**Data and code availability.** The SaG framework, Online Resource 1 (`docs/research/edt-sosym/SUPPLEMENT.md`, Tables S1–S18), all frozen protocols (Study 1: `9f84aad9`; Study 2: `0bbe06af`; H2.1-rep: `b8143b02`), archived traces, independent DDS pipeline (`examples/independent_dds_pipeline/`) and reproduction scripts (`reproduce/`) are available at [15], release **[TBD: paper-release tag]**, and will be archived at **[TBD: repository URL]** with persistent identifier **[TBD: Zenodo DOI]**.

**Author contributions.** **[TBD: CRediT statement, also entered in the submission system]**.

**Use of generative AI.** **[TBD: Declare any generative-AI assistance beyond copy editing, as required by Springer Nature policy]**.

**Ethics approval.** Not applicable.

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
10. Daniel Lehner, Jingxi Zhang, Jérôme Pfeiffer, Sabine Sint, Ann-Kathrin Splettstöer, Manuel Wimmer, and Andreas Wortmann. Model-driven engineering for digital twins: a systematic mapping study. *Software and Systems Modeling*, 24(5):1339–1377, 2025. https://doi.org/10.1007/s10270-025-01264-7.
11. Francis Bordeleau, Benoit Combemale, Romina Eramo, Mark van den Brand, and Manuel Wimmer. Towards model-driven digital twin engineering: Current opportunities and future challenges. In *Systems Modelling and Management (ICSMM 2020)*, volume 1262 of *Communications in Computer and Information Science*, pages 43–54. Springer, 2020. https://doi.org/10.1007/978-3-030-58167-1_4.
12. Judith Michael, Loek Cleophas, Steffen Zschaler, Tony Clark, Benoit Combemale, Thomas Godfrey, Djamel Eddine Khelladi, Vinay Kulkarni, Daniel Lehner, Bernhard Rumpe, Manuel Wimmer, Andreas Wortmann, et al. Model-driven engineering for digital twins: Opportunities and challenges. *Systems Engineering*, 28(5):659–670, 2025. https://doi.org/10.1002/sys.21815.
13. David Jones, Chris Snider, Aydin Nassehi, Jason Yon, and Ben Hicks. Characterising the digital twin: A systematic literature review. *CIRP Journal of Manufacturing Science and Technology*, 29:36–52, 2020. https://doi.org/10.1016/j.cirpj.2020.02.002.
14. Louise Wright and Stuart Davidson. How to tell the difference between a model and a digital twin. *Advanced Modeling and Simulation in Engineering Sciences*, 7:13, 2020. https://doi.org/10.1186/s40323-020-00147-4.
15. Ibrahim Onuralp Yigit and Feza Buzluca. Software-as-a-Graph [software]. GitHub, https://github.com/onuralpyigit/software-as-a-graph/tree/9f84aad92330fd576081daa771ae1ef3258fb928 (accessed 28 November 2026), 2026. Study 1 protocol freeze commit 9f84aad9 (study code tag fidelity-study-arms-code); Study 2 protocol freeze commit 0bbe06af; faithful H2.1 replication freeze commit b8143b02; release [TBD: paper-release tag].
16. Werner Kritzinger, Matthias Karner, Georg Traar, Jan Henjes, and Wilfried Sihn. Digital twin in manufacturing: A categorical literature review and classification. *IFAC-PapersOnLine*, 51(11):1016–1022, 2018. https://doi.org/10.1016/j.ifacol.2018.08.474.
17. Ibrahim Onuralp Yigit and Feza Buzluca. A graph-based dependency analysis method for identifying critical components in distributed publish–subscribe systems. In *Proc. IEEE Int. Conf. on Recent Advances in Systems Science and Engineering (RASSE)*, pages 1–9, 2025. https://doi.org/10.1109/RASSE64831.2025.11315354.
18. ISO. ISO 23247-1:2021 automation systems and integration – digital twin framework for manufacturing – part 1: Overview and general principles. Technical report, International Organization for Standardization, 2021.
19. Douglas C. Schmidt. Model-driven engineering. *IEEE Computer*, 39(2):25–31, 2006. https://doi.org/10.1109/MC.2006.58.
20. Romina Eramo, Francis Bordeleau, Benoit Combemale, Mark van den Brand, Manuel Wimmer, and Andreas Wortmann. Conceptualizing digital twins. *IEEE Software*, 39(2):39–46, 2022. https://doi.org/10.1109/MS.2021.3130755.
21. Daniel Lehner, Jérôme Pfeiffer, Erik-Felix Tinsel, Matthias Milan Strljic, Sabine Sint, Michael Vierhauser, Andreas Wortmann, and Manuel Wimmer. Digital twin platforms: Requirements, capabilities, and future prospects. *IEEE Software*, 39(2):53–61, 2022. https://doi.org/10.1109/MS.2021.3133795.
22. Hao Feng, Cláudio Gomes, Casper Thule, Kenneth Lausdahl, Alexandros Iosifidis, and Peter Gorm Larsen. Introduction to digital twin engineering. In *Proc. Annual Modeling and Simulation Conference (ANNSIM)*, pages 1–12. IEEE, 2021. https://doi.org/10.23919/ANNSIM52504.2021.9552135.
23. Jörg Christian Kirchhof, Judith Michael, Bernhard Rumpe, Simon Varga, and Andreas Wortmann. Model-driven digital twin construction: Synthesizing the integration of cyber-physical systems with their information systems. In *Proc. ACM/IEEE 23rd Int. Conf. on Model Driven Engineering Languages and Systems (MODELS)*, pages 90–101. ACM, 2020. https://doi.org/10.1145/3365438.3410941.
24. Jérôme Hugues, Anton Hristozov, John Hudak, and Joe Yankel. TwinOps: DevOps meets model-based engineering and digital twins for the engineering of CPS. In *Proc. 23rd ACM/IEEE Int. Conf. on Model Driven Engineering Languages and Systems: Companion Proceedings (MODELS-C)*, pages 94:1–94:5. ACM, 2020. https://doi.org/10.1145/3417990.3421446.
25. Krzysztof Czarnecki, J. Nathan Foster, Zhenjiang Hu, Ralf Lämmel, Andy Schürr, and James F. Terwilliger. Bidirectional transformations: A cross-discipline perspective. In *Theory and Practice of Model Transformations (ICMT 2009)*, volume 5563 of *LNCS*, pages 260–283. Springer, 2009. https://doi.org/10.1007/978-3-642-02408-5_19.
26. Perdita Stevens. Bidirectional model transformations in QVT: semantic issues and open questions. *Software and Systems Modeling*, 9(1):7–20, 2010. https://doi.org/10.1007/s10270-008-0109-9.
27. Gordon Blair, Nelly Bencomo, and Robert B. France. Models@run.time. *IEEE Computer*, 42(10):22–27, 2009. https://doi.org/10.1109/MC.2009.326.
28. Nelly Bencomo, Sebastian Götz, and Hui Song. Models@run.time: a guided tour of the state of the art and research challenges. *Software and Systems Modeling*, 18(5):3049–3082, 2019. https://doi.org/10.1007/s10270-018-00712-x.
29. Katerina Goseva-Popstojanova and Kishor S. Trivedi. Architecture-based approach to reliability assessment of software systems. *Performance Evaluation*, 45(2–3):179–204, 2001. https://doi.org/10.1016/S0166-5316(01)00034-7.
30. Julien Delange and Peter Feiler. Architecture fault modeling with the AADL Error-Model Annex. In *Proc. 40th EUROMICRO Conf. on Software Engineering and Advanced Applications (SEAA)*, pages 361–368, 2014. https://doi.org/10.1109/SEAA.2014.20.
31. Object Management Group. UML profile for MARTE: Modeling and analysis of real-time embedded systems, version 1.2. Technical Report formal/19-04-01, Object Management Group, 2019.
32. Steffen Becker, Heiko Koziolek, and Ralf Reussner. The Palladio component model for model-driven performance prediction. *Journal of Systems and Software*, 82(1):3–22, 2009. https://doi.org/10.1016/j.jss.2008.03.066.
33. Christoph Rathfelder, Benjamin Klatt, Kai Sachs, and Samuel Kounev. Modeling event-based communication in component-based software architectures for performance predictions. *Software and Systems Modeling*, 13(4):1291–1317, 2014. https://doi.org/10.1007/s10270-013-0316-x.
34. Christopher S. Timperley, Tobias Dürschmid, Bradley Schmerl, David Garlan, and Claire Le Goues. ROSDiscover: Statically detecting run-time architecture misconfigurations in robotics systems. In *2022 IEEE 19th International Conference on Software Architecture (ICSA)*, pages 112–123, 2022. https://doi.org/10.1109/ICSA53651.2022.00019.
35. André Santos, Alcino Cunha, and Nuno Macedo. The high-assurance ROS framework. In *Proc. IEEE/ACM 3rd Int. Workshop on Robotics Software Engineering (RoSE)*. IEEE, 2021. https://doi.org/10.1109/RoSE52553.2021.00013.
36. Jürgen Walter, Christian Stier, Heiko Koziolek, and Samuel Kounev. An expandable extraction framework for architectural performance models. In *Companion Proc. 8th ACM/SPEC International Conference on Performance Engineering (ICPE)*, pages 165–170. ACM, 2017. https://doi.org/10.1145/3053600.3053634.
37. Manar Mazkatli, Martin Armbruster, David Monschein, Robert Heinrich, and Anne Koziolek. Continuous integration of architectural performance models with parametric dependencies – the CIPM approach. *Automated Software Engineering*, 32(2):54, 2025. https://doi.org/10.1007/s10515-025-00521-9.
38. Bob Lantz, Brandon Heller, and Nick McKeown. A network in a laptop: rapid prototyping for software-defined networks. In *Proc. ACM SIGCOMM Workshop on Hot Topics in Networks (HotNets 2010)*. ACM, 2010. https://doi.org/10.1145/1868447.1868466.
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
