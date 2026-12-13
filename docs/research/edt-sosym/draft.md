# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Containerised Counterpart

---

**Authors:** Ibrahim Onuralp Yigit and Feza Buzluca  
**Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins*  
*KaTeX-safe Markdown mirror generated directly from `latex/sections/*.tex` (23-page manuscript, 4 figures, 11 tables, 57 references).*

## Abstract

Distributed publish–subscribe systems, such as Object Management Group (OMG) Data Distribution Service (DDS) and Message Queuing Telemetry Transport (MQTT) deployments, exhibit non-local failure cascades that appear only at runtime. We present a model-driven method for a pre-deployment architectural digital twin prototype built around one typed graph metamodel with import-time structural and semantic checks. One model feeds four failure and change simulators via a structural view, derives a dependency view through seven formalised rules, and compiles into a containerised counterpart running on Cyclone DDS or native Eclipse Mosquitto MQTT. A system-to-model calibrator fits discrete-event parameters from shared traces and abstains when identifying signal is absent. Because the counterpart is model-generated, we separate independent from shared mechanisms upfront and count only independent agreement as fidelity evidence. In a blinded replication over 13 full-rate DDS topologies, full station models lowered median-latency error on 11 systems (36% to 23%); a five-arm ablation and brokerless control showed, however, that emulated broker relays drove 97% of that gain via shared-plan service times. Native Mosquitto removed relay bias, exposed standby-failover and replica split-brain divergences, and lowered error via queueing-inverted transit calibration. Partitions exposed DDS rediscovery and MQTT reconnect lags, while open-loop crash rankings matched closed-form baselines. Blinded calibration reduced error across all 14 perturbed topologies, nominal-relative drift restored 25% latency tolerances, and three independently written DDS and MQTT applications confirmed exact selective crash stalls.

**Keywords:** Digital twin engineering; Model-driven engineering; Multi-view modelling; Publish–subscribe middleware; Simulation fidelity; Calibration

## Introduction

Publish–subscribe middleware such as Object Management Group (OMG) Data Distribution Service (DDS) [1], Robot Operating System 2 (ROS 2) [2], Apache Kafka [3] and Message Queuing Telemetry Transport (MQTT) [4] underpins safety- and mission-critical systems in air traffic management (ATM), autonomous driving and industrial control. Decoupling producers from consumers in space, time and synchronisation eases system evolution [5], yet hides non-local failure cascades that surface only at runtime. Because continuous delivery rarely keeps a full staging environment per change [6], engineers often evaluate architectural risk without executable evidence. Digital twins promise to couple a virtual model with a physical counterpart [7, 8], but recent mapping studies report three persistent shortfalls: digital-twin engineering remains ad hoc [9, 10], model–system synchronisation is rarely formalised [11, 12], and fidelity is seldom bounded [13, 14].

**Problem and scope.** We address these shortfalls with a model-driven method for a *pre-deployment architectural digital twin prototype* (DTP) in the open-source Software-as-a-Graph (SaG ) framework [15]. In Grieves & Vickers [7]'s taxonomy, a DTP precedes any deployed physical asset. Here, the physical role is played by a containerised emulation compiled from one metamodel onto two middleware back-ends—Docker with Cyclone DDS 11.0.1 (peer-to-peer or relay-emulated) and native Eclipse Mosquitto 2.0.21 MQTT 5.0 for brokered topologies—complemented by three independently written applications: two brokerless Cyclone DDS robotics deployments and one seven-container native Mosquitto Internet of Things (IoT) mesh (§6.3). On Kritzinger et al. [16]'s ladder, the built system reaches a *batch digital-shadow* level against its emulated counterpart; live actuation on a deployed instance remains designed only (§3.2, §7.2).

**Contributions.** The paper makes four contributions:

- **C1: Formalised multi-view graph metamodel (§3).** One typed graph with import-time structural and static semantic checks produces a raw structural view ($G_{\mathrm{struct}}$) for four simulators and a derived dependency view ($G_{\mathrm{an}}$) governed by seven formalised graph-pattern rules and executable parity tests.
- **C2: Model-to-system (M2S) generator (§4.1).** A deterministic compiler turns architecture, Quality-of-Service (QoS) contracts and unified fault specifications into a containerised emulation with trace links by construction and four tested correctness properties.
- **C3: System-to-model (S2M) calibration and nominal-relative drift (§4.2).** A statistical calibrator maps a shared trace schema back to discrete-event parameters under a tolerance-based consistency relation, abstains when identifying signal is absent, and monitors latency regressions relative to nominal observed baselines to bypass constant simulator bias.
- **C4: Independence-bounded validation (§5).** Before trace comparison, we classify counterpart mechanisms as independent of or shared with the model and benchmark crash rankings against closed-form baselines, separating independent fidelity from shared-construction consistency and parameter recovery across registered studies, blinded replications, causal ablations, brokerless DDS and native MQTT controls, and three standalone applications.

**Research questions and organisation.** Section 6 answers four research questions: **RQ1 (Consistency):** how effectively formalised checks and automated tests preserve semantic consistency across twin artefacts; **RQ2 (Calibration and drift):** which simulator parameters are identifiable from traces, how well calibration recovers perturbations, and how sensitive nominal-relative drift detection is; **RQ3 (Fidelity and divergence):** where queue-flow simulation agrees with independent middleware and operating-system behaviour, and where it diverges; and **RQ4 (Cost):** what computational cost each twin service incurs across delivery stages.

The paper proceeds from related work (§2) to the metamodel and twin services (§3), M2S generation and S2M calibration (§4), fidelity design (§5), evaluation (§6), discussion and threats to validity (§7), and conclusions (§8). The dependency rules extend a subset in Yigit & Buzluca [17]; a companion manuscript under review uses the simulators as ranking oracles without sharing results. Full tables, protocol audits and reproduction scripts appear in Online Resource 1 (Tables S1–S27) and [15].

## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] distinguish three digital-twin forms: the digital twin *prototype* (DTP) built prior to physical deployment, the deployed *instance* (DTI) and the *aggregate* (DTA). Along a complementary axis, Kritzinger et al. [16] classify integration by data-flow automation, from *digital model* (manual exchange) through *digital shadow* (automated observation) to *digital twin* (automated actuation). Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [18] all stress that twin engineering requires a distinct counterpart and explicitly bounded fidelity.

Model-driven engineering (MDE) coordinates software artefacts via metamodels and transformations [19]. Surveys of MDE for digital twins highlight four open challenges: multi-view consistency, formalised synchronisation, uncertainty handling and quantified fidelity [9–12, 20, 21]. Existing MDE-for-DT approaches—including MontiArc/UML/P synthesis [22, 23], TwinOps [24], the incubator reference study [25], Asset Administration Shell (AAS) studies [26] and DarTwin [27]—typically attach to deployed cyber-physical systems (CPS), alongside work on coupled co-simulation [28] and uncertainty-aware modelling [29, 30]. Because no physical system exists yet in our pre-deployment setting, MDE must synthesise both the analysis views and an executable counterpart. Unlike classical bidirectional transformation (BX) lenses [31, 32], our M2S compiler and S2M calibrator are deliberately asymmetric: M2S compiles $\mathcal{G}$ one-way into containers and chaos actions without mutating topology from traces, while S2M estimates simulator parameters under a tolerance-based consistency relation (§4).

### Architectural dependability, DDS/ROS 2 timing and calibration

Unlike *models@run.time* frameworks targeting online adaptation [33, 34], our prototype supports offline verification and batch calibration. Classical dependability and performance formalisms span reliability prediction [35], Architecture Analysis and Design Language Error Model Annex v2 (AADL EMV2) [36], Unified Modeling Language Modeling and Analysis of Real-Time and Embedded systems (UML MARTE) [37], Palladio [38] and static ROS extractors such as ROSDiscover [39] and HAROS [40]. Closest to our domain, Rathfelder et al. [41] extend Palladio for event-based publish–subscribe performance prediction without compiling a middleware counterpart or validating live DDS faults.

Real-time studies of ROS 2 and OMG DDS [1, 2] attribute end-to-end latency to executor scheduling, WaitSet polling, serialisation and transport overhead, ranging from QoS benchmarks [42, 43] to analytical response-time bounds on fixed chains [44, 45]. Our discrete-event simulator ($I_{\mathrm{dyn}}$) instead predicts system-wide delivery loss, fault cascades and median/tail latencies across full topologies, while our evaluation quantifies where DDS and operating-system transport floors, peer rediscovery and reliable retransmission diverge (§6.3). On calibration, Walter et al. [46] extract performance models from operational logs and Continuous Integration of Performance Models (CIPM) [47] updates Palladio models continuously from production traces; because our counterpart is model-generated, S2M adds explicit identifiability abstention (§4.2) and guards against circular fidelity claims (§5.1).

### Emulation, fault injection and simulation fidelity

Container testbeds such as Mininet [48] and Containernet [49] emulate networks on one host, while chaos engineering [50] and Filibuster [51] inject faults into deployed services. Our M2S compiler links these traditions by generating both containers and timed chaos actions from one typed graph and fault vocabulary. For fidelity, Muñoz et al. [52] assess physical–digital similarity via behavioural trace alignments. Guided by simulation verification and validation [53, 54], we take a complementary path: we separate independent from shared mechanisms upfront, benchmark crash rankings against closed-form baselines, and report residual divergence descriptively rather than fitting a Bayesian discrepancy surface [55]. Table 1 compares representative approaches across six pre-deployment DTP capabilities.

**Table 1.** Scope comparison with representative related work. *Views*: derived views with checked consistency; *M2S*: generated middleware counterpart; *Faults*: unified fault vocabulary; *S2M+Id*: calibration with identifiability limits; *Fidelity*: separates independent from shared agreement; *Deployed*: integration with an existing production/physical system. $\bullet$ supported; $\circ$ partial; – not addressed

| Approach | Primary focus | Views | M2S | Faults | S2M+Id | Fidelity | Deployed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPS MDE-DT & AAS [22–24, 26, 27] | Model-driven DT synthesis, AAS, TwinOps & evolution | $\circ$ | – | – | – | – | $\bullet$ |
| DT fidelity & uncertainty [10, 20, 30, 52] | Trace-alignment fidelity, uncertainty & MDE roadmaps | $\circ$ | – | – | $\circ$ | $\circ$ | $\circ$ |
| Co-sim & CPS testing [28, 29] | Coupled simulation & uncertainty testing | $\circ$ | – | $\circ$ | – | $\circ$ | $\circ$ |
| Palladio events / CIPM [38, 41, 47] | Pub–sub performance & continuous calibration | $\circ$ | – | – | $\circ$<sup>a</sup> | – | $\bullet$ |
| AADL EMV2 [36] | Architecture-level fault & error modelling | $\circ$ | – | $\circ$ | – | – | $\circ$ |
| ROS 2 timing [44, 45] | Analytical response-time bounds on chains | – | – | – | – | $\circ$ | $\bullet$ |
| ROSDiscover / HAROS [39, 40] | Static recovery & checking of ROS models | $\circ$ | – | – | – | – | $\bullet$ |
| Containernet / Filibuster [49, 51] | Container emulation; microservice fault injection | – | $\bullet$ | $\circ$ | – | – | $\bullet$ |
| **This work (SaG )** | **Pre-deployment architectural DTP for pub–sub** | $\bullet$ | $\bullet$ | $\circ$<sup>b</sup> | $\bullet$ | $\circ$<sup>c</sup> | $\circ$<sup>d</sup> |

*<sup>a</sup>No identifiability bounds. <sup>b</sup>Unsupported faults logged as caveats. <sup>c</sup>Single-host emulation (DDS + MQTT) + three standalone apps. <sup>d</sup>Production multi-host DTI integration designed only (§7.2).*

## Metamodel and Twin Architecture

Figure 1 shows the artefacts and transformations centred on one architecture model $\mathcal{G}$. Guided by publish–subscribe dependability [5, 41] and MDE-for-DT challenges [10–12], the prototype enforces five invariants: one well-formed model feeds every view, simulator and generated artefact; derived dependencies ($G_{\mathrm{an}}$) are parity-checked across implementations while failure simulators read only raw relations ($G_{\mathrm{struct}}$); $\mathcal{G}$ compiles into a containerised emulation driven by one fault vocabulary; calibration abstains whenever traces lack identifying signal; and advisory fidelity reports never mutate $\mathcal{G}$ silently. Because compiling the counterpart from $\mathcal{G}$ risks circularity, mechanism independence is bounded upfront (§5.1) and calibration always uses disjoint fitting and evaluation traces (§5.2).

As a running example, consider a four-container robotics pipeline (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`) across four hosts. Each service is an `Application` running on a `Node` and exchanging messages through `Topic` vertices; from these raw relations, the twin derives end-to-end dependencies, simulates faults and compiles runnable Cyclone DDS containers.

![Figure 1](figures/fig1_architecture.png)

**Figure 1.** Artefacts and transformations of the architectural digital twin prototype. Left: emulated counterpart (dashed); right: virtual side. Double border: single model; thick border: services. Calibration and fidelity comparison involve only $I_{\mathrm{dyn}}$

### Multi-view metamodel, well-formedness and derivation rules

> **Definition 1 (Architecture model).** An architecture model is a typed attributed graph $\mathcal{G} = (V, E, \tau_V, \tau_E, \alpha_V, \alpha_E, w_V, w_E)$ with vertex types $\tau_V : V \to \mathcal{T}_V = \{\mathsf{Application}, \mathsf{Library}, \mathsf{Topic}, \mathsf{Broker}, \mathsf{Node}, \mathsf{NetworkDevice}\}$; edges $E \subseteq V \times V \times \mathcal{T}_E$ partitioned into raw structural edges $E_s$ over $\mathcal{T}_s = \{\text{PUBLISHES\_TO}, \text{SUBSCRIBES\_TO}, \text{ROUTES}, \text{RUNS\_ON}, \text{CONNECTS\_TO}, \text{USES}\}$ and derived `depends_on` edges $E_d$; typed attribute maps $\alpha_V, \alpha_E$ (QoS, rates, host capacities, trigger policies and code metrics; Online Resource 1, Table S1); and normalised criticality weights $w_V, w_E \in [w_{\min}, 1]$ ($w_{\min} = 0.01$) keeping products and harmonic means well defined.

Figure 2 shows the abstract syntax of $\mathcal{G}$. Both graph loaders enforce three well-formedness predicates on $G_{\mathrm{struct}} = (V, E_s)$ at import time:

- **WF1 (Structural typing):** Every vertex lies in $\mathcal{T}_V$, and every structural edge $(u, v, \tau) \in E_s$ carries $\tau \in \mathcal{T}_s$ (rejecting unknown labels and stray `depends_on` arcs) with endpoints matching $(\tau_V(u), \tau_V(v)) \in \mathrm{Sig}(\tau)$ in Fig. 2.
- **WF2 (Identity):** Every vertex has a non-empty identifier ($\mathrm{id}(v) \ne \varepsilon$), and every edge endpoint resolves to $V$.
- **WF3 (Static semantics):** The library graph $(V, E_{\text{USES}})$ is a directed acyclic graph (DAG), every trigger policy parses under $\{\text{periodic}, \text{any\_of}, \text{all\_of}, \text{k\_of\_n:}K\}$ ($K \ge 1$), and every topic $t$ satisfies $\mathrm{freq}(t) \ge 0$ and $\mathrm{deadline}(t) \ge 0$.

Hosting cardinalities are deliberate: `Library` vertices carry no `runs_on` edge, mapping an `Application` or `Broker` to $k > 1$ hosts models active/warm-standby replication (lowest host ID active), and unhosted applications receive a logical host during plan resolution.

![Figure 2](figures/fig2_metamodel.png)

**Figure 2.** Abstract syntax of $\mathcal{G}$. Solid boxes: concrete types; dashed boxes: abstract groupings for WF1; arrows: structural edges in $E_s$ with many-to-many (`*') multiplicities (`connects_to` undirected). Elements carry weights in $[w_{\min}, 1]$

**Criticality weights and derivation rules.** Weights $w_V, w_E \in [0.01, 1]$ represent normalised *dependency criticality* rather than failure probabilities. Each topic $t$ combines QoS policies $q(t) \in [0, 1]$ (reliability, durability, priority, deadline), normalised payload $\tilde{s}(t) = \min(1, \log_2(1 + \mathrm{bytes})/20)$ against a 1 MiB envelope, and normalised rate $\tilde{f}(t) = \min(1, \log_{10}(1 + \mathrm{Hz})/3)$ against 1 kHz:

$$
w(t) = \mathrm{clamp}_{[0.01,1]}\!\big(\beta\,q(t) + \alpha\,\tilde{s}(t) + \psi\,\tilde{f}(t)\big), \qquad (\beta, \alpha, \psi) = (0.75, 0.15, 0.10).
$$

Incident publish, subscribe and route edges inherit $w(t)$. Across all 375 corpus topics, varying $(\beta, \alpha, \psi)$ from QoS-only $(1,0,0)$ to $(1/3,1/3,1/3)$ preserves topic rankings at Spearman $\rho \in [0.85, 0.97]$.

From $G_{\mathrm{struct}}$, the analysis view $G_{\mathrm{an}}(\ell)$ projects derived `depends_on` edges onto a layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$ via seven graph-pattern rules (Table 2; Rules 1–5 extend Yigit & Buzluca [17]). Rules 1–2 apply noisy-OR across parallel mediating topics while capping transitive `uses` chains at three hops ($U^{\le 3}$); Rules 3, 4 and 7 lift dependencies onto hosts and $(h_1, h_2)$-vertex separators in `connects_to` using worst-case maxima; Rule 5 uses the harmonic mean to damp low-criticality library coupling; and Rule 6 links co-hosted brokers symmetrically for shared host fate, leaving workload interference and replica failover to dynamic simulation.

**Table 2.** The seven `depends_on` derivation rules as graph patterns. $\xrightarrow{U^{\le 3}}$: up to three `uses` hops; $T_{uv}$: topics mediating $(u,v)$; $D_{xy}$: lower-level dependencies lifted to $(x,y)$

| Rule | Premise | Derived edge | Weight |
| --- | --- | --- | --- |
| 1 | $s \xrightarrow{U^{\le 3}} s' \xrightarrow{\text{SUB}} t \xleftarrow{\text{PUB}} p' \xleftarrow{U^{\le 3}} p$, $s \ne p$ | $s \to p$ | $1 - \prod_{t \in T_{sp}} (1 - w(t))$ |
| 2 | $a \xrightarrow{\text{PUB} \mid \text{SUB}} t \xleftarrow{\text{ROUTES}} b$ | $a \to b$ | $1 - \prod_{t \in T_{ab}} (1 - w(t))$ |
| 3 | $h_1 \xleftarrow{\text{RUNS\_ON}} a \to x \xrightarrow{\text{RUNS\_ON}} h_2$ (by Rule 1 or 2), $h_1 \ne h_2$ | $h_1 \to h_2$ | $\max_{d \in D_{h_1 h_2}} w_E(d)$ |
| 4 | $h \xleftarrow{\text{RUNS\_ON}} a \to b$ (by Rule 2) | $h \to b$ | $\max_{d \in D_{hb}} w_E(d)$ |
| 5 | $c \xrightarrow{\text{USES}} l$ | $c \to l$ | $2 w(c) w(l) / (w(c) + w(l))$ |
| 6 | $b_1 \xrightarrow{\text{RUNS\_ON}} h \xleftarrow{\text{RUNS\_ON}} b_2$, $b_1 \ne b_2$ | $b_1 \to b_2$, $b_2 \to b_1$ | $\max_h w(h)$ |
| 7 | $h_1 \to h_2$ (Rule 3), $h_1$–$h_2$ connected in `connects_to`, $d$ separates $(h_1, h_2)$ | $h_1 \to d$ | $\max_{h_2} w_E(h_1, h_2)$ |

### Twin services, failure simulators and maturity

Over $G_{\mathrm{struct}}$ and $G_{\mathrm{an}}$, the twin supports four services: what-if failure and change analysis across four simulators reading $G_{\mathrm{struct}}$ alongside closed-form baselines ($\mathbf{R}$, $\mathbf{R}_{\mathrm{infra}}$); host-crash placement verification; advisory change gating in continuous integration (CI), blocking only on structural defects; and hybrid two-tier verification (`hybrid-verify`), which calibrates $I_{\mathrm{dyn}}$, screens all candidate faults in simulation, and probes shortlisted top-$K$, disagreement and control targets on Docker. Table 3 summarises the views, simulators and baselines; built on SimPy [56], $I_{\mathrm{dyn}}$ models publication schedules, broker relays, host CPU pools, bounded queues, DDS QoS and timed faults (opt-in extensions in Online Resource 1, §S1).

**Table 3.** Quick reference to the twin's views, simulators and closed-form baselines

| Symbol | Kind | Role and modelling abstraction | Reads |
| --- | --- | --- | --- |
| $G_{\mathrm{struct}}$ | Structural view | Raw vertices and structural edges ($E_s$) after WF1–WF3 validation | $\mathcal{G}$ |
| $G_{\mathrm{an}}(\ell)$ | Analysis view | Derived `depends_on` edges on layer $\ell$ via Rules 1–7 (Table 2) | $G_{\mathrm{struct}}$ |
| $I^*$ | Graph simulator | Wave-based publish–subscribe breadth-first search (BFS) failure cascades | $G_{\mathrm{struct}}$ |
| $I_{\mathrm{comp}}$ | Graph simulator | Multi-layer physical, logical, network and library failure propagation | $G_{\mathrm{struct}}$ |
| $I_M$ | Graph simulator | Development-time change ripple over transposed Rules 1–7 dependencies | $G_{\mathrm{struct}}$ |
| $I_{\mathrm{dyn}}$ | Queue-flow sim. | Discrete-event SimPy simulator emitting message-level traces | $G_{\mathrm{struct}}$ |
| $\mathbf{R}, \mathbf{R}_{\mathrm{infra}}$ | Closed-form ref. | Static rate-weighted readership and crash-loss baselines (Eq. (2)) | Plan $\mathcal{P}$ |

**Dynamic impact and closed-form references.** For a fault $v$ injected at $t_f$ after warm-up $t_w$ over horizon $T$, $I_{\mathrm{dyn}}$ scores the drop in the fraction of expected messages delivered on time to surviving readers:

$$
I_{\mathrm{dyn}}(v) = \frac{D_{\mathrm{pre}}}{E_{\mathrm{pre}}} - \frac{D_{\mathrm{post}}}{E_{\mathrm{post}}}, \tag{1}
$$

where $D_w$ and $E_w$ count in-deadline and expected deliveries in $[t_w, t_f)$ and $[t_f, T]$, retaining scaled pre-fault demand of failed publishers in $E_{\mathrm{post}}$. To separate queueing dynamics from static topology arithmetic (§6.3), we pair $I_{\mathrm{dyn}}$ with two closed-form references computed solely from the deployment plan: publisher readership $\mathbf{R}(a)$ and infrastructure crash loss $\mathbf{R}_{\mathrm{infra}}(x)$ when removing failed set $F(x)$ kills all routing brokers or a share of publishers:

$$
\begin{aligned}
\mathbf{R}(a) &= \sum_{t \in \mathrm{pub}(a)} \frac{r_t}{|\mathrm{pub}(t)|}\,|\mathrm{sub}(t)\setminus\{a\}|, \qquad
  \mathbf{R}_{\mathrm{infra}}(x) = \frac{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)| \cdot \ell_t(F(x))}{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)|}, \\
  \ell_t(F) &= \begin{cases} 1 & \text{if } \mathrm{routers}(t)\neq\emptyset \wedge \mathrm{routers}(t)\subseteq F, \\ |\mathrm{pub}(t)\cap F|/|\mathrm{pub}(t)| & \text{otherwise,} \end{cases}
\end{aligned} \tag{2}
$$

where $r_t$ is topic $t$'s rate, $\mathrm{pub}(\cdot)$ and $\mathrm{sub}(\cdot)$ are its publisher and subscriber sets, $\mathrm{routers}(t)$ are its routing brokers, and $S_{\mathrm{infra}}(x) = \{a \in F(x)\setminus\{x\} : \mathrm{pub}(a)\neq\emptyset\}$ is the structural stall set.

**Validation scope and maturity.** Trace-level fidelity assessment (§5–§6) focuses on $I_{\mathrm{dyn}}$, the sole simulator emitting message-level traces; §6.3 also benchmarks $G_{\mathrm{an}}$, $I^*$ and $I_{\mathrm{comp}}$ on crash rankings, while RQ1 and RQ4 span all four simulators. On Kritzinger et al. [16]'s ladder, the built system covers the digital model, the generated DTP counterpart (automated M2S) and a batch emulated digital shadow (automated S2M calibration, fidelity reporting and batch drift on engineer-triggered runs); live production DTI integration remains designed only (§7.2).

## Round-Trip Engineering: M2S Generation and S2M Calibration

Our M2S compiler and S2M calibrator are deliberately asymmetric: M2S translates $\mathcal{G}$ one-way into a containerised counterpart, whereas S2M estimates parameters $\hat\theta$ for $I_{\mathrm{dyn}}$ from traces without rewriting $\mathcal{G}$. Because neither stage forms a classical bidirectional lens [31, 32], we claim no BX round-trip laws, checking four executable correctness properties on M2S and a tolerance-based consistency relation with explicit identifiability limits on S2M.

### Model to system (M2S): generating the emulated counterpart

M2S executes a deterministic compilation $\mathcal{M}: (\mathcal{G}, \mathcal{F}) \mapsto (\mathcal{P}, \mathcal{C}, \mathcal{A})$. Given a well-formed graph $\mathcal{G}$, a fault list $\mathcal{F}$ and a transport mode (`dds`, `mqtt` or `auto`, choosing MQTT whenever `Broker` vertices exist and DDS otherwise), it emits a deployment plan $\mathcal{P}$ (`deployment.json`), a Docker bundle $\mathcal{C}$ (one container per modelled host on a shared bridge running Cyclone DDS 11.0.1 or Eclipse Mosquitto 2.0.21 with `paho-mqtt` 2.1.0), and timed chaos actions plus caveats $\mathcal{A}$ (Table 4; Online Resource 1, Tables S2–S3).

Compilation has three stages. Plan resolution first computes topic rates, QoS, broker routes, replicas, trigger policies and mean service times (sized to utilisation $u = 0.65$) once into $\mathcal{P}$ via the simulators' own resolvers. Middleware mapping then instantiates the containers. Under `dds`, QoS attributes map to Cyclone DDS policies with a 1 s `AUTOMATIC` liveliness lease; because DDS is natively brokerless, topologies declaring `Broker` vertices compile them into partition-bridging relays (`BrokerRelay`, 1 s failover) while brokerless topologies run peer-to-peer (§6.3). Each relay worker sleeps for an exponential draw matching the plan's broker `service_mean_s` before republishing (even in CPU-bound mode), mixing a shared-plan sleep with one real DDS hop. Under `mqtt`, each resident `Broker` spawns an unmodified native `mosquitto` C daemon inside its host container (port $1883 + i$), preserving Rule 6 shared host fate while removing synthetic relay sleeps; DDS policies without MQTT wire equivalents emit caveats (Table 4). Multi-hosted applications run lowest-ID active and 1 s warm-standby replicas, and timing stubs (publisher threads, a bounded-queue priority worker, and a WaitSet poller or MQTT 5.0 loop avoiding Python Global Interpreter Lock (GIL) stalls) support sleep and CPU-capped SHA-256 burn modes (§6.3).

Packaging finally emits $\mathcal{C}$ and compiles $\mathcal{F}$ into timed chaos actions, recording unsupported modes as machine-readable `caveats`. Carrying modelled element IDs into containers, topics and traces establishes trace links by construction [11, 12]. Forty-four automated tests (34 DDS, 10 MQTT; Online Resource 1, Table S6) verify four executable properties: **P1** (plan preservation matching simulator resolution), **P2** (data-only QoS mapping per Table 4), **P3** (fault targeting and caveat emission), and **P4** (in-process stub parity for stall sets and DDS-status counters without Docker).

**Table 4.** Summary of M2S mappings from $\mathcal{G}$ and `FaultSpec` to Cyclone DDS 11.0.1, Eclipse Mosquitto 2.0.21 (MQTT 5.0) and Docker chaos actions (Online Resource 1, Tables S2–S3, S26)

| Layer | Model / Fault Construct | Counterpart Realisation |
| --- | --- | --- |
| QoS | `reliability`, `durability`, `history_depth` | `Reliable` (100 ms max blocking) / `BestEffort`; `Volatile`–`Persistent`; `KeepLast`($d$, default 100) |
| QoS | `deadline`, `transport_priority`, liveliness | `Deadline` (when declared); `TransportPriority` (0–3); plan-wide `Liveliness.Automatic`(1 s) |
| Topology | Broker, replica, workload mode | DDS: ingress/egress relay sleeping for plan `service_mean_s` (omitted if brokerless); MQTT: native `mosquitto` C daemon per broker ($1883+i$, QoS 0/1, `retain`, `MessageExpiryInterval`, keepalive $\ge 2$ s); warm-standby replicas (1 s); `sleep` or CPU-capped `cpu` app burn |
| Faults | Host crash / transient / freeze / slowdown | `docker kill` (and `start`); `docker pause`/`unpause`; resident slowdown control files |
| Faults | App/broker faults; link flap / switch crash | Polled control files (0.1 s; `SIGKILL`/`SIGSTOP` on native `mosquitto` PIDs); `tc` ingress drops over disconnected `connects_to` pairs |
| Caveats | Unsupported faults & MQTT QoS gaps | Buffer leak, redelivery storm, host omission, native-broker slowdown/omission/babbling, and MQTT QoS approximations logged as machine-readable `caveats` |

### System to model (S2M): telemetry, calibration and identifiability

Both $I_{\mathrm{dyn}}$ and the counterpart emit one OpenTelemetry-shaped JSON Lines (JSONL) schema with eight event kinds (`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`, `health`; Online Resource 1, §S3), eliminating dual-parser drift. From post-warm-up traces, S2M fits six parameter groups into $\hat\theta$: outage-robust topic rates ($\le 3\%$ median error on synthetic ATM), service-time means and coefficients of variation (CV, $\le 1\%$ on ATM), workload burstiness (periodic, Poisson or two-state Markov-modulated Poisson process (MMPP)), observable trigger policies (*periodic*, *any-of*, *all-of*, `k_of_n:$K$`, 100% on ATM under discriminating outages), post-partition rediscovery lag (`rediscovery_delay_s`) and exponential moving average (EMA) blending across updates.

S2M explicitly abstains when traces lack identifying signal: staleness windows, periodic burstiness, fault-free trigger policies, fault-free rediscovery lag and internal service times of black-box brokers (which emit no `forward` events) remain abstained by default. For black-box MQTT brokers, an opt-in estimator reads client-observed publish-to-receive transit sojourn $\bar{W}_b$ (`transit_ms`, before subscriber queueing) and applies single-server Markovian (M/M/1) inversion $S_b = \min\big(\bar{W}_b / (1 + \lambda_b \bar{W}_b),\, 0.80/\lambda_b\big)$ over calibrated arrival rate $\lambda_b$, keeping $\rho_b < 1$ where naive substitution $S_b \leftarrow \bar{W}_b$ causes queue blow-up (§6.3).

**Tolerance-based consistency and drift detection.** Agreement between simulated trace $\sigma(\mathcal{G}, \theta)$ and observed trace $\tau$ is checked on four steady-state metrics—topic rate, delivery rate, median latency (p50) and 95th-percentile latency (p95)—plus deadline-miss share. Letting $s_m(\sigma,\tau;\varepsilon_m) = |\mathcal{E}_m|^{-1}\sum_{k\in\mathcal{E}_m}\mathbb{I}[|s_k-o_k|/|o_k|\le\varepsilon_m]$ be the share of entities within relative tolerance $\varepsilon_m$ (0 when $s_k=o_k=0$, $\infty$ when $o_k=0<s_k$), consistency requires at least 80% entity pass per metric and bounded deadline-miss difference:

$$
\mathrm{Cons}(\theta, \tau; \varepsilon) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau; \varepsilon_m\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le \varepsilon_{\mathrm{miss}}, \tag{3}
$$

with defaults $\varepsilon^{\mathrm{def}} = (0.05, 0.10, 0.25, 0.35)$ and $\varepsilon_{\mathrm{miss}}^{\mathrm{def}} = 0.05$ (Online Resource 1, Table S4), always fitting $\hat\theta$ on $\tau_{\mathrm{cal}}$ and evaluating Eq. (3) on disjoint $\tau_{\mathrm{eval}}$.

Batch drift detection evaluates $\neg\mathrm{Cons}(\hat\theta, \tau_{\mathrm{new}}; \hat\varepsilon)$ separately for delivery and latency families. Because single-host transport offsets push raw simulator-versus-observation p50 errors past 25%, default tolerances fire on nominal baselines. A *noise-calibrated* detector (`calibrate_tolerances`) avoids false alarms by setting $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$ across three nominal runs (where $q_{0.85}$ is the 85th percentile of pooled per-entity errors, $N = 3|\mathcal{E}_m|$, or $N = 3$ for deadline-miss share), but widens p50 tolerances to 57–105% (§6.2). A *nominal-relative drift detector* (`detect_baseline_relative_drift`) removes simulator-bias inflation by replacing the simulator prediction $s_k$ with the per-entity median $\bar{o}_k$ of three nominal observed traces, cancelling any constant offset $\bar{o}_k - s_k$ and testing $\tau_{\mathrm{new}}$ directly against $\bar{o}_k$ under leave-one-out jitter tolerances floored at $\varepsilon^{\mathrm{def}}$. Equation (3) thus evaluates simulator-to-system fidelity, whereas nominal-relative drift monitors observation-to-nominal regressions to trigger re-calibration.

## Fidelity Assessment and Empirical Design

We assess fidelity across three trace dimensions (§5.1), bound mechanism independence upfront (§5.1), and evaluate $I_{\mathrm{dyn}}$ through registered studies, blinded replications, causal ablations, brokerless DDS and native MQTT controls, and three standalone applications (§5.2).

### Fidelity dimensions and independence analysis

Each advisory fidelity report pairs one simulated ($I_{\mathrm{dyn}}$) trace with one observed trace along three axes. Steady-state errors are judged by Eq. (3). Fault response applies Eq. (1) to counterpart traces to obtain observed impact $I_{\mathrm{obs}}(v)$ (reproducing engine $I_{\mathrm{dyn}}$ within $2\times 10^{-4}$ on simulated traces), scoring impact rankings by Spearman's $\rho$ (for $n \ge 5$ targets) and stalled publishers by Jaccard similarity $J$, marking a publisher stalled when silent for $\max(1\,\text{s}, 3/\hat r, 1.5\cdot\text{max pre-fault gap})$ until run end. Middleware status counts entities reporting non-zero DDS liveliness, deadline or sample-loss events, excluding unmodelled relays.

Because the counterpart is compiled from $\mathcal{G}$, reporting shared-configuration agreement as fidelity would be circular [53]. Table 5 separates independent from shared mechanisms prior to trace comparison; only the independent row counts as fidelity evidence, and every `hybrid-verify` report logs this scope bound. Steady-state latency is partially independent: under sleep stubs, shared plan parameters govern both application and broker-relay service times (§4.1), setting 85–99% of nominal latency scale, whereas Cyclone DDS transport, Linux bridge networking, Linux Completely Fair Scheduler (CFS) CPU sharing and queueing contention remain independent. Section 6.3 separates these effects via a five-arm ablation, a brokerless DDS control, single-core CPU-bound controls, P-core pinning and a near-zero service-time control.

**Table 5.** Independence analysis of the emulated counterpart. Only the independent row counts as fidelity evidence

| Counterpart part | Independent? | Consequence | Hypotheses / controls |
| --- | --- | --- | --- |
| DDS delivery, discovery and liveliness; native Mosquitto TCP forwarding, QoS 0/1 and reconnect; Linux bridge and CFS scheduling; elapsed time; kills and `tc` partitions | yes | what fidelity results can speak to | H2.1-rep (partial); brokerless, CPU & native MQTT controls; partitions; jitter in H2.3-rep |
| Topic rates, service times, broker relays, queue bounds, failover rule, placement | no (same plan) | not independent fidelity evidence | H2.2a/b, H2.3-rep, H1; baseline scale & broker hops of H2.1 |
| Trigger policies and late-drop handling | no (shared config) | reactive stub agreement is circular | reactive stub runs (non-stub checked in §6.3) |
| Application logic | no (stubs) | excludes real business logic | all stub studies (non-stub apps in §6.3) |

### Registered studies, blinded replications and environment

Protocols were frozen in our public repository [15] (not an external registry) before simulator comparison (claim tables and amendments in Online Resource 1, §S4, Table S5). The analysis unit is the *scenario*; topic rates scale by $\kappa \le 1$ to stay within pilot host capacity $B_h = 3{,}033$ msg/s, and latency is compared only at full rate ($\kappa = 1$). Alongside closed-form $\mathbf{R}$, $\mathbf{R}_{\mathrm{infra}}$ (Eq. (2)) and static/graph tiers ($G_{\mathrm{an}}, I^*, I_{\mathrm{comp}}$), we test five nested arms: **S0** (published $I_{\mathrm{dyn}}$), **S1** (S0 + DDS deadline semantics), **S2$_{\mathrm{brokers}}$** (S1 + per-process random number generators (RNGs), warm-standby replicas and broker-relay stations), **S2** (S2$_{\mathrm{brokers}}$ + shared host-CPU pools) and **S3** (S2 calibrated on disjoint traces).

**Registered studies, deviations and blinded replications.** Study 1 ($n = 8$ full-rate scenarios) tested whether S2 outranks S0 on open-loop publisher crashes (**H1**) via a one-sided exact Wilcoxon test [57] ($\alpha = 0.05$, Hodges–Lehmann (HL) shift, Holm-corrected H2–H5). Study 2 ($n = 14$), designed after Study 1's outcomes were known, added one restored topology and five hand-curated open-source-software (OSS)-inspired topologies (one scaled to $\kappa = 0.74$ and excluded from latency) to test S2 vs. S0 on p50 latency (**H2.1**, $n = 13$), infrastructure crash ranking and stalls against 0.85 (**H2.2a/b**), perturbed calibration (**H2.3**) and publisher omissions (**H2.4**). During execution, Study 2 departed from its protocol in four ways—fixed run order, omitted validity checks and reruns, unblinded per-scenario analysis and unarchived traces—while overrunning its budget (853 runs / 18 h) and omitting three descriptive analyses (Online Resource 1, Table S12). Unreplicated Study 2 rows in Table 10 are therefore isolated as *deviated execution*.

To ground both positive hypotheses on uncompromised evidence, we re-executed them under strict two-phase blinding (zero simulator or analysis imports during collection, globally shuffled runs, automated validity checks with reruns, SHA-256 sealed trace archives and 5-seed aggregation): **H2.1-rep** ($n = 13$, 39/39 valid, 0 reruns), followed by the five-arm ablation, brokerless DDS control and 12-run single-core CPU control; and **H2.3-rep** ($n = 14$, 28/28 valid, 0 reruns) under $+50\%/-35\%$ rate shifts and $2\times$ service slowdowns.

**Environment and code-invariance audit.** All Docker runs executed on one Ubuntu Linux workstation (Intel Core i7-1370P, 14 physical cores / 20 logical CPUs, 30 GiB RAM) with Docker 29.1.3, Cyclone DDS 11.0.1 and Eclipse Mosquitto 2.0.21 (`paho-mqtt` 2.1.0; official `eclipse-mosquitto:2.0` for the standalone IoT mesh). Runs used sleep stubs without CPU caps except in P-core and single-core CPU controls. *Peak CPU p95* polls `docker stats` at 1 Hz over $[5\,\text{s}, T]$ (100% = one logical core), taking the maximum linear-interpolated 95th percentile across containers and repetitions. Study 1 applied an 80% CPU cap only in its pilot ramp for $B_h$; validity checks in Study 1 and H2.1-rep enforced container liveness and $\le 10\%$ rate error while logging CPU descriptively, keeping three 101–102% CPU topologies in H2.1-rep. Git worktree diffs between Study 2 (`0bbe06af`) and H2.1-rep (`b8143b02`) verified zero bytes changed in core execution files and bit-exact (0.000 ms) fault-free S0/S2 latencies (Online Resource 1, Tables S16–S22).

## Evaluation

Provenance tags mark evidence sources throughout this section: **[P]** prototype tests and runs, **[S1]** registered Study 1, **[S2]** deviated Study 2 (§5.2), **[S2-rep]** blinded replications H2.1-rep and H2.3-rep (Online Resource 1, Tables S16, S20), **[PH]** post-hoc analyses (Tables S11, S22–S24), and **[F]** Docker follow-ups, ablations, controls, native MQTT evaluations and standalone apps (Tables S13–S15, S17–S19, S21–S27). Our byte-reproducible corpus [15] spans four subject groups: a synthetic 74-component ATM model with its switch variant (`atm_two_tier`) and 5-member scale family (29–444 components); eleven generated domain topologies plus two excluded pilot systems; five hand-curated OSS-inspired topologies (Autoware, EdgeX, Home Assistant, Train-Ticket and cloud microservices; §7.3); and three independently authored DDS and MQTT applications (§6.3).

### RQ1: Consistency across twin artefacts [P]

Consistency is tested rather than formally proved. A suite of 145 automated tests (Online Resource 1, Table S6) verifies WF1–WF3 enforcement across all 25 committed scenario and network JSON models (20,207 structural edges, including malformed-graph and cyclic-`uses` rejection), rule-by-rule `depends_on` parity across simulator and repositories, substrate separation, byte-identical regeneration, M2S P1–P4 across DDS and MQTT (44 tests), `hybrid-verify` contracts, blinding guards and nominal-relative drift checks. These checks caught and pinned three silent defects: incomplete simulator re-derivation (covering only one of seven rules and silently zeroing $I_M$ scores), Rule 1 double counting of topics reachable both directly and via a library (shifting weights up to $\Delta w = 0.374$ on `av`), and an unrecognised `trigger_policy` schema key on the linear standalone DDS pipeline that defaulted `all_of` to `any_of` (causing a spurious $J = 0.50$ stall mismatch; §6.3).

### RQ2: Calibration identifiability, recovery and drift sensitivity

**Identifiability and blinded recovery [P, S1, S2, S2-rep].** On synthetic ATM, S2M recovers topic rates within 3%, service means and CVs within 1%, and observable trigger policies at 100%, while abstaining on staleness windows and periodic burstiness. Study 1's unperturbed runs already had zero delivery error on 7 of 8 scenarios (H5 not significant). Under misspecification ($+50\%/-35\%$ on 40% of topic rates, $2\times$ busiest-host service time), calibration on three Docker counterparts cut delivery error by 77–96% with monotonic three-window EMA convergence (Online Resource 1, Table S8). Superseding deviated H2.3 ($8.2\% \to 1.8\%$), blinded H2.3-rep (28/28 valid; Table S20) confirms that calibrated S3 lowers disjoint delivery error on all 14 topologies: 5-seed median error drops from 6.2% to 1.8% (HL $+0.078$, 95% confidence interval (CI) [$+0.021$, $+0.174$], $p = 0.00012$), while median p50 latency error drops from 0.360 to 0.284. Because these perturbations act on shared-plan parameters (Table 5), H2.3-rep validates S2M as a parameter-recovery round trip through real Cyclone DDS rather than independent fidelity.

**Raw versus nominal-relative drift detection [PH, F, P].** Table 6 compares three batch drift detectors. Single-host transport offsets push raw simulator-versus-observation p50 errors past 25%, causing declared defaults to trigger false positives (FPs) on 100% of nominal baselines (Table S11c). Our Study 1 cross-validation (CV) pool pairs held-out nominal reps 3–4 against eight archived H2.3 Docker runs disjoint from reps 0–2 baseline fitting (Table S14). Noise-calibrated tolerances hold nominal FPs to 0/11 topologies (Clopper–Pearson 95% CI [0.0%, 28.5%]) with 11/11 rate-plus-service true positives ([71.5%, 100%]), but inflate raw p50 tolerances to 57–105% (median 72%; 104.8% on `microservices`, 99.4% on `healthcare`) and p95 to 45–86%, reducing H2.3 latency recall to 5/8 (Study 1 CV) and 3/4 (fresh Docker).

Nominal-relative drift (§4.2, Table S24) eliminates this inflation: on Study 1 CV ($n = 8$), tolerances remain at the declared 25%/35% floors on all eight topologies, FPs stay 0/8 (95% CI [0.0%, 36.9%]), and H2.3 latency recall rises from 5/8 to 8/8 ([63.1%, 100%]). In a pure service-slowdown sweep ($1.25\times$–$3.00\times$; Tables S19, S24) across six Docker topologies including high-tolerance `microservices` and `healthcare`, nominal-relative drift doubles unsaturated $1.25\times$ ($u = 0.81$) pure latency-only recall (2/6 to 4/6, 0/6 delivery) and reaches 6/6 by $1.50\times$ (Table 6). Same-session FPs remain 0/11, whereas one cross-session FP on saturated (101% CPU) `autoware` against week-old baselines shows that nominal references must match host session load. Under a *periodic* $\to$ *all-of* shift, the residual diagnostic recovered *all-of* on 2 of 3 topologies and *any-of* on `atm` [P].

**Table 6.** Comparison of batch drift detectors across Study 1 CV ($n=8$) and the 6-topology pure service-slowdown sweep ([PH, F]; Online Resource 1, Tables S11c, S14, S19, S24)

| Detector configuration | p50 / p95 tol. | Nominal FP | H2.3 lat. recall | $1.25\times$ lat. | $1.50\times$ lat. |
| --- | --- | --- | --- | --- | --- |
| Declared defaults (sim. vs. obs.) | 25% / 35% | 100% (fails) | — | — | — |
| Noise-calibrated (sim. vs. obs.) | 57–105% / 45–86% | 0/11 | 5/8 (62.5%) | 2/6 | 4/6 |
| **Nominal-relative (obs. vs. nom.)** | **25% / 35% (floor)** | **0/11 same-sess.<sup>a</sup>** | **8/8 (100%)** | **4/6** | **6/6 (100%)** |

*<sup>a</sup>0/8 Study 1 CV + 0/3 fresh Docker baselines; 1 cross-session FP occurred on saturated 101%-CPU `autoware` against week-old baselines.*

### RQ3: Agreement and divergence on independent behaviour

**Steady-state latency and the broker-relay confound [S1, S2, S2-rep, PH, F].** Superseding deviated H2.1 ($37.6\% \to 25.8\%$), blinded H2.1-rep (39/39 valid; Table S16) confirms that S2 lowers p50 error on 11 of 13 full-rate topologies (median $35.8\% \to 22.6\%$; HL $+0.150$, 95% CI [$+0.071$, $+0.228$], $p = 0.0012$), though 4 of 13 stay above 25% and two (`healthcare`, `iot_smart_city`) degrade slightly (Fig. 3). On p95, S0 meets 35% on 11/13 (median 29.1%) while S2 meets it on 13/13 (24.1%). Excluding the three topologies above 80% Peak CPU p95 (`autoware_ros2` 101.1%, `edgex` 101.5%, `homeassistant` 102.3%) under our pre-specified narrowing rule leaves $n = 10$ unsaturated topologies ($\le 58.8\%$ CPU), where H2.1 still holds (8/10 wins, $37.9\% \to 23.7\%$, HL $+0.141$, 95% CI [$+0.040$, $+0.227$], $p = 0.0068$). P-core pinning kept Peak CPU at 101% (confirming intra-container GIL load; S2 3/3), and a near-zero service-time control measured an unmodelled 0.65–3.36 ms DDS/OS floor (Table S18).

![Figure 3](figures/fig4_latency.png)

**Figure 3.** Steady-state p50 latency error per topology in blinded H2.1-rep [S2-rep] (39/39 valid runs, 5-seed median), S0 (open) to S2 (filled); dashed line: 25% tolerance (4/13 above). †OSS-inspired; `cloud_microservices` ($\kappa = 0.74$) excluded

Decomposing S0 $\to$ S2 reveals a *broker-relay confound* (Table 7; Online Resource 1, Tables S21–S22). In the five-arm ablation (Table 7a), broker-relay stations alone (S2$_{\mathrm{brokers}}$) produce 97% of the p50 gain ($p = 0.0017$) while host-CPU pools add zero sleep-stub benefit ($p = 0.63$). Because `BrokerRelay` sleeps for the plan's `service_mean_s` (§4.1), that gain reflects matching shared-plan sleep times rather than independent transport. Signed residuals (Table S22a) explain both regressions: `healthcare` (59.1 ms) and `iot_smart_city` (38.8 ms) have the longest plan broker times (vs. 2.7–3.1 ms on `edgex` and `atm`), flipping routed bias from negative under S0 ($-28.4\%$, $-22.5\%$) to positive overshoot ($+21.6\%$, $+13.3\%$).

Two controls separate genuine middleware and CPU contention. Stripping `Broker` vertices on four topologies (`atm`, `healthcare`, `iot_smart_city`, `realworld_edgex`; 24 Docker runs, Table S22b) yields native brokerless DDS: under sleep stubs, S0/S1 already reach 16.4–29.8% p50 error (21.0–24.7% p95 under S1) with no S2 gain (25.5–28.6%); under single-core CPU caps, S0/S1 degrade to 32.6–71.6% while S2 improves 3 of 4 topologies (`iot_smart_city` $0.716 \to 0.342$, `atm` $0.689 \to 0.540$, `edgex` $0.337 \to 0.185$) yet overshoots `healthcare` ($0.326 \to 0.697$) and `edgex` p95 ($0.148 \to 1.914$). On brokered single-core CPU caps (Table 7b), S2 similarly improves p95 on 3/4 and heavily contended p50 on 2/4 while degrading moderate-load p50 (`tiny_system`, `atm`) because SimPy's `PriorityResource` serialises full service times non-preemptively whereas Linux CFS time-shares.

**Table 7.** Causal decomposition of latency fidelity [PH, F]: (a) five-arm ablation on archived sleep-stub H2.1-rep traces ($n = 13$, 5-seed median); (b) diagnostic single-core CPU-bound contention control (1 core per host, 4 topologies $\times$ 3 reps; Online Resource 1, Tables S21–S22)

| Arm (cumulative additions) | Med p50 err | $\le 25\%$ | Med p95 err | $\le 35\%$ | Step p50 HL ($p$) |
| --- | --- | --- | --- | --- | --- |
| S0 (published $I_{\mathrm{dyn}}$) | 0.358 | 0/13 | 0.291 | 11/13 | — |
| S1 (+ DDS deadline semantics) | 0.335 | 1/13 | 0.220 | 13/13 | $+0.026$ ($0.0005$) |
| S1$_{\mathrm{rng}}$ (+ per-process RNG, replicas) | 0.361 | 0/13 | 0.226 | 13/13 | $-0.008$ ($0.85$) |
| **S2$_{\mathrm{brokers}}$ (+ broker-relay stations)** | **0.201** | 8/13 | **0.205** | 13/13 | **$+0.145$ ($0.0017$)** |
| S2 (+ shared host-CPU pool) | 0.226 | 9/13 | 0.241 | 13/13 | $-0.004$ ($0.63$) |
| Topology (max stations/core; peak CPU) | S0 p50 | S2$_{\mathrm{brokers}}$ p50 | S2 p50 | S2$_{\mathrm{brokers}}$ p95 | S2 p95 |
| `tiny_system` (5/core; 82.1%) | 0.641 | **0.292** | 0.441 | 0.308 | **0.118** |
| `atm` (6/core; 91.4%) | 0.713 | **0.395** | 0.451 | **0.302** | 0.371 |
| `realworld_trainticket` (5/core; 104.7%) | 0.938 | 0.881 | **0.758** | 0.972 | **0.889** |
| `realworld_edgex` (8/core; 101.0%) | 0.741 | 0.516 | **0.227** | 0.801 | **0.661** |

*\**(a) Five-arm ablation on archived sleep-stub H2.1-rep traces ($n = 13$ full-rate topologies)***

*\**(b) Brokered single-core CPU-bound diagnostic (`service_work="cpu"`, `cpu_cores=1`, 3 reps)***

**Network partitions and crash rankings [S1, S2, PH, F].** Across seven Docker topologies combining 10 s `tc` host cuts with a 10 s `SW0` switch crash on `atm_two_tier` exercising Rule 7 (Table S13), partitions exposed two competing Cyclone DDS behaviours: Simple Participant Discovery Protocol (SPDP) peer rediscovery added 0.21–4.39 s median lag (extending `BEST_EFFORT` outages to 11.8–12.7 s), whereas Real-Time Publish–Subscribe (RTPS) reliable writer-cache replay shortened `RELIABLE` outages below 10 s (down to zero loss on a 3 s cut). Adding scalar $\hat\tau_{\mathrm{redisc}} = 0.59$ s improved held-out $I_{\mathrm{dyn}}$ impact on 3 of 5 topologies and cross-loss on 2 of 5, confirming both mechanisms require joint modelling.

Benchmarking all model tiers against Study 1 observed crashes ($n = 8$; Table S23) separates criticality prioritisation from traffic loss. QoS-weighted static and graph tiers—$G_{\mathrm{an}}$ in-degree/PageRank ($\rho = 0.399$–$0.441$ publisher, $0.641$–$0.649$ infrastructure), $I^*$ ($\rho = 0.485$ publisher) and $I_{\mathrm{comp}}$ ($\rho = 0.467$ / $0.493$)—rank by $w(t)$ rather than raw rate $r_t$ (§7). Once rates enter, closed-form $\mathbf{R}$ ($\rho = 0.931$ vs. S2 $0.916$; H1 inconclusive) and $\mathbf{R}_{\mathrm{infra}}$ match or beat $I_{\mathrm{dyn}}$: in Fig. 4, $\mathbf{R}_{\mathrm{infra}}$ matches or beats S2 on ranking in 6/8 ($\rho = 0.993$ vs. $0.984$) and stall sets in 8/8 ($J = 1.000$ vs. $0.939$; 42/42 brokers stalling none; Table S11), confirming Study 2's H2.2a/b ($\rho = 0.979$, $J = 1.000$) as *shared-construction consistency*. Re-scoring Study 1 under Study 2's stall rule lifts `healthcare` $J$ from 0.28 to 0.90; publisher omissions (H2.4) were not significant.

![Figure 4](figures/fig5_infra.png)

**Figure 4.** Infrastructure crashes on Study 1 [S1, PH]: S2 (circle) vs. closed-form $\mathbf{R}_{\mathrm{infra}}$ (diamond) against observed counterpart; $\mathbf{R}_{\mathrm{infra}}$ matches or beats S2 on stalls in 8/8 and ranking in 6/8

**Native MQTT 5.0 brokered back-end [F].** To eliminate synthetic DDS relay sleeps, we compiled three brokered corpus topologies onto native Eclipse Mosquitto 2.0.21 via `–transport mqtt` (36.4 min; Table 8; Online Resource 1, Table S26): `realworld_homeassistant` (6 hosts, 3 brokers on `N0`), `realworld_edgex` (6 hosts, 3 brokers on `N0`) and `healthcare` (9 hosts, 3 brokers across `N3`/`N7`). Replacing Python relays with C Mosquitto cut peak CPU sharply ($102.3\% \to 40.9\%$ on `homeassistant`, $101.5\% \to 58.4\%$ on `edgex`) while exposing synthetic plan-time overshoot on `healthcare` (50.0–59.1 ms plan times vs. 5.5–11.6 ms real Mosquitto transit). Naively assigning observed sojourn $\bar{W}_b$ as broker service time triggered $\rho > 1$ queue blow-up on 315 Hz `homeassistant` `B0`; M/M/1 inversion (S3$_{\mathrm{transit}}$; §4.2) restored stability and beat S2 and S3$_{\mathrm{abstain}}$ across all three topologies on both p50 and p95 (Table 8).

Across 13 `mosquitto` `SIGKILL` and host `docker kill` probes, stall sets matched exactly ($J = 1.000$ on 13/13; 15/15 on `homeassistant` `N0`, 9/9 on `edgex` `N0`) and `edgex` impacts agreed within $\le 0.017$, yet two architectural divergences surfaced. On `homeassistant`, crashing `B0` exposed *standby-broker calibration blindness*: standby `B2` carried zero nominal traffic, so S2M abstained and kept its 6.08 ms plan time, saturating $I_{\mathrm{dyn}}$ on failover (0.899 vs. real 0.179, $\mathbf{R}_{\mathrm{infra}}$ 0.180). On `healthcare`, crashing `B0` or `N7` caused *broker-mediated replica split-brain*: replica heartbeats routed through `B0` disappeared, causing all 20 warm-standby replicas to promote together and double deliveries (obs $-0.142$ vs. sim 0.235; `N7` obs 0.353 vs. sim 0.552), a coupling hazard absent from peer-to-peer DDS. Under 10 s `tc` broker-host cuts, all cross-partition streams resumed (9/9, 11/11, 18/18) with 0.68–2.14 s keepalive reconnect lag, and QoS 1 buffering shortened `healthcare`'s outage to 6.20 s (Table 8).

**Table 8.** Native Eclipse Mosquitto 2.0.21 M2S back-end evaluation across three brokered corpus topologies ([F]; 35 s runs, 3 steady-state reps, 2 fault/partition reps; Online Resource 1, Table S26)

| Topology (CPU p95; cav.) | p50: S0 / S2 / S3$_{\mathrm{abs}}$ / **S3$_{\mathrm{trn}}$** | p95: S2 / **S3$_{\mathrm{trn}}$** | Crash $J$ | 10 s `tc` lag (outage) | Key independent finding |
| --- | --- | --- | --- | --- | --- |
| `homeassistant` (40.9%; 5) | .382 /.353 /.370 / **.317** | .314 / **.222** | 4/4, 1.00 | 0.68 s (9.17 s) | Standby `B2` abstention causes sim failover saturation (0.899 vs. 0.179) |
| `edgex` (58.4%; 6) | .772 /.705 /.672 / **.420** | .618 / **.391** | 4/4, 1.00 | 0.89 s (10.14 s) | 4/4 crash $\|\Delta I\| \le 0.017$; 2 unrouted topics logged as caveats |
| `healthcare` (6.8%; 5) | .290 /.470 /.511 / **.309** | .295 / **.196** | 5/5, 1.00 | 2.14 s (6.20 s) | Synthetic 59 ms overshoot fixed by S3$_{\mathrm{trn}}$; `B0` crash triggers 20-replica split-brain |

**Three independently authored applications [F].** Beyond generated stubs, we tested two brokerless Cyclone DDS robotics apps (real Interface Definition Language (IDL) structs) and one native MQTT IoT mesh (two official `eclipse-mosquitto:2.0` containers plus five `paho-mqtt` services), all running GIL-releasing SHA-256 CPU work with zero SaG imports and manual JSONL tracing (Table 9; Online Resource 1, Tables S15, S25, S27). On the four-container linear DDS pipeline (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`), single-trace calibration brought p95 error to 9.6% (p50 stayed 36.8% near the sub-2 ms DDS/OS floor); after the `trigger_policy` fix (§6.1), reactive $I_{\mathrm{dyn}}$ matched all three host crashes within 0.004 ($J = 1.000$) and recovered `planner` $\to$ `all_of`. On the seven-container branching/fan-in DDS mesh (dual sensors feeding parallel `all_of`/`any_of` stages into `planner` and `safety`, six crashable hosts), $I_{\mathrm{dyn}}$ achieved $\rho = 1.000$ and 6/6 exact selective stalls (distinguishing `H_tracker`'s dual cascade from `H_lidar`'s branch cascade and surviving disjunctive paths), while S2M recovered both conjunctive and disjunctive policies. Corpus-calibrated $\hat\tau_{\mathrm{redisc}} = 0.59$ s lowered 10 s partition outage error on both DDS apps, though observed SPDP lags remained 2.26–2.46 s.

In the seven-container Mosquitto MQTT IoT mesh, `temp_sensor` (QoS 0) and `motion_sensor` (QoS 1) route via `B_ingest` to `env_aggregator` (`any_of`) and `hvac_controller` (`all_of`), actuating `building_actuator` via `B_control` (two Mosquitto brokers plus four app hosts). While S3$_{\mathrm{abstain}}$ retained synthetic broker times (p50 error 3.44), M/M/1-inverted S3$_{\mathrm{transit}}$ placed both p50 (21.4%) and p95 (23.8%) inside the declared 25%/35% tolerances with zero delivery error (Table 9). Across all six crashes, $I_{\mathrm{dyn}}$ achieved $\rho = 1.000$, 6/6 exact stalls and max residual $\le 0.007$ (separating `H_broker_ingest`'s dual cascade, 0.988 vs. 0.995, from `H_broker_control`'s non-stalling cut, 0.164 vs. 0.165); S2M recovered `hvac_controller` $\to$ `all_of` and abstained on `env_aggregator` because no single crash entered both partial- and total-staleness states. Isolating `H_broker_ingest` for 10 s exposed 1.18 s reconnect lag (10.89 s outage), and transferring the out-of-sample MQTT corpus median lag ($\hat\tau_{\mathrm{mqtt}} = 0.89$ s; Table 8) cut outage error from 0.86 s to 0.03 s (Table 9).

**Table 9.** Validation on three independently written applications—two brokerless Cyclone DDS and one native `eclipse-mosquitto:2.0` MQTT 5.0 mesh ([F]; Online Resource 1, Tables S15, S25, S27). All use SHA-256 CPU work and zero SaG imports

| Application | Cal. error (deliv. / p50 / p95) | Crash $\rho$ | Stall $J$ (max res.) | Recovered policies | 10 s partition err |
| --- | --- | --- | --- | --- | --- |
| 4-container DDS pipeline (3 hosts) | 0.000 / $20.3\!\to\!0.368$ / $28.9\!\to\!0.096$ | —<sup>a</sup> | 3/3, $1.000$ ($\le 0.004$) | `planner` $\to$ `all_of` | $1.70\!\to\!1.10$ s (lag 2.26 s) |
| 7-container DDS mesh (6 hosts) | 0.000 / $8.35\!\to\!0.468$ / $33.0\!\to\!0.389$ | **1.000** | **6/6, 1.000** ($\le 0.013$) | `planner_node` $\to$ `all_of`; `safety_node` $\to$ `any_of` | $1.37\!\to\!0.77$ s<sup>b</sup> (lag 2.46 s) |
| 7-container MQTT IoT mesh (2 brokers + 4 hosts) | 0.000 / $7.81\!\to\!\mathbf{0.214}$ / $3.89\!\to\!\mathbf{0.238}$ | **1.000** | **6/6, 1.000** ($\le 0.007$) | `hvac_controller` $\to$ `all_of` (`env_aggregator` abstained<sup>c</sup>) | $0.86\!\to\!0.03$ s<sup>d</sup> (lag 1.18 s) |

*<sup>a</sup>Spearman $\rho$ omitted for $n < 5$ (§5.1). <sup>b</sup>Cross-loss error drops $0.046 \to 0.026$. <sup>c</sup>No single crash enters both partial- and total-staleness states for `any_of`. <sup>d</sup>Out-of-sample transfer of 3-topology MQTT median lag ($\hat\tau_{\mathrm{mqtt}} = 0.89$ s; rel-loss error $0.029 \to 0.001$; in-sample $\hat\tau = 1.18$ s gives 0.32 s).*

Table 10 summarises all registered hypotheses, separating blinded confirmatory replications from deviated Study 2 rows.

**Table 10.** Registered hypotheses, blinded replications and evidence classes [S1, S2, S2-rep]. With $n/n$ wins, exact Wilcoxon returns its minimum attainable $p$, adding no information beyond the sign count

| Hypothesis | Wins | Effect: HL [95% CI] | Decision | Evidence type |
| --- | --- | --- | --- | --- |
| H1: S2 vs. S0, publisher ranking [S1] | 6/8 | $+0.014$ [$-0.002$, $+0.094$] | inconclusive | shared construction |
| **H2.1-rep**: p50 error S0 $-$ S2 [S2-rep]<sup>a</sup> | **11/13** | **$+0.150$ [$+0.071$, $+0.228$]** | **better** | mostly shared plan<sup>b</sup> |
| **H2.3-rep**: delivery S2 $-$ S3 [S2-rep]<sup>a</sup> | **14/14** | **$+0.078$ [$+0.021$, $+0.174$]** | **confirmed** | parameter recovery |
| H2.2a: infrastructure $\rho - 0.85$ [S2]* | 14/14 | $+0.124$ [$+0.108$, $+0.139$] | consistent* (ref-matched) | consistency |
| H2.2b: infrastructure $J - 0.85$ [S2]* | 14/14 | $+0.150$ [$+0.150$, $+0.150$] | consistent* (ref-matched) | consistency |
| H2.4: omission vs. crash ref [S2]* | – | $+0.0003$ [$-0.0006$, $+0.0021$] | not significant* | independent |

*\**(a) Registered and blinded confirmatory studies [S1, S2-rep]***

*\**(b) Unreplicated Study 2 rows (deviated execution, Online Resource 1, Table S12) [S2]***

*\*Study 2 ran with protocol deviations (Table S12); H2.2a/b are matched by closed-form $\mathbf{R}_{\mathrm{infra}}$ (Fig. 4). <sup>a</sup>Supersedes Study 2's deviated runs (H2.1: 11/13, HL $+0.135$; H2.3: 14/14, HL $+0.096$) with full blinding, validity checks and archived traces (39/39 and 28/28 valid; $n=10$ unsaturated H2.1-rep: 8/10, HL $+0.141$, $p=0.0068$). <sup>b</sup>`BrokerRelay` sleeps for the shared plan's `service_mean_s` (§4.1), driving 97% of H2.1-rep's sleep-stub gain; only the extra DDS hop and the brokerless/CPU-capped controls probe independent middleware and OS contention (Table 7, Table S22).*

### RQ4: Cost of the twin's services and counterpart [P, S1, S2, S2-rep]

Single-machine costs span five orders of magnitude, from sub-second commit checks to multi-hour counterpart sweeps (Table 11). On `atm`, `hybrid-verify` screened 39 faults in simulation and probed 8 shortlisted targets on Docker in 107.4 min—roughly $5\times$ cheaper than exhaustive probing—attaining $\rho = 1.000$ on primary crash targets while logging five unsupported host-omission caveats. This tiering supports graph checks per commit, $I_{\mathrm{dyn}}$ screening per change set, shortlisted Docker probes at milestones and full sweeps periodically.

**Table 11.** Measured single-machine cost of twin services and counterpart ([P], last row [S1, S2, S2-rep])

| Artefact | Workload | Cost |
| --- | --- | --- |
| Change gate (analysis + checks) | ATM scale family, 29–444 components | 0.01–1.01 s |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152) | 0.06–0.45 s |
| Queue-flow simulator ($I_{\mathrm{dyn}}$) | per fault (`atm`/`av`); 5-seed whole corpus | 1.5–4.3 s (12.7 CPU-h) |
| Hybrid verification (in-process / Docker) | `tiny_system` (17); `atm` (39 screened, 8 probed $\times$ 3) | 54.2 s; 107.4 min |
| Emulated counterpart sweeps (Docker + DDS) | 1 run; H2.3-rep (28); H2.1-rep (39); Study 2 (853); Study 1 (2,738) | $\approx$71 s; 34.9 m; 47.4 m; 18.0 h; $\approx$56 h |
| Native MQTT sweeps (Docker + Mosquitto) | M2S 3-topology sweep (44 runs); 7-container standalone IoT mesh (18 runs) | 36.4 m; 12.9 m |

## Discussion and Threats to Validity

### Engineering lessons and scope of model tiers

Our Cyclone DDS and Eclipse Mosquitto evaluations (leaving Kafka untested) yield three engineering lessons for pre-deployment architectural digital twins. Compiling the counterpart from $\mathcal{G}$ with one trace schema creates trace links by construction (§4.1), keeps shared assumptions enumerable (Table 5) and removes dual-parser drift. Bounding independence upfront, ablating bundled simulator changes and benchmarking closed-form references stop shared-construction consistency or shared-plan broker sleeps from masquerading as fidelity (Table 7, Online Resource 1, Table S22). Explicit abstention, nominal-relative drift monitoring (§6.2), automated parity checks (§6.1) and tiered service execution (Table 11) keep verification honest and affordable across delivery cadences.

The modest correlation between the static/graph tiers ($G_{\mathrm{an}}$, $I^*$, $I_{\mathrm{comp}}$) and observed crash delivery loss ($\rho = 0.40$–$0.65$; §6.3, Table S23) reflects their intended role. Those sub-second tiers support development-time change-impact analysis ($I_M$) and QoS-weighted criticality prioritisation in CI, ranking low-rate safety-critical `RELIABLE` topics ahead of high-rate `BEST_EFFORT` streams; runtime message-volume loss depends on raw rates $r_t$ captured by closed-form baselines ($\mathbf{R}$, $\mathbf{R}_{\mathrm{infra}}$).

Because $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ match $I_{\mathrm{dyn}}$ on open-loop crash rankings, discrete-event simulation earns its cost strictly on dynamic behaviour across four maturity levels. On *steady-state latency across broker hops and CPU contention*, ablations and cross-middleware controls separated shared-plan DDS relay sleeps from real queueing: native Mosquitto removes relay bias, exposes synthetic broker overshoot and requires M/M/1 inversion for black-box calibration, while single-core CPU caps show partial contention capture on brokerless DDS alongside overshoots from non-preemptive SimPy scheduling versus preemptive Linux CFS. On *network partitions*, both DDS (SPDP rediscovery and RTPS replay) and Mosquitto (TCP/MQTT reconnect and QoS 1 replay) confirm that discovery lag and reliable buffering must be modelled jointly. On *reactive cascades*, all three independently authored DDS and MQTT apps confirmed exact selective `all_of`/`any_of` and broker-induced stalls. Queue overflow and back-pressure never occurred under nominal full-rate operation and remain unvalidated.

### From batch digital shadow to live digital twin

The built prototype operates at a batch digital-shadow level against its emulated counterpart (§3.2). Reaching a live DTI of a deployed system requires three designed-only capabilities: continuous telemetry ingestion through OpenTelemetry collectors, topology-drift diffing proposing engineer-reviewed model repairs rather than silent rewrites, and engineer-in-the-loop actuation for auditable changes. Calibration and same-session nominal-relative referencing must precede live drift alarms so host-load shifts stay separated from constant simulator bias.

### Threats to validity

**Construct validity.** Observed impact $I_{\mathrm{obs}}$ adopts $I_{\mathrm{dyn}}$'s delivery-loss definition, and Jaccard similarity ignores partial stalls. Trace-level fidelity covers $I_{\mathrm{dyn}}$ only, while $G_{\mathrm{an}}$, $I^*$ and $I_{\mathrm{comp}}$ are benchmarked on crash rankings (Table S23). The five OSS-inspired topologies combine documented component names with author-chosen rates, QoS and placement, and ATM is synthetic. Nominal-relative drift detection restores the 25% p50 floor lost under raw noise-calibrated tolerances (57–105%), but assumes nominal baselines reflect current host load, as seen in one cross-session false positive on saturated `autoware` (§6.2).

**Internal validity.** Shared assumptions are declared upfront in Table 5. Under sleep stubs, plan service times govern 85–99% of nominal latency above the 0.65–3.36 ms DDS/OS floor, and ablation shows `BrokerRelay`'s shared-plan sleeps drove 97% of H2.1-rep's gain (§6.3). Under single-core CPU caps, host-CPU pools capture contention on 3 of 4 brokerless topologies yet overshoot others (up to 89% on brokered p50) because SimPy serialises work non-preemptively whereas Linux CFS time-shares. Intra-container GIL saturation on three topologies was verified via P-core pinning and the $n = 10$ unsaturated subset ($p = 0.0068$). Study 2's deviations (Online Resource 1, Table S12) are mitigated by isolating unreplicated rows in Table 10 and replicating H2.1 and H2.3 under verified code invariance (Table S17).

**External validity.** Containers share one Linux host and bridge, omitting physical propagation delay and clock skew, and fault injection covers kills, pauses and `tc` drops only. Studies 1 and 2 run Python stubs over Cyclone DDS with relay-emulated brokers, whereas the native MQTT 5.0 back-end validates three brokered topologies on unmodified Mosquitto 2.0.21. Our three standalone apps run SHA-256 CPU work with zero SaG imports, yet remain author-written, single-host and manually instrumented; Kafka and C++/ROS 2 back-ends remain future work, and Rule 7 is exercised only on `atm_two_tier`.

**Conclusion validity.** Corpus topologies are generated or hand-curated rather than randomly sampled, so $p$-values describe this corpus only. When all $n$ topologies move in one direction, we foreground sign counts and Hodges–Lehmann intervals over minimum attainable exact-Wilcoxon $p$-values. Scenario-level drift CIs ($n = 8$–$11$) remain wide, while H2.1-rep and H2.3-rep restore all registered safeguards on both headline claims.

## Conclusion

We presented a model-driven engineering method for a pre-deployment architectural digital twin prototype of distributed publish–subscribe systems. One typed graph metamodel—with formalised WF1–WF3 checks, explicit criticality weights, seven dependency rules and 145 automated parity tests—drives four failure and change simulators. From the same model, a deterministic M2S compiler generates containerised counterparts on Cyclone DDS and native Eclipse Mosquitto MQTT with four tested correctness properties, while an S2M calibrator maps shared traces back to discrete-event parameters, abstaining when identifying signal is absent and pairing fidelity checks with nominal-relative drift detection that restores 25% latency tolerances.

Evaluations across blinded replications, causal ablations, brokerless DDS and single-core CPU controls, native Mosquitto back-ends, partition sweeps, cross-tier crash benchmarks and three standalone applications confirm why independent fidelity, shared-construction consistency and parameter recovery must remain separate. Queue-flow simulation proves useful for reactive cascades, calibrated parameter recovery and bounded timing analysis, while exposing concrete divergence sources: DDS/OS transport floors, SPDP rediscovery, RTPS and QoS 1 replay, standby-broker calibration blindness, broker-mediated replica split-brain and preemptive Linux CFS scheduling. Future work will extend this prototype to multi-host deployments with physical network latency, joint rediscovery and reliable-replay partition models, production C++/ROS 2 and Kafka back-ends, and the live digital-twin capabilities in §7.2.

## Statements and Declarations

**Funding.** No funds, grants or other support were received.

**Competing interests.** The authors have no relevant financial or non-financial competing interests to declare.

**Author contributions.** **[TBD: CRediT statement, also entered in the submission system]**.

**Data and code availability.** The SaG framework, Online Resource 1 (`docs/research/edt-sosym/SUPPLEMENT.md`, Tables S1–S27), frozen study protocols, archived traces, all three standalone applications (`examples/independent_dds_pipeline/`, `examples/independent_dds_mesh/`, `examples/independent_mqtt_iot/`) and reproduction scripts are available at [15], release **[TBD: paper-release tag]**, and will be archived at **[TBD: repository URL]** with persistent identifier **[TBD: Zenodo DOI]**.

**Prior and concurrent work.** Dependency derivation extends a smaller subset published in Yigit & Buzluca [17]. A companion manuscript under review at the Journal of Systems and Software uses the failure simulators as ranking oracles for learned criticality prediction without sharing results. A separate tool paper in preparation addresses modelling, quality diagnosis and refactoring without overlapping the twin method or evaluation reported here.

**Use of generative AI.** **[TBD: Declare any generative-AI assistance beyond copy editing, as required by Springer Nature policy]**.

**Ethics approval.** Not applicable.

## References

1. Object Management Group. Data Distribution Service (DDS). Technical Report formal/2015-04-10, version 1.4, Object Management Group, 2015.
2. Steven Macenski, Tully Foote, Brian Gerkey, Chris Lalancette, and William Woodall. Robot operating system 2: Design, architecture, and uses in the wild. *Science Robotics*, 7 (66): eabm6074, 2022. https://doi.org/10.1126/scirobotics.abm6074.
3. Jay Kreps, Neha Narkhede, and Jun Rao. Kafka: A distributed messaging system for log processing. In *Proc. 6th Int. Workshop on Networking Meets Databases (NetDB)*, pages 1–7, 2011.
4. OASIS. MQTT version 5.0. OASIS Standard, https://docs.oasis-open.org/mqtt/mqtt/v5.0/mqtt-v5.0.html (accessed 9 September 2026), 2019.
5. Patrick T. Eugster, Pascal A. Felber, Rachid Guerraoui, and Anne-Marie Kermarrec. The many faces of publish/subscribe. *ACM Computing Surveys*, 35 (2): 114–131, 2003. https://doi.org/10.1145/857076.857078.
6. Jez Humble and David Farley. *Continuous Delivery: Reliable Software Releases through Build, Test, and Deployment Automation*. Addison-Wesley, 2010.
7. Michael Grieves and John Vickers. Digital twin: Mitigating unpredictable, undesirable emergent behavior in complex systems. In Franz-Josef Kahlen, Shannon Flumerfelt, and Anabela Alves, editors, *Transdisciplinary Perspectives on Complex Systems: New Findings and Approaches*, pages 85–113. Springer, 2017. https://doi.org/10.1007/978-3-319-38756-7_4.
8. Fei Tao, He Zhang, Ang Liu, and Andrew Y. C. Nee. Digital twin in industry: State-of-the-art. *IEEE Transactions on Industrial Informatics*, 15 (4): 2405–2415, 2019. https://doi.org/10.1109/TII.2018.2873186.
9. Manuela Dalibor, Nico Jansen, Bernhard Rumpe, David Schmalzing, Louis Wachtmeister, Manuel Wimmer, and Andreas Wortmann. A cross-domain systematic mapping study on software engineering for digital twins. *Journal of Systems and Software*, 193: 111361, 2022. https://doi.org/10.1016/j.jss.2022.111361.
10. Daniel Lehner, Jingxi Zhang, Jérôme Pfeiffer, Sabine Sint, Ann-Kathrin Splettstößer, Manuel Wimmer, and Andreas Wortmann. Model-driven engineering for digital twins: a systematic mapping study. *Software and Systems Modeling*, 24 (5): 1339–1377, 2025. https://doi.org/10.1007/s10270-025-01264-7.
11. Francis Bordeleau, Benoit Combemale, Romina Eramo, Mark van den Brand, and Manuel Wimmer. Towards model-driven digital twin engineering: Current opportunities and future challenges. In *Systems Modelling and Management (ICSMM 2020)*, volume 1262 of *Communications in Computer and Information Science*, pages 43–54. Springer, 2020. https://doi.org/10.1007/978-3-030-58167-1_4.
12. Judith Michael, Loek Cleophas, Steffen Zschaler, Tony Clark, Benoit Combemale, Thomas Godfrey, Djamel Eddine Khelladi, Vinay Kulkarni, Daniel Lehner, Bernhard Rumpe, Manuel Wimmer, Andreas Wortmann, Shaukat Ali, Balbir Barn, Ion Barosan, Nelly Bencomo, Francis Bordeleau, Georg Grossmann, Gabor Karsai, Oliver Kopp, Bernhard Mitschang, Paula Muñoz Ariza, Alfonso Pierantonio, Fiona A. C. Polack, Matthias Riebisch, Holger Schlingloff, Markus Stumptner, Antonio Vallecillo, Mark van den Brand, and Hans Vangheluwe. Model-driven engineering for digital twins: Opportunities and challenges. *Systems Engineering*, 28 (5): 659–670, 2025. https://doi.org/10.1002/sys.21815.
13. David Jones, Chris Snider, Aydin Nassehi, Jason Yon, and Ben Hicks. Characterising the digital twin: A systematic literature review. *CIRP Journal of Manufacturing Science and Technology*, 29: 36–52, 2020. https://doi.org/10.1016/j.cirpj.2020.02.002.
14. Louise Wright and Stuart Davidson. How to tell the difference between a model and a digital twin. *Advanced Modeling and Simulation in Engineering Sciences*, 7: 13, 2020. https://doi.org/10.1186/s40323-020-00147-4.
15. Ibrahim Onuralp Yigit and Feza Buzluca. Software-as-a-Graph [software]. GitHub, https://github.com/onuralpyigit/software-as-a-graph (accessed 8 December 2026), 2026. Study 1 protocol freeze commit 9f84aad9 (study code tag fidelity-study-arms-code); Study 2 protocol freeze commit 0bbe06af; H2.1-rep protocol freeze commit b8143b02; H2.3-rep protocol freeze and release [TBD: paper-release tag].
16. Werner Kritzinger, Matthias Karner, Georg Traar, Jan Henjes, and Wilfried Sihn. Digital twin in manufacturing: A categorical literature review and classification. *IFAC-PapersOnLine*, 51 (11): 1016–1022, 2018. https://doi.org/10.1016/j.ifacol.2018.08.474.
17. Ibrahim Onuralp Yigit and Feza Buzluca. A graph-based dependency analysis method for identifying critical components in distributed publish–subscribe systems. In *Proc. IEEE Int. Conf. on Recent Advances in Systems Science and Engineering (RASSE)*, pages 1–9, 2025. https://doi.org/10.1109/RASSE64831.2025.11315354.
18. ISO. ISO 23247-1:2021 automation systems and integration –- digital twin framework for manufacturing –- part 1: Overview and general principles. Technical report, International Organization for Standardization, 2021.
19. Douglas C. Schmidt. Model-driven engineering. *IEEE Computer*, 39 (2): 25–31, 2006. https://doi.org/10.1109/MC.2006.58.
20. Romina Eramo, Francis Bordeleau, Benoit Combemale, Mark van den Brand, Manuel Wimmer, and Andreas Wortmann. Conceptualizing digital twins. *IEEE Software*, 39 (2): 39–46, 2022. https://doi.org/10.1109/MS.2021.3130755.
21. Daniel Lehner, Jérôme Pfeiffer, Erik-Felix Tinsel, Matthias Milan Strljic, Sabine Sint, Michael Vierhauser, Andreas Wortmann, and Manuel Wimmer. Digital twin platforms: Requirements, capabilities, and future prospects. *IEEE Software*, 39 (2): 53–61, 2022. https://doi.org/10.1109/MS.2021.3133795.
22. Jörg Christian Kirchhof, Judith Michael, Bernhard Rumpe, Simon Varga, and Andreas Wortmann. Model-driven digital twin construction: Synthesizing the integration of cyber-physical systems with their information systems. In *Proc. ACM/IEEE 23rd Int. Conf. on Model Driven Engineering Languages and Systems (MODELS)*, pages 90–101. ACM, 2020. https://doi.org/10.1145/3365438.3410941.
23. Pascal Bibow, Manuela Dalibor, Christian Hopmann, Benjamin Mainz, Bernhard Rumpe, Daniel Schmalzing, Markus Schmitz, and Andreas Wortmann. Model-driven development of a digital twin for injection molding. In *Proc. 32nd Int. Conf. on Advanced Information Systems Engineering (CAiSE)*, volume 12127 of *LNCS*, pages 85–100. Springer, 2020. https://doi.org/10.1007/978-3-030-49435-3_6.
24. Jérôme Hugues, Anton Hristozov, John Hudak, and Joe Yankel. TwinOps: DevOps meets model-based engineering and digital twins for the engineering of CPS. In *Proc. 23rd ACM/IEEE Int. Conf. on Model Driven Engineering Languages and Systems: Companion Proceedings (MODELS-C)*, pages 94:1–94:5. ACM, 2020. https://doi.org/10.1145/3417990.3421446.
25. Hao Feng, Cláudio Gomes, Casper Thule, Kenneth Lausdahl, Alexandros Iosifidis, and Peter Gorm Larsen. Introduction to digital twin engineering. In *Proc. Annual Modeling and Simulation Conference (ANNSIM)*, pages 1–12. IEEE, 2021. https://doi.org/10.23919/ANNSIM52504.2021.9552135.
26. Jingxi Zhang, Carsten Ellwein, Malte Heithoff, Judith Michael, and Andreas Wortmann. Digital twin and the asset administration shell: An analysis of the three types of AASs and their feasibility for digital twin engineering. *Software and Systems Modeling*, 24: 771–793, 2025. https://doi.org/10.1007/s10270-024-01255-0.
27. Joost Mertens, Stefan Klikovits, Francis Bordeleau, Joachim Denil, and Øystein Haugen. Continuous evolution of digital twins using the DarTwin notation. *Software and Systems Modeling*, 24 (5): 1405–1426, 2025. https://doi.org/10.1007/s10270-024-01216-7.
28. Cláudio Gomes, Casper Thule, David Broman, Peter Gorm Larsen, and Hans Vangheluwe. Co-simulation: A survey. *ACM Computing Surveys*, 51 (3): 49:1–49:33, 2018. https://doi.org/10.1145/3179993.
29. Man Zhang, Shaukat Ali, Tao Yue, Roland Norgren, and Oscar Okariz. Uncertainty-wise cyber-physical system test modeling. *Software and Systems Modeling*, 18 (2): 1379–1418, 2019. https://doi.org/10.1007/s10270-017-0609-6.
30. Julien Deantoni, Paula Muñoz, Cláudio Gomes, Clark Verbrugge, Rakshit Mittal, Robert Heinrich, Stijn Bellis, and Antonio Vallecillo. Quantifying and combining uncertainty for improving the behavior of digital twin systems. *at – Automatisierungstechnik*, 73 (2): 81–99, 2025. https://doi.org/10.1515/auto-2024-0036.
31. Krzysztof Czarnecki, J. Nathan Foster, Zhenjiang Hu, Ralf Lämmel, Andy Schürr, and James F. Terwilliger. Bidirectional transformations: A cross-discipline perspective. In *Theory and Practice of Model Transformations (ICMT 2009)*, volume 5563 of *LNCS*, pages 260–283. Springer, 2009. https://doi.org/10.1007/978-3-642-02408-5_19.
32. Perdita Stevens. Bidirectional model transformations in QVT: semantic issues and open questions. *Software and Systems Modeling*, 9 (1): 7–20, 2010. https://doi.org/10.1007/s10270-008-0109-9.
33. Gordon Blair, Nelly Bencomo, and Robert B. France. Models@run.time. *IEEE Computer*, 42 (10): 22–27, 2009. https://doi.org/10.1109/MC.2009.326.
34. Nelly Bencomo, Sebastian Götz, and Hui Song. Models@run.time: a guided tour of the state of the art and research challenges. *Software and Systems Modeling*, 18 (5): 3049–3082, 2019. https://doi.org/10.1007/s10270-018-00712-x.
35. Katerina Goseva-Popstojanova and Kishor S. Trivedi. Architecture-based approach to reliability assessment of software systems. *Performance Evaluation*, 45 (2–3): 179–204, 2001. https://doi.org/10.1016/S0166-5316(01)00034-7.
36. Julien Delange and Peter Feiler. Architecture fault modeling with the AADL Error-Model Annex. In *Proc. 40th EUROMICRO Conf. on Software Engineering and Advanced Applications (SEAA)*, pages 361–368, 2014. https://doi.org/10.1109/SEAA.2014.20.
37. Object Management Group. UML profile for MARTE: Modeling and analysis of real-time embedded systems, version 1.2. Technical Report formal/19-04-01, Object Management Group, 2019.
38. Steffen Becker, Heiko Koziolek, and Ralf Reussner. The Palladio component model for model-driven performance prediction. *Journal of Systems and Software*, 82 (1): 3–22, 2009. https://doi.org/10.1016/j.jss.2008.03.066.
39. Christopher S. Timperley, Tobias Dürschmid, Bradley Schmerl, David Garlan, and Claire Le Goues. ROSDiscover: Statically detecting run-time architecture misconfigurations in robotics systems. In *2022 IEEE 19th International Conference on Software Architecture (ICSA)*, pages 112–123, 2022. https://doi.org/10.1109/ICSA53651.2022.00019.
40. André Santos, Alcino Cunha, and Nuno Macedo. The high-assurance ROS framework. In *Proc. IEEE/ACM 3rd Int. Workshop on Robotics Software Engineering (RoSE)*, pages 37–40. IEEE, 2021. https://doi.org/10.1109/RoSE52553.2021.00013.
41. Christoph Rathfelder, Benjamin Klatt, Kai Sachs, and Samuel Kounev. Modeling event-based communication in component-based software architectures for performance predictions. *Software and Systems Modeling*, 13 (4): 1291–1317, 2014. https://doi.org/10.1007/s10270-013-0316-x.
42. Yuya Maruyama, Shinpei Kato, and Takuya Azumi. Exploring the performance of ROS2. In *Proc. 13th Int. Conf. on Embedded Software (EMSOFT)*, pages 5:1–5:10. ACM, 2016. https://doi.org/10.1145/2968478.2968502.
43. Tobias Kronauer, Joshwa Pohlmann, Maximilian Matthé, Till Smejkal, and Gerhard P. Fettweis. Latency analysis of ROS2 multi-node systems. In *Proc. IEEE Int. Conf. on Multisensor Fusion and Integration for Intelligent Systems (MFI)*, pages 1–7. IEEE, 2021. https://doi.org/10.1109/MFI52462.2021.9591166.
44. Daniel Casini, Tobias Blaß, Ingo Lütkebohle, and Björn B. Brandenburg. Response-time analysis of ROS 2 processing chains under reservation-based scheduling. In *Proc. 31st Euromicro Conf. on Real-Time Systems (ECRTS)*, volume 133 of *LIPIcs*, pages 6:1–6:23, 2019. https://doi.org/10.4230/LIPIcs.ECRTS.2019.6.
45. Harun Teper, Mario Günzel, Niklas Ueter, Georg von der Brüggen, and Jian-Jia Chen. End-to-end timing analysis in ROS2. In *Proc. IEEE Real-Time Systems Symposium (RTSS)*, pages 53–65. IEEE, 2022. https://doi.org/10.1109/RTSS55097.2022.00015.
46. Jürgen Walter, Christian Stier, Heiko Koziolek, and Samuel Kounev. An expandable extraction framework for architectural performance models. In *Companion Proc. 8th ACM/SPEC International Conference on Performance Engineering (ICPE)*, pages 165–170. ACM, 2017. https://doi.org/10.1145/3053600.3053634.
47. Manar Mazkatli, Martin Armbruster, David Monschein, Robert Heinrich, and Anne Koziolek. Continuous integration of architectural performance models with parametric dependencies – the CIPM approach. *Automated Software Engineering*, 32 (2): 54, 2025. https://doi.org/10.1007/s10515-025-00521-9.
48. Bob Lantz, Brandon Heller, and Nick McKeown. A network in a laptop: rapid prototyping for software-defined networks. In *Proc. 9th ACM SIGCOMM Workshop on Hot Topics in Networks (HotNets-IX)*, pages 19:1–19:6. ACM, 2010. https://doi.org/10.1145/1868447.1868466.
49. Manuel Peuster, Holger Karl, and Steven van Rossem. MeDICINE: Rapid prototyping of production-ready network services in multi-PoP environments. In *Proc. IEEE Conference on Network Function Virtualization and Software Defined Networks (NFV-SDN)*, pages 148–153. IEEE, 2016. https://doi.org/10.1109/NFV-SDN.2016.7919490.
50. Ali Basiri, Niosha Behnam, Ruud de Rooij, Lorin Hochstein, Luke Kosewski, Justin Reynolds, and Casey Rosenthal. Chaos engineering. *IEEE Software*, 33 (3): 35–41, 2016. https://doi.org/10.1109/MS.2016.60.
51. Christopher S. Meiklejohn, Andrea Estrada, Yiwen Song, Heather Miller, and Rohan Padhye. Service-level fault injection testing. In *Proc. ACM Symposium on Cloud Computing (SoCC)*, pages 388–402. ACM, 2021. https://doi.org/10.1145/3472883.3487005.
52. Paula Muñoz, Manuel Wimmer, Javier Troya, and Antonio Vallecillo. Measuring the fidelity of a physical and a digital twin using trace alignments. *IEEE Transactions on Software Engineering*, 50 (12): 3122–3145, 2024. https://doi.org/10.1109/TSE.2024.3462978.
53. Robert G. Sargent. Verification and validation of simulation models. *Journal of Simulation*, 7 (1): 12–24, 2013. https://doi.org/10.1057/jos.2012.20.
54. Jack P. C. Kleijnen. *Design and Analysis of Simulation Experiments*. Springer, 2nd edition, 2015. https://doi.org/10.1007/978-3-319-18087-8.
55. Marc C. Kennedy and Anthony O'Hagan. Bayesian calibration of computer models. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 63 (3): 425–464, 2001. https://doi.org/10.1111/1467-9868.00294.
56. Team SimPy. Simpy: Discrete event simulation for Python [software]. Version 4.1.1, https://pypi.org/project/simpy/4.1.1/ (accessed 9 September 2026), 2023.
57. Frank Wilcoxon. Individual comparisons by ranking methods. *Biometrics Bulletin*, 1 (6): 80–83, 1945. https://doi.org/10.2307/3001968.
