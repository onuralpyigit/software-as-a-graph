# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Containerised Counterpart

---

**Authors:** Ibrahim Onuralp Yigit and Feza Buzluca  
**Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins*  
*KaTeX-safe Markdown mirror generated directly from `latex/sections/*.tex` (26-page manuscript, 4 figures, 12 tables, 56 references).*

## Abstract

Distributed publish–subscribe systems, such as OMG Data Distribution Service (DDS) and Message Queuing Telemetry Transport (MQTT) deployments, exhibit non-local failure cascades emerging only at runtime. We present a model-driven method for a pre-deployment architectural digital twin prototype built around one typed graph metamodel with formalised structural and static semantic checks. One model yields a structural view for four simulators, a dependency view derived by seven formalised rules, and a containerised counterpart running on peer-to-peer Cyclone DDS or native Eclipse Mosquitto MQTT. A system-to-model calibrator maps shared traces back to a discrete-event queue-flow simulator and abstains on unidentifiable parameters. Because the counterpart is model-generated, we separate independent from shared mechanisms and count only independent agreement as fidelity evidence. In a blinded, pre-registered confirmatory study (124 runs across 16 topologies, including eight unseen models), we tested three claims across both middlewares. First, under brokerless DDS with single-core CPU caps, non-preemptive host-CPU pools did not improve median latency (1/8) and degraded tail latency (0/8, $p = 0.016$) relative to preemptive Linux scheduling, whereas calibrated independent stations matched tails closely. Second, on native Mosquitto, queueing-inverted transit calibration prevented instability and improved all four misspecified broker models while remaining regime-dependent overall (4/8). Third, nominal-relative drift detection achieved zero same-session false positives (0/12) and 100% recall at $1.50\times$ slowdowns (12/12) at declared 25% tolerances ($p = 0.00024$). Three independently written DDS and Mosquitto applications confirmed exact reactive crash cascades.

**Keywords:** Digital twin engineering; Model-driven engineering; Multi-view modelling; Publish–subscribe middleware; Simulation fidelity; Calibration

## Introduction

Publish–subscribe middleware—including OMG DDS [1], ROS 2 [2], Kafka [3] and MQTT [4]—underlies mission-critical systems such as air traffic management (ATM), autonomous vehicles and industrial control. Decoupling producers from consumers in space, time and synchronisation [5] simplifies system evolution, but hides non-local failure cascades that emerge only at runtime. Because continuous delivery rarely maintains a full staging environment for every change [6], engineers often assess architectural risk without executable evidence.

Digital twins couple a virtual model with a physical counterpart [7, 8]. Yet mapping studies report three persistent gaps: digital-twin engineering remains ad hoc [9, 10], model–system synchronisation is rarely formalised [11, 12], and fidelity is seldom bounded [13, 14].

**Problem, scope and why an emulated counterpart is a Digital Twin Prototype.** We present a model-driven method for a *pre-deployment architectural digital twin prototype* (DTP) in the open-source Software-as-a-Graph (SaG ) framework [15]. A natural question for any pre-deployment twin is whether coupling models to an *emulated* counterpart truly qualifies as a digital twin. Following Grieves & Vickers [7] and ISO 23247-1 [16], a DTP intentionally precedes any deployed physical asset (a digital twin *instance*, DTI); here, its physical role is played by a containerised counterpart compiled from one metamodel onto two real middleware stacks—peer-to-peer Cyclone DDS 11.0.1 and native Eclipse Mosquitto 2.0.21 MQTT 5.0—complemented by three independently written DDS and Mosquitto applications (§6.3). On Kritzinger et al. [17]'s integration ladder, the built system reaches a *batch digital-shadow* level against this counterpart, while live actuation on a deployed system is designed only (§7.2). Crucially, fidelity against an emulated counterpart proves how accurately virtual models capture real middleware transport, broker queueing, OS scheduling, crash cascades and parameter identifiability, while *not* claiming to validate production business logic or physical WAN links. Equally important, four core artefacts engineered here transfer directly to a deployed DTI without redesign: the formalised typed metamodel, the shared OpenTelemetry trace schema, the abstaining S2M calibrator and nominal-relative drift monitor, and the independence-bounded validation protocol (§7.2).

**Contributions.** Our work makes four contributions:

- **C1: Formalised multi-view graph metamodel (§3).** One typed graph with import-time structural and semantic checks yields two separated views: a raw structural view ($G_{\mathrm{struct}}$) for four failure and change simulators, and a dependency view ($G_{\mathrm{an}}$) derived by seven formalised graph-pattern rules, backed by executable parity tests.
- **C2: Dual-middleware model-to-system (M2S) generator (§4.1).** A deterministic compiler turns one platform-independent architecture, Quality-of-Service (QoS) contracts and unified fault specifications into runnable containers on either Cyclone DDS or native Eclipse Mosquitto MQTT, with trace links by construction, machine-readable caveats and four tested correctness properties.
- **C3: System-to-model (S2M) calibration and nominal-relative drift (§4.2).** A statistical calibrator maps a shared trace schema to discrete-event simulator parameters under a tolerance-based consistency relation. It abstains when parameters are unidentifiable, supports queueing-inverted black-box broker calibration, and uses nominal-relative drift detection to bypass constant simulator bias.
- **C4: Independence-bounded validation (§5).** Before comparing traces, we classify counterpart mechanisms as independent of or shared with the model and benchmark crash rankings against closed-form structural references. Across a blinded, pre-registered cross-middleware confirmatory study (124 runs across 16 topologies), partition sweeps and three standalone applications, this framework separates independent fidelity, shared-construction consistency, parameter recovery and genuine simulator divergences.

**Research questions and roadmap.** Our evaluation (§6) addresses four research questions:

- **RQ1 (Consistency):** How effectively do formalised checks and automated tests maintain semantic consistency across twin artefacts?
- **RQ2 (Calibration and drift):** Which simulator parameters are identifiable from traces, how well does calibration recover perturbations, and how accurate is nominal-relative drift detection across DDS and MQTT?
- **RQ3 (Fidelity and divergence):** Where does queue-flow simulation agree with independent DDS, Mosquitto and Linux OS behaviour, and where does it diverge?
- **RQ4 (Cost):** What is the computational cost of each twin service across delivery stages?

The rest of the paper is organised as follows. Section 2 reviews related work. Section 3 defines the metamodel, derivation rules and twin services, and Section 4 presents M2S generation and S2M calibration. Section 5 details our fidelity framework and pre-registered confirmatory design, Section 6 reports RQ1–RQ4, Section 7 discusses lessons, DTP-to-DTI transfer and threats to validity, and Section 8 concludes. Dependency derivation extends a reduced subset in Yigit & Buzluca [18]; a companion manuscript under review uses the failure simulators as ranking oracles without sharing results. Full tables, merged pre-registration protocols and reproduction scripts appear in Online Resource 1 (Tables S1–S28) and [15].

## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] distinguish three digital-twin forms: the digital twin *prototype* (DTP) built prior to physical deployment, the deployed *instance* (DTI) and the *aggregate* (DTA). Along a complementary axis, Kritzinger et al. [17] classify integration by data-flow automation, from *digital model* (manual exchange) through *digital shadow* (automated observation) to *digital twin* (automated actuation). Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [16] all stress that twin engineering requires a distinct counterpart and explicitly bounded fidelity.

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

From $G_{\mathrm{struct}}$, the analysis view $G_{\mathrm{an}}(\ell)$ projects derived `depends_on` edges onto a layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$ via seven graph-pattern rules (Table 2; Rules 1–5 extend Yigit & Buzluca [18]). Rules 1–2 apply noisy-OR across parallel mediating topics while capping transitive `uses` chains at three hops ($U^{\le 3}$); Rules 3, 4 and 7 lift dependencies onto hosts and $(h_1, h_2)$-vertex separators in `connects_to` using worst-case maxima; Rule 5 uses the harmonic mean to damp low-criticality library coupling; and Rule 6 links co-hosted brokers symmetrically for shared host fate, leaving workload interference and replica failover to dynamic simulation.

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

**Validation scope and maturity.** Trace-level fidelity assessment (§5–§6) focuses on $I_{\mathrm{dyn}}$, the sole simulator emitting message-level traces; §6.3 also benchmarks $G_{\mathrm{an}}$, $I^*$ and $I_{\mathrm{comp}}$ on crash rankings, while RQ1 and RQ4 span all four simulators. On Kritzinger et al. [17]'s ladder, the built system covers the digital model, the generated DTP counterpart (automated M2S) and a batch emulated digital shadow (automated S2M calibration, fidelity reporting and batch drift on engineer-triggered runs); live production DTI integration remains designed only (§7.2).

## Round-Trip Engineering: M2S Generation and S2M Calibration

Our M2S generator and S2M calibrator are intentionally asymmetric. M2S compiles $\mathcal{G}$ one-way into a containerised emulated counterpart, whereas S2M statistically estimates a parameter profile $\hat\theta$ for $I_{\mathrm{dyn}}$ from traces without rewriting $\mathcal{G}$. Because neither stage is a classical bidirectional lens [31, 32], we claim no round-trip BX laws. Instead, we check four executable correctness properties on M2S and define a tolerance-based consistency relation with explicit identifiability limits on S2M.

### Model to system (M2S): generating dual-middleware counterparts

M2S implements a deterministic compilation $\mathcal{M}: (\mathcal{G}, \mathcal{F}) \mapsto (\mathcal{P}, \mathcal{C}, \mathcal{A})$. Given a well-formed graph $\mathcal{G}$, unified fault list $\mathcal{F}$ and transport mode (`dds`, `mqtt` or `auto`, which selects MQTT when `Broker` vertices exist and peer-to-peer DDS otherwise), it produces a resolved deployment plan $\mathcal{P}$ (`deployment.json`), a Docker bundle $\mathcal{C}$ (one container per modelled host on a shared bridge), and timed chaos actions plus caveats $\mathcal{A}$. Compilation proceeds in three stages (Table 4; Tables S2–S3):

1. **Deployment plan resolution:** Resolves topic rates, QoS, broker routes, replicas, trigger policies and mean service times (sized to target utilisation $u = 0.65$) once into $\mathcal{P}$ using the simulators' own resolution functions.
2. **Platform-specific middleware mapping and stub runtime:** @@BLOCK3@@ Multi-hosted applications run lowest-ID active and 1 s warm-standby replicas. Application logic is replaced by timing stubs—publisher threads, one priority worker over bounded queues, and a WaitSet poller (DDS) or MQTT 5.0 client loop avoiding Python Global Interpreter Lock (GIL) callback stalls—supporting both a sleep mode and a CPU-bound mode burning GIL-releasing SHA-256 work under Docker container CPU caps matching `cpu_cores`.
3. **Build context, unified faults and trace links:** Emits $\mathcal{C}$ (using distinct DDS and MQTT Docker images) and compiles $\mathcal{F}$ into timed chaos actions (Table 4); unsupported fault modes log machine-readable `caveats`. Carrying modelled element IDs directly into containers, middleware topics and trace attributes establishes trace links by construction [11, 12].

**Table 4.** Summary of M2S mappings from $\mathcal{G}$ and `FaultSpec` to Cyclone DDS 11.0.1, Eclipse Mosquitto 2.0.21 (MQTT 5.0) and Docker chaos actions (Online Resource 1, Tables S2–S3, S26)

| Layer | Model / Fault Construct | Counterpart Realisation |
| --- | --- | --- |
| DDS QoS | `reliability`, `durability`, `history_depth`, `deadline`, `priority`, liveliness | `Reliable` (100 ms max blocking) / `BestEffort`; `Volatile`–`Persistent`; `KeepLast`($d$); `Deadline`; `TransportPriority` (0–3); `Liveliness.Automatic`(1 s) |
| MQTT QoS | `reliability`, `durability`, `deadline`, liveliness | QoS 1 / QoS 0; `retain` (latest 1 sample); `MessageExpiryInterval` ($\ge 1$ s); TCP keepalive ($\ge 2$ s); `priority` and `KeepLast` enforced locally + logged as caveats |
| Topology | Broker, replica, workload mode | Brokerless DDS peer-to-peer (or legacy `BrokerRelay`); MQTT native `mosquitto` C daemon per broker ($1883+i$); warm-standby replicas (1 s); `sleep` or CPU-capped `cpu` burn |
| Faults | Host / app / broker / network faults | `docker kill`/`start`/`pause`; polled control files (0.1 s; `SIGKILL`/`SIGSTOP` on native `mosquitto` PIDs); `tc` ingress drops over disconnected `connects_to` pairs |
| Caveats | Unsupported faults & QoS gaps | Buffer leak, redelivery storm, host omission, native-broker slowdown/omission/babbling, and MQTT QoS approximations logged as machine-readable `caveats` |

**Correctness properties.** Forty-four automated tests (34 DDS + 10 MQTT; Table S6) verify four executable M2S properties:

- **P1 (Plan preservation):** Resolved topics, routes, host residents and replicas match simulator resolution across both back-ends.
- **P2 (QoS and caveat mapping):** Data-only DDS and MQTT 5.0 QoS mappings and caveat generators match Table 4.
- **P3 (Fault compilation):** Supported faults target identical elements and unsupported modes emit explicit caveats.
- **P4 (In-process parity):** Without Docker, the stub runtime matches simulator stall sets and DDS-status counters (live middleware behaviour is evaluated in §6).

### System to model (S2M): telemetry, calibration and identifiability

Both $I_{\mathrm{dyn}}$ and both middleware counterparts emit one shared OpenTelemetry-shaped JSONL trace schema (`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`, `health`; §S3), eliminating dual-parser drift. From post-warm-up traces, S2M fits six parameter groups into $\hat\theta$ and abstains whenever traces lack identifying signal (thresholds in §S3):

1. *Outage-robust topic rates:* Recovers active publication rates while subtracting silence windows.
2. *Service-time distributions:* Fits mean and coefficient of variation (CV) for applications and instrumented brokers from delivery, deadline-miss and forward events.
3. *Workload burstiness:* Classifies periodic, Poisson or two-state Markov-modulated Poisson process (MMPP) arrivals; abstains on periodic runs.
4. *Observable trigger policies:* Infers *periodic*, *any-of*, *all-of* or `k_of_n:$K$` under discriminating input outages; abstains on fault-free traces.
5. *Post-partition recovery lag:* Estimates `rediscovery_delay_s` from partition heal; abstains on fault-free traces.
6. *Incremental EMA blending:* Smooths rolling re-calibration updates via an exponential moving average (EMA).

Parameters without observable trace signatures—staleness windows, latent burstiness, fault-free recovery lag and internal service times of unmodified black-box brokers (which emit no `forward` events)—are marked abstained by default. When calibrating against black-box MQTT brokers, an opt-in estimator reads client-observed publish-to-receive transit sojourn $\bar{W}_b$ (`transit_ms`, recorded before subscriber queueing) and applies M/M/1 sojourn inversion over calibrated broker arrival rate $\lambda_b$:

$$
S_b = \min\!\left(\frac{\bar{W}_b}{1 + \lambda_b \bar{W}_b},\; \frac{0.80}{\lambda_b}\right). \tag{3}
$$

This guarantees single-server stability ($\rho_b = \lambda_b S_b \le 0.80 < 1$) where naive substitution $S_b \leftarrow \bar{W}_b$ causes queue blow-up whenever $\lambda_b \bar{W}_b \ge 1$ (§6.3).

**Tolerance-based consistency.** To judge whether a calibrated simulator agrees with an observed trace $\tau$, we check four steady-state metrics $m \in \{\text{topic\_rate}, \text{delivery\_rate}, \text{latency\_p50}, \text{latency\_p95}\}$ plus overall deadline-miss share. For each metric $m$, let $s_m(\sigma,\tau;\varepsilon_m) = |\mathcal{E}_m|^{-1}\sum_{k\in\mathcal{E}_m}\mathbb{I}[|s_k-o_k|/|o_k|\le\varepsilon_m]$ be the fraction of shared entities whose simulated value $s_k$ stays within relative tolerance $\varepsilon_m$ of observed value $o_k$ (taking relative error as $0$ when $s_k=o_k=0$, and $\infty$ when $o_k=0<s_k$). Consistency holds when at least 80% of shared entities pass on every metric and deadline-miss share stays within $\varepsilon_{\mathrm{miss}}$:

$$
\mathrm{Cons}(\theta, \tau; \varepsilon) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau; \varepsilon_m\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le \varepsilon_{\mathrm{miss}}. \tag{4}
$$

Default tolerances are $\varepsilon^{\mathrm{def}} = (0.05, 0.10, 0.25, 0.35)$ and $\varepsilon_{\mathrm{miss}}^{\mathrm{def}} = 0.05$ (Table S4). Calibration always fits $\hat\theta$ on $\tau_{\mathrm{cal}}$ and evaluates Eq. (4) on a strictly disjoint trace $\tau_{\mathrm{eval}}$.

**Noise-calibrated vs. nominal-relative drift detection.** Simulator-vs-observed drift detection flags $\neg\mathrm{Cons}(\hat\theta, \tau_{\mathrm{new}}; \hat\varepsilon)$ separately for delivery and latency metric families. Unmodelled single-host transport offsets push raw simulator-vs-observation latency errors past 25%, causing declared defaults to trigger constant false alarms. A *noise-calibrated* detector (`calibrate_tolerances`) avoids false positives by setting $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$ across three nominal runs, but inflates p50 tolerances to 47–185% (§6.2). To avoid simulator-bias inflation when monitoring runtime regressions, our *nominal-relative drift detector* (`detect_baseline_relative_drift`) replaces the simulator reference $s_k$ with the per-entity median $\bar{o}_k$ of three nominal observed traces. Any constant simulator offset $\bar{o}_k - s_k$ cancels identically, keeping tolerances at the declared floors $\varepsilon^{\mathrm{def}}$ under leave-one-out jitter bounds. The two checks are complementary: Eq. (4) audits simulator-to-system fidelity, whereas nominal-relative drift monitors runtime regressions to trigger S2M re-calibration.

## Fidelity Assessment and Empirical Design

We operationalise fidelity across three trace dimensions (§5.1), separate independent evidence from shared construction (§5.1), and evaluate $I_{\mathrm{dyn}}$ through a blinded, pre-registered cross-middleware confirmatory study complemented by partition sweeps, model-tier crash benchmarks and three independently written DDS and Mosquitto applications (§5.2).

### Fidelity dimensions and independence analysis

Each advisory fidelity report compares one simulated ($I_{\mathrm{dyn}}$) trace against one observed trace along three dimensions:

1. **Steady state:** Per-entity relative errors checked against the tolerance-based consistency relation in Eq. (4).
2. **Fault response:** Observed impact $I_{\mathrm{obs}}(v)$ applies Eq. (1) directly to counterpart traces (reproducing engine $I_{\mathrm{dyn}}$ within $2\times 10^{-4}$ on simulated traces). Impact rankings are compared via Spearman's $\rho$ (reported only for $n \ge 5$ targets), and stall sets via Jaccard similarity $J$. A publisher is marked stalled if it remains silent for $\max(1\,\text{s}, 3/\hat r, 1.5\cdot\text{max pre-fault gap})$ until run end.
3. **Middleware status:** Counts of entities reporting non-zero DDS liveliness, deadline or sample-loss events, excluding unmodelled relay processes.

Because the generated counterpart is compiled from $\mathcal{G}$, reporting agreement that holds by construction as “fidelity” would be circular [53]. Table 5 classifies each counterpart mechanism prior to any trace comparison. Only the independent row counts as fidelity evidence, and every `hybrid-verify` report logs this scope bound.

**Table 5.** Independence analysis of the emulated counterpart. Only the independent row counts as fidelity evidence

| Counterpart part | Independent? | Consequence | Evaluated by |
| --- | --- | --- | --- |
| DDS delivery, discovery and liveliness; native Mosquitto TCP forwarding, QoS 0/1 and reconnect; Linux bridge and CFS scheduling; elapsed time; kills and `tc` partitions | yes | what fidelity results can speak to | Confirmatory C-H1, C-H2, C-H3; native MQTT crashes; partitions; standalone apps |
| Topic rates, service times, legacy DDS broker relays, queue bounds, failover rule, placement | no (same plan) | not independent fidelity evidence | Crash consistency ($\mathbf{R}_{\mathrm{infra}}$); perturbation recovery round trip |
| Trigger policies and late-drop handling | no (shared config) | reactive stub agreement is circular | Non-stub apps in §6.3 |
| Application logic | no (stubs) | excludes real business logic | Non-stub apps in §6.3 |

### Empirical design and pre-registered confirmatory study

All study protocols are unified and frozen in `docs/research/fidelity/PREREGISTRATION.md` [15] prior to execution. The unit of analysis is the *scenario*. We evaluate nested simulator arms alongside closed-form structural references ($\mathbf{R}, \mathbf{R}_{\mathrm{infra}}$, Eq. (2)) and static/graph tiers ($G_{\mathrm{an}}, I^*, I_{\mathrm{comp}}$):

- **S0:** Published baseline $I_{\mathrm{dyn}}$ engine (no broker stations, no host-CPU pools).
- **S1:** S0 plus DDS deadline semantics, per-process RNG streams and replica awareness (independent per-app stations).
- **S2:** Full simulator adding broker stations and shared host-CPU pools (`PriorityResource`) on top of S1.
- **S3:** S2 (or S1, denoted S3$_{\mathrm{S1}}$) calibrated on a strictly disjoint counterpart trace; on native MQTT, S3$_{\mathrm{abstain}}$ abstains on black-box broker times whereas S3$_{\mathrm{transit}}$ applies M/M/1 inversion (Eq. (3)).

**Exploratory motivation from preliminary DDS studies.** Preliminary corpus sweeps over Cyclone DDS (Study 1, $n = 8$, 2,738 runs; Study 2 and its blinded replications H2.1-rep [$n = 13$, 39 runs] and H2.3-rep [$n = 14$, 28 runs]; full matrices and protocol audits archived in Online Resource 1, Tables S9–S24) established three baseline findings that shaped our final confirmatory design:

1. *Closed-form crash equivalence:* On open-loop infrastructure crashes, static rate-weighted $\mathbf{R}_{\mathrm{infra}}$ matched or exceeded $I_{\mathrm{dyn}}$ on ranking in 6/8 topologies ($\rho = 0.993$ vs. $0.984$) and stall sets in 8/8 ($J = 1.000$ vs. $0.939$), proving that open-loop crash agreement is shared-construction consistency rather than dynamic fidelity.
2. *Parameter recovery round trip:* Under $+50\%/-35\%$ rate shifts and $2\times$ service slowdowns, blinded calibration (H2.3-rep, 28/28 valid runs) reduced disjoint delivery error on 14 of 14 topologies ($6.2\% \to 1.8\%$, HL $+0.078$, $p = 0.00012$).
3. *The `BrokerRelay` sleep-stub confound:* Although blinded H2.1-rep reduced sleep-stub p50 error on 11 of 13 topologies ($35.8\% \to 22.6\%$, $p = 0.0012$), a five-arm ablation (Table S21) revealed that M2S-emulated DDS `BrokerRelay` stations sleeping for the shared plan's `service_mean_s` drove 97% of that gain ($p = 0.0017$), while host-CPU pools added zero sleep-stub benefit ($p = 0.63$).

**Final pre-registered cross-middleware confirmatory study (C-H1, C-H2, C-H3).** Eliminating synthetic `BrokerRelay` sleeps cleanly separates peer-to-peer brokerless DDS from native Mosquitto MQTT. We therefore froze a clean, blinded confirmatory protocol (`PREREGISTRATION.md`, Part V) across **16 unique topologies**—including **eight brand-new unseen generated topologies** (four brokerless DDS and four brokered MQTT stored separately in `data/scenarios_confirmatory/` to keep the v1 corpus manifest untouched) plus eight existing topologies run with fresh seeds—comprising **124 Docker runs** (Table 6).

**Table 6.** Pre-registered cross-middleware confirmatory study design (124 blinded Docker runs across 16 unique topologies; 35 s runs, 5 s warm-up, 5-seed simulator median, strictly disjoint calibration and evaluation)

| Study | Question | $n$ (runs) | Configuration & arms | Pre-registered test & decision rule |
| --- | --- | --- | --- | --- |
| **C-H1** | Brokerless 1-core CPU-capped host pools (DDS) | 8 (32) | Brokerless DDS, `service_work="cpu"`, Docker `cpus=1` asserted per host ($u \approx 0.75$); S1 vs. S2 (and calibrated S3$_{\mathrm{S1}}$ vs. S3$_{\mathrm{S2}}$); 1 cal + 3 eval | Exact Wilcoxon (Holm across C-H1a p50 one-sided, C-H1b p95 two-sided); C-H1a confirmed iff $p_{\mathrm{Holm}} < 0.05$, $\mathrm{HL} > 0$, $\ge 6/8$ wins |
| **C-H2** | Native Mosquitto M/M/1 transit calibration (MQTT) | 8 (32) | Native Mosquitto 2.0.21 (`–transport mqtt`), sleep stubs; S2 vs. S3$_{\mathrm{abstain}}$ vs. S3$_{\mathrm{transit}}$ (plus S0); 1 cal + 3 eval | 4-way Holm one-sided exact Wilcoxon (S3$_{\mathrm{transit}}$ vs. S2 & S3$_{\mathrm{abstain}}$ on p50/p95); confirmed iff $p_{\mathrm{Holm}} < 0.05$, $\mathrm{HL} > 0$, delivery err $\le 0.05$ |
| **C-H3** | Nominal-relative drift: same-session FP & $1.50\times$ recall | 12 (60) | 6 brokerless DDS + 6 native MQTT; same-session 3 nominal fit + 1 held-out nominal (FP) + 1 pure $1.50\times$ slowdown (TP) | C-H3a: FP $\le 1/12$ and med p50 tol $\le 0.30$; C-H3b: recall $\ge 10/12$ (binomial $p < 0.02$), $\ge$ raw recall, narrower p50 tol (Wilcoxon $p < 0.01$) |

**Execution safeguards and environment.** All 124 confirmatory runs executed under strict two-phase blinding: Phase 1 (`confirmatory_study.py sweep`) imports zero simulator, calibrator or statistical modules (verified by AST test), runs globally shuffled schedules (keeping each C-H3 topology's 5 runs contiguous in one session), enforces container liveness and $\le 10\%$ rate error, and seals gzip archives with SHA-256 checksums before Phase 2 (`analyze`) unlocks. All Docker experiments ran on one Linux workstation: Intel Core i7-1370P (14 physical cores, 20 logical CPUs), 30 GiB RAM, Ubuntu Linux kernel `7.0.0-44-generic`, Docker `29.1.3`, Cyclone DDS 11.0.1 and Eclipse Mosquitto 2.0.21 (`paho-mqtt` 2.1.0; official `eclipse-mosquitto:2.0` image for the standalone IoT mesh). *Peak CPU p95* polls `docker stats` at 1 Hz over $[5\,\text{s}, T]$ (100% = one logical core) and takes the max container 95th percentile.

## Evaluation

Our byte-reproducible evaluation corpus [15] spans 33 WF1–WF3-validated architectural models and three independently written applications: (i) a synthetic 74-component ATM model with its two-tier switch variant (`atm_two_tier`) and 5-member scale family (29–444 components); (ii) eleven generated domain topologies and five hand-curated OSS-inspired topologies (Autoware, EdgeX, Home Assistant, Train-Ticket and cloud microservices; §7.3); (iii) eight brand-new unseen confirmatory topologies (four brokerless DDS and four brokered MQTT in `data/scenarios_confirmatory/`); and (iv) three standalone DDS and Mosquitto applications (§6.3).

### RQ1: Consistency across twin artefacts

Consistency is verified via executable specification tests rather than formal proof. A suite of 151 automated tests (Online Resource 1, Table S6) verifies WF1–WF3 enforcement across all 33 models (20,207 structural edges on the 25 committed models plus all eight confirmatory models, including malformed-graph and cyclic-`uses` rejection), rule-by-rule `depends_on` parity across simulator and repositories, substrate separation, byte-identical regeneration, M2S P1–P4 across Cyclone DDS and native Mosquitto (44 tests), `hybrid-verify` contracts, two-phase AST blinding and single-core CPU-cap assertions (6 tests), and nominal-relative drift checks.

These checks caught and pinned three silent defects during development: incomplete simulator re-derivation (covering only one of seven rules and silently zeroing $I_M$ scores), Rule 1 double counting of topics reachable both directly and via a library (shifting weights up to $\Delta w = 0.374$ on `av`), and an unrecognised `trigger_policy` schema key on the linear standalone DDS pipeline that silently defaulted `all_of` to `any_of` (producing a spurious $J = 0.50$ stall mismatch; §6.3).

### RQ2: Calibration identifiability, recovery and drift accuracy

**Identifiability and blinded parameter recovery.** On synthetic ATM, S2M recovers topic rates within 3%, service means and CVs within 1%, and observable trigger policies at 100%, while abstaining on staleness windows and periodic burstiness. Under parameter misspecification ($+50\%/-35\%$ shifts on 40% of topic rates and $2\times$ busiest-host service time), iterative calibration on Docker counterparts cut delivery error by 77–96% with monotonic three-window EMA convergence (Table S8). In our blinded 14-topology replication (H2.3-rep, 28/28 valid runs; Table S20), calibrated S3 reduced disjoint evaluation delivery error on 14 of 14 topologies: 5-seed median error fell from 6.2% to 1.8% (HL $+0.078$, 95% CI [$+0.021$, $+0.174$], $p = 0.00012$) while median p50 latency error fell from 0.360 to 0.284. Because these perturbations modify shared-plan parameters (Table 5), this confirms S2M as a parameter-recovery round trip through real Cyclone DDS rather than independent fidelity.

**Cross-middleware nominal-relative drift detection (Confirmatory C-H3).** Constant single-host transport offsets push raw simulator-versus-observation p50 errors past 25%, causing declared default tolerances to trigger 100% false positives (FPs) on nominal baselines (Table S11c). Noise-calibrating tolerances against raw simulator residuals eliminates nominal FPs but inflates the p50 threshold drastically—to 46.5–184.9% across our confirmatory topologies (median 56.0%; reaching 184.9% on `healthcare` due to synthetic broker-time overshoot; Table S28c)—blunting sensitivity to genuine slowdowns.

In our blinded confirmatory study C-H3 ($n = 12$: six brokerless DDS + six native Mosquitto MQTT topologies, 60/60 valid runs; Table 7), nominal-relative drift (§4.2) confirmed both pre-registered criteria:

- **C-H3a (Confirmed):** Same-session nominal FPs were **0/12** (0.0%, Clopper–Pearson 95% CI [0.0%, 26.5%]: 0/6 DDS, 0/6 MQTT), while p50 and p95 tolerances remained at the exact declared **25.0% / 35.0%** floors on all 12 topologies—less than half the raw noise-calibrated p50 median of 56.0% (exact one-sided Wilcoxon $p = 0.000244$).
- **C-H3b (Confirmed):** Under a pure $1.50\times$ busiest-host service slowdown (unchanged topic rates), nominal-relative drift achieved **12/12** latency recall (100.0%, 95% CI [73.5%, 100%], exact binomial $p = 0.000244$), with 11/12 flagged strictly on latency (only `realworld_autoware_ros2_brokerless` also flagged delivery).

Although raw noise-calibrated tolerances also reached 12/12 at $1.50\times$ across C-H3's clean DDS/MQTT baselines, our exploratory 6-topology DDS dose-response sweep ($1.25\times$–$3.00\times$; Table S24) shows where the narrower 25% floor matters: at a subtler $1.25\times$ slowdown ($u = 0.81$), nominal-relative drift doubled pure latency-only recall from 2/6 to 4/6 (and raised Study 1 CV H2.3 recall from 5/8 to 8/8; Online Resource 1, Table S24). One cross-session FP observed in that sweep on saturated (101% CPU) `autoware` against week-old baselines confirms that nominal references must reflect current host session load. Under a *periodic* $\to$ *all-of* shift, the residual diagnostic recovered *all-of* on 2 of 3 topologies and *any-of* on `atm`.

**Table 7.** Batch drift detection across confirmatory C-H3 ($n = 12$: 6 brokerless DDS + 6 native Mosquitto MQTT, 60/60 valid runs; Online Resource 1, Table S28c) and exploratory DDS dose-response ($n = 6$; Table S24)

| Detector configuration | C-H3 p50 tol. (med) | C-H3 p95 tol. | C-H3 FP | C-H3 $1.50\times$ lat. | Expl. $1.25\times$ lat. |
| --- | --- | --- | --- | --- | --- |
| Declared defaults (sim. vs. obs.) | 25.0% | 35.0% | 100% (fails) | — | — |
| Raw noise-calibrated (sim. vs. obs.) | 46.5–184.9% (56.0%) | 46.2–79.1% | 0/12 | 12/12 | 2/6 |
| **Nominal-relative (obs. vs. nom.)** | **25.0% (floor)** | **35.0% (floor)** | **0/12** | **12/12<sup>a</sup>** | **4/6** |

*<sup>a</sup>11/12 triggered strictly on latency; exact Wilcoxon comparing p50 tolerances: $p = 0.000244$. Same-session FPs are 0/6 on brokerless DDS and 0/6 on native MQTT.*

### RQ3: Agreement and divergence on independent behaviour

**Brokerless single-core CPU contention (Confirmatory C-H1).** Removing synthetic DDS broker relays isolates genuine OS scheduling under CPU contention. In confirmatory C-H1 ($n = 8$ brokerless Cyclone DDS topologies—four unseen generated and four existing—32/32 valid runs with verified Docker `cpus=1` per host and GIL-releasing `service_work="cpu"`, peak CPU p95 65.1–101.6%; Table S28a), adding SimPy's shared host-CPU pools (S2) over independent per-app stations (S1) *falsified* our hypothesis on both median and tail latency (Fig. 3):

- **C-H1a (p50, not confirmed):** S2 improved only **1/8** topologies (`conf_dds_robotics`, $0.428 \to 0.107$), while median p50 error worsened from **0.349** (S1) to **0.677** (S2) (HL $-0.246$, 95% CI [$-0.541$, $+0.058$], $p_{\mathrm{Holm}} = 0.980$).
- **C-H1b (p95, statistically significant degradation):** S2 improved **0/8** topologies, degrading median p95 error from **0.244** (S1) to **0.861** (S2) (HL $-0.650$, 95% CI [$-1.222$, $-0.247$], two-sided $p_{\mathrm{Holm}} = 0.0156$).
- **Calibrated secondary contrast (S3$_{\mathrm{S1}}$ vs. S3$_{\mathrm{S2}}$):** Calibrating independent per-app stations on a disjoint CPU-capped trace (S3$_{\mathrm{S1}}$) absorbed Linux Completely Fair Scheduler (CFS) time-sharing cleanly, achieving median p50 error **0.286** (4/8 inside 25%) and median p95 error **0.119** (**7/8 inside 35%**, range 0.064–0.379; Fig. 3). By contrast, calibrating shared host pools (S3$_{\mathrm{S2}}$) double-counted CFS contention already embedded in the observed service times, inflating median errors to 1.193 (p50) and 1.727 (p95; 0/8 wins on p95, HL $-1.498$, $p = 0.0078$; Table S28a).

The mechanism is structural: Linux CFS preemptively time-shares a single core in millisecond quanta across co-located threads, whereas SimPy's non-preemptive `PriorityResource` serialises each job to completion, causing severe head-of-line blocking at the tail. A near-zero service-time control additionally measured a 0.65–3.36 ms DDS/OS transport floor (Table S18).

![Figure 3](figures/fig3_ch1_cpu.png)

**Figure 3.** Confirmatory C-H1 on eight brokerless single-core CPU-capped Cyclone DDS topologies (32/32 valid runs, 5-seed median): arrows trace S1 (open circle) to non-preemptive host-CPU pool S2 (filled circle), which worsens p50 in 7/8 and significantly degrades p95 in 8/8 ($p_{\mathrm{Holm}} = 0.0156$); calibrated independent stations S3$_{\mathrm{S1}}$ (triangle) bring 7/8 tails inside the 35% dashed tolerance. $^{\star}$Unseen confirmatory topology

**Native Eclipse Mosquitto MQTT 5.0 back-end (Confirmatory C-H2 and broker faults).** Compiling brokered architectures onto native C Mosquitto 2.0.21 eliminated the Python relay overhead (cutting peak CPU from 102.3% to 37.0–40.9% on `homeassistant` and from 101.5% to 47.1–58.4% on `edgex`). In confirmatory C-H2 ($n = 8$: four unseen generated + four existing brokered topologies, 32/32 valid runs; Table 8), M/M/1-inverted transit calibration (S3$_{\mathrm{transit}}$, Eq. (3)) preserved $\rho < 1$ queue stability across all eight topologies (median delivery error **0.007** $\le 0.05$; whereas naive $\bar{W}_b$ assignment caused queue blow-up on 315 Hz `homeassistant` `B0`) and achieved the lowest overall median p50 error (0.300 vs. S0 0.356, S2 0.351, S3$_{\mathrm{abstain}}$ 0.358). However, 4-way Holm confirmatory tests did *not* establish universal superiority across all eight topologies (4/8 p50 wins, HL $+0.044$, $p_{\mathrm{Holm}} = 0.922$; 3/8 p95 wins, $p_{\mathrm{Holm}} = 1.000$).

Inspection of Table 8 reveals a sharp **4-versus-4 regime boundary**:

- On all **4/4 existing heterogeneous or misspecified models** (`homeassistant`, `edgex`, `healthcare`, `integration_hub`), where plan broker times diverged markedly from real Mosquitto transit (e.g. 50.0–59.1 ms plan vs. 8.6–14.6 ms observed on `healthcare`; 1.9–2.7 ms vs. 24.8–29.3 ms on `edgex`), S3$_{\mathrm{transit}}$ beat both S2 and S3$_{\mathrm{abstain}}$ on p50 in 4/4 (and p95 in 3/4), bringing `healthcare` (24.7% / 21.0%) and `integration_hub` (24.2% / 23.9%) inside the declared 25%/35% tolerances.
- On all **4/4 unseen generated balanced topologies**, default plan broker times (5.0–11.3 ms) already approximated observed single-host Mosquitto+client transit (6.6–16.2 ms), so S2 and S3$_{\mathrm{abstain}}$ attained 10.3–32.1% p50 error (19.6–30.7% p95), whereas M/M/1 exponential inversion slightly underpredicted periodic-arrival (M/D/1-like) transit (25.0–38.5% p50).

Thus, S3$_{\mathrm{transit}}$ should be enabled when observed broker transit diverges materially from nominal plan service times, while default abstention remains preferable when nominal broker parameters are already well calibrated.

**Table 8.** Confirmatory C-H2 on eight native Eclipse Mosquitto 2.0.21 MQTT 5.0 topologies (32/32 valid runs, 5-seed median; Online Resource 1, Table S28b). Bold marks the lowest error between S2, S3$_{\mathrm{abstain}}$ and S3$_{\mathrm{transit}}$

| Topology (CPU p95) | Plan / Obs. ms | p50: S2 / S3$_{\mathrm{abs}}$ / S3$_{\mathrm{trn}}$ | p95: S2 / S3$_{\mathrm{abs}}$ / S3$_{\mathrm{trn}}$ | Deliv. err | Regime |
| --- | --- | --- | --- | --- | --- |
| `conf_mqtt_building`$^{\star}$ (18.0%) | 5.0–9.3 / 15.2–16.2 | .321 / **.310** /.385 | **.287** /.307 /.373 | .002 | Balanced (M/D/1) |
| `conf_mqtt_grid`$^{\star}$ (13.7%) | 9.3–9.8 / 6.6–12.9 | .254 / **.245** /.288 | .218 / **.198** /.327 | .005 | Balanced (M/D/1) |
| `conf_mqtt_warehouse`$^{\star}$ (17.3%) | 6.1–10.9 / 8.8–15.5 | **.162** /.183 /.250 | .202 / **.198** /.251 | .008 | Balanced (M/D/1) |
| `conf_mqtt_clinic`$^{\star}$ (14.0%) | 9.5–11.3 / 6.8–12.5 | .120 / **.103** /.312 | .219 / **.196** /.313 | .006 | Balanced (M/D/1) |
| `homeassistant` (37.0%) | 2.1–6.1 / 3.0–10.1 | .449 /.416 / **.314** | .343 / **.306** /.353 | .007 | Misspecified (win) |
| `edgex` (47.1%) | 1.9–7.7 / 1.4–29.3 | .694 /.680 / **.428** | .523 /.599 / **.436** | .010 | Misspecified (win) |
| `healthcare` (7.1%) | 50.0–59.1 / 8.6–14.6 | .467 /.406 / **.247** | .269 /.268 / **.210** | .032 | Misspecified (win) |
| `integration_hub` (14.3%) | 5.8–11.6 / 2.7–14.7 | .381 /.415 / **.242** | .326 /.378 / **.239** | .032 | Misspecified (win) |
| **Median ($n = 8$)** | — | .351 /.358 / **.300** | **.278** /.287 /.320 | **.007** | 4/4 misspec. win |

*$^{\star}$Unseen confirmatory topology. S0 medians: 0.356 (p50), 0.247 (p95). Delivery error reported for S3$_{\mathrm{transit}}$ ($\le 0.05$ stability bound).*

Across 13 `mosquitto` `SIGKILL` and host `docker kill` probes on three brokered topologies (44-run native MQTT fault sweep, 36.4 min; Table S26), stall sets matched exactly ($J = 1.000$ on 13/13; 15/15 on `homeassistant` `N0`, 9/9 on `edgex` `N0`) and `edgex` impacts agreed within $\le 0.017$, yet two genuine architectural divergences surfaced:

1. *Standby-broker calibration blindness:* On `homeassistant`, crashing active broker `B0` failed traffic over to idle standby `B2`; because `B2` carried zero nominal traffic, S2M abstained and retained its 6.08 ms plan time, saturating $I_{\mathrm{dyn}}$ on failover (0.899 vs. observed 0.179, $\mathbf{R}_{\mathrm{infra}}$ 0.180).
2. *Broker-mediated replica split-brain:* On `healthcare`, crashing `B0` or `N7` severed replica heartbeats routed through `B0`, causing all 20 warm-standby replicas to promote simultaneously and double deliveries (observed $-0.142$ vs. simulated 0.235; `N7` observed 0.353 vs. simulated 0.552), a coupling hazard absent from peer-to-peer DDS.

**Network partitions and model-tier crash benchmarks.** Across ten topologies spanning both middlewares (seven DDS topologies including a 10 s `SW0` switch crash exercising Rule 7 on `atm_two_tier`, plus three native Mosquitto topologies; Tables S13, S26), 10 s `tc` host cuts exposed parallel recovery and buffering trade-offs. On Cyclone DDS, Simple Participant Discovery Protocol (SPDP) peer rediscovery added 0.21–4.39 s median lag (extending `BEST_EFFORT` outages to 11.8–12.7 s), whereas Real-Time Publish–Subscribe (RTPS) reliable writer-cache replay shortened `RELIABLE` outages below 10 s (down to zero loss on a 3 s cut); adding scalar $\hat\tau_{\mathrm{redisc}} = 0.59$ s improved held-out $I_{\mathrm{dyn}}$ impact on 3 of 5 topologies and cross-loss on 2 of 5. On native Mosquitto, all cross-partition streams resumed (9/9, 11/11, 18/18) with 0.68–2.14 s TCP/MQTT keepalive reconnect lag, while QoS 1 buffering shortened `healthcare`'s outage to 6.20 s. Both middlewares therefore require joint rediscovery and reliable-buffering models.

Benchmarking all model tiers against observed crashes ($n = 8$; Table S23) separates criticality prioritisation from message-volume loss. QoS-weighted static and graph tiers—$G_{\mathrm{an}}$ in-degree/PageRank ($\rho = 0.399$–$0.441$ publisher, $0.641$–$0.649$ infrastructure), $I^*$ ($\rho = 0.485$ publisher) and $I_{\mathrm{comp}}$ ($\rho = 0.467$/$0.493$)—rank by $w(t)$ rather than raw rate $r_t$ (§7). Once rates enter, closed-form $\mathbf{R}$ ($\rho = 0.931$ vs. S2 0.916) and $\mathbf{R}_{\mathrm{infra}}$ match or beat $I_{\mathrm{dyn}}$: in Fig. 4, $\mathbf{R}_{\mathrm{infra}}$ matches or beats S2 on ranking in 6/8 ($\rho = 0.993$ vs. 0.984) and stall sets in 8/8 ($J = 1.000$ vs. 0.939; 42/42 brokers stalling none), confirming open-loop crash agreement as *shared-construction consistency*.

![Figure 4](figures/fig5_infra.png)

**Figure 4.** Open-loop infrastructure crashes ($n = 8$ topologies; Online Resource 1, Table S11): S2 (circle) vs. closed-form $\mathbf{R}_{\mathrm{infra}}$ (diamond) against observed counterpart; $\mathbf{R}_{\mathrm{infra}}$ matches or beats S2 on stalls in 8/8 and ranking in 6/8

**Three independently authored applications.** Beyond generated stubs, we validated the twin on two brokerless Cyclone DDS robotics apps (real Interface Definition Language (IDL) structs) and one native MQTT IoT mesh (two official `eclipse-mosquitto:2.0` containers plus five `paho-mqtt` services), all running GIL-releasing SHA-256 CPU work with zero SaG imports and manual JSONL tracing (Table 9; Tables S15, S25, S27). On the four-container linear DDS pipeline (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`), single-trace calibration brought p95 error to 9.6% (p50 stayed 36.8% near the sub-2 ms DDS/OS floor); after the `trigger_policy` fix (§6.1), reactive $I_{\mathrm{dyn}}$ matched all three host crashes within 0.004 ($J = 1.000$) and recovered `planner` $\to$ `all_of`. On the seven-container branching/fan-in DDS mesh (six crashable hosts), $I_{\mathrm{dyn}}$ achieved $\rho = 1.000$ and 6/6 exact selective stalls (distinguishing `H_tracker`'s dual cascade from `H_lidar`'s branch cascade and surviving disjunctive paths), while S2M recovered both `all_of` and `any_of` policies. Corpus-calibrated $\hat\tau_{\mathrm{redisc}} = 0.59$ s lowered 10 s partition outage error on both DDS apps (though observed SPDP lags remained 2.26–2.46 s).

In the seven-container Mosquitto MQTT IoT mesh, `temp_sensor` (QoS 0) and `motion_sensor` (QoS 1) route via `B_ingest` to `env_aggregator` (`any_of`) and `hvac_controller` (`all_of`), actuating `building_actuator` via `B_control`. While S3$_{\mathrm{abstain}}$ retained synthetic broker times (p50 error 3.44), M/M/1-inverted S3$_{\mathrm{transit}}$ placed both p50 (21.4%) and p95 (23.8%) inside the declared 25%/35% tolerances with zero delivery error (Table 9). Across all six crashes, $I_{\mathrm{dyn}}$ achieved $\rho = 1.000$, 6/6 exact stalls and max residual $\le 0.007$ (separating `H_broker_ingest`'s dual cascade, 0.988 vs. 0.995, from `H_broker_control`'s non-stalling cut, 0.164 vs. 0.165); S2M recovered `hvac_controller` $\to$ `all_of` and abstained on `env_aggregator` because no single crash entered both partial- and total-staleness states. Isolating `H_broker_ingest` for 10 s exposed 1.18 s reconnect lag (10.89 s outage), and transferring the out-of-sample 3-topology MQTT median lag ($\hat\tau_{\mathrm{mqtt}} = 0.89$ s; Table S26) cut outage error from 0.86 s to 0.03 s.

**Table 9.** Validation on three independently written applications—two brokerless Cyclone DDS and one native `eclipse-mosquitto:2.0` MQTT 5.0 mesh (Online Resource 1, Tables S15, S25, S27). All use SHA-256 CPU work and zero SaG imports

| Application | Cal. error (deliv. / p50 / p95) | Crash $\rho$ | Stall $J$ (max res.) | Recovered policies | 10 s partition err |
| --- | --- | --- | --- | --- | --- |
| 4-container DDS pipeline (3 hosts) | 0.000 / $20.3\!\to\!0.368$ / $28.9\!\to\!0.096$ | —<sup>a</sup> | 3/3, $1.000$ ($\le 0.004$) | `planner` $\to$ `all_of` | $1.70\!\to\!1.10$ s (lag 2.26 s) |
| 7-container DDS mesh (6 hosts) | 0.000 / $8.35\!\to\!0.468$ / $33.0\!\to\!0.389$ | **1.000** | **6/6, 1.000** ($\le 0.013$) | `planner_node` $\to$ `all_of`; `safety_node` $\to$ `any_of` | $1.37\!\to\!0.77$ s<sup>b</sup> (lag 2.46 s) |
| 7-container MQTT IoT mesh (2 brokers + 4 hosts) | 0.000 / $7.81\!\to\!\mathbf{0.214}$ / $3.89\!\to\!\mathbf{0.238}$ | **1.000** | **6/6, 1.000** ($\le 0.007$) | `hvac_controller` $\to$ `all_of` (`env_aggregator` abstained<sup>c</sup>) | $0.86\!\to\!0.03$ s<sup>d</sup> (lag 1.18 s) |

*<sup>a</sup>Spearman $\rho$ omitted for $n < 5$ (§5.1). <sup>b</sup>Cross-loss error drops $0.046 \to 0.026$. <sup>c</sup>No single crash enters both partial- and total-staleness states for `any_of`. <sup>d</sup>Out-of-sample transfer of 3-topology MQTT median lag ($\hat\tau_{\mathrm{mqtt}} = 0.89$ s; rel-loss error $0.029 \to 0.001$; in-sample $\hat\tau = 1.18$ s gives 0.32 s).*

Table 10 summarises all pre-registered confirmatory claims alongside their evidence class.

**Table 10.** Summary of pre-registered confirmatory hypotheses across brokerless Cyclone DDS and native Mosquitto MQTT 5.0 (Online Resource 1, Tables S20, S28)

| Claim | Wins | Effect / 95% CI | $p$ | Outcome | Evidence class |
| --- | --- | --- | --- | --- | --- |
| C-H1a: DDS 1-core p50 (S1 vs. S2) | 1/8 | HL $-0.246$ [$-0.541, +0.058$] | 0.980<sup>a</sup> | not confirmed | indep. (OS/DDS) |
| C-H1b: DDS 1-core p95 (S1 vs. S2) | 0/8 | HL $-0.650$ [$-1.222, -0.247$] | **0.0156**<sup>a</sup> | **S2 degrades p95** | indep. (OS/DDS) |
| C-H2a/b: MQTT p50 (S3$_{\mathrm{trn}}$ vs. S2/S3$_{\mathrm{abs}}$) | 4/8 | HL $+0.044$ [$-0.113, +0.203$] | 0.922<sup>b</sup> | regime-dep. (4/4 misspec.) | indep. (Mosquitto) |
| C-H2c/d: MQTT p95 (S3$_{\mathrm{trn}}$ vs. S2/S3$_{\mathrm{abs}}$) | 3/8 | HL $-0.011$ [$-0.095, +0.073$] | 1.000<sup>b</sup> | not confirmed | indep. (Mosquitto) |
| **C-H3a**: Drift same-sess. FP (DDS+MQTT) | **0/12** | 95% CI [0.0%, 26.5%]; tol 25% | **0.00024**<sup>c</sup> | **confirmed** | indep. (DDS+MQTT) |
| **C-H3b**: Drift $1.50\times$ lat. recall | **12/12** | 95% CI [73.5%, 100%] | **0.00024**<sup>d</sup> | **confirmed** | indep. (DDS+MQTT) |
| **Perturbation recovery**: deliv. (S2 vs. S3) | **14/14** | HL $+0.078$ [$+0.021, +0.174$] | **0.00012** | **confirmed** | parameter recovery |

*<sup>a</sup>2-way Holm exact Wilcoxon (one-sided p50, two-sided p95). <sup>b</sup>4-way Holm exact Wilcoxon (C-H2a/c CIs shown; C-H2b/d: [$-0.126, +0.177$] / [$-0.098, +0.111$]). <sup>c</sup>One-sided exact Wilcoxon comparing nominal-relative (25.0%) vs. raw (56.0%) p50 tolerances. <sup>d</sup>Exact one-sided binomial test vs. 0.50.*

### RQ4: Cost of twin services and counterpart

Single-machine costs span five orders of magnitude, from sub-second commit checks to multi-hour counterpart sweeps (Table 11). On `atm`, `hybrid-verify` screened 39 faults in simulation and probed 8 shortlisted targets on Docker in 107.4 min—roughly $5\times$ cheaper than exhaustive probing—attaining $\rho = 1.000$ on primary crash targets while logging five unsupported host-omission caveats. This tiering supports graph checks per commit, $I_{\mathrm{dyn}}$ screening per change set, shortlisted Docker probes at milestones and full confirmatory sweeps periodically.

**Table 11.** Measured single-machine cost of twin services and containerised counterpart sweeps

| Artefact | Workload | Cost |
| --- | --- | --- |
| Change gate (analysis + checks) | ATM scale family, 29–444 components | 0.01–1.01 s |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152) | 0.06–0.45 s |
| Queue-flow simulator ($I_{\mathrm{dyn}}$) | per fault (`atm`/`av`); 5-seed whole corpus | 1.5–4.3 s (12.7 CPU-h) |
| Hybrid verification (in-process / Docker) | `tiny_system` (17); `atm` (39 screened, 8 probed $\times$ 3) | 54.2 s; 107.4 min |
| Confirmatory suite (DDS + Mosquitto) | C-H1 (32) + C-H2 (32) + C-H3 (60) = 124 runs | 95.3 min ($\approx$46 s/run) |
| Native MQTT fault & standalone sweeps | 3-topology crash/partition (44 runs); IoT mesh (18 runs) | 36.4 min; 12.9 min |
| Preliminary DDS sweeps | 1 run; H2.3-rep (28); H2.1-rep (39); Study 1 (2,738) | $\approx$71 s; 34.9 m; 47.4 m; $\approx$56 h |

## Discussion and Threats to Validity

### Engineering lessons and scope of model tiers

Our cross-middleware evaluation on Cyclone DDS and Eclipse Mosquitto (leaving Kafka untested) yields three concrete engineering lessons for pre-deployment architectural digital twins. First, compiling both virtual simulators and the containerised counterpart from one typed metamodel $\mathcal{G}$ with one OpenTelemetry trace schema creates trace links by construction (§4.1), keeps shared assumptions enumerable (Table 5) and removes dual-parser drift. Second, pre-registered falsification, causal ablations and closed-form baselines prevent shared-construction agreement or synthetic stub sleeps from masquerading as fidelity: C-H1 falsified non-preemptive host-CPU pooling against preemptive Linux CFS ($p_{\mathrm{Holm}} = 0.0156$ tail degradation), showing that calibrated independent stations (S3$_{\mathrm{S1}}$, median p95 error 11.9%) outperform uncalibrated or calibrated non-preemptive pools; C-H2 separated misspecified broker models where M/M/1 transit calibration wins cleanly (4/4) from already-balanced periodic plans where exponential inversion underpredicts (4/4); and C-H3 confirmed nominal-relative drift across both middlewares (0/12 FP, 12/12 recall at the 25% floor, $p = 0.00024$). Third, explicit abstention, automated parity checks (§6.1) and tiered execution (Table 11) keep verification honest and affordable across delivery cadences.

The modest correlation between the static/graph tiers ($G_{\mathrm{an}}$, $I^*$, $I_{\mathrm{comp}}$) and observed crash delivery loss ($\rho = 0.40$–$0.65$; §6.3, Table S23) reflects their intended role. Those sub-second tiers support development-time change-impact analysis ($I_M$) and QoS-weighted criticality prioritisation in CI, ranking low-rate safety-critical `RELIABLE` topics ahead of high-rate `BEST_EFFORT` streams; runtime message-volume loss depends on raw rates $r_t$ captured by closed-form baselines ($\mathbf{R}$, $\mathbf{R}_{\mathrm{infra}}$).

Because $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ match $I_{\mathrm{dyn}}$ on open-loop crash rankings, discrete-event simulation earns its runtime strictly on dynamic behaviour across four maturity levels:

1. *Reactive cascades (validated):* All three independently authored DDS and Mosquitto apps confirmed exact selective `all_of`/`any_of` and broker-induced stalls ($\rho = 1.000$, $J = 1.000$).
2. *Steady-state timing and calibration (regime-bounded):* On brokerless CPU-capped DDS, calibrated independent stations (S3$_{\mathrm{S1}}$) capture preemptive CFS timing far better than non-preemptive host pools; on native Mosquitto, M/M/1-inverted calibration prevents $\rho > 1$ instability and fixes misspecified broker plans (4/4) while remaining unnecessary when plan times already match periodic transit.
3. *Network partitions (partially modelled):* Both DDS (SPDP rediscovery and RTPS replay) and Mosquitto (TCP/MQTT reconnect and QoS 1 replay) confirm that rediscovery lag and reliable buffering must be modelled jointly.
4. *Queue overflow and back-pressure (unvalidated):* Nominal full-rate traffic did not saturate bounded queues and remains untested.

### From pre-deployment DTP to deployed DTI

A recurring question for pre-deployment twins is whether coupling models to an *emulated* counterpart truly qualifies as a digital twin. In Grieves & Vickers [7] and ISO 23247-1 [16], a *digital twin prototype* (DTP) intentionally precedes any deployed physical asset (a digital twin *instance*, DTI), supporting design-time verification before production code or hardware exists. Against our containerised DDS and Mosquitto counterparts, SaG operates at a *batch digital-shadow* level on Kritzinger et al. [17]'s ladder. Emulation fidelity proves how accurately the virtual models reproduce real middleware transport, broker queueing, OS scheduling, crash cascades and parameter identifiability, while explicitly *not* proving fidelity to production business logic or physical WAN links.

Crucially, transitioning from this pre-deployment DTP to a live DTI of a deployed system does not discard the core engineering artefacts (Table 12). Four components transfer directly unchanged: the formalised typed metamodel $\mathcal{G}$ (WF1–WF3 and Rules 1–7), the shared OpenTelemetry JSONL trace schema (already validated on three zero-SaG -import standalone apps), the abstaining S2M calibrator and nominal-relative drift monitor, and the independence-bounded validation protocol. Reaching a live DTI requires replacing the M2S containerised stubs with instrumented production services and adding three designed-only operational capabilities: continuous telemetry ingestion through OpenTelemetry collectors, topology-drift diffing proposing engineer-reviewed model repairs rather than silent rewrites, and engineer-in-the-loop actuation for auditable changes. Calibration and same-session nominal-relative referencing must precede live drift alarms so host-load shifts remain separated from constant simulator bias.

**Table 12.** Transferability of built DTP artefacts to a deployed production DTI

| Artefact | DTI transfer | Role in deployed DTI |
| --- | --- | --- |
| Metamodel $\mathcal{G}$, WF1–WF3, Rules 1–7 | Direct (unchanged) | Single architectural source of truth, change gates and criticality tiers |
| Shared OTel JSONL trace schema | Direct (unchanged) | Decoupled telemetry contract; emitted by production OTel collectors or sidecars |
| S2M calibrator, abstention & nominal-relative drift monitor | Direct (unchanged) | Maps live traces to $I_{\mathrm{dyn}}$, abstains on unidentifiable/idle standby paths, detects latency drift without bias inflation |
| Independence analysis & fidelity protocol | Direct (unchanged) | Distinguishes architectural assumptions from live middleware/OS divergences |
| M2S containerised stubs & chaos runner | Replaced in DTI | Replaced by deployed services; retained offline for pre-release regression testing |
| Continuous ingestion, topology diff & actuation | Added (designed) | Streaming collector ingest, engineer-reviewed topology repair proposals, auditable deployment gates |

### Threats to validity

**Construct validity.** Observed impact $I_{\mathrm{obs}}$ adopts $I_{\mathrm{dyn}}$'s delivery-loss definition, and Jaccard similarity ignores partial stalls. Trace-level fidelity covers $I_{\mathrm{dyn}}$ only, while $G_{\mathrm{an}}$, $I^*$ and $I_{\mathrm{comp}}$ are benchmarked on crash rankings (Table S23). The five OSS-inspired topologies combine documented component names with author-chosen rates, QoS and placement, and ATM and the eight confirmatory models are synthetic. Nominal-relative drift restores the 25% p50 floor across both DDS and MQTT, but assumes nominal baselines match current host load, as demonstrated by one exploratory cross-session false positive on saturated `autoware` (§6.2).

**Internal validity.** Shared assumptions are declared upfront in Table 5. In preliminary sleep-stub DDS sweeps, `BrokerRelay`'s shared-plan sleeps drove 97% of S0 $\to$ S2 latency gain (Table S21); eliminating synthetic relays in C-H1 and C-H2 isolated genuine OS and Mosquitto dynamics. Two simulator model mismatches directly explained C-H1 and C-H2 non-confirmations: non-preemptive SimPy host pools versus preemptive Linux CFS scheduling (C-H1b, $p_{\mathrm{Holm}} = 0.0156$), and M/M/1 exponential inversion under periodic arrivals on balanced topologies (C-H2). Earlier protocol deviations in preliminary Study 2 (Table S12) are archived separately and excluded from all confirmatory inferences in Table 10, which rest solely on blinded, SHA-256-sealed runs verified by AST blinding guards.

**External validity.** All Docker experiments executed on a single Linux workstation over a local Docker bridge, omitting multi-host physical NICs, propagation delay, switch hardware and clock skew; validating multi-host deployments remains necessary future work. Fault injection covers kills, pauses and `tc` drops only. Our three standalone apps run real SHA-256 CPU work with zero SaG imports (including official `eclipse-mosquitto:2.0`), yet remain author-written, single-host and manually instrumented; Kafka and C++/ROS 2 back-ends remain future work, and Rule 7 is exercised only on `atm_two_tier`.

**Conclusion validity.** Corpus topologies are generated or hand-curated rather than randomly sampled from industry, so $p$-values describe this corpus only. All confirmatory hypotheses used exact non-parametric tests with Holm–Bonferroni family-wise correction and Hodges–Lehmann CIs. Even with $n = 8$–$12$ topologies per confirmatory block, scenario-level binomial CIs remain moderately wide (e.g. 0/12 FP has 95% CI [0.0%, 26.5%]); larger multi-host corpora would tighten interval estimates.

## Conclusion

We presented a model-driven engineering method for a pre-deployment architectural digital twin prototype of distributed publish–subscribe systems. One typed graph metamodel—with formalised WF1–WF3 checks, explicit criticality weights, seven dependency rules and 151 automated parity tests—drives four failure and change simulators. From the same model, a deterministic M2S compiler generates containerised counterparts on peer-to-peer Cyclone DDS and native Eclipse Mosquitto MQTT with four tested correctness properties, while an S2M calibrator maps shared traces back to discrete-event parameters, abstaining when identifying signal is absent and pairing fidelity checks with nominal-relative drift detection.

A blinded, pre-registered cross-middleware confirmatory study (124 runs across 16 topologies, including eight unseen models), complemented by partition sweeps, cross-tier crash benchmarks and three independently written DDS and Mosquitto applications, demonstrated why independent fidelity, shared-construction consistency and parameter recovery must remain separate. Confirmatory testing yielded three decisive results: (i) under single-core CPU-capped brokerless DDS, non-preemptive host-CPU pools failed to improve median latency (1/8) and significantly degraded tails (0/8, $p_{\mathrm{Holm}} = 0.0156$) against preemptive Linux CFS, whereas calibrated independent stations matched 7/8 tails inside 35%; (ii) on native Mosquitto, M/M/1-inverted transit calibration guaranteed queue stability and improved all four misspecified broker models while proving unnecessary on already-balanced periodic topologies; and (iii) nominal-relative drift detection achieved zero same-session false positives (0/12) and 100% recall at $1.50\times$ slowdowns (12/12) while holding declared 25% latency tolerances ($p = 0.00024$). Alongside exact reactive crash cascades on all three standalone apps, these experiments exposed concrete divergence sources—DDS/OS transport floors, SPDP rediscovery, RTPS and QoS 1 replay, standby-broker calibration blindness, broker-mediated replica split-brain and preemptive CFS scheduling—while establishing four reusable artefacts that transfer directly from this DTP to a deployed DTI. Future work will extend the prototype to multi-host deployments with physical network latency, preemptive processor-sharing and M/D/1 queueing models, joint rediscovery–replay partition models, production C++/ROS 2 and Kafka back-ends, and the live digital-twin capabilities in §7.2.

## Statements and Declarations

**Funding.** No funds, grants or other support were received.

**Competing interests.** The authors have no relevant financial or non-financial competing interests to declare.

**Author contributions.** **[TBD: CRediT statement, also entered in the submission system]**.

**Data and code availability.** The SaG framework, Online Resource 1 (`docs/research/edt-sosym/SUPPLEMENT.md`, Tables S1–S28), unified frozen pre-registration protocols (`docs/research/fidelity/PREREGISTRATION.md`), unseen confirmatory topologies (`data/scenarios_confirmatory/`), archived SHA-256-sealed traces, all three standalone applications (`examples/independent_dds_pipeline/`, `examples/independent_dds_mesh/`, `examples/independent_mqtt_iot/`) and reproduction scripts are available at [15], release **[TBD: paper-release tag]**, and will be archived at **[TBD: repository URL]** with persistent identifier **[TBD: Zenodo DOI]**.

**Prior and concurrent work.** Dependency derivation extends a smaller subset published in Yigit & Buzluca [18]. A companion manuscript under review at the Journal of Systems and Software uses the failure simulators as ranking oracles for learned criticality prediction without sharing results. A separate tool paper in preparation addresses modelling, quality diagnosis and refactoring without overlapping the twin method or evaluation reported here.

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
16. ISO. ISO 23247-1:2021 automation systems and integration –- digital twin framework for manufacturing –- part 1: Overview and general principles. Technical report, International Organization for Standardization, 2021.
17. Werner Kritzinger, Matthias Karner, Georg Traar, Jan Henjes, and Wilfried Sihn. Digital twin in manufacturing: A categorical literature review and classification. *IFAC-PapersOnLine*, 51 (11): 1016–1022, 2018. https://doi.org/10.1016/j.ifacol.2018.08.474.
18. Ibrahim Onuralp Yigit and Feza Buzluca. A graph-based dependency analysis method for identifying critical components in distributed publish–subscribe systems. In *Proc. IEEE Int. Conf. on Recent Advances in Systems Science and Engineering (RASSE)*, pages 1–9, 2025. https://doi.org/10.1109/RASSE64831.2025.11315354.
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
