# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Containerised Counterpart

---

**Authors:** Ibrahim Onuralp Yigit and Feza Buzluca  
**Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins*  
*KaTeX-safe Markdown mirror generated directly from `latex/sections/*.tex` (28-page manuscript, 4 figures, 11 tables, 57 references).*

## Abstract

Distributed publish–subscribe systems, such as OMG Data Distribution Service (DDS) and Message Queuing Telemetry Transport (MQTT) deployments, exhibit non-local failure cascades emerging only at runtime. We present a model-driven method for a pre-deployment architectural digital twin prototype built around one typed graph metamodel with formalised structural and static semantic checks. One model yields a structural view for four simulators, a dependency view derived by seven formalised rules, and a containerised counterpart running on Cyclone DDS or native Eclipse Mosquitto MQTT. A system-to-model calibrator maps shared traces back to a discrete-event queue-flow simulator and abstains on unidentifiable parameters. Because the counterpart is model-generated, we classify mechanisms as independent or shared and count only independent agreement as fidelity evidence. In a blinded replication across 13 full-rate DDS topologies, our full simulator reduced median-latency error on 11 of 13 (36% to 23%), yet a five-arm ablation and brokerless control revealed that emulated broker relays drove 97% of that sleep-stub gain via shared-plan service times. Compiling three brokered topologies onto native Mosquitto eliminated synthetic relay bias, exposed standby-failover and replica split-brain divergences, and cut error via queueing-inverted transit calibration. Network partitions exposed DDS peer rediscovery and MQTT reconnect lags, while crash rankings matched closed-form references. Blinded calibration cut delivery error on 14 of 14 perturbed topologies, and nominal-relative drift restored 25% latency tolerances (6 of 6 slowdowns caught). Finally, three independently written apps—two brokerless DDS and one native Mosquitto mesh—confirmed exact reactive crash stalls.

**Keywords:** Digital twin engineering; Model-driven engineering; Multi-view modelling; Publish–subscribe middleware; Simulation fidelity; Calibration

## Introduction

Publish–subscribe middleware—including OMG DDS [1], ROS 2 [2], Kafka [3] and MQTT [4]—underlies mission-critical systems such as air traffic management (ATM), autonomous vehicles and industrial control. Decoupling producers from consumers in space, time and synchronisation [5] simplifies system evolution, but hides non-local failure cascades that emerge only at runtime. Because continuous delivery rarely maintains a full staging environment for every change [6], engineers often assess architectural risk without executable evidence.

Digital twins couple a virtual model with a physical counterpart [7, 8]. Yet mapping studies report three persistent gaps: digital-twin engineering remains ad hoc [9, 10], model–system synchronisation is rarely formalised [11, 12], and fidelity is seldom bounded [13, 14].

**Problem and scope.** We present a model-driven method for a *pre-deployment architectural digital twin prototype* (DTP) in the open-source Software-as-a-Graph (SaG ) framework [15]. Following Grieves & Vickers [7], a DTP precedes any physical instance. Here, its physical role is played by a containerised emulated counterpart compiled from one metamodel onto two middleware back-ends—Docker with Cyclone DDS 11.0.1 (peer-to-peer or relay-emulated) and native Eclipse Mosquitto 2.0.21 MQTT 5.0 (for brokered topologies)—complemented by three independently written applications: two brokerless Cyclone DDS robotics deployments and one seven-container native Mosquitto IoT mesh (§6.3). On Kritzinger et al. [16]'s integration ladder, the built prototype reaches a *batch digital-shadow* level against this emulated counterpart. Live actuation on a deployed system is designed only (§3.2, §7.2).

**Contributions.** Our work makes four contributions:

- **C1: Formalised multi-view graph metamodel (§3).** One typed graph with import-time structural and semantic checks yields two separated views: a raw structural view ($G_{\mathrm{struct}}$) for four failure and change simulators, and a dependency view ($G_{\mathrm{an}}$) derived by seven formalised graph-pattern rules, backed by executable parity tests.
- **C2: Model-to-system (M2S) generator (§4.1).** A deterministic compiler turns architecture, Quality-of-Service (QoS) contracts and unified fault specifications into a containerised emulation with trace links by construction and four tested correctness properties.
- **C3: System-to-model (S2M) calibration and nominal-relative drift (§4.2).** A statistical calibrator maps a shared trace schema to discrete-event simulator parameters under a tolerance-based consistency relation. It abstains when parameters are unidentifiable and uses a nominal-relative drift detector (comparing new traces against nominal observed baselines) to bypass constant simulator bias in batch drift detection.
- **C4: Independence-bounded validation (§5).** Before comparing traces, we classify counterpart mechanisms as independent of or shared with the model and benchmark crash rankings against closed-form structural references. This separates independent fidelity, shared-construction consistency and parameter recovery across registered studies, blinded replications, causal ablations, brokerless DDS and native MQTT controls, and three standalone applications.

**Research questions and roadmap.** Our evaluation (§6) addresses four research questions:

- **RQ1 (Consistency):** How effectively do formalised checks and automated tests maintain semantic consistency across twin artefacts?
- **RQ2 (Calibration and drift):** Which simulator parameters are identifiable from traces, how well does calibration recover perturbations, and how sensitive is nominal-relative drift detection?
- **RQ3 (Fidelity and divergence):** Where does queue-flow simulation agree with independent middleware and OS behaviour, and where does it diverge?
- **RQ4 (Cost):** What is the computational cost of each twin service across delivery stages?

The rest of the paper is organised as follows. Section 2 reviews related work. Section 3 defines the metamodel, derivation rules and twin services, and Section 4 presents M2S generation and S2M calibration. Section 5 details our fidelity framework and empirical design, Section 6 reports RQ1–RQ4, Section 7 discusses lessons, live-twin gaps and threats to validity, and Section 8 concludes. Dependency derivation extends a reduced subset in Yigit & Buzluca [17]; a companion manuscript under review uses the failure simulators as ranking oracles without sharing results. Full tables, protocol audits and reproduction scripts appear in Online Resource 1 (Tables S1–S27) and [15].

## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] distinguish three digital-twin forms: the digital twin *prototype* (DTP), which precedes any physical instance; the deployed *instance* (DTI); and the *aggregate* (DTA). Kritzinger et al. [16] classify integration by data-flow automation, moving from *digital model* (manual exchange) through *digital shadow* (automated observation) to *digital twin* (automated actuation). Complementing these taxonomies, Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [18] stress the need for a distinct counterpart and explicitly bounded fidelity.

Model-driven engineering (MDE) connects engineering artefacts through metamodels and transformations [19]. Surveys of MDE for digital twins highlight four recurring open challenges: multi-view consistency, precise synchronisation, uncertainty handling and quantified fidelity [9–12, 20, 21]. Existing MDE-for-DT frameworks typically connect to already-deployed cyber-physical assets. Examples include MontiArc/UML/P synthesis [22, 23], TwinOps [24], the incubator reference study [25], Asset Administration Shell (AAS) feasibility analyses [26] and DarTwin for continuous evolution [27]. Related lines address coupled co-simulation [28] and uncertainty-aware DT/CPS modelling [29, 30].

Our pre-deployment setting differs because no physical instance exists yet. Consequently, MDE must generate both the virtual analysis views and an executable middleware counterpart. Unlike classical bidirectional transformation (BX) lenses [31, 32], our M2S generator and S2M calibrator are intentionally asymmetric: M2S compiles $\mathcal{G}$ one-way into containers and chaos actions without inverting traces into topology rewrites, whereas S2M estimates simulator parameters under a tolerance-based consistency relation (§4).

### Architectural dependability, DDS/ROS 2 timing and calibration

Unlike *models@run.time* frameworks targeting online self-adaptation [33, 34], our twin targets offline pre-deployment verification and batch calibration. Classical architectural dependability and performance modelling spans reliability analysis [35], AADL EMV2 [36], UML MARTE [37] and Palladio [38], alongside static ROS extractors such as ROSDiscover [39] and HAROS [40]. Closest to our domain, Rathfelder et al. [41] extend Palladio for event-based publish–subscribe performance prediction, but do not compile a middleware counterpart or validate live DDS faults.

Real-time studies of ROS 2 and OMG DDS [1, 2] show that end-to-end latency depends on executor scheduling, WaitSet polling, serialisation and transport overhead. Prior work ranges from QoS and multi-node latency benchmarks [42, 43] to analytical response-time and cause–effect bounds on fixed chains [44, 45]. Rather than computing worst-case bounds for single chains, our discrete-event simulator ($I_{\mathrm{dyn}}$) models system-wide delivery loss, fault cascades and median/tail latency across full topologies. Our evaluation then quantifies where real DDS/OS transport floors, peer rediscovery and reliable retransmission diverge from the simulation (§6.3).

In performance calibration, Walter et al. [46] extract models from operational logs and CIPM [47] continuously calibrates Palladio models from production traces. Because our counterpart is generated from the model itself, our S2M stage goes further by stating explicit identifiability limits (§4.2) and guarding against circular fidelity claims (§5.1).

### Emulation, fault injection and simulation fidelity

Container testbeds such as Mininet [48] and Containernet [49] emulate network topologies on a single host, while chaos engineering [50] and Filibuster [51] inject faults into deployed services. Our M2S compiler bridges these worlds by turning a typed architecture graph and a single fault vocabulary directly into a containerised emulation with timed chaos actions.

On fidelity assessment, Muñoz et al. [52] measure physical–digital twin similarity via trace alignments over behavioural sequences. Drawing on simulation verification and validation [53, 54], our approach is complementary: we separate shared from independent counterpart mechanisms, benchmark crash rankings against closed-form structural references, and report residual divergence descriptively rather than fitting a Bayesian discrepancy surface [55].

To position our contribution clearly, Table 1 compares representative approaches across six author-chosen capabilities essential to a pre-deployment DTP, including whether each integrates with a deployed production system (*Deployed*).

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

Figure 1 shows the artefacts and transformations centred on a single architecture model instance $\mathcal{G}$. Guided by publish–subscribe dependability [5, 41] and MDE-for-DT challenges [10–12], our architectural twin enforces five core requirements:

1. **Single typed source of truth:** One well-formed model $\mathcal{G}$ drives every analysis view, simulator and generated artefact.
2. **View and substrate separation:** Derived dependencies ($G_{\mathrm{an}}$) are parity-checked across implementations, whereas failure simulators read only raw structural relations ($G_{\mathrm{struct}}$).
3. **Emulated counterpart:** $\mathcal{G}$ compiles directly into a containerised emulation controlled by one unified fault vocabulary.
4. **Identifiable calibration:** Calibration fits simulator parameters from traces and explicitly abstains whenever traces lack identifying signal.
5. **Advisory fidelity and batch drift detection:** Fidelity reports compare simulated and observed traces against declared or baseline-calibrated tolerances without silently rewriting the model.

Compiling the counterpart from $\mathcal{G}$ introduces a circular-validation risk, so we bound independence before comparing traces (§5.1). Likewise, calibration always uses disjoint fitting and evaluation traces (§5.2).

To keep concepts concrete, consider a four-container robotics pipeline (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`) deployed across four hosts. In $\mathcal{G}$, each service is an `Application` running on a `Node` and communicating through `Topic` vertices. From these raw relations, the twin derives end-to-end dependencies, simulates crashes or slowdowns, and compiles runnable containers on Cyclone DDS.

![Figure 1](figures/fig1_architecture.png)

**Figure 1.** Artefacts and transformations of the architectural digital twin prototype. Left: emulated counterpart (dashed); right: virtual side. Double border: single model; thick border: services. Calibration and fidelity comparison involve only $I_{\mathrm{dyn}}$

### Multi-view metamodel, well-formedness and derivation rules

> **Definition 1 (Architecture model).** An architecture model is a typed attributed graph $\mathcal{G} = (V, E, \tau_V, \tau_E, \alpha_V, \alpha_E, w_V, w_E)$ with four parts: \begin{itemize}[leftmargin=*,nosep] \item **Typed vertices:** $\tau_V : V \to \mathcal{T}_V = \{\mathsf{Application}, \mathsf{Library}, \mathsf{Topic}, \mathsf{Broker}, \mathsf{Node}, \mathsf{NetworkDevice}\}$. \item **Partitioned edges:** $E \subseteq V \times V \times \mathcal{T}_E$ separates raw structural edges $E_s$ ($\mathcal{T}_s = \{\text{PUBLISHES\_TO}, \text{SUBSCRIBES\_TO}, \text{ROUTES}, \text{RUNS\_ON}, \text{CONNECTS\_TO}, \text{USES}\}$) from derived `depends_on` edges $E_d$. \item **Typed attributes:** $\alpha_V$ and $\alpha_E$ attach QoS policies, publication rates, host capacities, trigger policies and code-quality metrics (Table S1). \item **Criticality weights:** $w_V, w_E \in [w_{\min}, 1]$ (with $w_{\min} = 0.01$) assign normalised criticality scores so products and harmonic means stay well defined. \end{itemize}

Figure 2 shows the abstract syntax of $\mathcal{G}$. At import time, both graph loaders enforce three formal well-formedness predicates on the structural view $G_{\mathrm{struct}} = (V, E_s)$:

- **WF1 (Structural typing):** Every vertex has a valid type in $\mathcal{T}_V$. Every edge $(u, v, \tau) \in E_s$ carries a structural label $\tau \in \mathcal{T}_s$ (rejecting unknown types and stray `depends_on` arcs) whose endpoint types satisfy the signature $(\tau_V(u), \tau_V(v)) \in \mathrm{Sig}(\tau)$ in Figure 2.
- **WF2 (Identity):** Every vertex has a non-empty identifier ($\mathrm{id}(v) \ne \varepsilon$), and every edge endpoint resolves to an existing vertex in $V$.
- **WF3 (Static semantics):** The library graph $(V, E_{\text{USES}})$ is acyclic (a DAG). Every declared trigger policy parses under $\{\text{periodic}, \text{any\_of}, \text{all\_of}, \text{k\_of\_n:}K\}$ with $K \ge 1$, and every topic $t$ satisfies $\mathrm{freq}(t) \ge 0$ and $\mathrm{deadline}(t) \ge 0$.

Hosting cardinalities are deliberate. `Library` vertices carry no `runs_on` host. An `Application` or `Broker` mapped to $k > 1$ hosts models active/warm-standby replication (with the lowest host ID active), whereas unhosted applications fall back to a logical host during deployment resolution.

![Figure 2](figures/fig2_metamodel.png)

**Figure 2.** Abstract syntax of $\mathcal{G}$. Solid boxes: concrete types; dashed boxes: abstract groupings for WF1; arrows: structural edges in $E_s$ with many-to-many (`*') multiplicities (`connects_to` undirected). Elements carry weights in $[w_{\min}, 1]$

**Criticality weights.** Weights $w_V, w_E \in [0.01, 1]$ represent normalised *dependency criticality* rather than failure probabilities. Each topic $t$ combines declared QoS policies, payload size and publication rate: \begin{equation*} w(t) = \mathrm{clamp}_{[0.01,1]}\!\bigl(\beta q(t) + \alpha \tilde{s}(t) + \psi \tilde{f}(t)\bigr), \qquad (\beta, \alpha, \psi) = (0.75, 0.15, 0.10). \end{equation*} Here $q(t) \in [0, 1]$ scores reliability, durability, priority and deadline; $\tilde{s}(t) = \min(1, \log_2(1 + \mathrm{bytes})/20)$ normalises payload against a 1 MiB RTPS envelope; and $\tilde{f}(t) = \min(1, \log_{10}(1 + \mathrm{Hz})/3)$ normalises rate against 1 kHz. Incident publish, subscribe and route edges inherit $w(t)$. Across all 375 corpus topics, varying $(\beta, \alpha, \psi)$ from QoS-only $(1,0,0)$ to equal weights $(1/3,1/3,1/3)$ preserves topic ranking at Spearman $\rho \in [0.85, 0.97]$.

**Derived analysis view and aggregation rules.** From $G_{\mathrm{struct}}$, the **analysis view** $G_{\mathrm{an}}(\ell)$ projects derived `depends_on` edges onto a chosen layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$ using seven graph-pattern rules (Table 2; Rules 1–5 extend Yigit & Buzluca [17]). Different layers use aggregation operators suited to their semantics:

- *Noisy-OR (Rules 1–2):* Combines parallel mediating topics monotonically while bounding transitive `uses` chains to three hops ($U^{\le 3}$).
- *Worst-case maximum (Rules 3, 4, 7):* Lifts dependencies onto hosts and $(h_1, h_2)$-vertex separators in `connects_to` without noisy-OR saturation.
- *Harmonic mean (Rule 5):* Damps coupling to low-criticality libraries.
- *Shared host fate (Rule 6):* Links co-hosted brokers symmetrically; workload-dependent interference among co-hosted applications and replica failover are left to dynamic simulation.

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

Built over $G_{\mathrm{struct}}$ and $G_{\mathrm{an}}$, the twin provides four engineering services:

1. *What-if failure and change analysis:* Runs four simulators reading $G_{\mathrm{struct}}$ only, always paired with closed-form structural references ($\mathbf{R}$, $\mathbf{R}_{\mathrm{infra}}$).
2. *Placement verification:* Evaluates host-crash blast radii before deployment.
3. *Advisory change gating:* Checks pull requests in continuous integration, blocking only on structural defects.
4. *Hybrid two-tier verification:* Calibrates $I_{\mathrm{dyn}}$, screens all candidate faults cheaply in simulation, and probes only shortlisted top-$K$, disagreement and control faults on Docker (`hybrid-verify`).

Table 3 summarises the twin's views, four simulators and two closed-form references. The discrete-event queue-flow simulator $I_{\mathrm{dyn}}$ is built on SimPy [56] and models publication schedules, broker relays, host CPU pools, bounded queues, DDS QoS and timed faults (opt-in extensions in §S1).

**Table 3.** Quick reference to the twin's views, simulators and closed-form baselines

| Symbol | Kind | Role and modelling abstraction | Reads |
| --- | --- | --- | --- |
| $G_{\mathrm{struct}}$ | Structural view | Raw vertices and structural edges ($E_s$) after WF1–WF3 validation | $\mathcal{G}$ |
| $G_{\mathrm{an}}(\ell)$ | Analysis view | Derived `depends_on` edges on layer $\ell$ via Rules 1–7 (Table 2) | $G_{\mathrm{struct}}$ |
| $I^*$ | Graph simulator | Wave-based publish–subscribe BFS failure cascades | $G_{\mathrm{struct}}$ |
| $I_{\mathrm{comp}}$ | Graph simulator | Multi-layer physical, logical, network and library failure propagation | $G_{\mathrm{struct}}$ |
| $I_M$ | Graph simulator | Development-time change ripple over transposed Rules 1–7 dependencies | $G_{\mathrm{struct}}$ |
| $I_{\mathrm{dyn}}$ | Queue-flow sim. | Discrete-event SimPy simulator emitting message-level traces | $G_{\mathrm{struct}}$ |
| $\mathbf{R}, \mathbf{R}_{\mathrm{infra}}$ | Closed-form ref. | Static rate-weighted readership and crash-loss baselines (Eq. (2)) | Plan $\mathcal{P}$ |

**Dynamic impact and closed-form references.** Intuitively, $I_{\mathrm{dyn}}$ scores a fault $v$ injected at time $t_f$ (after warm-up $t_w$, over horizon $T$) as the drop in the fraction of expected messages delivered on time to surviving readers:

$$
I_{\mathrm{dyn}}(v) = \frac{D_{\mathrm{pre}}}{E_{\mathrm{pre}}} - \frac{D_{\mathrm{post}}}{E_{\mathrm{post}}}, \tag{1}
$$

where $D_w$ and $E_w$ count in-deadline and expected deliveries in the pre-fault window $[t_w, t_f)$ and post-fault window $[t_f, T]$, including scaled pre-fault demand of failed publishers in $E_{\mathrm{post}}$.

To separate genuine queueing and protocol dynamics from static topology arithmetic (§6.3), we benchmark impact rankings against two **closed-form structural references** computed solely from the deployment plan. Publisher readership $\mathbf{R}(a)$ sums the per-publisher publication rate weighted by downstream subscribers. Infrastructure crash loss $\mathbf{R}_{\mathrm{infra}}(x)$ computes the fraction of surviving-subscriber traffic lost when removing component set $F(x)$ kills either all routing brokers or a share of publishers:

$$
\begin{aligned}
\mathbf{R}(a) &= \sum_{t \in \mathrm{pub}(a)} \frac{r_t}{|\mathrm{pub}(t)|}\,|\mathrm{sub}(t)\setminus\{a\}|, \qquad
  \mathbf{R}_{\mathrm{infra}}(x) = \frac{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)| \cdot \ell_t(F(x))}{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)|}, \\
  \ell_t(F) &= \begin{cases} 1 & \text{if } \mathrm{routers}(t)\neq\emptyset \wedge \mathrm{routers}(t)\subseteq F, \\ |\mathrm{pub}(t)\cap F|/|\mathrm{pub}(t)| & \text{otherwise.} \end{cases}
\end{aligned} \tag{2}
$$

Here $r_t$ is topic $t$'s publication rate, $\mathrm{pub}(\cdot)$ and $\mathrm{sub}(\cdot)$ are its publisher and subscriber sets, and $\mathrm{routers}(t)$ are the brokers routing $t$. The corresponding structural stall set is $S_{\mathrm{infra}}(x) = \{a \in F(x)\setminus\{x\} : \mathrm{pub}(a)\neq\emptyset\}$.

**Validation scope and maturity.** Trace-level fidelity validation (§5–§6) focuses on $I_{\mathrm{dyn}}$ because it is the only simulator emitting message-level traces comparable to Cyclone DDS. Section 6.3 also benchmarks $G_{\mathrm{an}}$, $I^*$ and $I_{\mathrm{comp}}$ against observed counterpart crash rankings, while RQ1 and RQ4 cover all four simulators. On Kritzinger et al. [16]'s ladder, the built prototype spans three rungs: the *digital model*, the *emulated DTP counterpart* (automated M2S), and a *batch emulated digital shadow* (automated S2M calibration, fidelity reporting and batch drift with engineer-triggered runs). The *live digital twin* rung on a deployed instance remains designed only (§7.2).

## Round-Trip Engineering: M2S Generation and S2M Calibration

Our M2S generator and S2M calibrator are intentionally asymmetric. M2S compiles $\mathcal{G}$ one-way into a containerised emulated counterpart, whereas S2M statistically estimates a parameter profile $\hat\theta$ for $I_{\mathrm{dyn}}$ from traces without rewriting $\mathcal{G}$. Because neither stage is a classical bidirectional lens [31, 32], we claim no round-trip BX laws. Instead, we check four executable correctness properties on M2S and define a tolerance-based consistency relation with explicit identifiability limits on S2M.

### Model to system (M2S): generating the emulated counterpart

M2S implements a deterministic compilation $\mathcal{M}: (\mathcal{G}, \mathcal{F}) \mapsto (\mathcal{P}, \mathcal{C}, \mathcal{A})$. Given a well-formed graph $\mathcal{G}$, unified fault list $\mathcal{F}$ and transport mode (`dds`, `mqtt` or `auto`, which selects MQTT when `Broker` vertices exist and DDS otherwise), it produces a resolved deployment plan $\mathcal{P}$ (`deployment.json`), a Docker bundle $\mathcal{C}$ (one container per modelled host on a shared bridge running Cyclone DDS 11.0.1 or Eclipse Mosquitto 2.0.21 + `paho-mqtt` 2.1.0), and timed chaos actions plus caveats $\mathcal{A}$. Compilation proceeds in three stages (Table 4; Tables S2–S3):

1. **Deployment plan resolution:** Resolves topic rates, QoS, broker routes, replicas, trigger policies and mean service times (sized to target utilisation $u = 0.65$) once into $\mathcal{P}$ using the simulators' own resolution functions.
2. **Middleware mapping and stub runtime:** Under `dds`, M2S maps QoS attributes to Cyclone DDS policies with a 1 s `AUTOMATIC` liveliness lease. Because OMG DDS is natively brokerless, topologies declaring `Broker` vertices compile them into ingress/egress relay processes (`BrokerRelay`) across DDS partitions with 1 s failover, whereas brokerless topologies run peer-to-peer native DDS (§6.3). Each relay worker sleeps for an exponentially distributed draw matching the deployment plan's declared broker `service_mean_s` before republishing onto the egress partition (always using sleep, even in CPU-bound mode); broker-hop latency therefore combines a shared-plan sleep duration with one real extra DDS forwarding hop. Under `mqtt`, each resident `Broker` vertex spawns an unmodified native `mosquitto` C daemon inside its host container on a deterministic port ($1883 + i$), preserving Rule 6 shared host fate under `docker kill` and `tc` partitions while eliminating synthetic relay sleeps; DDS-specific policies lacking wire equivalents (`transport_priority`, sub-second `deadline`, `KeepLast` history, unrouted topics) emit machine-readable caveats (Table 4). Multi-hosted applications run lowest-ID active and 1 s warm-standby replicas. Application logic is replaced by timing stubs—publisher threads, one priority worker over bounded queues, and a WaitSet poller (DDS) or MQTT 5.0 client loop avoiding GIL stalls—supporting default sleep and CPU-capped SHA-256 burn modes (§6.3).
3. **Build context, unified faults and trace links:** Emits $\mathcal{C}$ and compiles $\mathcal{F}$ into timed chaos actions (Table 4); unsupported fault modes log machine-readable `caveats` rather than failing silently. Carrying modelled element IDs directly into containers, DDS topics and trace attributes creates trace links by construction [11, 12].

**Table 4.** Summary of M2S mappings from $\mathcal{G}$ and `FaultSpec` to Cyclone DDS 11.0.1, Eclipse Mosquitto 2.0.21 (MQTT 5.0) and Docker chaos actions (Online Resource 1, Tables S2–S3, S26)

| Layer | Model / Fault Construct | Counterpart Realisation |
| --- | --- | --- |
| QoS | `reliability`, `durability`, `history_depth` | `Reliable` (100 ms max blocking) / `BestEffort`; `Volatile`–`Persistent`; `KeepLast`($d$, default 100) |
| QoS | `deadline`, `transport_priority`, liveliness | `Deadline` (when declared); `TransportPriority` (0–3); plan-wide `Liveliness.Automatic`(1 s) |
| Topology | Broker, replica, workload mode | DDS: ingress/egress relay sleeping for plan `service_mean_s` (omitted if brokerless); MQTT: native `mosquitto` C daemon per broker ($1883+i$, QoS 0/1, `retain`, `MessageExpiryInterval`, keepalive $\ge 2$ s); warm-standby replicas (1 s); `sleep` or CPU-capped `cpu` app burn |
| Faults | Host crash / transient / freeze / slowdown | `docker kill` (and `start`); `docker pause`/`unpause`; resident slowdown control files |
| Faults | App/broker faults; link flap / switch crash | Polled control files (0.1 s; `SIGKILL`/`SIGSTOP` on native `mosquitto` PIDs); `tc` ingress drops over disconnected `connects_to` pairs |
| Caveats | Unsupported faults & MQTT QoS gaps | Buffer leak, redelivery storm, host omission, native-broker slowdown/omission/babbling, and MQTT QoS approximations logged as machine-readable `caveats` |

**Correctness properties.** Forty-four automated tests (34 DDS + 10 MQTT; Table S6) verify four executable M2S properties:

- **P1 (Plan preservation):** Resolved topics, routes, host residents and replicas match simulator resolution.
- **P2 (QoS mapping):** Data-only QoS mappings match Table 4.
- **P3 (Fault compilation):** Supported faults target identical elements and unsupported modes emit caveats.
- **P4 (In-process parity):** Without Docker, the stub runtime matches simulator stall sets and DDS-status counters (live DDS behaviour is tested in §5).

### System to model (S2M): telemetry, calibration and identifiability

Both $I_{\mathrm{dyn}}$ and the counterpart emit one shared OpenTelemetry-shaped JSONL trace schema (`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`, `health`; §S3), eliminating dual-parser drift. From post-warm-up traces, S2M fits six parameter groups into $\hat\theta$ and abstains whenever traces lack identifying signal (thresholds in §S3):

1. *Outage-robust topic rates:* Recovered within 3% median error on synthetic ATM.
2. *Service-time distributions:* Mean and coefficient of variation (CV) for applications and brokers from delivery, deadline-miss and forward events; recovered within 1% on ATM.
3. *Workload burstiness:* Classifies periodic, Poisson or two-state Markov-modulated Poisson process (MMPP) arrivals; abstains on periodic runs.
4. *Observable trigger policies:* Infers *periodic*, *any-of*, *all-of* or `k_of_n:$K$` under discriminating outages (100% accuracy on ATM); abstains on fault-free traces.
5. *Post-partition rediscovery lag:* Estimates `rediscovery_delay_s` from partition recovery; abstains on fault-free traces.
6. *Incremental EMA blending:* Smooths rolling re-calibration updates via an exponential moving average (EMA).

Parameters without observable trace signatures—staleness windows, latent burstiness, fault-free rediscovery lag and internal service times of unmodified black-box brokers (which emit no `forward` events)—are marked abstained by default. When calibrating against black-box MQTT brokers, an opt-in estimator reads client-observed publish-to-receive transit sojourn $\bar{W}_b$ (`transit_ms`, before subscriber queueing) and applies M/M/1 inversion $S_b = \min\big(\bar{W}_b / (1 + \lambda_b \bar{W}_b),\, 0.80/\lambda_b\big)$ over calibrated arrival rate $\lambda_b$, guaranteeing $\rho_b < 1$ stability where naive substitution $S_b \leftarrow \bar{W}_b$ would cause queue blow-up (§6.3).

**Tolerance-based consistency.** To judge whether a calibrated simulator agrees with an observed trace $\tau$, we check four steady-state metrics $m \in \{\text{topic\_rate}, \text{delivery\_rate}, \text{latency\_p50}, \text{latency\_p95}\}$ plus overall deadline-miss share. For each metric $m$, let $s_m(\sigma,\tau;\varepsilon_m) = |\mathcal{E}_m|^{-1}\sum_{k\in\mathcal{E}_m}\mathbb{I}[|s_k-o_k|/|o_k|\le\varepsilon_m]$ be the fraction of shared entities whose simulated value $s_k$ stays within relative tolerance $\varepsilon_m$ of observed value $o_k$ (taking relative error as $0$ when $s_k=o_k=0$, and $\infty$ when $o_k=0<s_k$). Consistency holds when at least 80% of shared entities pass on every metric and deadline-miss share stays within $\varepsilon_{\mathrm{miss}}$:

$$
\mathrm{Cons}(\theta, \tau; \varepsilon) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau; \varepsilon_m\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le \varepsilon_{\mathrm{miss}}. \tag{3}
$$

Default tolerances are $\varepsilon^{\mathrm{def}} = (0.05, 0.10, 0.25, 0.35)$ and $\varepsilon_{\mathrm{miss}}^{\mathrm{def}} = 0.05$ (Table S4). Calibration always fits $\hat\theta$ on $\tau_{\mathrm{cal}}$ and evaluates Eq. (3) on a disjoint trace $\tau_{\mathrm{eval}}$.

**Noise-calibrated vs. nominal-relative drift detection.** Simulator-vs-observed drift detection flags $\neg\mathrm{Cons}(\hat\theta, \tau_{\mathrm{new}}; \hat\varepsilon)$ separately for delivery and latency metric families. On a single host, unmodelled transport offsets push raw simulator-vs-observation latency errors past 25%, causing declared defaults to trigger constant false alarms. A *noise-calibrated* detector (`calibrate_tolerances`) avoids false positives by setting $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$ across three nominal runs—where $q_{0.85}$ is the linear-interpolated 85th percentile over all pooled per-entity errors ($N = 3|\mathcal{E}_m|$ entity–run observations; $N = 3$ for scalar deadline-miss share). However, this inflates latency tolerances to 57–105% (§6.2).

To avoid simulator-bias inflation when monitoring runtime regressions, we therefore evaluate a *nominal-relative drift detector* (an observation-to-nominal baseline regression check, implemented as `detect_baseline_relative_drift`). Replacing the simulator reference $s_k$ with the per-entity median $\bar{o}_k$ of three nominal observed traces removes the simulator prediction $s_k$ from the steady-state check entirely: any constant bias $\bar{o}_k - s_k$ cancels identically, leaving a direct comparison of $\tau_{\mathrm{new}}$ against $\bar{o}_k$ under leave-one-out jitter tolerances floored at $\varepsilon^{\mathrm{def}}$. Thus, the two checks serve complementary roles: Eq. (3) evaluates simulator-to-system fidelity, whereas nominal-relative drift detection monitors observation-to-nominal regressions to trigger S2M re-calibration of $I_{\mathrm{dyn}}$ when runtime behaviour shifts.

## Fidelity Assessment and Empirical Design

We operationalise fidelity across three trace dimensions (§5.1), separate independent evidence from shared construction (§5.1), and evaluate $I_{\mathrm{dyn}}$ through registered studies, blinded replications, causal ablations, native brokerless DDS and native MQTT controls, and three standalone applications (§5.2).

### Fidelity dimensions and independence analysis

Each advisory fidelity report compares one simulated ($I_{\mathrm{dyn}}$) trace against one observed trace along three dimensions:

1. **Steady state:** Per-entity relative errors checked against the tolerance-based consistency relation in Eq. (3).
2. **Fault response:** Observed impact $I_{\mathrm{obs}}(v)$ applies Eq. (1) directly to counterpart traces (reproducing engine $I_{\mathrm{dyn}}$ within $2\times 10^{-4}$ on simulated traces). Impact rankings are compared via Spearman's $\rho$ (reported only for $n \ge 5$ targets), and stall sets via Jaccard similarity $J$. A publisher is marked stalled if it remains silent for $\max(1\,\text{s}, 3/\hat r, 1.5\cdot\text{max pre-fault gap})$ until run end.
3. **Middleware status:** Counts of entities reporting non-zero DDS liveliness, deadline or sample-loss events, excluding unmodelled relay processes.

Because the counterpart is compiled from $\mathcal{G}$, reporting agreement that holds by construction as “fidelity” would be circular [53]. Table 5 classifies each counterpart mechanism prior to any trace comparison. Only the independent row counts as fidelity evidence, and every `hybrid-verify` report logs this scope bound.

Steady-state latency is only *partially* independent. Under sleep stubs, shared plan parameters govern both application and broker-relay service times (§4.1), determining 85–99% of nominal latency scale. By contrast, Cyclone DDS transport, Linux bridge networking, Linux Completely Fair Scheduler (CFS) CPU sharing and queueing contention are genuinely independent. Section 6.3 separates these contributions using a five-arm ablation, a native brokerless DDS control, single-core CPU-bound controls, P-core pinning and a near-zero service-time control.

**Table 5.** Independence analysis of the emulated counterpart. Only the independent row counts as fidelity evidence

| Counterpart part | Independent? | Consequence | Hypotheses / controls |
| --- | --- | --- | --- |
| DDS delivery, discovery and liveliness; native Mosquitto TCP forwarding, QoS 0/1 and reconnect; Linux bridge and CFS scheduling; elapsed time; kills and `tc` partitions | yes | what fidelity results can speak to | H2.1-rep (partial); brokerless, CPU & native MQTT controls; partitions; jitter in H2.3-rep |
| Topic rates, service times, broker relays, queue bounds, failover rule, placement | no (same plan) | not independent fidelity evidence | H2.2a/b, H2.3-rep, H1; baseline scale & broker hops of H2.1 |
| Trigger policies and late-drop handling | no (shared config) | reactive stub agreement is circular | reactive stub runs (non-stub checked in §6.3) |
| Application logic | no (stubs) | excludes real business logic | all stub studies (non-stub apps in §6.3) |

### Registered studies, blinded replications and environment

Study protocols were frozen in our public repository [15] (not an external registry) prior to simulator comparison (claim tables and amendments in §S4, Table S5). The unit of analysis is the *scenario*. Topic rates are scaled by $\kappa \le 1$ so the busiest host stays within pilot capacity $B_h = 3{,}033$ msg/s, and latency is compared only on full-rate scenarios ($\kappa = 1$). We evaluate five nested simulator arms alongside closed-form $\mathbf{R}$, $\mathbf{R}_{\mathrm{infra}}$ (Eq. (2)) and static/graph model tiers ($G_{\mathrm{an}}, I^*, I_{\mathrm{comp}}$):

- **S0:** Published baseline $I_{\mathrm{dyn}}$ engine.
- **S1:** S0 plus DDS deadline semantics.
- **S2$_{\mathrm{brokers}}$:** S1 plus per-process RNG, warm-standby replicas and broker-relay stations.
- **S2:** Full simulator arm adding shared host-CPU pools on top of S2$_{\mathrm{brokers}}$.
- **S3:** Full S2 arm calibrated on disjoint counterpart traces.

**Registered studies and Study 2 deviation disclosure.** **Study 1** ($n = 8$ full-rate scenarios) tested whether S2 ranks open-loop publisher crashes better than S0 (**H1**) using a one-sided exact Wilcoxon test [57] ($\alpha = 0.05$, Hodges–Lehmann (HL) shift, Holm-corrected secondary hypotheses H2–H5). **Study 2** ($n = 14$) was designed after Study 1's outcomes were known, adding one restored topology and five hand-curated open-source-software (OSS)-inspired topologies (one scaled to $\kappa = 0.74$ and excluded from latency). It tested S2 vs. S0 on p50 latency (**H2.1**, $n = 13$), infrastructure crash ranking and stall sets against 0.85 (**H2.2a/b**), perturbed calibration (**H2.3**) and publisher omissions (**H2.4**).

During execution, Study 2's runner departed from its frozen protocol in four ways: fixed run order, omitted validity checks and reruns, unblinded per-scenario analysis and missing trace archiving. It also overran its budget (853 runs / 18 h) and skipped three descriptive analyses (full audit in Online Resource 1, Table S12). Accordingly, all unreplicated Study 2 rows in Table 10 are separated and explicitly qualified as *deviated execution*.

**Faithful blinded replications and controls.** To ensure no headline claim rests on deviated execution, we re-executed both load-bearing positive hypotheses under strict two-phase blinding. Sweeps ran with zero simulator or analysis imports, globally shuffled schedules, automated validity checks with reruns, SHA-256 verification on sealed gzip trace archives, and 5-seed simulator aggregation. **H2.1-rep** ($n = 13$, 39/39 valid runs, 0 reruns) was followed by a five-arm causal ablation, a four-topology native brokerless DDS control, and a 12-run single-core CPU-bound control. **H2.3-rep** ($n = 14$, 28/28 valid runs, 0 reruns) evaluated disjoint calibration and evaluation traces under Study 2's $+50\%/-35\%$ rate shift and $2\times$ service-time slowdown.

**Execution environment and CPU metric.** All Docker runs executed on one Linux workstation: Intel Core i7-1370P (14 physical cores: 6 P-cores with SMT and 8 E-cores; 20 logical CPUs), 30 GiB RAM, Ubuntu Linux kernel `7.0.0-44-generic`, Docker `29.1.3`, Cyclone DDS 11.0.1 and Eclipse Mosquitto 2.0.21 (`paho-mqtt` 2.1.0; official `eclipse-mosquitto:2.0` image for the standalone IoT mesh). Runs used sleep-mode stubs with no container CPU pinning or caps except in the dedicated P-core and single-core CPU-bound controls. *Peak CPU p95* polls `docker stats` at 1 Hz over $[5\,\text{s}, T]$ (100% = one logical core), computes the linear-interpolated 95th percentile per container, and takes the maximum across containers and repetitions. Study 1 applied an 80% CPU limit only in its initial pilot ramp calibrating $B_h$. In both Study 1 and H2.1-rep, run validity enforced container liveness and $\le 10\%$ rate error while logging CPU descriptively, which is why the three 101–102% CPU topologies remained in H2.1-rep.

**Code-invariance verification.** Automated git worktree diffing and regression checks between Study 2 (`0bbe06af`) and H2.1-rep (`b8143b02`) confirmed zero bytes changed in core testbed execution files. Additive follow-up code (WF1 validation, partition lag and drift calibration) remained inert on fault-free S0/S2 runs, reproducing bit-exact (0.000 ms) S0 and S2 steady-state latencies (Tables S16–S22).

## Evaluation

Each evaluation subsection and table carries provenance tags identifying the source of evidence. Specifically, **[P]** denotes prototype tests and runs, **[S1]** registered Study 1, **[S2]** deviated Study 2 (§5.2), and **[S2-rep]** the blinded replications H2.1-rep and H2.3-rep (Tables S16, S20). Post-hoc analyses carry **[PH]** (Tables S11, S22–S24), while Docker follow-ups, ablations, controls, native MQTT evaluations and standalone applications carry **[F]** (Tables S13–S15, S17–S19, S21–S27).

Our byte-reproducible corpus [15] spans four subject groups:

- A synthetic 74-component ATM model, its two-tier switch variant (`atm_two_tier`) and a 5-member ATM scale family (29–444 components).
- Eleven generated domain topologies plus two excluded pilot systems (`tiny_system` and an integration hub).
- Five hand-curated OSS-inspired topologies: Autoware, EdgeX, Home Assistant, Train-Ticket and cloud microservices (§7.3).
- Three independently authored applications: two brokerless Cyclone DDS robotics deployments and one seven-container native Mosquitto MQTT IoT mesh (§6.3).

### RQ1: Consistency across twin artefacts [P]

Consistency is *tested*, not formally proved. A suite of **145 automated tests** (Table S6) checks WF1–WF3 enforcement across all 25 committed scenario/network JSON models (20,207 structural edges), including malformed-graph and cyclic-`uses` rejection. The same suite verifies rule-by-rule `depends_on` parity across simulator and repositories, substrate separation, byte-identical regeneration, M2S properties P1–P4 across DDS and MQTT (44 tests), `hybrid-verify` contracts, replication blinding guards and nominal-relative drift checks.

These checks caught and permanently pinned **three silent defects**:

1. *Incomplete simulator re-derivation:* Re-derivation covered only one of the seven rules, silently zeroing change-ripple scores in $I_M$.
2. *Rule 1 double counting:* The in-memory repository double-counted topics reachable both directly and through a library, shifting weights by up to $\Delta w = 0.374$ on `av`.
3. *Trigger-policy schema mismatch:* On the linear standalone DDS pipeline, an unrecognised schema key silently defaulted `all_of` to `any_of`, creating a spurious $J = 0.50$ stall mismatch (§6.3).

### RQ2: Calibration identifiability, recovery and drift sensitivity

**Identifiability and blinded parameter recovery [P, S1, S2, S2-rep].** On synthetic ATM, S2M recovers topic rates within 3%, service means and CVs within 1%, and observable trigger policies at 100%, while abstaining on staleness windows and periodic burstiness. Study 1's unperturbed runs already had zero delivery error on 7 of 8 scenarios (H5 not significant). Under rate and service-time misspecification ($+50\%/-35\%$ on 40% of topic rates and $2\times$ busiest-host service time), calibration on three Docker counterparts cut delivery error by 77–96% with monotonic three-window EMA convergence (Table S8).

Superseding Study 2's deviated H2.3 ($8.2\% \to 1.8\%$), blinded **H2.3-rep** (28/28 valid runs; Table S20) confirms that calibrated S3 lowers disjoint delivery error on **14 of 14 topologies**. The 5-seed median delivery error drops from 6.2% to 1.8% (HL $+0.078$, 95% confidence interval (CI) [$+0.021$, $+0.174$], $p = 0.00012$), while median p50 latency error drops from 0.360 to 0.284. Because these perturbations act on shared-construction parameters (Table 5), H2.3-rep validates S2M as a parameter-recovery round trip through real Cyclone DDS rather than independent fidelity.

**Raw vs. nominal-relative drift detection [PH, F, P].** Table 6 compares three batch drift configurations. Because unmodelled single-machine transport offsets push baseline p50 latency errors past 25%, declared defaults flag 100% of nominal baselines (Table S11c). To evaluate held-out drift without relying on Study 2's unarchived runs, our Study 1 cross-validation (CV) pool pairs held-out nominal reps 3–4 against eight post-Study-2 Docker runs archived under H2.3 misspecification, strictly disjoint from reps 0–2 baseline fitting (Table S14).

Fitting noise-calibrated tolerances on three nominal runs lowers false positives to **0/11 unique topologies** (Clopper–Pearson 95% CI [0.0%, 28.5%]) with **11/11** rate-plus-service true positives ([71.5%, 100%]). However, it achieves this only by widening raw p50 tolerances to **57–105%** (median 72%; 104.8% on `microservices`, 99.4% on `healthcare`) and p95 tolerances to **45–86%**. That widening cuts H2.3 latency-family recall to 5/8 (Study 1 CV) and 3/4 (fresh Docker).

Comparing new observations directly against nominal observed baselines via nominal-relative drift (§4.2, Table S24) removes the simulator's constant offset from the check and eliminates tolerance inflation. On Study 1 CV ($n = 8$), tolerances remain at the exact declared floors (**25.0% p50**, **35.0% p95** on 8/8) while false positives stay at **0/8** (95% CI [0.0%, 36.9%]). Meanwhile, H2.3 latency recall rises from **5/8 (62.5%) to 8/8 (100%, [63.1%, 100%])**.

To isolate pure latency sensitivity with zero rate shift, we extended our service-slowdown sweep ($1.25\times$–$3.00\times$; Tables S19, S24) from four to **six Docker topologies** by adding the two highest-tolerance models (`microservices` and `healthcare`, whose raw p50 tolerances reached 103.4% and 102.6%). Raw noise-calibrated tolerances miss both high-tolerance topologies at $1.25\times$ (2/6) and $1.50\times$ (4/6). Nominal-relative drift keeps 25%/35% floors on all six topologies, doubles unsaturated $1.25\times$ ($u = 0.81$) pure latency-only recall from **2/6 to 4/6** (0/6 delivery), and reaches **6/6 (100%)** by **1.50$\times$** (4/6 pure latency-only; 6/6 through $3.00\times$). Same-session nominal false positives stay **0/11** (0/8 Study 1 CV plus 0/3 fresh `microservices`, `healthcare` and `tiny_system`). One cross-session false positive occurred on CPU-saturated (101%) `autoware` evaluated against week-old baselines, confirming that nominal baselines must match host session conditions. Separately, under a *periodic* $\to$ *all-of* shift, the residual diagnostic recovered *all-of* on 2 of 3 topologies and *any-of* on `atm` [P].

**Table 6.** Comparison of batch drift detectors across Study 1 CV ($n=8$) and the 6-topology pure service-slowdown sweep ([PH, F]; Tables S11c, S14, S19, S24)

| Detector configuration | p50 / p95 tol. | Nominal FP | H2.3 lat. recall | $1.25\times$ lat. | $1.50\times$ lat. |
| --- | --- | --- | --- | --- | --- |
| Declared defaults (sim. vs. obs.) | 25% / 35% | 100% (fails) | — | — | — |
| Noise-calibrated (sim. vs. obs.) | 57–105% / 45–86% | 0/11 | 5/8 (62.5%) | 2/6 | 4/6 |
| **Nominal-relative (obs. vs. nom.)** | **25% / 35% (floor)** | **0/11 same-sess.<sup>a</sup>** | **8/8 (100%)** | **4/6** | **6/6 (100%)** |

*<sup>a</sup>0/8 Study 1 CV + 0/3 fresh Docker baselines; 1 cross-session FP occurred on saturated 101%-CPU `autoware` against week-old baselines.*

### RQ3: Agreement and divergence on independent behaviour

**Steady-state latency and the broker-relay confound [S1, S2, S2-rep, PH, F].** Superseding Study 2's deviated run ($37.6\% \to 25.8\%$), blinded **H2.1-rep** (39/39 valid runs; Table S16) confirms that S2 lowers p50 latency error on **11 of 13** full-rate topologies (median $35.8\% \to 22.6\%$; HL $+0.150$, 95% CI [$+0.071$, $+0.228$], $p = 0.0012$). Even so, **4 of 13** stay above the 25% tolerance and two (`healthcare`, `iot_smart_city`) worsen slightly (Figure 3). On p95 latency, S0 meets 35% on 11/13 (median 29.1%) whereas S2 meets it on **13/13** (24.1%).

We also applied a pre-specified narrowing rule that restricts H2.1 to CPU-saturated emulation if excluding saturated topologies yields $p \ge 0.05$, fewer than 8/10 wins, or $\mathrm{HL} < 0.05$. Removing the three topologies with Peak CPU p95 $> 80\%$ (`autoware_ros2` 101.1%, `edgex` 101.5%, `homeassistant` 102.3%) leaves $n = 10$ unsaturated topologies (Peak CPU p95 $\le 58.8\%$). On this subset, H2.1 still holds with 8/10 wins, median error falling from 37.9% to 23.7%, and HL $+0.141$ (95% CI [$+0.040$, $+0.227$], $p = 0.0068$; Table S16). Dedicated P-core pinning kept Peak CPU at 101% (confirming intra-container GIL load, S2 winning 3/3), and a near-zero service-time control measured an unmodelled 0.65–3.36 ms DDS/OS floor (Table S18).

![Figure 3](figures/fig4_latency.png)

**Figure 3.** Steady-state p50 latency error per topology in blinded H2.1-rep [S2-rep] (39/39 valid runs, 5-seed median), S0 (open) to S2 (filled); dashed line: 25% tolerance (4/13 above). †OSS-inspired; `cloud_microservices` ($\kappa = 0.74$) excluded

Decomposing S0 $\to$ S2 reveals a crucial **broker-relay confound** (Table 7; Tables S21–S22):

- *Five-arm ablation and regression diagnosis:* Across the 39 archived sleep-stub traces (Table 7a), S1 already achieves 13/13 within 35% p95, per-process RNG adds nothing, and **broker-relay stations alone (S2$_{\mathrm{brokers}}$) drive 97% of the p50 gain** ($p = 0.0017$). Host-CPU pools (S2) add zero sleep-stub benefit ($p = 0.63$). Because `BrokerRelay` sleeps for the shared deployment plan's `service_mean_s` before forwarding (§4.1), this 97% gain reflects matching shared-plan broker sleep times rather than independent network transport. Signed per-topic analysis (Table S22a) also explains both regressions. Because `healthcare` and `iot_smart_city` have the longest plan broker service times (59.1 ms and 38.8 ms vs. 2.7–3.1 ms on `edgex` and `atm`), S2$_{\mathrm{brokers}}$ flips routed-topic bias from negative under S0 ($-28.4\%$, $-22.5\%$) to positive overshoot ($+21.6\%$, $+13.3\%$).
- *Native brokerless DDS control:* Because OMG DDS is natively brokerless, H2.1-rep's sleep-stub gain reflects M2S-emulated broker relays (§4.1). Stripping all `Broker` vertices on four topologies (`atm`, `healthcare`, `iot_smart_city`, `realworld_edgex`; 24 Docker runs, Table S22b) confirms this mechanism. Under sleep stubs, S0 and S1 already reach 16.4–29.8% p50 error (21.0–24.7% p95 under S1), and S2 adds no improvement (25.5–28.6%). Under single-core CPU caps, however, S0/S1 degrade to 32.6–71.6% p50 error while S2 cuts p50 error on **3 of 4 native brokerless topologies**. Specifically, error drops on `iot_smart_city` ($0.716 \to 0.342$, p95 $0.648 \to 0.268$), `atm` ($0.689 \to 0.540$, p95 $0.512 \to 0.328$) and `edgex` ($0.337 \to 0.185$). At the same time, it exposes non-preemptive queueing overshoots on `healthcare` ($0.326 \to 0.697$) and `edgex` p95 ($0.148 \to 1.914$).
- *Brokered single-core CPU-contention diagnostic:* On four brokered topologies under single-core CPU caps (Table 7b), S2 lowers p95 error on 3 of 4 topologies and p50 error on the two most contended. Yet large residuals remain (44–89% on `trainticket` and `edgex`), and S2 degrades p50 at moderate load (`tiny_system`, `atm`) because Linux CFS time-shares preemptively whereas SimPy's `PriorityResource` serialises full service times.

**Table 7.** Causal decomposition of latency fidelity [PH, F]: (a) five-arm ablation on archived sleep-stub H2.1-rep traces ($n = 13$, 5-seed median); (b) diagnostic single-core CPU-bound contention control (1 core per host, 4 topologies $\times$ 3 reps; Tables S21–S22)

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

**Network partitions and discovery dynamics [F].** Across seven Docker topologies—combining 10 s `tc` host cuts with a 10 s `SW0` switch crash on `atm_two_tier` exercising Rule 7 (Table S13)—partitions exposed *two* competing unmodelled Cyclone DDS mechanisms. First, Simple Participant Discovery Protocol (SPDP) peer rediscovery introduced 0.21–4.39 s median lag, extending `BEST_EFFORT` outages to 11.8–12.7 s. Second, Real-Time Publish–Subscribe (RTPS) reliable writer-cache retransmission on heal shortened `RELIABLE` outages below 10 s (down to zero loss on a 3 s cut). Adding a calibrated scalar delay $\hat\tau_{\mathrm{redisc}} = 0.59$ s improved held-out $I_{\mathrm{dyn}}$ impact error on 3 of 5 topologies and cross-loss on 2 of 5, confirming that both mechanisms must be modelled jointly.

**Crash rankings: graph tiers vs. closed-form references [S1, S2, PH].** Benchmarking every model tier ($G_{\mathrm{an}}$, $I^*$, $I_{\mathrm{comp}}$, $\mathbf{R}$, $\mathbf{R}_{\mathrm{infra}}$ and $I_{\mathrm{dyn}}$) against Study 1's archived observations ($n = 8$; Table S23) clarifies what each abstraction captures. QoS-weighted static and graph tiers—$G_{\mathrm{an}}$ weighted in-degree/PageRank (median $\rho = 0.399$–$0.441$ publisher, $0.641$–$0.649$ infrastructure), $I^*$ ($\rho = 0.485$ publisher) and $I_{\mathrm{comp}}$ throughput loss ($\rho = 0.467$ publisher, $0.493$ infrastructure)—rank by criticality $w(t)$ rather than raw message rate $r_t$. As discussed in §7, this low delivery-loss correlation reflects their design role in change-impact and criticality prioritisation rather than a modelling defect.

Once publication rates enter the model, closed-form $\mathbf{R}$ ($\rho = 0.931$ vs. S2 $0.916$; H1 inconclusive) and $\mathbf{R}_{\mathrm{infra}}$ match or exceed $I_{\mathrm{dyn}}$. As Figure 4 shows, $\mathbf{R}_{\mathrm{infra}}$ beats or ties S2 on ranking in 6 of 8 topologies (median $\rho = 0.993$ vs. $0.984$) and on stall sets in 8 of 8 ($J = 1.000$ vs. $0.939$; 42/42 brokers stalling none; Table S11). This proves Study 2's H2.2a/b ($\rho = 0.979$, $J = 1.000$) reflects *shared-construction consistency*, not independent fidelity. Re-scoring Study 1 under Study 2's stall rule lifts `healthcare` $J$ from 0.28 to 0.90, and publisher omissions (H2.4) were not significant.

![Figure 4](figures/fig5_infra.png)

**Figure 4.** Infrastructure crashes on Study 1 [S1, PH]: S2 (circle) vs. closed-form $\mathbf{R}_{\mathrm{infra}}$ (diamond) against observed counterpart; $\mathbf{R}_{\mathrm{infra}}$ matches or beats S2 on stalls in 8/8 and ranking in 6/8

**Native MQTT 5.0 brokered back-end [F].** To eliminate DDS `BrokerRelay` sleep stubs on naturally brokered models, we compiled three corpus topologies—`realworld_homeassistant` (6 hosts, 3 brokers on `N0`), `realworld_edgex` (6 hosts, 3 brokers on `N0`, 2 unrouted topics logged as fallback caveats) and `healthcare` (9 hosts, 3 brokers across `N3`/`N7`, one of H2.1-rep's synthetic-broker regressions)—onto native Eclipse Mosquitto 2.0.21 daemons via `–transport mqtt` (36.4 min total; Table 8; Table S26). Four independent cross-middleware findings emerged:

1. *Lower host CPU and synthetic-broker overshoot:* Replacing DDS relays with C Mosquitto cut peak CPU from 102.3% to 40.9% on `homeassistant` and from 101.5% to 58.4% on `edgex` (`healthcare`: 6.8%). On `healthcare`, synthetic plan broker times (50.0–59.1 ms) overshot real Mosquitto transit (5.5–11.6 ms), degrading p50 error from 0.290 (S0) to 0.470 (S2) and 0.511 (S3 with default internal-broker abstention).
2. *M/M/1-inverted black-box transit calibration:* Naively setting single-server broker service time to observed sojourn $\bar{W}_b$ caused $\rho > 1$ queue blow-up on 315 Hz `homeassistant` `B0`. Applying M/M/1 inversion (§4.2) restored stability and beat both S2 and S3$_{\mathrm{abstain}}$ on **3 of 3** topologies for both p50 and p95 latency (Table 8; `healthcare` p50 $0.511 \to 0.309$, p95 $0.306 \to 0.196$; `edgex` p50 $0.672 \to 0.420$).
3. *Native broker/host crashes expose two real architectural divergences:* Across all 13 individual `mosquitto` `SIGKILL` and host `docker kill` probes, stall sets matched exactly ($J = 1.000$ on 13/13; 15/15 stalls on `homeassistant` `N0`, 9/9 on `edgex` `N0`), and `edgex` impacts matched within $\le 0.017$ (4/4). However, crashing `homeassistant` `B0` exposed *standby-broker calibration blindness*: because standby `B2` carried zero nominal traffic, S2M abstained on `B2`, leaving its synthetic 6.08 ms plan time which saturated in $I_{\mathrm{dyn}}$ on failover (sim 0.899 vs. real Mosquitto 0.179, $\mathbf{R}_{\mathrm{infra}}$ 0.180). On `healthcare`, crashing `B0` or `N7` exposed *broker-mediated replica split-brain*: routing replica heartbeats through default broker `B0` caused all 20 warm-standby replicas to lose heartbeat visibility and promote concurrently, doubling deliveries (obs $-0.142$ vs. sim 0.235; `N7` obs 0.353 vs. sim 0.552)—a coupling hazard structurally absent from peer-to-peer DDS.
4. *TCP/MQTT partition recovery:* Across 10 s `tc` cuts isolating the primary broker host, 100% of cross-partition streams resumed (9/9, 11/11, 18/18) with 0.68–2.14 s TCP/MQTT keepalive reconnect lag (comparable in scale to DDS SPDP lag), while QoS 1 client buffering on low-rate `healthcare` shortened effective outage to 6.20 s (mirroring RTPS reliable replay).

**Table 8.** Native Eclipse Mosquitto 2.0.21 M2S back-end evaluation across three brokered corpus topologies ([F]; 35 s runs, 3 steady-state reps, 2 fault/partition reps; Table S26)

| Topology (CPU p95; cav.) | p50: S0 / S2 / S3$_{\mathrm{abs}}$ / **S3$_{\mathrm{trn}}$** | p95: S2 / **S3$_{\mathrm{trn}}$** | Crash $J$ | 10 s `tc` lag (outage) | Key independent finding |
| --- | --- | --- | --- | --- | --- |
| `homeassistant` (40.9%; 5) | .382 /.353 /.370 / **.317** | .314 / **.222** | 4/4, 1.00 | 0.68 s (9.17 s) | Standby `B2` abstention causes sim failover saturation (0.899 vs. 0.179) |
| `edgex` (58.4%; 6) | .772 /.705 /.672 / **.420** | .618 / **.391** | 4/4, 1.00 | 0.89 s (10.14 s) | 4/4 crash $\|\Delta I\| \le 0.017$; 2 unrouted topics logged as caveats |
| `healthcare` (6.8%; 5) | .290 /.470 /.511 / **.309** | .295 / **.196** | 5/5, 1.00 | 2.14 s (6.20 s) | Synthetic 59 ms overshoot fixed by S3$_{\mathrm{trn}}$; `B0` crash triggers 20-replica split-brain |

**Three independently authored applications: brokerless DDS and native MQTT [F].** To validate beyond generated timing stubs across both middleware paradigms, we built two brokerless Cyclone DDS robotics applications (real IDL structs) and one brokered native MQTT smart-building IoT mesh (two dedicated official `eclipse-mosquitto:2.0` containers and five `paho-mqtt` services), all using GIL-releasing SHA-256 CPU work, zero SaG imports and manual JSONL tracing (Table 9; Tables S15, S25, S27):

1. *Four-container linear DDS pipeline* (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`): Calibrating from one 35 s trace eliminated disjoint delivery error and brought p95 error to 9.6% (within 35%). Median p50 error remained at 36.8% because sub-2 ms CPU work sits near the DDS/OS transport floor. After fixing the `trigger_policy` defect (§6.1), reactive $I_{\mathrm{dyn}}$ matched all three host-crash impacts within 0.004 and stall sets exactly ($J = 1.000$), while S2M independently recovered `planner` $\to$ `all_of`.
2. *Seven-container branching/fan-in DDS mesh*: Dual sensors (`lidar`, `radar`) feed parallel `vision` (`all_of`) and `tracker` (`any_of`), converging into `planner` (`all_of`) and `safety` (`any_of`) before `actuator` (six crashable hosts, 2 reps each). Reactive $I_{\mathrm{dyn}}$ achieved **Spearman $\rho = 1.000$** and **exact selective stall sets ($J = 1.000$ on 6/6)** with max impact residual $\le 0.013$, distinguishing `H_tracker`'s dual cascade, `H_lidar`'s branch cascade and surviving disjunctive paths. S2M recovered **both** `planner_node` $\to$ `all_of` and `safety_node` $\to$ `any_of` from crash telemetry.
3. *Seven-container Mosquitto MQTT IoT mesh*: Dual sensors (`temp_sensor` QoS 0; `motion_sensor` QoS 1) route through official `eclipse-mosquitto:2.0` broker `B_ingest` into `env_aggregator` (`any_of`) and `hvac_controller` (`all_of`), which actuates `building_actuator` via a second Mosquitto broker `B_control` (six crash targets: two official Mosquitto containers + four app hosts, 2 reps each). Default S3$_{\mathrm{abstain}}$ left synthetic broker times (p50 error 3.44), whereas M/M/1-inverted S3$_{\mathrm{transit}}$ brought **both p50 (21.4%) and p95 (23.8%) inside declared 25%/35% tolerances** with 0.000 delivery error. Across all six crashes, reactive $I_{\mathrm{dyn}}$ achieved **Spearman $\rho = 1.000$**, **6/6 exact stall sets ($J = 1.000$)** and max residual $\le 0.007$—including `H_broker_ingest`'s full dual-service cascade (0.988 vs. 0.995) vs. `H_broker_control`'s non-stalling cut (0.164 vs. 0.165). S2M recovered `hvac_controller` $\to$ `all_of` and rightly abstained on `env_aggregator` per single trace because no single outage exercised both partial- and total-staleness states. Isolating broker host `H_broker_ingest` via 10 s `tc` drops exposed 1.18 s TCP/MQTT reconnect lag (10.89 s effective outage); transferring the out-of-sample three-topology MQTT corpus median lag ($\hat\tau_{\mathrm{mqtt}} = 0.89$ s; Table 8) cut outage error from 0.86 s ($\tau = 0$) to 0.03 s (in-sample $\hat\tau = 1.18$ s: 0.32 s).

In both DDS applications, transferring corpus-calibrated $\hat\tau_{\mathrm{redisc}} = 0.59$ s also cut 10 s partition outage error substantially (Table 9), though real SPDP lags remained 2.26–2.46 s.

**Table 9.** Validation on three independently written applications—two brokerless Cyclone DDS and one native `eclipse-mosquitto:2.0` MQTT 5.0 mesh ([F]; Tables S15, S25, S27). All use SHA-256 CPU work and zero SaG imports

| Application | Cal. error (deliv. / p50 / p95) | Crash $\rho$ | Stall $J$ (max res.) | Recovered policies | 10 s partition err |
| --- | --- | --- | --- | --- | --- |
| 4-container DDS pipeline (3 hosts) | 0.000 / $20.3\!\to\!0.368$ / $28.9\!\to\!0.096$ | —<sup>a</sup> | 3/3, $1.000$ ($\le 0.004$) | `planner` $\to$ `all_of` | $1.70\!\to\!1.10$ s (lag 2.26 s) |
| 7-container DDS mesh (6 hosts) | 0.000 / $8.35\!\to\!0.468$ / $33.0\!\to\!0.389$ | **1.000** | **6/6, 1.000** ($\le 0.013$) | `planner_node` $\to$ `all_of`; `safety_node` $\to$ `any_of` | $1.37\!\to\!0.77$ s<sup>b</sup> (lag 2.46 s) |
| 7-container MQTT IoT mesh (2 brokers + 4 hosts) | 0.000 / $7.81\!\to\!\mathbf{0.214}$ / $3.89\!\to\!\mathbf{0.238}$ | **1.000** | **6/6, 1.000** ($\le 0.007$) | `hvac_controller` $\to$ `all_of` (`env_aggregator` abstained<sup>c</sup>) | $0.86\!\to\!0.03$ s<sup>d</sup> (lag 1.18 s) |

*<sup>a</sup>Spearman $\rho$ omitted for $n < 5$ (§5.1). <sup>b</sup>Cross-loss error drops $0.046 \to 0.026$. <sup>c</sup>No single crash enters both partial- and total-staleness states for `any_of`. <sup>d</sup>Out-of-sample transfer of 3-topology MQTT median lag ($\hat\tau_{\mathrm{mqtt}} = 0.89$ s; rel-loss error $0.029 \to 0.001$; in-sample $\hat\tau = 1.18$ s gives 0.32 s).*

Table 10 summarises all registered hypotheses, separating blinded confirmatory outcomes from deviated Study 2 rows.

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

*\**(b) Unreplicated Study 2 rows (deviated execution, Table S12) [S2]***

*\*Study 2 ran with protocol deviations (Table S12); H2.2a/b are matched by closed-form $\mathbf{R}_{\mathrm{infra}}$ (Figure 4). <sup>a</sup>Supersedes Study 2's deviated runs (H2.1: 11/13, HL $+0.135$; H2.3: 14/14, HL $+0.096$) with full blinding, validity checks and archived traces (39/39 and 28/28 valid; $n=10$ unsaturated H2.1-rep: 8/10, HL $+0.141$, $p=0.0068$). <sup>b</sup>`BrokerRelay` sleeps for the shared plan's `service_mean_s` (§4.1), driving 97% of H2.1-rep's sleep-stub gain; only the extra DDS hop and the brokerless/CPU-capped controls probe independent middleware and OS contention (Table 7, Table S22).*

### RQ4: Cost of the twin's services and counterpart [P, S1, S2, S2-rep]

Table 11 spans sub-second commit checks to multi-hour sweeps. On `atm`, `hybrid-verify` probed 8 of 39 screened targets in 107.4 min—roughly $5\times$ cheaper than exhaustive probing—while attaining $\rho = 1.000$ on primary crash targets and logging 5 unsupported host-omission caveats. This cost ladder keeps verification tractable: run graph checks on every commit, $I_{\mathrm{dyn}}$ per change set, shortlisted Docker probes at milestones, and full counterpart sweeps periodically.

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

### Lessons and scope of model tiers

Drawn from our Cyclone DDS and Eclipse Mosquitto MQTT evaluations (transfer to Kafka remains untested), three practical engineering lessons stand out:

1. **Generate the counterpart and share one trace schema.** Compiling containers from $\mathcal{G}$ gives trace links by construction (§4.1), makes shared assumptions enumerable (Table 5) and eliminates dual-parser drift.
2. **Bound independence, ablate bundled changes and check closed-form references.** Checking closed-form baselines stopped shared-construction consistency ($J = 1.000$) from masquerading as fidelity. Ablating simulator additions exposed that shared-plan `BrokerRelay` sleep times drove 97% of H2.1-rep's gain (Table 7, Table S22) and clarified how QoS-weighted static tiers ($G_{\mathrm{an}}, I^*, I_{\mathrm{comp}}$) complement rate-aware dynamic tiers (Table S23).
3. **Abstain explicitly, decouple regression checks from simulator bias and tier service cost.** Abstention prevents fabricated parameter fits, nominal-relative drift detection avoids 57–105% latency tolerance inflation (§6.2), automated checks caught three silent defects (§6.1), and tiering services aligns verification cost with delivery cadence (Table 11).

**Role of the static dependency view and graph simulators.** The low correlation of $G_{\mathrm{an}}$, $I^*$ and $I_{\mathrm{comp}}$ with observed crash delivery loss ($\rho = 0.40$–$0.65$; §6.3, Table S23) is not a modelling failure, but an empirical confirmation of their design boundary. These sub-second tiers are built for *development-time change-impact analysis* ($I_M$) and *QoS-weighted criticality prioritisation* during CI gating—ranking a low-rate, safety-critical `RELIABLE` topic ahead of a high-rate `BEST_EFFORT` stream. They are not designed to predict message-volume delivery loss, which is governed by raw publication rates $r_t$. The observed gap confirms the intended division of labour across model tiers: $G_{\mathrm{an}}$, $I^*$ and $I_{\mathrm{comp}}$ prioritise architectural criticality at commit time, whereas rate-aware closed-form references ($\mathbf{R}, \mathbf{R}_{\mathrm{infra}}$) and $I_{\mathrm{dyn}}$ quantify runtime traffic loss and timing dynamics.

**Where discrete-event simulation earns its keep.** Because closed-form $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ match $I_{\mathrm{dyn}}$ on open-loop crash rankings (§6.3), discrete-event simulation earns its keep strictly on dynamic questions. Our evidence places four dynamic phenomena at distinct maturity levels:

- **Steady-state latency across broker hops and CPU contention (mechanistically separated across DDS and MQTT):** Shared-plan `BrokerRelay` sleep times drive DDS sleep-stub gains, whereas compiling brokered models onto native C Mosquitto removes relay bias, exposes synthetic broker-time overshoot (`healthcare`), and requires M/M/1 sojourn inversion for black-box calibration (§6.3). Under single-core CPU caps on native brokerless DDS, host-CPU pools partially capture contention on 3 of 4 topologies but overshoot on others due to non-preemptive SimPy vs. preemptive Linux CFS scheduling.
- **Network partitions (demonstrated on both DDS and MQTT):** Partition sweeps exposed SPDP rediscovery lag plus RTPS reliable retransmission on DDS, and 0.68–2.14 s TCP/MQTT keepalive reconnect lag plus QoS 1 replay on Mosquitto, showing recovery and replay must be modelled jointly.
- **Reactive cascades (confirmed on three standalone DDS and MQTT apps):** Across two brokerless DDS robotics apps and a seven-container native Mosquitto IoT mesh ($n = 6$, $\rho = 1.000$, $J = 1.000$ on both meshes), $I_{\mathrm{dyn}}$ predicted selective `all_of`/`any_of` and broker-induced stalls accurately.
- **Queue overflow and back-pressure (not demonstrated):** Neither occurred under nominal full-rate operation.

### From batch digital shadow to live digital twin

The built prototype reaches a batch-shadow level against its emulated counterpart (§3.2). Extending it into a live digital twin instance (DTI) of a deployed system requires three designed-only capabilities:

1. *Continuous telemetry ingestion* through standard OpenTelemetry collectors.
2. *Topology-drift diffing* that proposes engineer-reviewed model repairs rather than silent rewrites.
3. *Engineer-in-the-loop actuation* to keep deployment changes auditable.

Calibration and same-session nominal-relative referencing must precede live drift detection so genuine host-load shifts are separated from constant simulator bias.

### Threats to validity

**Construct validity.** Observed impact $I_{\mathrm{obs}}$ adopts $I_{\mathrm{dyn}}$'s delivery-loss definition, and Jaccard similarity ignores partial stalls. Trace-level fidelity covers $I_{\mathrm{dyn}}$ only, whereas $G_{\mathrm{an}}$, $I^*$ and $I_{\mathrm{comp}}$ are benchmarked on crash rankings (Table S23). The five OSS-inspired topologies borrow documented component names with author-chosen rates, QoS and placement rather than live extractions, and ATM is synthetic. Finally, raw noise-calibrated tolerances inflate p50 latency bounds to 57–105%. Nominal-relative drift detection restores 25% tolerances by comparing new observations directly against nominal observed baselines (bypassing simulator predictions), but assumes nominal baselines reflect current host load—as shown by one cross-session false positive on saturated `autoware`.

**Internal validity.** Shared model–counterpart assumptions are bounded upfront in Table 5. Steady-state latency is largely shaped by the shared plan: declared service times determine 85–99% of nominal scale above the 0.65–3.36 ms DDS/OS floor. Our ablation and native brokerless control confirm that `BrokerRelay`'s shared-plan sleep durations (§4.1)—not independent network transport—drove 97% of H2.1-rep's sleep-stub gain. Explicit single-core CPU controls partially capture host-CPU contention on 3 of 4 brokerless topologies, but overshoot on others (brokerless `healthcare` p50 $0.326 \to 0.697$, `edgex` p95 $0.148 \to 1.914$, and up to 89% on brokered p50) because SimPy serialises work non-preemptively whereas Linux CFS time-shares. Intra-container GIL saturation on three topologies was checked via P-core pinning and the $n = 10$ unsaturated subset ($p = 0.0068$). Study 2's protocol deviations (Table S12) are mitigated by separating unreplicated rows in Table 10 and replicating H2.1 and H2.3 under verified code invariance (Table S17).

**External validity.** All containers share one host and one Linux bridge, omitting physical propagation delay and cross-host clock skew; fault injection is limited to kills, pauses and `tc` drops. Studies 1–2 execute Python timing stubs over Cyclone DDS with relay-emulated brokers, whereas our native MQTT 5.0 back-end validates three brokered corpus topologies on unmodified Mosquitto 2.0.21 daemons. Our three independently written applications (two brokerless Cyclone DDS robotics deployments and one seven-container native `eclipse-mosquitto:2.0` IoT mesh) use SHA-256 CPU work with zero SaG imports, but remain author-written, single-host and manually instrumented. Native Kafka and C++/ROS 2 back-ends are not yet built, and Rule 7 is exercised only on `atm_two_tier`.

**Conclusion validity.** Corpus topologies are generated or author-curated rather than randomly sampled, so $p$-values describe this corpus only. When $n/n$ topologies move in the same direction, we lead with sign counts and Hodges–Lehmann intervals rather than $p$-values. Scenario-level drift CIs ($n = 8$–$11$ unique topologies) remain appropriately wide, and H2.1-rep and H2.3-rep restore all registered safeguards on both headline claims.

## Conclusion

We presented a model-driven method for a pre-deployment architectural digital twin prototype of distributed publish–subscribe systems. One typed graph metamodel with formalised WF1–WF3 predicates, explicit weight semantics, seven derivation rules and 145 automated parity tests powers four self-contained simulators (C1). From the same model, an M2S compiler generates containerised counterparts on both Cyclone DDS and native Eclipse Mosquitto MQTT with four tested correctness properties (C2). In return, an S2M calibrator maps shared traces back to discrete-event parameters with explicit abstention and nominal-relative drift detection that restores 25% latency tolerances (C3), all governed by an independence-bounded validation method (C4).

Our empirical results underscore the value of separating independent fidelity, shared-construction consistency and parameter recovery. They also show why bundled simulator refinements must be ablated rather than pooled as “fidelity”. Across blinded replications, causal ablations, native brokerless and single-core CPU controls, partition sweeps and cross-tier crash comparisons ($G_{\mathrm{an}}$ through $I_{\mathrm{dyn}}$), the method pinpoints where queue-flow simulation adds predictive value. Validation on three standalone applications—two brokerless Cyclone DDS robotics deployments and one seven-container native Mosquitto IoT mesh—alongside three M2S-generated Mosquitto topologies reinforces these boundaries, while highlighting DDS/OS transport floors, SPDP rediscovery, RTPS/QoS-1 replay, standby-broker abstention, broker-mediated replica split-brain and preemptive CFS scheduling as key divergence sources.

Future work will extend the twin along four directions: multi-host deployments with physical network latency, joint rediscovery and reliable-replay partition modelling, production C++/ROS 2 and Kafka back-ends, and the live digital-twin capabilities outlined in §7.2.

## Statements and Declarations

**Funding.** No funds, grants, or other support was received.

**Competing interests.** The authors have no competing interests to declare that are relevant to the content of this article.

**Author contributions.** **[TBD: CRediT statement, also entered in the submission system]**.

**Data and code availability.** The SaG framework, Online Resource 1 (`docs/research/edt-sosym/SUPPLEMENT.md`, Tables S1–S27), frozen study protocols, archived traces, all three standalone applications (`examples/independent_dds_pipeline/`, `examples/independent_dds_mesh/`, `examples/independent_mqtt_iot/`) and reproduction scripts are available at [15], release **[TBD: paper-release tag]**, and will be archived at **[TBD: repository URL]** with persistent identifier **[TBD: Zenodo DOI]**.

**Prior and concurrent work.** Dependency derivation extends a reduced subset in Yigit & Buzluca [17]. A companion manuscript under review at the Journal of Systems and Software uses the failure simulators as ranking oracles for learned criticality prediction (no results reused). A separate tool paper in preparation covers modelling, quality diagnosis and refactoring without sharing the twin method or results here.

**Use of generative AI.** **[TBD: Declare any generative-AI assistance beyond copy editing, as required by Springer Nature policy]**.

**Ethics approval.** Not applicable.

## References

1. Object Management Group. Data Distribution Service (DDS). Technical Report formal/2015-04-10, version 1.4, Object Management Group, 2015.
2. Steven Macenski, Tully Foote, Brian Gerkey, Chris Lalancette, and William Woodall. Robot operating system 2: Design, architecture, and uses in the wild. *Science Robotics*, 7 (66): eabm6074, 2022. https://doi.org/10.1126/scirobotics.abm6074.
3. Jay Kreps, Neha Narkhede, and Jun Rao. Kafka: A distributed messaging system for log processing. In *Proc.\ 6th Int.\ Workshop on Networking Meets Databases (NetDB)*, pages 1–7, 2011.
4. OASIS. MQTT version 5.0. OASIS Standard, https://docs.oasis-open.org/mqtt/mqtt/v5.0/mqtt-v5.0.html (accessed 9 September 2026), 2019.
5. Patrick T. Eugster, Pascal A. Felber, Rachid Guerraoui, and Anne-Marie Kermarrec. The many faces of publish/subscribe. *ACM Computing Surveys*, 35 (2): 114–131, 2003. https://doi.org/10.1145/857076.857078.
6. Jez Humble and David Farley. *Continuous Delivery: Reliable Software Releases through Build, Test, and Deployment Automation*. Addison-Wesley, 2010.
7. Michael Grieves and John Vickers. Digital twin: Mitigating unpredictable, undesirable emergent behavior in complex systems. In Franz-Josef Kahlen, Shannon Flumerfelt, and Anabela Alves, editors, *Transdisciplinary Perspectives on Complex Systems: New Findings and Approaches*, pages 85–113. Springer, 2017. https://doi.org/10.1007/978-3-319-38756-7_4.
8. Fei Tao, He Zhang, Ang Liu, and Andrew Y. C. Nee. Digital twin in industry: State-of-the-art. *IEEE Transactions on Industrial Informatics*, 15 (4): 2405–2415, 2019. https://doi.org/10.1109/TII.2018.2873186.
9. Manuela Dalibor, Nico Jansen, Bernhard Rumpe, David Schmalzing, Louis Wachtmeister, Manuel Wimmer, and Andreas Wortmann. A cross-domain systematic mapping study on software engineering for digital twins. *Journal of Systems and Software*, 193: 111361, 2022. https://doi.org/10.1016/j.jss.2022.111361.
10. Daniel Lehner, Jingxi Zhang, Jérôme Pfeiffer, Sabine Sint, Ann-Kathrin Splettstö\sser, Manuel Wimmer, and Andreas Wortmann. Model-driven engineering for digital twins: a systematic mapping study. *Software and Systems Modeling*, 24 (5): 1339–1377, 2025. https://doi.org/10.1007/s10270-025-01264-7.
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
22. Jörg Christian Kirchhof, Judith Michael, Bernhard Rumpe, Simon Varga, and Andreas Wortmann. Model-driven digital twin construction: Synthesizing the integration of cyber-physical systems with their information systems. In *Proc.\ ACM/IEEE 23rd Int.\ Conf.\ on Model Driven Engineering Languages and Systems (MODELS)*, pages 90–101. ACM, 2020. https://doi.org/10.1145/3365438.3410941.
23. Pascal Bibow, Manuela Dalibor, Christian Hopmann, Benjamin Mainz, Bernhard Rumpe, Daniel Schmalzing, Markus Schmitz, and Andreas Wortmann. Model-driven development of a digital twin for injection molding. In *Proc.\ 32nd Int.\ Conf.\ on Advanced Information Systems Engineering (CAiSE)*, volume 12127 of *LNCS*, pages 85–100. Springer, 2020. https://doi.org/10.1007/978-3-030-49435-3_6.
24. Jérôme Hugues, Anton Hristozov, John Hudak, and Joe Yankel. TwinOps: DevOps meets model-based engineering and digital twins for the engineering of CPS. In *Proc.\ 23rd ACM/IEEE Int.\ Conf.\ on Model Driven Engineering Languages and Systems: Companion Proceedings (MODELS-C)*, pages 94:1–94:5. ACM, 2020. https://doi.org/10.1145/3417990.3421446.
25. Hao Feng, Cláudio Gomes, Casper Thule, Kenneth Lausdahl, Alexandros Iosifidis, and Peter Gorm Larsen. Introduction to digital twin engineering. In *Proc.\ Annual Modeling and Simulation Conference (ANNSIM)*, pages 1–12. IEEE, 2021. https://doi.org/10.23919/ANNSIM52504.2021.9552135.
26. Jingxi Zhang, Carsten Ellwein, Malte Heithoff, Judith Michael, and Andreas Wortmann. Digital twin and the asset administration shell: An analysis of the three types of AASs and their feasibility for digital twin engineering. *Software and Systems Modeling*, 24: 771–793, 2025. https://doi.org/10.1007/s10270-024-01255-0.
27. Joost Mertens, Stefan Klikovits, Francis Bordeleau, Joachim Denil, and \Oystein Haugen. Continuous evolution of digital twins using the DarTwin notation. *Software and Systems Modeling*, 24 (5): 1405–1426, 2025. https://doi.org/10.1007/s10270-024-01216-7.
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
40. André Santos, Alcino Cunha, and Nuno Macedo. The high-assurance ROS framework. In *Proc.\ IEEE/ACM 3rd Int.\ Workshop on Robotics Software Engineering (RoSE)*, pages 37–40. IEEE, 2021. https://doi.org/10.1109/RoSE52553.2021.00013.
41. Christoph Rathfelder, Benjamin Klatt, Kai Sachs, and Samuel Kounev. Modeling event-based communication in component-based software architectures for performance predictions. *Software and Systems Modeling*, 13 (4): 1291–1317, 2014. https://doi.org/10.1007/s10270-013-0316-x.
42. Yuya Maruyama, Shinpei Kato, and Takuya Azumi. Exploring the performance of ROS2. In *Proc.\ 13th Int.\ Conf.\ on Embedded Software (EMSOFT)*, pages 5:1–5:10. ACM, 2016. https://doi.org/10.1145/2968478.2968502.
43. Tobias Kronauer, Joshwa Pohlmann, Maximilian Matthé, Till Smejkal, and Gerhard P. Fettweis. Latency analysis of ROS2 multi-node systems. In *Proc.\ IEEE Int.\ Conf.\ on Multisensor Fusion and Integration for Intelligent Systems (MFI)*, pages 1–7. IEEE, 2021. https://doi.org/10.1109/MFI52462.2021.9591166.
44. Daniel Casini, Tobias Bla\ss, Ingo Lütkebohle, and Björn B. Brandenburg. Response-time analysis of ROS 2 processing chains under reservation-based scheduling. In *Proc.\ 31st Euromicro Conf.\ on Real-Time Systems (ECRTS)*, volume 133 of *LIPIcs*, pages 6:1–6:23, 2019. https://doi.org/10.4230/LIPIcs.ECRTS.2019.6.
45. Harun Teper, Mario Günzel, Niklas Ueter, Georg von der Brüggen, and Jian-Jia Chen. End-to-end timing analysis in ROS2. In *Proc.\ IEEE Real-Time Systems Symposium (RTSS)*, pages 53–65. IEEE, 2022. https://doi.org/10.1109/RTSS55097.2022.00015.
46. Jürgen Walter, Christian Stier, Heiko Koziolek, and Samuel Kounev. An expandable extraction framework for architectural performance models. In *Companion Proc. 8th ACM/SPEC International Conference on Performance Engineering (ICPE)*, pages 165–170. ACM, 2017. https://doi.org/10.1145/3053600.3053634.
47. Manar Mazkatli, Martin Armbruster, David Monschein, Robert Heinrich, and Anne Koziolek. Continuous integration of architectural performance models with parametric dependencies – the CIPM approach. *Automated Software Engineering*, 32 (2): 54, 2025. https://doi.org/10.1007/s10515-025-00521-9.
48. Bob Lantz, Brandon Heller, and Nick McKeown. A network in a laptop: rapid prototyping for software-defined networks. In *Proc.\ 9th ACM SIGCOMM Workshop on Hot Topics in Networks (HotNets-IX)*, pages 19:1–19:6. ACM, 2010. https://doi.org/10.1145/1868447.1868466.
49. Manuel Peuster, Holger Karl, and Steven van Rossem. MeDICINE: Rapid prototyping of production-ready network services in multi-PoP environments. In *Proc. IEEE Conference on Network Function Virtualization and Software Defined Networks (NFV-SDN)*, pages 148–153. IEEE, 2016. https://doi.org/10.1109/NFV-SDN.2016.7919490.
50. Ali Basiri, Niosha Behnam, Ruud de Rooij, Lorin Hochstein, Luke Kosewski, Justin Reynolds, and Casey Rosenthal. Chaos engineering. *IEEE Software*, 33 (3): 35–41, 2016. https://doi.org/10.1109/MS.2016.60.
51. Christopher S. Meiklejohn, Andrea Estrada, Yiwen Song, Heather Miller, and Rohan Padhye. Service-level fault injection testing. In *Proc. ACM Symposium on Cloud Computing (SoCC)*, pages 388–402. ACM, 2021. https://doi.org/10.1145/3472883.3487005.
52. Paula Muñoz, Manuel Wimmer, Javier Troya, and Antonio Vallecillo. Measuring the fidelity of a physical and a digital twin using trace alignments. *IEEE Transactions on Software Engineering*, 50 (12): 3122–3145, 2024. https://doi.org/10.1109/TSE.2024.3462978.
53. Robert G. Sargent. Verification and validation of simulation models. *Journal of Simulation*, 7 (1): 12–24, 2013. https://doi.org/10.1057/jos.2012.20.
54. Jack P. C. Kleijnen. *Design and Analysis of Simulation Experiments*. Springer, 2nd edition, 2015. https://doi.org/10.1007/978-3-319-18087-8.
55. Marc C. Kennedy and Anthony O'Hagan. Bayesian calibration of computer models. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 63 (3): 425–464, 2001. https://doi.org/10.1111/1467-9868.00294.
56. Team SimPy. Simpy: Discrete event simulation for Python [software]. Version 4.1.1, https://pypi.org/project/simpy/4.1.1/ (accessed 9 September 2026), 2023.
57. Frank Wilcoxon. Individual comparisons by ranking methods. *Biometrics Bulletin*, 1 (6): 80–83, 1945. https://doi.org/10.2307/3001968.
