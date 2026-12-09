# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Container Counterpart

---

**Authors:** Ibrahim Onuralp Yigit and Feza Buzluca  
**Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins*  
*KaTeX-safe Markdown mirror generated directly from `latex/sections/*.tex` (21-page manuscript, 4 figures, 7 tables, 57 references).*

## Abstract

Distributed publish–subscribe systems, such as OMG Data Distribution Service (DDS) deployments, exhibit non-local failure cascades visible only at runtime. We present a model-driven method for a pre-deployment architectural digital twin prototype built around one typed graph metamodel with formalised structural and static semantic checks. One model yields a structural view for four failure and change simulators, a dependency view derived by seven formalised rules, and a generated Docker + Cyclone DDS counterpart. A system-to-model calibrator maps a shared trace schema back to a discrete-event queue-flow simulator and abstains on unidentifiable parameters. Because the counterpart shares the model, we classify mechanisms as independent or shared and count only independent agreement as fidelity evidence. Across 13 full-rate topologies, a blinded, randomised replication confirmed median-latency error reduction on 11 of 13 (36% to 23%); however, a five-arm ablation and a native brokerless DDS control revealed that M2S-emulated broker-relay stations drove 97% of that sleep-stub gain, whereas 1-core CPU-capped controls isolated host-CPU contention while exposing scheduler-preemption residuals. Partitions exposed peer rediscovery lag and reliable retransmission, while crash rankings matched closed-form references (consistency, not fidelity). Blinded calibration cut delivery error on 14 of 14 perturbed topologies, and baseline-relative drift detection restored 25% latency tolerances while catching 1.50$\times$ slowdowns on 6 of 6 topologies. Two independently written Cyclone DDS apps (including a 7-container branching mesh) confirmed exact reactive crash stalls and trigger-policy recovery.

**Keywords:** Digital twin engineering; Model-driven engineering; Multi-view modelling; Publish–subscribe middleware; Simulation fidelity; Calibration

## Introduction

Publish–subscribe middleware—including OMG DDS [1], ROS 2 [2], Kafka [3] and MQTT [4]—underlies mission-critical systems such as air traffic management (ATM), autonomous vehicles and industrial control. Decoupling producers from consumers in space, time and synchronisation [5] aids evolution but hides non-local failure modes whose cascades emerge only in deployment. Because continuous delivery rarely maintains a full staging environment for every change [6], architectural risk is often assessed without executable evidence.

Digital twins couple a virtual model with a physical counterpart [7, 8], yet mapping studies report that digital-twin engineering remains ad hoc [9, 10], synchronisation is rarely formalised [11, 12], and fidelity is seldom bounded [13, 14].

**Problem and contributions.** We present a model-driven method for a *pre-deployment architectural digital twin prototype* (DTP) in the open-source Software-as-a-Graph (SaG ) framework [15]. Following Grieves & Vickers [7], a DTP precedes any physical instance; its physical role is played by a generated Docker + Cyclone DDS 11.0.1 counterpart, complemented by two independently written Cyclone DDS applications—a four-container linear pipeline and a seven-container non-linear branching mesh (§6.3). On Kritzinger et al. [16]'s ladder, the built prototype reaches a batch digital-shadow level against that counterpart; live actuation on a deployed instance is designed only (§3.2, §7.2). Our contributions are:

- **C1: Formalised multi-view graph metamodel (§3).** One typed graph with import-time well-formedness predicates (WF1–WF3) yields a structural view ($G_{\mathrm{struct}}$) for four simulators and a dependency view ($G_{\mathrm{an}}$) derived by seven formalised rules, verified by executable parity tests.
- **C2: Model-to-system (M2S) generator (§4.1).** Compiles architecture, QoS contracts and unified faults into a Docker + Cyclone DDS counterpart with trace links by construction and four tested correctness properties (P1–P4).
- **C3: System-to-model (S2M) calibration and baseline-relative drift (§4.2).** Maps a shared trace schema to discrete-event simulator parameters under tolerance-based consistency, abstains on unidentifiable parameters and eliminates simulator-bias inflation in batch drift detection.
- **C4: Independence-bounded validation (§5).** Classifies counterpart mechanisms as independent or shared, benchmarks against closed-form references and graph simulators, and separates fidelity, consistency and parameter recovery across registered studies, blinded replications, ablations, brokerless DDS controls and two non-stub DDS apps.

**Research questions and artefacts.** We evaluate (§6): **RQ1** (cross-artefact semantic consistency), **RQ2** (parameter identifiability, calibration recovery and drift sensitivity), **RQ3** (independent middleware fidelity, latency mechanisms and divergence) and **RQ4** (service cost per delivery stage). Dependency derivation extends a reduced subset in Yigit & Buzluca [17]; a companion manuscript under review uses the simulators as ranking oracles without sharing results. Full tables, audits and reproduction scripts appear in Online Resource 1 (Tables S1–S25) and [15].

## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] distinguish the digital twin *prototype* (DTP, preceding any physical instance) from the deployed *instance* (DTI) and *aggregate* (DTA). Kritzinger et al. [16] grade integration by data-flow automation—from *digital model* (manual) through *digital shadow* (automated observation) to *digital twin* (automated actuation)—while Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [18] emphasise a distinct counterpart and explicitly bounded fidelity.

Model-driven engineering (MDE) connects artefacts via metamodels and transformations [19]. MDE-for-DT surveys identify persistent open challenges: multi-view consistency, precise synchronisation, uncertainty and quantified fidelity [9–12, 20, 21]. Existing MDE-for-DT frameworks typically bind to deployed cyber-physical assets—e.g., MontiArc/UML/P synthesis [22, 23], TwinOps [24], the incubator reference study [25], Asset Administration Shell (AAS) feasibility analyses [26] and DarTwin for continuous evolution [27]—alongside co-simulation [28] and uncertainty-wise DT/CPS modelling [29, 30].

In our pre-deployment setting, no physical instance exists yet, so MDE must generate both virtual views and an executable middleware counterpart. Unlike bidirectional transformation (BX) lenses [31, 32], our M2S generator and S2M calibrator are intentionally asymmetric: M2S compiles $\mathcal{G}$ one-way into containers and chaos actions without inverting traces into topology rewrites, while S2M estimates simulator parameters under a tolerance-based consistency relation (§4).

### Architectural dependability, DDS/ROS 2 timing and calibration

Unlike *models@run.time* for online self-adaptation [33, 34], our twin targets offline pre-deployment verification and batch calibration. Architectural dependability and performance modelling spans reliability analysis [35], AADL EMV2 [36], UML MARTE [37], Palladio [38] and static ROS extractors such as ROSDiscover [39] and HAROS [40]. Closest in domain, Rathfelder et al. [41] extend Palladio for event-based pub–sub performance prediction without compiling a middleware counterpart or validating live DDS faults.

Real-time studies of ROS 2 and OMG DDS [1, 2] show that end-to-end latency is shaped by executor scheduling, WaitSet polling, serialisation and transport overhead—from QoS and multi-node latency benchmarks [42, 43] to analytical response-time and cause–effect bounds [44, 45]. Rather than worst-case bounds for fixed chains, our queue-flow simulator ($I_{\mathrm{dyn}}$) models system-wide delivery loss, fault cascades and median/tail latency across pub–sub topologies, while our evaluation quantifies where DDS/OS transport floors, peer rediscovery and reliable retransmission diverge (§6.3).

For calibration, Walter et al. [46] extract performance models from logs and CIPM [47] continuously calibrates Palladio models from production traces. Because our counterpart is model-generated, S2M additionally states identifiability limits (§4.2) and guards against circular fidelity claims (§5.1).

### Emulation, fault injection and simulation fidelity

Container testbeds such as Mininet [48] and Containernet [49] emulate topologies on one host, while chaos engineering [50] and Filibuster [51] inject faults into deployed services. Our M2S stage compiles a typed architecture graph and unified fault vocabulary directly into Docker + Cyclone DDS containers and timed chaos actions. On fidelity measurement, Muñoz et al. [52] quantify physical–digital twin similarity via trace alignments over behavioural sequences; our approach is complementary, drawing on simulation verification and validation [53, 54] to separate shared from independent mechanisms, benchmark fault rankings against closed-form structural references and report residual divergence descriptively rather than fitting a Bayesian discrepancy surface [55]. Table 1 positions our work across six author-chosen capabilities, including integration with a deployed system (*Deployed*).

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

*<sup>a</sup>No identifiability bounds. <sup>b</sup>Unsupported faults logged as caveats. <sup>c</sup>Single-host emulation + two standalone DDS apps. <sup>d</sup>Production multi-host DTI integration designed only (§7.2).*

## Metamodel and Twin Architecture

Figure 1 illustrates the artefacts and transformations centred on one architecture model instance $\mathcal{G}$. Guided by publish–subscribe dependability [5, 41] and MDE-for-DT challenges [10–12], the twin enforces five requirements: (1) a *single typed source of truth* $\mathcal{G}$; (2) *view and substrate separation*, where derived dependencies ($G_{\mathrm{an}}$) are parity-checked across implementations while failure simulators read only raw structural edges ($G_{\mathrm{struct}}$); (3) an *executable counterpart* compiled from $\mathcal{G}$ under one fault vocabulary; (4) *identifiable calibration* that abstains when traces lack signal; and (5) *advisory fidelity and batch drift detection* against declared or baseline-calibrated tolerances. Compiling the counterpart from $\mathcal{G}$ creates a circular-validation risk requiring explicit independence bounding (§5.1), and calibration requires disjoint fitting and evaluation traces (§5.2).

![Figure 1](figures/fig1_architecture.png)

**Figure 1.** Artefacts and transformations of the architectural digital twin prototype. Left: generated counterpart (dashed); right: virtual side. Double border: single model; thick border: services. Calibration and fidelity comparison involve only $I_{\mathrm{dyn}}$

### Multi-view metamodel, well-formedness and derivation rules

> **Definition 1 (Architecture model).** An architecture model is a typed attributed graph $\mathcal{G} = (V, E, \tau_V, \tau_E, \alpha_V, \alpha_E, w_V, w_E)$ where $\tau_V : V \to \mathcal{T}_V = \{\mathsf{Application}, \mathsf{Library}, \mathsf{Topic}, \mathsf{Broker}, \mathsf{Node}, \mathsf{NetworkDevice}\}$ types vertices; $E \subseteq V \times V \times \mathcal{T}_E$ partitions into structural edges $E_s$ ($\mathcal{T}_s = \{\text{PUBLISHES\_TO}, \text{SUBSCRIBES\_TO}, \text{ROUTES}, \text{RUNS\_ON}, \text{CONNECTS\_TO}, \text{USES}\}$) and derived `depends_on` edges $E_d$; $\alpha_V, \alpha_E$ attach typed attributes (QoS, rates, capacities, trigger policies, code metrics; Table S1); and $w_V, w_E \in [w_{\min}, 1]$ ($w_{\min} = 0.01$) assign normalised criticality weights so products and harmonic means stay well defined.

Figure 2 depicts the abstract syntax of $\mathcal{G}$. At import time, both graph loaders enforce three formal well-formedness invariants on $G_{\mathrm{struct}} = (V, E_s)$:

- **WF1 (Structural typing):** $\forall v \in V,\ \tau_V(v) \in \mathcal{T}_V$; $\forall (u, v, \tau) \in E_s,\ \tau \in \mathcal{T}_s$ (rejecting unknown types and stray `depends_on` arcs) and $(\tau_V(u), \tau_V(v)) \in \mathrm{Sig}(\tau)$ matching Figure 2.
- **WF2 (Identity):** $\forall v \in V,\ \mathrm{id}(v) \ne \varepsilon$ and every edge endpoint resolves to an existing vertex in $V$.
- **WF3 (Static semantics):** $(V, E_{\text{USES}})$ is acyclic (DAG); every declared trigger policy parses under $\{\text{periodic}, \text{any\_of}, \text{all\_of}, \text{k\_of\_n:}K\}$ ($K \ge 1$); and for every topic $t$, $\mathrm{freq}(t) \ge 0$ and $\mathrm{deadline}(t) \ge 0$.

Hosting cardinalities are intentional: `Library` vertices have no `runs_on` host; an `Application` or `Broker` with $k > 1$ `runs_on` hosts models active/warm-standby replication (lowest host ID active), while unhosted applications default to a fallback logical host during deployment resolution.

![Figure 2](figures/fig2_metamodel.png)

**Figure 2.** Abstract syntax of $\mathcal{G}$. Solid boxes: concrete types; dashed boxes: abstract groupings for WF1; arrows: structural edges in $E_s$ with many-to-many (`*') multiplicities (`connects_to` undirected). Elements carry weights in $[w_{\min}, 1]$

**Weight semantics and derivation rules.** Weights $w_V, w_E \in [0.01, 1]$ represent normalised *dependency criticality* (not failure probabilities): $w(t) = \mathrm{clamp}_{[0.01,1]}(\beta\,q(t) + \alpha\,\tilde{s}(t) + \psi\,\tilde{f}(t))$ with $(\beta, \alpha, \psi) = (0.75, 0.15, 0.10)$, where $q(t) \in [0, 1]$ scores declared QoS policies (reliability, durability, priority, deadline), $\tilde{s}(t) = \min(1, \log_2(1 + \mathrm{bytes})/20)$ normalises payload against a 1 MiB RTPS envelope and $\tilde{f}(t) = \min(1, \log_{10}(1 + \mathrm{Hz})/3)$ normalises rate against 1 kHz; incident pub/sub/route edges inherit $w(t)$. Across 375 corpus topics, varying $(\beta, \alpha, \psi)$ from QoS-only $(1,0,0)$ to equal $(1/3,1/3,1/3)$ preserves topic-weight ranking at Spearman $\rho \in [0.85, 0.97]$. From $G_{\mathrm{struct}}$, the **analysis view** $G_{\mathrm{an}}(\ell)$ projects derived `depends_on` edges onto layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$ via seven graph-pattern rules (Table 2; Rules 1–5 extend Yigit & Buzluca [17]): *noisy-OR* (Rules 1–2) aggregates parallel mediating topics monotonically while bounding transitive `uses` chains to $U^{\le 3}$; *worst-case maximum* (Rules 3, 4, 7) lifts dependencies onto hosts and $(h_1, h_2)$-vertex separators in `connects_to` without noisy-OR saturation; *harmonic mean* (Rule 5) damps coupling to low-criticality libraries; and *Rule 6* links co-hosted brokers, while workload-dependent co-hosted app interference and replica failover are resolved dynamically in simulation.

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

Over $G_{\mathrm{struct}}$ and $G_{\mathrm{an}}$, the twin provides four services: *what-if failure/change analysis* (four simulators reading $G_{\mathrm{struct}}$ only, with simulator impact rankings always reported alongside the closed-form structural references $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ below), *placement verification* under host crashes, *advisory change gating* in continuous integration (blocking only on structural defects), and *hybrid two-tier verification* (`hybrid-verify`), which calibrates $I_{\mathrm{dyn}}$, screens all faults in simulation and probes only shortlisted top-$K$, disagreement and control faults on Docker.

The four simulators span complementary abstractions: **$I^*$** (wave-based pub–sub BFS cascades), **$I_{\mathrm{comp}}$** (multi-layer physical, logical, network and library failure propagation), **$I_M$** (development-time change ripple over transposed Rules 1–7 dependencies), and **$I_{\mathrm{dyn}}$** (SimPy [56] discrete-event queue-flow simulator modelling schedules, broker relays, host CPU pools, bounded queues, DDS QoS and timed faults; opt-in extensions in §S1). For a fault $v$ at $t_f$ (warm-up $t_w$, horizon $T$), $I_{\mathrm{dyn}}$ scores delivery loss across surviving readers as

$$
I_{\mathrm{dyn}}(v) = \frac{D_{\mathrm{pre}}}{E_{\mathrm{pre}}} - \frac{D_{\mathrm{post}}}{E_{\mathrm{post}}}, \tag{1}
$$

where $D_w$ and $E_w$ count in-deadline and expected deliveries in $w \in \{\mathrm{pre}=[t_w, t_f),\,\mathrm{post}=[t_f, T]\}$ (including scaled pre-fault demand of failed publishers in $E_{\mathrm{post}}$).

To separate dynamic queueing/protocol behaviour from static topology arithmetic (§6.3), rankings are benchmarked against two **closed-form structural references** computed from the deployment plan alone—publisher readership $\mathbf{R}(a)$ and infrastructure crash loss $\mathbf{R}_{\mathrm{infra}}(x)$ removing component set $F(x)$:

$$
\begin{aligned}
\mathbf{R}(a) &= \sum_{t \in \mathrm{pub}(a)} \frac{r_t}{|\mathrm{pub}(t)|}\,|\mathrm{sub}(t)\setminus\{a\}|, \qquad
  \mathbf{R}_{\mathrm{infra}}(x) = \frac{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)| \cdot \ell_t(F(x))}{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)|}, \\
  \ell_t(F) &= \begin{cases} 1 & \text{if } \mathrm{routers}(t)\neq\emptyset \wedge \mathrm{routers}(t)\subseteq F, \\ |\mathrm{pub}(t)\cap F|/|\mathrm{pub}(t)| & \text{otherwise,} \end{cases}
\end{aligned} \tag{2}
$$

where $r_t$ is topic $t$'s publication rate, $\mathrm{pub}(\cdot)$ and $\mathrm{sub}(\cdot)$ denote publisher and subscriber sets, $\mathrm{routers}(t)$ denotes brokers routing $t$, and the structural stall set is $S_{\mathrm{infra}}(x) = \{a \in F(x)\setminus\{x\} : \mathrm{pub}(a)\neq\emptyset\}$.

Trace-level fidelity validation (§5–§6) focuses on $I_{\mathrm{dyn}}$—the sole simulator emitting message-level traces comparable to Cyclone DDS—while §6.3 also benchmarks $G_{\mathrm{an}}$, $I^*$ and $I_{\mathrm{comp}}$ against observed counterpart crash rankings, and RQ1/RQ4 cover all four simulators. On Kritzinger et al. [16]'s ladder, the built prototype spans the *digital model*, the *generated DTP counterpart* (automated M2S), and a *batch emulated digital shadow* (automated S2M calibration, fidelity reports and batch drift with engineer-triggered runs); the *live digital twin* rung on a deployed DTI is designed only (§7.2).

## Round-Trip Engineering: M2S Generation and S2M Calibration

M2S and S2M are intentionally asymmetric: M2S compiles $\mathcal{G}$ one-way into a container counterpart, while S2M statistically estimates a parameter profile $\hat\theta$ for $I_{\mathrm{dyn}}$ from traces without rewriting $\mathcal{G}$. Neither claims classical BX round-trip laws [31, 32]; instead we check four M2S correctness properties and define a tolerance-based S2M consistency relation with identifiability bounds.

### Model to system (M2S): generating the executable counterpart

Formally, M2S implements a deterministic compilation $\mathcal{M}: (\mathcal{G}, \mathcal{F}) \mapsto (\mathcal{P}, \mathcal{C}, \mathcal{A})$ mapping a well-formed graph $\mathcal{G}$ and unified fault list $\mathcal{F}$ into a resolved deployment plan $\mathcal{P}$ (`deployment.json`), a Docker + Cyclone DDS 11.0.1 container bundle $\mathcal{C}$ (one container per modelled host on a shared bridge), and timed chaos actions plus caveats $\mathcal{A}$ in three stages (Table 3; Tables S2–S3):

1. **Deployment plan resolution:** Resolves topic rates, QoS, broker routes, replicas, trigger policies and mean service times (sized to target utilisation $u = 0.65$) once into $\mathcal{P}$ via the simulators' own resolution functions.
2. **Middleware mapping and stub runtime:** Maps QoS to Cyclone DDS policies (1 s `AUTOMATIC` liveliness). Because OMG DDS is natively brokerless, topologies with `Broker` vertices compile them into ingress/egress relay processes across DDS partitions (1 s failover) to emulate brokered pub–sub architectures, whereas topologies with no brokers run peer-to-peer native DDS (§6.3). Multi-hosted apps run lowest-ID active / 1 s warm-standby replicas. Application logic is replaced by timing stubs (publisher threads, one priority worker on bounded queues, WaitSet poller avoiding Python Global Interpreter Lock (GIL) callback stalls) supporting `service_work="sleep"` (default) and `service_work="cpu"` (GIL-releasing SHA-256 burn under Docker `cpus` caps matching `cpu_cores`, §6.3).
3. **Build context, unified faults and trace links:** Emits $\mathcal{C}$ and compiles $\mathcal{F}$ into timed chaos actions (Table 3); unsupported modes log machine-readable `caveats`. Carrying modelled element IDs into containers, topics and trace attributes creates trace links by construction [11, 12].

**Table 3.** Summary of M2S mappings from $\mathcal{G}$ and `FaultSpec` to Cyclone DDS 11.0.1 and Docker chaos actions (full detail in Online Resource 1, Tables S2–S3)

| Layer | Model / Fault Construct | Counterpart Realisation |
| --- | --- | --- |
| QoS | `reliability`, `durability`, `history_depth` | `Reliable` (100 ms max blocking) / `BestEffort`; `Volatile`–`Persistent`; `KeepLast`($d$, default 100) |
| QoS | `deadline`, `transport_priority`, liveliness | `Deadline` (when declared); `TransportPriority` (0–3); plan-wide `Liveliness.Automatic`(1 s) |
| Topology | Broker, replica, `service_work` | Ingress/egress relay (1 s failover; omitted if brokerless); warm-standby replicas (1 s); `sleep` or CPU-capped `burn_cpu` |
| Faults | Host crash / transient / freeze / slowdown | `docker kill` (and `start`); `docker pause`/`unpause`; resident slowdown control files |
| Faults | App/broker faults; link flap / switch crash | Polled control files (0.1 s); `tc` ingress unicast+multicast drops over disconnected `connects_to` pairs |
| Caveats | Buffer leak, redelivery storm, host omission | Logged as machine-readable `caveats` (never silently skipped) |

**Correctness properties.** Thirty-four automated tests (Table S6) check four executable properties: **P1 (plan preservation)**—resolved topics, routes, residents and replicas match simulator resolution; **P2 (QoS mapping)**—data-only mappings match Table 3; **P3 (fault compilation)**—supported faults target identical elements and unsupported modes emit caveats; and **P4 (in-process parity)**—without Docker, the stub runtime matches simulator stall sets and DDS-status counters (real-DDS behaviour is tested in §5).

### System to model (S2M): telemetry, calibration and identifiability

Both $I_{\mathrm{dyn}}$ and the counterpart emit one shared OpenTelemetry-shaped JSONL trace schema (`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`, `health`; §S3), preventing dual-parser drift. From post-warm-up traces, S2M fits six parameter groups into $\hat\theta$ and abstains when traces lack signal (thresholds in §S3): (1) *outage-robust topic rates* (within 3% median error on synthetic ATM); (2) *app/broker service-time distributions* (mean and coefficient of variation, CV, from `deliver`, `deadline_miss` and `forward` events; within 1% on ATM); (3) *workload burstiness* (periodic, two-state Markov-modulated Poisson process (MMPP) or Poisson; abstains on periodic runs); (4) *observable trigger policies* (*periodic*, *any-of*, *all-of*, `k_of_n:$K$` under discriminating outages; 100% accuracy on ATM, abstains when fault-free); (5) *post-partition rediscovery lag* (`rediscovery_delay_s`; abstains when fault-free); and (6) *incremental exponential moving average (EMA)* blending for rolling re-calibration. Staleness windows, latent burstiness and fault-free rediscovery lag remain explicitly abstained.

**Consistency and baseline-relative drift.** Over steady-state metrics $m \in \{\text{topic\_rate}, \text{delivery\_rate}, \text{latency\_p50}, \text{latency\_p95}\}$ comparing trace $\sigma$ against $\tau$, let $s_m(\sigma,\tau;\varepsilon_m) = |\mathcal{E}_m|^{-1}\sum_{k\in\mathcal{E}_m}\mathbb{I}[|s_k-o_k|/|o_k|\le\varepsilon_m]$ be the share of shared entities within tolerance $\varepsilon_m$ ($0$ if $s_k=o_k=0$; $\infty$ if $o_k=0<s_k$). Tolerance-based consistency is

$$
\mathrm{Cons}(\theta, \tau; \varepsilon) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau; \varepsilon_m\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le \varepsilon_{\mathrm{miss}}, \tag{3}
$$

with defaults $\varepsilon^{\mathrm{def}} = (0.05, 0.10, 0.25, 0.35)$ and $\varepsilon_{\mathrm{miss}}^{\mathrm{def}} = 0.05$ (Table S4). Calibration fits $\hat\theta$ on $\tau_{\mathrm{cal}}$ and evaluates on disjoint $\tau_{\mathrm{eval}}$. Batch drift flags $\neg\mathrm{Cons}(\hat\theta, \tau_{\mathrm{new}}; \hat\varepsilon)$ separately for delivery and latency families. Because unmodelled single-machine transport offsets push raw simulator-vs-observation latency errors past 25%, `calibrate_tolerances` sets $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$ over three nominal runs—where $q_{0.85}$ is the linear-interpolated 85th percentile over all per-entity errors pooled across the three runs ($N = 3|\mathcal{E}_m|$ entity–run observations; $N = 3$ for scalar `deadline_miss_share`)—which suppresses false positives at the cost of widening latency tolerances to 57–105% (§6.2). To separate constant simulator bias from true runtime regressions, we also evaluate a *baseline-relative* detector (`detect_baseline_relative_drift`) that compares $\tau_{\mathrm{new}}$ against the per-entity median $\bar{o}_k$ of the three nominal baselines (algebraically equivalent to subtracting per-entity simulator bias) with leave-one-out jitter tolerances floored at $\varepsilon^{\mathrm{def}}$.

## Fidelity Assessment and Empirical Design

We operationalise fidelity across three trace dimensions (§5.1), separate independent evidence from shared construction (§5.1), and evaluate $I_{\mathrm{dyn}}$ across registered studies, blinded replications, causal ablations, native brokerless controls and two standalone DDS applications (§5.2).

### Fidelity dimensions and independence analysis

Each advisory fidelity report compares one simulated ($I_{\mathrm{dyn}}$) and one observed trace across three dimensions: (1) **steady state** (per-entity relative errors against Eq. (3)); (2) **fault response**, where $I_{\mathrm{obs}}(v)$ applies Eq. (1) to observed traces (reproducing $I_{\mathrm{dyn}}$ within $2\times 10^{-4}$), rankings use Spearman's $\rho$ (reported only for $n \ge 5$ targets) and stall sets use Jaccard $J$ (a publisher stalls if silent for $\max(1\,\text{s}, 3/\hat r, 1.5\cdot\text{max pre-fault gap})$ until run end); and (3) **middleware status** (entities with non-zero DDS liveliness, deadline or sample-loss counters, excluding unmodelled relays).

Because the counterpart is compiled from $\mathcal{G}$, reporting agreement that holds by construction as fidelity would be circular [53]. Table 4 classifies counterpart mechanisms prior to comparison; only the independent row counts as fidelity evidence, and every `hybrid-verify` report logs this scope bound. Steady-state latency is only *partially* independent: shared plan parameters set 85–99% of nominal scale under sleep stubs, whereas Cyclone DDS transport, Linux bridge networking, Linux Completely Fair Scheduler (CFS) CPU sharing and contention are independent—separated in §6.3 via a five-arm ablation, a native brokerless DDS control, 1-core CPU-burning controls, P-core pinning and a near-zero service-time control.

**Table 4.** Independence analysis of the generated counterpart. Only the independent row counts as fidelity evidence

| Counterpart part | Independent? | Consequence | Hypotheses / controls |
| --- | --- | --- | --- |
| DDS delivery, discovery and liveliness; Linux bridge and CFS scheduling; elapsed time; kills and `tc` partitions | yes | what fidelity results can speak to | H2.1-rep (partial); brokerless & CPU controls; partitions; jitter in H2.3-rep |
| Topic rates, service times, broker relays, queue bounds, failover rule, placement | no (same plan) | not independent fidelity evidence | H2.2a/b, H2.3-rep, H1; baseline scale & broker hops of H2.1 |
| Trigger policies and late-drop handling | no (shared config) | reactive stub agreement is circular | reactive stub runs (non-stub checked in §6.3) |
| Application logic | no (stubs) | excludes real business logic | all stub studies (non-stub apps in §6.3) |

### Registered studies, blinded replications and environment

Protocols were frozen in our public repository [15] (not an external registry) prior to simulator comparison (claim tables and amendments in §S4, Table S5). The unit of analysis is the *scenario*. Topic rates scale by $\kappa \le 1$ so the busiest host stays within pilot capacity $B_h = 3{,}033$ msg/s, and latency is compared only at $\kappa = 1$. Core arms are **S0** (published $I_{\mathrm{dyn}}$), **S1** (+ DDS deadlines), **S2$_{\mathrm{brokers}}$** (+ per-process RNG, replicas, broker relays), **S2** (+ shared host-CPU pools) and **S3** (disjoint-calibrated S2), alongside closed-form $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ (Eq. (2)) and C1 graph tiers ($G_{\mathrm{an}}, I^*, I_{\mathrm{comp}}$).

**Registered studies and Study 2 deviation disclosure.** **Study 1** ($n = 8$ full-rate scenarios) tested whether S2 ranks open-loop publisher crashes better than S0 (**H1**; one-sided exact Wilcoxon [57], $\alpha = 0.05$, Hodges–Lehmann (HL) shift, Holm-corrected secondary H2–H5). **Study 2** ($n = 14$, designed after Study 1's outcomes were known, adding one restored and five hand-curated open-source-software (OSS)-inspired topologies, one at $\kappa = 0.74$ excluded from latency) tested S2 vs. S0 on p50 latency (**H2.1**, $n = 13$), infrastructure crash ranking/stalls against 0.85 (**H2.2a/b**), perturbed calibration (**H2.3**) and publisher omissions (**H2.4**). Because Study 2's runner departed from its frozen protocol in four ways—fixed run order, omitted validity checks/reruns, unblinded per-scenario analysis and no trace archiving (plus an 853-run / 18 h overrun and three skipped descriptive analyses; full audit in Online Resource 1, Table S12)—all unreplicated Study 2 rows in Table 6 are separated and qualified as *deviated execution*.

**Faithful blinded replications, controls and environment.** To ensure no headline claim rests on deviated execution, we re-executed both load-bearing positive hypotheses under strict two-phase blinding (zero simulator/analysis imports during sweeps; SHA-256 verification on sealed gzip trace archives), globally shuffled schedules, validity checks with reruns and 5-seed simulator aggregation: **H2.1-rep** ($n = 13$, 39/39 valid runs, 0 reruns; followed by a five-arm ablation, a 4-topology native brokerless DDS control and a 12-run `service_work="cpu"` control with `cpu_cores=1`) and **H2.3-rep** ($n = 14$, 28/28 valid runs, 0 reruns; disjoint `cal`/`eval` under Study 2's $+50\%/-35\%$ rate and $2\times$ service-time shift). All Docker runs used one Linux workstation—Intel Core i7-1370P (14 physical cores: 6 P-cores with SMT + 8 E-cores; 20 logical CPUs), 30 GiB RAM, Ubuntu Linux kernel `7.0.0-44-generic`, Docker `29.1.3`, Cyclone DDS 11.0.1—running `service_work="sleep"` with no container CPU pinning or caps except in the dedicated P-core and `service_work="cpu"` controls. *Peak CPU p95* polls `docker stats` at 1 Hz over $[5\,\text{s}, T]$ (100% = one logical core), computes the linear-interpolated 95th percentile per container, and takes the maximum across containers and repetitions. Study 1 used an 80% CPU limit only in its initial pilot ramp calibrating $B_h$; `run_validity` in both Study 1 and H2.1-rep enforces container liveness and $\le 10\%$ rate error while logging container CPU descriptively, which is why the three 101–102% topologies remained in H2.1-rep. Automated `git worktree` diffing and regression between Study 2 (`0bbe06af`) and H2.1-rep (`b8143b02`) confirmed zero bytes changed in core testbed execution files, additive follow-up code (WF1, partition lag, drift calibration) inert on fault-free S0/S2 runs, and bit-exact (0.000 ms) S0/S2 steady-state latency (diff summary and audits in Tables S16–S22).

## Evaluation

We evaluate RQ1–RQ4 with provenance tags: **[P]** (prototype tests/runs), **[S1]** (registered Study 1), **[S2]** (Study 2, deviated; §5.2), **[S2-rep]** (blinded replications H2.1-rep, H2.3-rep; Tables S16, S20), **[PH]** (post-hoc analyses; Tables S11, S22–S24) and **[F]** (Docker follow-ups, ablations, controls and standalone DDS apps; Tables S13–S15, S17–S19, S21–S25). Our byte-reproducible corpus [15] spans a synthetic 74-component ATM model, a two-tier switch variant (`atm_two_tier`), a 5-member ATM scale family (29–444 components), eleven generated domain topologies, two excluded pilots (`tiny_system`, integration hub), five hand-curated OSS-inspired topologies (Autoware, EdgeX, Home Assistant, Train-Ticket, cloud microservices; §7.3) and two independently authored Cyclone DDS robotics applications (§6.3).

### RQ1: Consistency across twin artefacts

Consistency is *tested*, not formally proved: **135 automated tests** [P] (Table S6) verify WF1–WF3 enforcement across all 49 committed JSON files (40,164 structural edges), malformed-graph and cyclic-`uses` rejection, rule-by-rule `depends_on` parity across simulator and repositories, substrate separation, byte-identical scenario regeneration, M2S P1–P4 (34 tests), `hybrid-verify` contracts, blinding guards and baseline-relative drift checks. These tests caught and pin **three silent defects**: (1) a simulator re-derivation covering only one of seven rules (zeroing $I_M$); (2) an in-memory Rule 1 double count on topics reachable directly and via a library ($\Delta w = 0.374$ on `av`); and (3) a `trigger_policy` schema mismatch on the linear standalone DDS pipeline that silently defaulted `all_of` to `any_of`, causing a spurious $J = 0.50$ stall mismatch (§6.3).

### RQ2: Calibration identifiability, recovery and drift sensitivity

**Identifiability and blinded recovery [P, S1, S2, S2-rep].** On synthetic ATM, S2M recovers topic rates within 3%, service means/CVs within 1% and observable trigger policies at 100%, abstaining on staleness windows and periodic burstiness [P]; Study 1's unperturbed runs already had zero delivery error on 7/8 scenarios (H5 n.s.) [S1]. Under misspecification ($+50\%/-35\%$ on 40% of topic rates, $2\times$ busiest-host service time), calibration on three Docker counterparts cut delivery error by 77–96% with monotonic three-window EMA convergence (Table S8) [P]. Superseding Study 2's deviated H2.3 ($8.2\% \to 1.8\%$ [S2]), blinded **H2.3-rep** [S2-rep] (28/28 valid runs; Table S20) confirms S3 lowers disjoint delivery error on **14/14 topologies** (5-seed median $6.2\% \to 1.8\%$; HL $+0.078$, 95% confidence interval (CI) [$+0.021$, $+0.174$], $p = 0.00012$) while cutting p50 latency error $0.360 \to 0.284$. Because shifts act on shared-construction parameters (Table 4), H2.3-rep validates S2M as a parameter-recovery round trip through real Cyclone DDS rather than independent fidelity.

**Raw vs. baseline-relative drift detection [PH, F].** At declared defaults (Table S4), raw `detect_drift` flagged 100% of nominal baselines (Table S11c [PH]) because unmodelled single-machine transport offsets push baseline p50 errors past 25%. Because original Study 2 did not archive per-run traces, the Study 1 cross-validation drift pool evaluates held-out nominal reps 3–4 alongside eight post-Study-2 follow-up Docker runs re-executed and archived under Study 2's H2.3 misspecification settings [F], strictly disjoint from reps 0–2 baseline calibration (Table S14). Fitting `calibrate_tolerances` on three nominal runs suppresses scenario-level false positives to **0/11 unique topologies** (Clopper–Pearson 95% CI [0.0%, 28.5%]) with **11/11 rate+service TP** ([71.5%, 100%]; Table S14), but only by widening raw `latency_p50` tolerances to **57–105%** (median 72%; 104.8% on `microservices`, 99.4% on `healthcare`) and `latency_p95` to **45–86%**—reducing H2.3 latency-family recall to 5/8 (Study 1 CV) and 3/4 (fresh Docker).

Subtracting per-entity simulator bias via `detect_baseline_relative_drift` (§4.2, Table S24) eliminates this tolerance inflation: on Study 1 CV ($n = 8$) [PH], baseline-relative tolerances stay at the exact declared floors (**25.0% p50**, **35.0% p95** on 8/8), preserve **0/8 FP** (95% CI [0.0%, 36.9%]), and raise H2.3 latency-family recall from **5/8 (62.5%) to 8/8 (100%, [63.1%, 100%])**. Extending our pure service-slowdown dose-response sweep ($1.25\times$–$3.00\times$, zero rate shift; Table S19 + Table S24) [F] from 4 to **6 Docker topologies** by adding the two highest-tolerance models (`microservices` 103.4% and `healthcare` 102.6% raw p50 tolerances) confirms both the flaw in raw widening and its remedy: raw tolerances miss both high-tolerance topologies at $1.25\times$ (**2/6**) and $1.50\times$ (**4/6**), whereas baseline-relative drift keeps 25%/35% floors on all 6 topologies, doubles unsaturated $1.25\times$ ($u = 0.81$) pure latency-only recall (**2/6 $\to$ 4/6**, 0/6 delivery), and reaches **6/6 (100%)** latency recall by **1.50$\times$** (4/6 pure latency-only; 6/6 at $1.75\times$–$3.00\times$), with **0/11 same-session nominal FP** (0/8 Study 1 CV + 0/3 fresh `microservices`/`healthcare`/`tiny_system`; 1 cross-session FP occurred on saturated 101%-CPU `autoware` evaluated against week-old baselines, underscoring that nominal baselines must match host session conditions). Under a *periodic* $\to$ *all-of* shift, the residual diagnostic inferred *all-of* on 2/3 topologies and *any-of* on `atm` [P].

### RQ3: Agreement and divergence on independent behaviour

**Steady-state latency, broker-relay confound and controls [S1, S2, S2-rep, PH, F].** Superseding Study 2's deviated run ($37.6\% \to 25.8\%$ [S2]), blinded **H2.1-rep** [S2-rep] (39/39 valid runs; Table S16) confirms S2 lowers p50 error on **11/13** full-rate topologies (median $35.8\% \to 22.6\%$; HL $+0.150$, 95% CI [$+0.071$, $+0.228$], $p = 0.0012$), yet **4/13** remain above 25% and two (`healthcare`, `iot_smart_city`) worsen slightly (Figure 3). On p95 latency, S0 met 35% on 11/13 (29.1%) and S2 on **13/13** (24.1%). Under a pre-specified narrowing rule (narrowing H2.1 to CPU-saturated single-host emulation if $p \ge 0.05$, wins $< 8/10$ or $\mathrm{HL} < 0.05$), excluding the three topologies with Peak CPU p95 $> 80\%$ (`autoware_ros2` 101.1%, `edgex` 101.5%, `homeassistant` 102.3%) retains H2.1 on the $n = 10$ unsaturated topologies (Peak CPU p95 $\le 58.8\%$; 8/10 wins, median $37.9\% \to 23.7\%$, HL $+0.141$, 95% CI [$+0.040$, $+0.227$], $p = 0.0068$; Table S16). Dedicated P-core pinning kept Peak CPU at 101% (confirming intra-container GIL load, S2 winning 3/3), and a near-zero service-time control measured an unmodelled 0.65–3.36 ms DDS/OS floor (Table S18) [F].

![Figure 3](figures/fig4_latency.png)

**Figure 3.** Steady-state p50 latency error per topology in blinded H2.1-rep [S2-rep] (39/39 valid runs, 5-seed median), S0 (open) to S2 (filled); dashed line: 25% tolerance (4/13 above). †OSS-inspired; `cloud_microservices` ($\kappa = 0.74$) excluded

Decomposing S0 $\to$ S2 uncovers a crucial **broker-relay confound** (Table 5, Tables S21–S22):

- *Five-arm ablation and S2 regression diagnosis [PH, F]:* On the 39 archived sleep-stub traces (Table 5a), S1 already achieves 13/13 within 35% p95, RNG adds nothing, and **broker-relay stations alone (S2$_{\mathrm{brokers}}$) drive 97% of the p50 gain** ($p = 0.0017$), whereas host-CPU pools (S2$_{\mathrm{full}}$) add zero sleep-stub benefit ($p = 0.63$). Signed per-topic diagnosis (Table S22a) explains the two regressions: `healthcare` and `iot_smart_city` have the longest broker service times (59.1 ms and 38.8 ms vs. 2.7–3.1 ms on `edgex`/`atm`), causing S2$_{\mathrm{brokers}}$ to flip signed bias on routed topics from negative (S0: $-28.4\%$, $-22.5\%$) to positive ($+21.6\%$, $+13.3\%$), overshooting observed latency.
- *Native brokerless DDS control [F]:* Because OMG DDS is brokerless, H2.1-rep's sleep-stub gain reflects M2S-emulated broker relays (§4.1). Stripping all `Broker` vertices on four topologies (`atm`, `healthcare`, `iot_smart_city`, `realworld_edgex`; 24 Docker runs, Table S22b) confirms this: under `sleep` stubs, S0/S1 already attain 16.4–29.8% p50 error (21.0–24.7% p95 under S1) and S2$_{\mathrm{full}}$ adds no gain (25.5–28.6%). Under 1-core `cpu` caps (`cpu_cores=1`), however, S0/S1 degrade to 32.6–71.6% p50 error while S2$_{\mathrm{full}}$ cuts p50 error on **3/4 native brokerless topologies** (`iot_smart_city` $0.716 \to 0.342$, p95 $0.648 \to 0.268$; `atm` $0.689 \to 0.540$, p95 $0.512 \to 0.328$; `edgex` $0.337 \to 0.185$) while exposing non-preemptive queueing overshoots on `healthcare` ($0.326 \to 0.697$) and `edgex` p95 ($0.148 \to 1.914$).
- *Brokered 1-core CPU-contention diagnostic [F]:* Similarly, on four brokered topologies under `service_work="cpu"` (`cpu_cores=1`; Table 5b), S2$_{\mathrm{full}}$ cuts p95 error on 3/4 topologies and p50 error on the two most contended, yet large residuals remain (44–89% on `trainticket`/`edgex`) and S2$_{\mathrm{full}}$ degrades p50 at moderate load (`tiny_system`, `atm`) because Linux CFS time-shares preemptively whereas SimPy's `PriorityResource` serialises full service times.

**Table 5.** Causal decomposition of latency fidelity [F]: (a) five-arm ablation on archived sleep-stub H2.1-rep traces ($n = 13$, 5-seed median); (b) diagnostic 1-core CPU-bound contention control (`service_work="cpu"`, `cpu_cores=1`, 4 topologies $\times$ 3 reps; Tables S21–S22)

| Arm (cumulative additions) | Med p50 err | $\le 25\%$ | Med p95 err | $\le 35\%$ | Step p50 HL ($p$) |
| --- | --- | --- | --- | --- | --- |
| S0 (published $I_{\mathrm{dyn}}$) | 0.358 | 0/13 | 0.291 | 11/13 | — |
| S1 (+ DDS deadline semantics) | 0.335 | 1/13 | 0.220 | 13/13 | $+0.026$ ($0.0005$) |
| S1$_{\mathrm{rng}}$ (+ per-process RNG, replicas) | 0.361 | 0/13 | 0.226 | 13/13 | $-0.008$ ($0.85$) |
| **S2$_{\mathrm{brokers}}$ (+ broker-relay stations)** | **0.201** | 8/13 | **0.205** | 13/13 | **$+0.145$ ($0.0017$)** |
| S2$_{\mathrm{full}}$ (+ shared host-CPU pool) | 0.226 | 9/13 | 0.241 | 13/13 | $-0.004$ ($0.63$) |
| Topology (max stations/core; peak CPU) | S0 p50 | S2$_{\mathrm{brokers}}$ p50 | S2$_{\mathrm{full}}$ p50 | S2$_{\mathrm{brokers}}$ p95 | S2$_{\mathrm{full}}$ p95 |
| `tiny_system` (5/core; 82.1%) | 0.641 | **0.292** | 0.441 | 0.308 | **0.118** |
| `atm` (6/core; 91.4%) | 0.713 | **0.395** | 0.451 | **0.302** | 0.371 |
| `realworld_trainticket` (5/core; 104.7%) | 0.938 | 0.881 | **0.758** | 0.972 | **0.889** |
| `realworld_edgex` (8/core; 101.0%) | 0.741 | 0.516 | **0.227** | 0.801 | **0.661** |

*\**(a) Five-arm ablation on archived sleep-stub H2.1-rep traces ($n = 13$ full-rate topologies)***

*\**(b) Brokered 1-core CPU-bound diagnostic (`service_work="cpu"`, `cpu_cores=1` per host, 3 reps)***

**Partitions, crash tiers ($G_{\mathrm{an}}, I^*, I_{\mathrm{comp}}$ vs. $\mathbf{R** _{\mathrm{infra}}, I_{\mathrm{dyn}}$) and grey failure [S1, S2, PH, F].} Across seven Docker topologies (10 s `tc` host cuts plus a 10 s `SW0` switch crash on `atm_two_tier` exercising Rule 7; Table S13) [F], partitions exposed *two* competing unmodelled Cyclone DDS mechanisms: Simple Participant Discovery Protocol (SPDP) peer rediscovery lag (medians 0.21–4.39 s, extending `BEST_EFFORT` outages to 11.8–12.7 s) and Real-Time Publish–Subscribe (RTPS) reliable writer-cache retransmission on heal (shortening `RELIABLE` outages below 10 s, down to zero loss on a 3 s cut). Adding calibrated scalar $\hat\tau_{\mathrm{redisc}} = 0.59$ s improved held-out $I_{\mathrm{dyn}}$ impact error on 3/5 topologies and cross-loss on 2/5, showing both mechanisms must be modelled jointly.

On crashes, benchmarking all C1–C4 tiers against Study 1's archived observations ($n = 8$; Table S23) [PH] clarifies what each abstraction captures: QoS-weighted static/graph tiers—derived $G_{\mathrm{an}}$ weighted in-degree/PageRank (median $\rho = 0.399$–$0.441$ publisher, $0.641$–$0.649$ infrastructure), $I^*$ ($\rho = 0.485$ publisher) and $I_{\mathrm{comp}}$ throughput loss ($\rho = 0.467$ publisher, $0.493$ infrastructure)—rank by criticality $w(t)$ rather than raw message rate $r_t$. Once publication rates enter the model, closed-form $\mathbf{R}$ ($\rho = 0.931$ vs. S2 $0.916$; H1 inconclusive [S1]) and $\mathbf{R}_{\mathrm{infra}}$ (Figure 4: median $\rho$ 0.993 vs. S2 0.984 in 6/8; $J$ 1.000 vs. 0.939 in 8/8; 42/42 brokers stalling none; Table S11) match or exceed $I_{\mathrm{dyn}}$—proving Study 2's H2.2a/b ($\rho = 0.979$, $J = 1.000$ [S2]) reflects *shared-construction consistency*, not fidelity. Re-scoring Study 1 under Study 2's stall rule lifts `healthcare` $J$ from 0.28 to 0.90, and publisher omissions (H2.4) were not significant [S2].

![Figure 4](figures/fig5_infra.png)

**Figure 4.** Infrastructure crashes on Study 1 [S1, PH]: S2 (circle) vs. closed-form $\mathbf{R}_{\mathrm{infra}}$ (diamond) against observed counterpart; $\mathbf{R}_{\mathrm{infra}}$ matches or beats S2 on stalls in 8/8 and ranking in 6/8

**Two independently authored non-stub Cyclone DDS applications [F].** To probe beyond generated timing stubs, we evaluated two brokerless Cyclone DDS robotics apps using real Interface Definition Language (IDL) structs, SHA-256 CPU work, zero SaG imports and manual JSONL tracing:

1. *Four-container linear pipeline* (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`; Table S15): calibration from one 35 s trace cut disjoint delivery error to 0.000, p50 error $20.3 \to 0.368$ (above 25% due to the DDS/OS floor on sub-2 ms CPU work) and p95 error $28.9 \to 0.096$ (9.6%, within 35%). After fixing the `trigger_policy` defect (§6.1), reactive $I_{\mathrm{dyn}}$ matched all three host-crash impacts within 0.004 and stall sets exactly ($J = 1.0$), S2M recovered `planner` $\to$ `all_of` from the crash trace, and transferring $\hat\tau_{\mathrm{redisc}} = 0.59$ s cut 10 s partition outage error $1.70 \to 1.10$ s (2.26 s observed lag).
2. *Seven-container non-linear branching/fan-in mesh* (dual sensors `lidar`/`radar` feeding parallel `vision` (`all_of`) and `tracker` (`any_of`), converging into `planner` (`all_of`) and `safety` (`any_of`) before `actuator`; 6 crashable hosts, Table S25): calibration cut disjoint rate/delivery error to 0.000, p50 $8.35 \to 0.468$ and p95 $33.0 \to 0.389$ (sub-4 ms service times above the transport floor). Across all $n = 6$ host crashes (2 reps each), reactive $I_{\mathrm{dyn}}$ achieved **Spearman $\rho = 1.000$**, **exact selective stall sets ($J = 1.000$ on 6/6)**—capturing `H_tracker`'s dual cascade on `planner`+`safety`, `H_lidar`'s branch cascade on `vision`+`planner` while `tracker` survived on radar, and non-stalling `H_radar`/`H_planner` crashes—with max impact residual $\le 0.013$. S2M independently recovered **both** `planner_node` $\to$ `all_of` and `safety_node` $\to$ `any_of` from crash telemetry, and transferring $\hat\tau_{\mathrm{redisc}} = 0.59$ s on a 10 s `H_tracker` partition (2.46 s observed lag) cut outage error $1.37 \to 0.77$ s and cross-loss error $0.046 \to 0.026$.

Table 6 summarises all registered hypotheses, separating blinded confirmatory outcomes from deviated Study 2 rows.

**Table 6.** Registered hypotheses, blinded replications and evidence classes [S1, S2, S2-rep]. With $n/n$ wins, exact Wilcoxon returns its minimum attainable $p$, adding no information beyond the sign count

| Hypothesis | Wins | Effect: HL [95% CI] | Decision | Evidence type |
| --- | --- | --- | --- | --- |
| H1: S2 vs. S0, publisher ranking [S1] | 6/8 | $+0.014$ [$-0.002$, $+0.094$] | inconclusive | shared construction |
| **H2.1-rep**: p50 error S0 $-$ S2 [S2-rep]<sup>a</sup> | **11/13** | **$+0.150$ [$+0.071$, $+0.228$]** | **better** | partially independent<sup>b</sup> |
| **H2.3-rep**: delivery S2 $-$ S3 [S2-rep]<sup>a</sup> | **14/14** | **$+0.078$ [$+0.021$, $+0.174$]** | **confirmed** | parameter recovery |
| H2.2a: infrastructure $\rho - 0.85$ [S2]* | 14/14 | $+0.124$ [$+0.108$, $+0.139$] | consistent* (ref-matched) | consistency |
| H2.2b: infrastructure $J - 0.85$ [S2]* | 14/14 | $+0.150$ [$+0.150$, $+0.150$] | consistent* (ref-matched) | consistency |
| H2.4: omission vs. crash ref [S2]* | – | $+0.0003$ [$-0.0006$, $+0.0021$] | not significant* | independent |

*\**(a) Registered and blinded confirmatory studies [S1, S2-rep]***

*\**(b) Unreplicated Study 2 rows (deviated execution, Table S12) [S2]***

*\*Study 2 ran with protocol deviations (Table S12); H2.2a/b are matched by closed-form $\mathbf{R}_{\mathrm{infra}}$ (Figure 4). <sup>a</sup>Supersedes Study 2's deviated runs (H2.1: 11/13, HL $+0.135$; H2.3: 14/14, HL $+0.096$) with full blinding, validity checks and archived traces (39/39 and 28/28 valid; $n=10$ unsaturated H2.1-rep: 8/10, HL $+0.141$, $p=0.0068$). <sup>b</sup>Broker relays drive 97% of sleep-stub gain; native brokerless and CPU controls isolate host-CPU contention (Table 5, Table S22).*

### RQ4: Cost of the twin's services and counterpart

Table 7 spans sub-second commit checks to multi-hour sweeps. On `atm`, `hybrid-verify` probed 8 of 39 screened targets in 107.4 min ($\approx 5\times$ cheaper than exhaustive probing; $\rho = 1.000$ on primary crash targets, logging 5 unsupported host-omission caveats), confirming that tiering graph checks per commit, $I_{\mathrm{dyn}}$ per change set, shortlisted Docker probes at milestones and full sweeps periodically keeps verification tractable.

**Table 7.** Measured single-machine cost of twin services and counterpart ([P], last row [S1, S2, S2-rep])

| Artefact | Workload | Cost |
| --- | --- | --- |
| Change gate (analysis + checks) | ATM scale family, 29–444 components | 0.01–1.01 s |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152) | 0.06–0.45 s |
| Queue-flow simulator ($I_{\mathrm{dyn}}$) | per fault (`atm`/`av`); 5-seed whole corpus | 1.5–4.3 s (12.7 CPU-h) |
| Hybrid verification (in-process / Docker) | `tiny_system` (17); `atm` (39 screened, 8 probed $\times$ 3) | 54.2 s; 107.4 min |
| Counterpart sweeps (Docker + DDS) | 1 run; H2.3-rep (28); H2.1-rep (39); Study 2 (853); Study 1 (2,738) | $\approx$71 s; 34.9 m; 47.4 m; 18.0 h; $\approx$56 h |

## Discussion and Threats to Validity

### Lessons and scope of discrete-event simulation

Drawn from Cyclone DDS (transfer to Kafka/MQTT remains untested), three engineering lessons stand out: (1) *generate the counterpart and share one trace schema*, yielding trace links by construction (§4.1), enumerable shared assumptions (Table 4) and zero parser drift; (2) *bound independence, ablate bundled changes and check closed-form references*, preventing shared-construction consistency ($J = 1.000$) from masquerading as fidelity, exposing M2S's broker-relay confound (Table 5, Table S22), and clarifying how QoS-weighted static/graph tiers ($G_{\mathrm{an}}, I^*, I_{\mathrm{comp}}$) complement rate-aware dynamic tiers (Table S23); and (3) *abstain explicitly, subtract systematic bias in drift detection and tier cost*, avoiding 57–105% latency tolerance inflation (§6.2), catching three silent defects (§6.1) and matching service cost to delivery stage (Table 7).

Because $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ match $I_{\mathrm{dyn}}$ on open-loop crash ranking (§6.3), discrete-event simulation earns its keep strictly on dynamic questions, across four evidence levels: (1) *steady-state latency across broker hops and CPU contention*—**mechanistically separated** (broker-relay stations drive sleep-stub gains; under 1-core CPU-burning caps on both brokered and native brokerless DDS, host-CPU pools reduce error on contended topologies while exposing non-preemptive SimPy vs. preemptive Linux CFS residuals); (2) *network partitions*—**partially demonstrated** (exposing SPDP lag and RTPS retransmission); (3) *reactive cascades*—**confirmed on two standalone Cyclone DDS apps**, including a 7-container branching/fan-in mesh ($n = 6$, $\rho = 1.000$, $J = 1.000$); and (4) *queue overflow/back-pressure*—**not demonstrated** under nominal full-rate operation.

### From batch digital shadow to live digital twin

The prototype reaches a batch-shadow level against its generated counterpart (§3.2). Extending it into a live DTI of a deployed system requires three designed-only capabilities: continuous telemetry ingestion via standard OpenTelemetry collectors, topology-drift diffing proposing engineer-reviewed repairs rather than silent rewrites, and engineer-in-the-loop actuation. Calibration and same-session baseline-relative referencing must precede live drift detection so host-load changes are distinguished from simulator bias.

### Threats to validity

**Construct validity.** $I_{\mathrm{obs}}$ adopts $I_{\mathrm{dyn}}$'s delivery-loss definition; Jaccard ignores partial stalls; trace-level fidelity covers $I_{\mathrm{dyn}}$ only (while $G_{\mathrm{an}}, I^*, I_{\mathrm{comp}}$ are benchmarked on crash rankings in Table S23). The five OSS-inspired topologies use documented names with author-chosen rates, QoS and placement (not live extractions), and ATM is synthetic. Raw noise-calibrated tolerances inflate `latency_p50` to 57–105%; baseline-relative drift restores 25% tolerances but assumes nominal baseline traces reflect current host load (evidenced by 1 cross-session FP on saturated `autoware`).

**Internal validity.** Shared assumptions are bounded by Table 4. Steady-state latency is only partially independent: shared service times set 85–99% of nominal scale above the 0.65–3.36 ms DDS/OS floor, and our ablation plus native brokerless DDS control confirm that M2S-emulated broker relays—not native DDS transport—drove H2.1-rep's sleep-stub gain. Explicit 1-core CPU-burning controls isolate host-CPU contention while exposing large residuals (up to 89%) from SimPy's non-preemptive scheduling vs. Linux CFS. Intra-container GIL saturation on three topologies was checked via P-core pinning and the $n = 10$ unsaturated exclusion ($p = 0.0068$). Study 2's deviations (Table S12) are mitigated by separating unreplicated rows in Table 6 and replicating H2.1 and H2.3 under verified code invariance (Table S17).

**External validity.** Containers share one host and Linux bridge (no physical propagation delay or clock skew; faults limited to kills, pauses and `tc` drops). Studies 1–2 use Python stubs; our two independently written Cyclone DDS apps (4-container linear and 7-container non-linear branching/fan-in mesh) use real IDL structs and SHA-256 CPU work with zero SaG imports, but remain author-written, single-host and manually instrumented. Brokers are relay-emulated in brokerless DDS, native Kafka/MQTT/ROS 2 back-ends are unbuilt, and Rule 7 is exercised only on `atm_two_tier`.

**Conclusion validity.** Topologies are generated or author-curated rather than randomly sampled, so $p$-values describe this corpus only; at $n/n$ wins we lead with sign counts and HL intervals. Scenario-level drift CIs ($n = 8$–$11$ unique topologies) remain appropriately wide, and H2.1-rep/H2.3-rep restore all registered safeguards on both headline claims.

## Conclusion

We presented a model-driven method for a pre-deployment architectural digital twin prototype of distributed publish–subscribe systems centred on one typed graph metamodel: formalised WF1–WF3 predicates, defined weight semantics, seven derivation rules, four self-contained simulators and 135 automated parity tests (C1); an M2S compiler to a Docker + Cyclone DDS counterpart with tested properties P1–P4 (C2); an S2M calibrator with tolerance-based consistency, identifiability abstention and baseline-relative drift detection restoring 25% latency tolerances (C3); and an independence-bounded validation method (C4).

Our evaluation demonstrates the value of separating independent fidelity, shared-construction consistency and parameter recovery—and of ablating bundled simulator refinements rather than pooling all agreement as “fidelity”. Across blinded replications, causal ablations, native brokerless and 1-core CPU controls, partition sweeps, C1-to-runtime crash comparisons and two standalone Cyclone DDS applications (including a 7-container branching/fan-in mesh), the method pinpoints where queue-flow simulation adds predictive value and where real middleware diverges (DDS/OS transport floors, SPDP rediscovery, RTPS retransmission and preemptive CFS scheduling). Future work targets multi-host deployment, joint SPDP+RTPS modelling, production C++/ROS 2 and native brokered back-ends, and the live-twin capabilities of §7.2.

## Statements and Declarations

**Funding.** No funds, grants, or other support was received.

**Competing interests.** The authors have no competing interests to declare that are relevant to the content of this article.

**Author contributions.** **[TBD: CRediT statement, also entered in the submission system]**.

**Data and code availability.** The SaG framework, Online Resource 1 (`docs/research/edt-sosym/SUPPLEMENT.md`, Tables S1–S25), frozen study protocols, archived traces, both standalone Cyclone DDS applications (`examples/independent_dds_pipeline/`, `examples/independent_dds_mesh/`) and reproduction scripts are available at [15], release **[TBD: paper-release tag]**, and will be archived at **[TBD: repository URL]** with persistent identifier **[TBD: Zenodo DOI]**.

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
