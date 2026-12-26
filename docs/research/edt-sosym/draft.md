# Independence-Aware Fidelity Assessment of Digital Twin Prototypes: A Model-Driven Approach for Publish–Subscribe Systems

---

**Authors:** Ibrahim Onuralp Yigit and Feza Buzluca  
**Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins*  
*KaTeX-safe Markdown mirror generated directly from `latex/sections/*.tex` (27-page manuscript, 4 figures, 10 tables, 63 references).*

## Abstract

Publish–subscribe middleware decouples components but can hide failure cascades that appear only at runtime. Assessing a digital twin prototype (DTP) before deployment is challenging because no physical system is available for comparison. Moreover, agreement between a simulator and an executable counterpart generated from the same architecture model may reflect shared assumptions rather than fidelity. This paper presents a model-driven approach that uses a single typed graph model to derive analysis and simulation views, generate container-based counterparts on Data Distribution Service (DDS) or Message Queuing Telemetry Transport (MQTT) middleware, and calibrate the simulator from their traces. Its main contribution is an independence-aware method for assessing DTP fidelity. The method classifies counterpart mechanisms as independent, shared or stubbed, counts agreement only on independent mechanisms as fidelity evidence, and checks crash results against closed-form baselines. These baselines predicted observed crashes about as well as the simulator did, so we do not count crash agreement as fidelity evidence. In a blinded study of 124 runs across 16 topologies, neither simulator-timing hypothesis was confirmed: a shared-CPU model increased tail-latency error in the tested single-core DDS configurations, and transit-based broker calibration did not reliably reduce MQTT latency error. In a secondary analysis, calibrated independent stations reproduced tail latency within 35% on 7 of 8 DDS topologies. Separately, a drift detector for monitoring raised no false alarms on 12 topologies and detected all tested global $1.5\times$ slowdowns. These results show how independence-aware assessment makes the evidential limits of pre-deployment DTP validation explicit.

**Keywords:** Digital twin engineering; Model-driven engineering; Multi-view modelling; Publish–subscribe middleware; Fidelity assessment; Calibration

## Introduction

Mission-critical systems in air traffic management (ATM), autonomous driving and industrial control rely on publish–subscribe middleware such as OMG DDS [1], ROS 2 [2], Kafka [3] and MQTT [4]. Decoupling producers from consumers in space, time and synchronisation eases system evolution [5], but it also hides failure cascades that surface only at runtime. Teams rarely maintain a full staging environment for every change [6], so architectural risk is often judged without executable evidence.

Digital twins address this gap by pairing a virtual model with a physical counterpart [7, 8]. Mapping studies nevertheless report three recurring weaknesses: twin engineering remains ad hoc [9, 10], synchronisation between model and system is rarely formalised [11, 12], and fidelity claims are seldom bounded [13, 14]. This paper addresses the third weakness by asking which agreement between a twin and its counterpart can be accepted as evidence of fidelity. This question matters for model-driven engineering in particular, because generators make it easy to derive both sides of the comparison from a single model.

**The problem: agreement by shared construction.** Before deployment, no physical system is available against which a digital twin prototype (DTP) can be compared. An executable counterpart can be generated from the same architecture model, but agreement between the two may then merely reflect shared assumptions. For example, if both take component placement from the same deployment plan, they will largely agree on which components stop when a host fails, whether or not the simulator captures runtime behaviour. We refer to this as *agreement by shared construction*. To address this problem, we propose an *independence-aware method* for assessing the fidelity of DTPs. It distinguishes such agreement from *fidelity evidence*, that is, agreement on behaviour that the model does not prescribe, such as middleware delivery and operating-system scheduling.

**Scope.** We do not claim a deployed digital twin instance (DTI) [7, 15]. We assess a pre-deployment architectural DTP against a generated, containerised counterpart that takes the physical role. The counterpart runs on real middleware (Cyclone DDS and Eclipse Mosquitto) and a real operating system. It thus exposes mechanisms that the architecture model does not prescribe, such as middleware discovery, message forwarding and operating-system scheduling. This setup does not validate production business logic or wide-area network behaviour.

**Contributions.** This paper makes three contributions, culminating in a method for judging how far agreement between a pre-deployment DTP and its generated counterpart can be trusted as evidence of fidelity:

- **C1: Unified model-based engineering of architectural DTPs (§3).** One typed graph metamodel with well-formedness rules provides both the structural view used for simulation and the derived dependency view used for analysis. Both views therefore stay traceable to a single architecture model. This paper adds network devices, the well-formedness rules and Rule 7 to the two views and Rules 1–6 of our earlier work [16, 17].
- **C2: Model-to-System generation and System-to-Model calibration (§4).** The same model is compiled into executable DDS or MQTT counterparts. Simulator parameters are estimated from their traces, with explicit abstention when they are not identifiable, and a drift detector compares new runs with nominal ones. This provides an executable counterpart before any physical system exists.
- **C3: Independence-aware fidelity assessment (§5).** We propose a method that classifies mechanisms as independent, shared or stubbed, counts only agreement on independent mechanisms as fidelity evidence, and tests crash-related agreement against closed-form baselines. This is the central contribution of the paper; C1 and C2 provide the basis on which it is built and evaluated.

All three are implemented in the open-source Software-as-a-Graph (SaG ) framework [18].

**Main findings.** We applied the method in a blinded study of 124 container runs on 16 topologies, together with earlier crash experiments and exploratory tests.

- **Crash agreement is not fidelity evidence here.** Closed-form baselines computed from the deployment plan predicted observed crash impact about as well as the simulator did.
- **Neither simulator timing hypothesis was confirmed.** Shared host-CPU pools did not reduce median latency error on single-core DDS hosts and increased tail error. Queueing-based broker calibration did not reliably reduce error on Mosquitto.
- **Tail latency gave the clearest fidelity evidence.** In a secondary analysis, calibrated independent stations reproduced p95 latency within 35% on 7 of 8 DDS topologies, but median latency within 25% on only 4 of 8.
- **The drift detector met its criteria.** It raised no false alarm on 12 topologies and detected all 12 global $1.50\times$ slowdowns, with narrower tolerances than a detector based on simulator residuals. This result concerns monitoring, not simulator fidelity.

**Relation to our other work.** Two of our other papers use the same modelling framework. A conference paper introduced the basic publish–subscribe graph and its first dependency rule [16]. A companion manuscript, under review at the Journal of Systems and Software (JSS), asks a different question: when does graph learning rank critical components better than simple formulas? [17]. There, the simulators $I^*$, $I_{\mathrm{comp}}$ and $I_{\mathrm{dyn}}$ serve as given reference labels. Unlike that work, this paper investigates when agreement between a simulator and its executable counterpart is evidence of fidelity. The two manuscripts share background: the graph model and its two views, dependency Rules 1–6, the topic weights, basic versions of these three simulators, the publisher baseline $\mathbf{R}$, and models from the same corpus. We restate this background only as far as needed. The generated DDS and MQTT counterparts, trace calibration, drift detection, the independence-aware assessment method and all container experiments appear only here. No learned model is used in this paper, and no experimental result is reported in both.

**Research questions and structure.** Section 6 answers four questions:

- **RQ1:** Are the generated twin artefacts consistent with the architecture model and with each other, as far as automated tests can check?
- **RQ2:** Which simulator parameters can be recovered from traces, and how accurately is drift detected?
- **RQ3:** Where does the simulator agree with, or diverge from, independent middleware and operating-system behaviour, and which agreement is explained by shared construction?
- **RQ4:** What do the twin services and the counterpart cost to run?

Section 2 reviews related work. Sections 3, 4 and 5 present C1, C2 and C3. Section 7 discusses lessons and threats to validity, and Section 8 concludes. Detailed tables, study protocols and reproduction commands are in Online Resource 1 (Tables S1–S30) and [18].

## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] separate digital twins into three forms: the pre-deployment *prototype* (DTP), the deployed *instance* (DTI) and the *aggregate* (DTA). Along a complementary integration axis, Kritzinger et al. [19] distinguish a *digital model* (manual exchange), a *digital shadow* (automated observation) and a *digital twin* (automated actuation). In these terms, our implementation is a *batch digital shadow* of an emulated counterpart: traces flow automatically from the counterpart to the simulator, but they are processed after each run, and live actuation is designed but not implemented. Across these taxonomies, Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [15] converge on two requirements: a twin needs an independent counterpart and explicitly bounded fidelity. Pre-deployment twins are already established in manufacturing, where virtual commissioning validates real control software against a simulated plant before physical installation [20]. Our setting inverts these roles. We run real middleware and operating-system mechanisms with stubbed application logic, in order to measure the fidelity limits of the architectural simulator itself.

Model-driven engineering (MDE) coordinates heterogeneous artefacts through metamodels and transformations [21]. Surveys of MDE for digital twins highlight four persistent challenges: multi-view consistency, formalised synchronisation, uncertainty handling and quantified fidelity [9–12, 22, 23]. Existing MDE-for-DT frameworks—including MontiArc and UML/P synthesis [24, 25], TwinOps [26], the incubator reference study [27], Asset Administration Shell (AAS) architectures [28] and DarTwin [29]—generally attach to deployed cyber-physical systems (CPS), alongside work on coupled co-simulation [30] and uncertainty-aware modelling [31, 32]. Recent EDTConf contributions likewise target cost-aware DT deployment (Twin2Clouds [33]), explicit continuous reporting (DTInsight [34]) and reliable composable interfaces (BRIC-DT [35]).

Because no physical deployment exists yet in our pre-deployment setting, MDE must generate both the analysis views and an executable counterpart. Unlike symmetric bidirectional transformation (BX) lenses [36, 37], our two directions are deliberately asymmetric. M2S compiles $\mathcal{G}$ into containers and chaos actions. S2M only fits simulator parameters and never changes the topology (§4).

### Architectural dependability, DDS/ROS 2 timing and calibration

Unlike *models@run.time* approaches designed for online adaptation [38, 39], SaG targets offline architectural verification and batch calibration. Classical dependability and performance notations span architecture-based reliability prediction [40], AADL Error Model Annex v2 (EMV2) [41], UML MARTE [42], Palladio [43] and static ROS extractors such as ROSDiscover [44] and HAROS [45]. Closest to our domain, Rathfelder et al. [46] extend Palladio for event-based publish–subscribe performance prediction, though without compiling a middleware counterpart or validating live faults.

Empirical timing studies of ROS 2 and OMG DDS [1, 2] trace end-to-end latency to executor scheduling, WaitSet polling, serialisation and transport overhead. These studies range from QoS benchmarks [47, 48] to analytical response-time bounds on fixed chains [49, 50]. Our discrete-event simulator ($I_{\mathrm{dyn}}$) instead models delivery loss, cascades and latency for the full topology. Our experiments examine where it diverges from real transport, rediscovery and retransmission (§6.3). On calibration, Walter et al. [51] extract performance models from operational logs and Continuous Integration of Performance Models (CIPM) [52] updates Palladio models from production traces. Our counterpart is generated from the model. S2M therefore abstains when a parameter is not identifiable (§4.2), and our assessment method guards against circular fidelity claims (§5.1).

### Emulation, fault injection and simulation fidelity

Container testbeds such as Mininet [53] and Containernet [54] emulate networks on a single host, while chaos engineering [55] and Filibuster [56] inject faults into running services. Our M2S compiler bridges these two traditions by generating both containers and timed chaos actions from one typed graph and fault vocabulary.

For fidelity assessment, Muñoz et al. [57] measure physical–digital similarity through behavioural trace alignments. Their measure shows how closely two traces agree. It does not ask whether the agreement was built in, which is the question that arises when the counterpart is generated from the same model. Drawing on simulation verification and validation [58, 59], we address that question by classifying mechanisms as independent or shared before comparison and by testing crash rankings against closed-form baselines. We report remaining divergence descriptively rather than fitting a Bayesian discrepancy model [60]. combemale2026duallens [61] similarly separate verification of the twin as software (our RQ1) from validation of how faithfully it represents its counterpart (our RQ3). Table 1 positions our work against representative approaches.

**Table 1.** Comparison with representative related work across six pre-deployment DTP capabilities. *Views*: checked derived views; *M2S*: generated middleware counterpart; *Faults*: unified fault vocabulary; *S2M+Id*: calibration with identifiability limits; *Fidelity*: independence-aware assessment (independent vs. shared/stubbed); *Deployed*: live production/physical integration. $\bullet$ supported; $\circ$ partial; – not addressed

| Approach | Primary focus | Views | M2S | Faults | S2M+Id | Fidelity | Deployed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPS MDE-DT & AAS [24–26, 28, 29] | Model-driven DT synthesis, AAS, TwinOps & evolution | $\circ$ | – | – | – | – | $\bullet$ |
| DT fidelity & uncertainty [10, 22, 32, 57] | Trace-alignment fidelity, uncertainty & MDE roadmaps | $\circ$ | – | – | $\circ$ | $\circ$ | $\circ$ |
| Co-sim & CPS testing [30, 31] | Coupled simulation & uncertainty testing | $\circ$ | – | $\circ$ | – | $\circ$ | $\circ$ |
| Palladio events / CIPM [43, 46, 52] | Pub–sub performance & continuous calibration | $\circ$ | – | – | $\circ$<sup>a</sup> | – | $\bullet$ |
| AADL EMV2 [41] | Architecture-level fault & error modelling | $\circ$ | – | $\circ$ | – | – | $\circ$ |
| ROS 2 timing [49, 50] | Analytical response-time bounds on chains | – | – | – | – | $\circ$ | $\bullet$ |
| ROSDiscover / HAROS [44, 45] | Static recovery & checking of ROS models | $\circ$ | – | – | – | – | $\bullet$ |
| Containernet / Filibuster [54, 56] | Container emulation; microservice fault injection | – | $\bullet$ | $\circ$ | – | – | $\bullet$ |
| **This work (SaG )** | **Pre-deployment architectural DTP for pub–sub** | $\bullet$ | $\bullet$ | $\circ$<sup>b</sup> | $\bullet$ | $\bullet^{c}$ | –<sup>d</sup> |

*<sup>a</sup>No identifiability bounds. <sup>b</sup>Unsupported faults logged as caveats. <sup>c</sup>Single-host emulation (DDS + MQTT) + three standalone applications. <sup>d</sup>Production multi-host DTI integration designed only (§7.2).*

## Metamodel and Twin Architecture

This section presents **C1**. Figure 1 shows how every artefact in the prototype originates from one architecture model $\mathcal{G}$. The design follows requirements from publish–subscribe dependability [5, 46] and from MDE for digital twins [10–12]. It enforces five invariants:

1. one well-formed model feeds all views, simulators and generated artefacts;
2. derived dependencies ($G_{\mathrm{an}}$) are parity-checked across implementations, whereas failure simulators read only raw structural relations ($G_{\mathrm{struct}}$);
3. $\mathcal{G}$ compiles deterministically into a containerised counterpart driven by one fault vocabulary;
4. calibration abstains whenever traces lack identifying signal; and
5. advisory fidelity reports never rewrite $\mathcal{G}$ silently.

Because the counterpart is compiled from $\mathcal{G}$, we also declare in advance which mechanisms are independent (§5.1) and keep calibration traces separate from evaluation traces (§5.2).

As a running example, consider a four-container robotics pipeline (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`) deployed across four hosts. Each service is an `Application` running on a `Node` and exchanging messages through `Topic` vertices. From these raw relations alone, the twin derives end-to-end dependencies, simulates faults and compiles runnable Cyclone DDS containers.

![Figure 1](figures/fig1_architecture.png)

**Figure 1.** Artefacts and transformations of the architectural digital twin prototype. Left: emulated counterpart (dashed); right: virtual side. Double border: single model; thick border: services. Calibration and fidelity comparison involve only $I_{\mathrm{dyn}}$

### Multi-view metamodel, well-formedness and derivation rules

> **Definition 1 (Architecture model).** An architecture model is a typed attributed graph $\mathcal{G} = (V, E, \tau_V, \tau_E, \alpha_V, \alpha_E, w_V, w_E)$ with vertex types $\tau_V : V \to \mathcal{T}_V = \{\mathsf{Application}, \mathsf{Library}, \mathsf{Topic}, \mathsf{Broker}, \mathsf{Node}, \mathsf{NetworkDevice}\}$; edges $E \subseteq V \times V \times \mathcal{T}_E$ partitioned into raw structural edges $E_s$ over $\mathcal{T}_s = \{\text{PUBLISHES\_TO}, \text{SUBSCRIBES\_TO}, \text{ROUTES}, \text{RUNS\_ON}, \text{CONNECTS\_TO}, \text{USES}\}$ and derived `depends_on` edges $E_d$; typed attribute maps $\alpha_V, \alpha_E$ (QoS, rates, host capacities, trigger policies and code metrics; Online Resource 1, Table S1); and normalised criticality weights $w_V, w_E \in [w_{\min}, 1]$ ($w_{\min} = 0.01$) keeping products and harmonic means well defined.

Figure 2 depicts the abstract syntax of $\mathcal{G}$. Both graph loaders check three well-formedness predicates on $G_{\mathrm{struct}} = (V, E_s)$ at import time:

- **WF1 (Structural typing):** Every vertex lies in $\mathcal{T}_V$, and every structural edge $(u, v, \tau) \in E_s$ carries $\tau \in \mathcal{T}_s$ (rejecting unknown labels and stray `depends_on` arcs) with endpoints matching $(\tau_V(u), \tau_V(v)) \in \mathrm{Sig}(\tau)$ in Fig. 2.
- **WF2 (Identity):** Every vertex has a non-empty identifier ($\mathrm{id}(v) \ne \varepsilon$), and every edge endpoint resolves to $V$.
- **WF3 (Static semantics):** The library graph $(V, E_{\text{USES}})$ is acyclic, every trigger policy parses under $\{\text{periodic}, \text{any\_of}, \text{all\_of}, \text{k\_of\_n:}K\}$ ($K \ge 1$), and every topic $t$ satisfies $\mathrm{freq}(t) \ge 0$ and $\mathrm{deadline}(t) \ge 0$.

Hosting multiplicities are intentional: `Library` vertices have no `runs_on` edge, placing an `Application` or `Broker` on $k > 1$ hosts models active/warm-standby replication (lowest host ID active), and unhosted applications receive a logical host during plan resolution.

**Lightweight executable MDE realisation.** We implement $\mathcal{G}$, WF1–WF3 and all transformations directly in Python and JSON rather than on Eclipse/EMF tooling, similar to recent Python-based DT frameworks such as CoFMPy [62]. Modelling, graph analysis, simulation, code generation and calibration then share one runtime, with no conversion between tools. The usual MDE concepts still apply. WF1–WF3 play the role of OCL invariants on Fig. 2, Rules 1–7 form a declarative model-to-model transformation, and M2S is a model-to-text and deployment generator. The price is the loss of EMF's graphical editors and OCL provers. We compensate in part by publishing the abstract syntax (Fig. 2, Table S1) and by checking the transformations with automated tests (RQ1).

![Figure 2](figures/fig2_metamodel.png)

**Figure 2.** Abstract syntax of $\mathcal{G}$. Solid boxes: concrete types; dashed boxes: abstract groupings for WF1; arrows: structural edges in $E_s$ with many-to-many (`*') multiplicities (`connects_to` undirected). Elements carry weights in $[w_{\min}, 1]$

**Criticality weights and derivation rules.** Weights $w_V, w_E \in [0.01, 1]$ capture normalised *dependency criticality* rather than failure probabilities. Each topic $t$ combines QoS policies $q(t) \in [0, 1]$ (reliability, durability, priority), normalised payload $\tilde{s}(t) = \min(1, \log_2(1 + \mathrm{bytes})/20)$ against a 1 MiB envelope, and normalised rate $\tilde{f}(t) = \min(1, \log_{10}(1 + \mathrm{Hz})/3)$ against 1 kHz:

$$
w(t) = \mathrm{clamp}_{[0.01,1]}\!\big(\beta\,q(t) + \alpha\,\tilde{s}(t) + \psi\,\tilde{f}(t)\big), \qquad (\beta, \alpha, \psi) = (0.75, 0.15, 0.10).
$$

Incident publish, subscribe and route edges inherit $w(t)$. Across the 375 topics of the seven core domain topologies, shifting $(\beta, \alpha, \psi)$ from QoS-only $(1,0,0)$ to equal weights $(1/3,1/3,1/3)$ preserves topic rankings at Spearman $\rho \in [0.85, 0.97]$.

From $G_{\mathrm{struct}}$, the analysis view $G_{\mathrm{an}}(\ell)$ projects derived `depends_on` edges onto a layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$ via seven graph-pattern rules (Table 2). The application-level form of Rule 1 was introduced in Yigit & Buzluca [16]. Rules 1–6 and the topic weights are also described in our companion manuscript [17]; Rule 7 is new here. Rules 1 and 2 aggregate parallel mediating topics with noisy-OR while bounding transitive `uses` chains to three hops ($U^{\le 3}$). Rules 3, 4 and 7 lift dependencies onto hosts and $(h_1, h_2)$-vertex separators in `connects_to` by worst-case maxima; Rule 5 uses the harmonic mean to damp low-criticality library coupling; and Rule 6 links co-hosted brokers symmetrically for shared host fate, leaving workload contention and replica failover to dynamic simulation.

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

### Twin services, failure simulators and closed-form baselines

The twin offers four engineering services:

- what-if analysis of failures and changes;
- verification of component placement against host crashes;
- advisory change gating in continuous integration, which blocks only on structural defects; and
- hybrid verification (`hybrid-verify`), which calibrates $I_{\mathrm{dyn}}$, screens all candidate faults in simulation, and tests a shortlist on Docker.

Four simulators read the raw relations $G_{\mathrm{struct}}$ (Fig. 1). Three are fast graph simulators: $I^*$ propagates failures along publish–subscribe paths, $I_{\mathrm{comp}}$ adds the physical, network and library layers, and $I_M$ estimates how far a change ripples through dependencies. The fourth, $I_{\mathrm{dyn}}$, is a discrete-event queue-flow simulator built on SimPy [63]. It models publication schedules, broker stations, host CPU pools, bounded queues, DDS QoS and timed faults (Online Resource 1, §S1). It is the only simulator that emits message-level traces. Basic versions of $I^*$, $I_{\mathrm{comp}}$ and $I_{\mathrm{dyn}}$ are also used in [17]; the broker stations, host CPU pools, reactive triggers, timed faults and traces of $I_{\mathrm{dyn}}$ are specific to this paper.

For a fault $v$ injected at $t_f$ after warm-up $t_w$ over horizon $T$, $I_{\mathrm{dyn}}$ measures the drop in the fraction of expected messages delivered on time to surviving readers:

$$
I_{\mathrm{dyn}}(v) = \frac{D_{\mathrm{pre}}}{E_{\mathrm{pre}}} - \frac{D_{\mathrm{post}}}{E_{\mathrm{post}}}, \tag{1}
$$

where $D_w$ and $E_w$ count in-deadline and expected deliveries in $[t_w, t_f)$ and $[t_f, T]$, keeping scaled pre-fault demand of failed publishers in $E_{\mathrm{post}}$. Some crash effects follow from the deployment plan $\mathcal{P}$ alone and need no simulation. To identify them, we compare $I_{\mathrm{dyn}}$ with two closed-form baselines (§6.3). $\mathbf{R}(a)$ is the message rate lost by readers when publisher $a$ stops; it is the rate-weighted reference of [17], without self-subscriptions. $\mathbf{R}_{\mathrm{infra}}(x)$ is the share of deliveries lost when an infrastructure crash $x$ removes the set $F(x)$, that is, all routing brokers or some publishers of a topic:

$$
\begin{aligned}
\mathbf{R}(a) &= \sum_{t \in \mathrm{pub}(a)} \frac{r_t}{|\mathrm{pub}(t)|}\,|\mathrm{sub}(t)\setminus\{a\}|, \qquad
  \mathbf{R}_{\mathrm{infra}}(x) = \frac{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)| \cdot \ell_t(F(x))}{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)|}, \\
  \ell_t(F) &= \begin{cases} 1 & \text{if } \mathrm{routers}(t)\neq\emptyset \wedge \mathrm{routers}(t)\subseteq F, \\ |\mathrm{pub}(t)\cap F|/|\mathrm{pub}(t)| & \text{otherwise,} \end{cases}
\end{aligned} \tag{2}
$$

where $r_t$ is topic $t$'s rate, $\mathrm{pub}(\cdot)$ and $\mathrm{sub}(\cdot)$ are its publisher and subscriber sets, $\mathrm{routers}(t)$ are its routing brokers, and $S_{\mathrm{infra}}(x) = \{a \in F(x)\setminus\{x\} : \mathrm{pub}(a)\neq\emptyset\}$ is the structural stall set. The fidelity assessment in §5 and §6 concerns $I_{\mathrm{dyn}}$. The other tiers are included only in the crash-ranking benchmark.

## Model-to-System Generation and System-to-Model Calibration

This section presents **C2**. M2S compiles $\mathcal{G}$ into a containerised counterpart. S2M estimates a parameter profile $\hat\theta$ for $I_{\mathrm{dyn}}$ from observed traces and never modifies $\mathcal{G}$. The two directions do not form a bidirectional lens [36, 37], so we claim no round-trip laws. Instead, we test four correctness properties of M2S, and we bound S2M with a consistency relation and explicit abstention rules.

### Model to system (M2S): generating dual-middleware counterparts

M2S defines a deterministic compilation $\mathcal{M}: (\mathcal{G}, \mathcal{F}) \mapsto (\mathcal{P}, \mathcal{C}, \mathcal{A})$. Given a well-formed graph $\mathcal{G}$, a unified fault list $\mathcal{F}$ and a transport mode (`dds`, `mqtt` or `auto`, which selects MQTT when `Broker` vertices exist and peer-to-peer DDS otherwise), it emits a resolved deployment plan $\mathcal{P}$ (`deployment.json`), a Docker bundle $\mathcal{C}$ with one container per modelled host on a shared bridge, and timed chaos actions plus machine-readable caveats $\mathcal{A}$ (Table 3; Online Resource 1, Tables S2–S3).

Compilation runs in three stages:

1. **Plan resolution:** Topic rates, QoS settings, broker routes, replica roles, trigger policies and mean service times (sized to target utilisation $u = 0.65$) are computed once into $\mathcal{P}$ using the simulators' own resolution functions.
2. **Middleware lowering:** The plan is realised on one of two stacks. With *DDS* (Cyclone DDS 11.0.1), brokerless models become peer-to-peer participants. If a model declares `Broker` vertices, M2S emulates them with relay workers (`BrokerRelay`) that sleep for the planned broker service time. This emulated mode is not used in the confirmatory study (§5.2). With *MQTT* (Eclipse Mosquitto 2.0.21, MQTT 5.0), each modelled broker runs as one unmodified `mosquitto` daemon on port $1883 + i$, and clients use `paho-mqtt` 2.1.0. DDS features without an MQTT equivalent are reported as caveats. On both stacks, an application placed on several hosts runs one active replica (lowest host ID) and warm standbys with a 1 s lease. Timing stubs replace the application logic. They either sleep or burn CPU time with SHA-256 hashing, under Docker CPU limits that match `cpu_cores`.
3. **Packaging and chaos compilation:** M2S packages $\mathcal{C}$ with separate DDS and MQTT Docker images and compiles $\mathcal{F}$ into timed chaos actions. Carrying modelled element IDs straight into containers, middleware topics and trace attributes establishes trace links by construction [11, 12].

**Table 3.** M2S mappings from $\mathcal{G}$ and `FaultSpec` to Cyclone DDS 11.0.1, Eclipse Mosquitto 2.0.21 (MQTT 5.0) and Docker chaos actions (Online Resource 1, Tables S2–S3, S26)

| Layer | Model / Fault Construct | Counterpart Realisation |
| --- | --- | --- |
| DDS QoS | `reliability`, `durability`, `history_depth`, `deadline`, `priority`, liveliness | `Reliable` (100 ms max blocking) / `BestEffort`; `Volatile`–`Persistent`; `KeepLast`($d$); `Deadline`; `TransportPriority` (0–3); `Liveliness.Automatic`(1 s) |
| MQTT QoS | `reliability`, `durability`, `deadline`, liveliness | QoS 1 / QoS 0; `retain` (latest 1 sample); `MessageExpiryInterval` ($\ge 1$ s); TCP keepalive ($\ge 2$ s); `priority` and `KeepLast` enforced locally + logged as caveats |
| Topology | Broker, replica, workload mode | Brokerless DDS peer-to-peer (or legacy `BrokerRelay`); MQTT native `mosquitto` C daemon per broker ($1883+i$); warm-standby replicas (1 s); `sleep` or CPU-capped `cpu` burn |
| Faults | Host / app / broker / network faults | `docker kill`/`start`/`pause`; polled control files (0.1 s; `SIGKILL`/`SIGSTOP` on native `mosquitto` PIDs); `tc` ingress drops over disconnected `connects_to` pairs |
| Caveats | Unsupported faults & QoS gaps | Buffer leak, redelivery storm, host omission, native-broker slowdown/omission/babbling, and MQTT QoS approximations logged as machine-readable `caveats` |

**Correctness properties.** Forty-four automated tests (34 DDS, 10 MQTT; Table S6) check four executable properties: **P1** (*plan preservation*: resolved topics, routes, residents and replicas match simulator resolution on both back-ends), **P2** (*QoS and caveat mapping*: data-only DDS/MQTT mappings match Table 3), **P3** (*fault compilation*: supported faults target identical elements and unsupported modes emit caveats), and **P4** (*in-process parity*: without Docker, the stub runtime reproduces simulator stall sets and DDS-status counters, leaving live middleware dynamics to §6).

### System to model (S2M): telemetry, calibration and identifiability

$I_{\mathrm{dyn}}$ and both middleware counterparts emit one shared OpenTelemetry-shaped JSONL trace schema (`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`, `health`; Online Resource 1, §S3), preventing dual-parser drift. From post-warm-up traces, S2M fits six parameter groups into $\hat\theta$ (thresholds in §S3). Publication rates are estimated after silent periods have been removed. Delivery, deadline-miss and forward events give the means and coefficients of variation (CVs) of service times, for applications and for instrumented brokers. Repeated calibrations are smoothed with an exponential moving average.

Three further parameter groups are fitted only when traces contain identifying signal:

- **Arrival burstiness:** classifies periodic, Poisson or two-state Markov-modulated Poisson process (MMPP) streams, abstaining on periodic runs;
- **Trigger policies:** infers *periodic*, *any-of*, *all-of* or `k_of_n:$K$` from discriminating input outages, abstaining on fault-free traces; and
- **Post-partition recovery lag:** estimates `rediscovery_delay_s` only after a healed network partition.

S2M abstains by default on parameters that leave no signature in the traces. These include staleness windows, recovery lag without a fault, and the internal service time of an unmodified broker, which emits no `forward` events. For such brokers, an optional estimator uses the mean transit time $\bar{W}_b$ that clients observe between publishing and receiving, before any subscriber queueing. It treats the broker as an M/M/1 queue with arrival rate $\lambda_b$ and solves for the service time:

$$
S_b = \min\!\left(\frac{\bar{W}_b}{1 + \lambda_b \bar{W}_b},\; \frac{0.80}{\lambda_b}\right). \tag{3}
$$

The cap keeps utilisation $\rho_b = \lambda_b S_b$ at or below 0.80, so that the simulated queue stays stable. Using $\bar{W}_b$ directly as the service time would make the queue unstable whenever $\lambda_b \bar{W}_b \ge 1$.

**Tolerance-based consistency and drift detection.** We judge simulator-to-trace agreement on four steady-state metrics $m \in \{\text{topic\_rate}, \text{delivery\_rate}, \text{latency\_p50}, \text{latency\_p95}\}$ and overall deadline-miss share. For each metric $m$, let $s_m(\sigma,\tau;\varepsilon_m) = |\mathcal{E}_m|^{-1}\sum_{k\in\mathcal{E}_m}\mathbb{I}[|s_k-o_k|/|o_k|\le\varepsilon_m]$ be the fraction of shared entities whose simulated value $s_k$ falls within relative tolerance $\varepsilon_m$ of observed value $o_k$ (defining relative error as $0$ when $s_k=o_k=0$ and $\infty$ when $o_k=0<s_k$). Consistency holds when at least 80% of shared entities pass every metric and deadline-miss share stays within $\varepsilon_{\mathrm{miss}}$:

$$
\mathrm{Cons}(\theta, \tau; \varepsilon) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau; \varepsilon_m\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le \varepsilon_{\mathrm{miss}}. \tag{4}
$$

Default tolerances are $\varepsilon^{\mathrm{def}} = (0.05, 0.10, 0.25, 0.35)$ and $\varepsilon_{\mathrm{miss}}^{\mathrm{def}} = 0.05$ (Table S4). Calibration fits $\hat\theta$ on $\tau_{\mathrm{cal}}$ and checks Eq. (4) on a disjoint trace $\tau_{\mathrm{eval}}$.

Drift detection asks a different question: has the running system changed? We compare two detectors:

- The *raw* detector compares new runs with the simulator. A constant transport offset alone can exceed the default latency tolerance, so the tolerances are widened to $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$, where $q_{0.85}$ is the 85th percentile of the errors in three nominal runs.
- The *nominal-relative* detector compares new runs with the per-entity median $\bar{o}_k$ of three nominal observed runs. The simulator is not involved, so its constant offset plays no role. Tolerances stay at $\varepsilon^{\mathrm{def}}$ unless the variation between nominal runs requires more.

Equation (4) thus assesses simulator fidelity, whereas the nominal-relative detector monitors the system and signals when S2M should recalibrate.

## Independence-Aware Fidelity Assessment and Empirical Design

This section presents our main contribution (**C3**): a method for deciding how much of the agreement between a DTP and its generated counterpart counts as fidelity evidence. Section 5.1 describes the method. Section 5.2 describes the experiments in which we apply it.

### The assessment method

The counterpart is compiled from $\mathcal{G}$. Treating agreement that holds by construction as fidelity would therefore be circular [58]. The method avoids this in three steps.

**Step 1: classify mechanisms before comparing traces.** Each counterpart mechanism is assigned to one of three classes (Table 4):

- *Independent:* the behaviour comes from real middleware or the operating system, and the model does not prescribe it.
- *Shared:* the simulator and the counterpart read the same value or rule from the deployment plan.
- *Stubbed:* the counterpart replaces the real mechanism with a placeholder.

Only agreement on independent mechanisms counts as fidelity evidence.

**Table 4.** Classification of counterpart mechanisms (C3). Only the *Independent* row can provide fidelity evidence

| Counterpart part | Class | What agreement means | Evaluated by |
| --- | --- | --- | --- |
| DDS delivery, discovery and liveliness; Mosquitto forwarding, QoS 0/1 and reconnect; Linux bridge and Completely Fair Scheduler (CFS); elapsed time; kills and `tc` partitions | Independent | Fidelity evidence | C-H1, C-H2; partitions; latency of the standalone applications |
| Topic rates, service times, emulated DDS broker relays, queue bounds, failover rule, placement | Shared (same plan) | Agreement by shared construction | Crashes in Studies 1 and 2 and on Mosquitto ($\mathbf{R}_{\mathrm{infra}}$); parameter recovery |
| Trigger policies and late-drop handling | Shared (same configuration) | Agreement by shared construction | Reactive cascades in the standalone applications (§6.3) |
| Application logic | Stubbed | Real business logic is not tested | Standalone applications (§6.3) |

**Step 2: compare one simulated and one observed trace.** Each report compares an $I_{\mathrm{dyn}}$ trace with a counterpart trace in three dimensions:

1. **Steady state:** per-entity relative errors, checked against the consistency relation in Eq. (4).
2. **Fault response:** observed impact $I_{\mathrm{obs}}(v)$ applies Eq. (1) to counterpart traces. Rankings are compared with Spearman's $\rho$ (only for $n \ge 5$ targets) and stall sets with Jaccard similarity $J$. A publisher counts as stalled when it stays silent until the end of the run for at least $\max(1\,\text{s}, 3/\hat r, 1.5\cdot\text{max pre-fault gap})$.
3. **Middleware status:** the number of entities reporting liveliness, deadline or sample-loss events. Mosquitto exposes no equivalent per-entity counters, so this dimension is evaluated on DDS only.

**Step 3: test crash agreement against closed-form baselines.** Crash rankings are also compared with the baselines $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ (Eq. (2)). A baseline may use only information declared in the deployment plan, and no simulated time, queues or observed traces. If a baseline predicts the observed crashes about as well as the simulator does, the agreement is attributed to shared construction. For applications with reactive triggers, we also apply the declared trigger policies to $\mathbf{R}_{\mathrm{infra}}$ (added after seeing the results, §6.3), because it ignores them otherwise. Our companion manuscript uses related formulas to check whether a *ranker* merely restates a simulator [17]. Here, the question is whether the *simulator* adds anything beyond the plan when both are compared with an observed counterpart. Every `hybrid-verify` report records this boundary.

### Empirical design

Table 5 lists all evidence used in this paper. Only Part V, the first row, tests confirmatory hypotheses. The other rows are verification, preliminary, replication or exploratory work.

**Table 5.** Evidence sources, ordered from confirmatory to exploratory. Tables S*n* are in Online Resource 1

| Evidence source | Status | Scale | RQ | What it can show |
| --- | --- | --- | --- | --- |
| Part V, C-H1 and C-H2: DDS host CPU, MQTT calibration (Table 6) | Confirmatory | 16 topologies, 64 runs | RQ3 | fidelity (independent) |
| Part V, C-H3: drift detection (Table 6) | Confirmatory | 12 topologies, 60 runs | RQ2 | monitor performance (C2) |
| Automated tests (S6) | Verification | 33 models, 156 tests | RQ1 | consistency |
| H2.3-rep: recovery of perturbed parameters (S20) | Replication | 14 topologies, 28 runs | RQ2 | parameter recovery |
| Study 1: open-loop crashes (S9, S11, S23) | Preliminary, inconclusive | 8 topologies, 2,738 observed and 10,950 simulator runs | RQ3 | shared construction |
| Study 2: larger DDS sweep (S10–S12) | Preliminary, 4 deviations | 14 topologies, 853 runs | RQ3 | superseded; crashes: not fidelity evidence |
| H2.1-rep and ablation of emulated relays (S16, S21) | Replication | 13 topologies, 39 runs | RQ3 | confounded |
| Part VI: follow-up designed after Part V (S5b, S5c) | Exploratory | 16 topologies, 160 runs | RQ2, RQ3 | descriptive only |
| Iterative calibration; synthetic ATM (S8) | Exploratory | 3 topologies; synthetic ATM | RQ2 | parameter recovery |
| DDS drift at $1.25\times$–$3.00\times$ (S19, S24) | Exploratory | 6 topologies, 5 levels | RQ2 | monitor performance (C2) |
| DDS partitions and latency-floor controls (S13, S18) | Exploratory | 14 and 9 runs | RQ3 | fidelity (independent) |
| Mosquitto faults and partitions (S26) | Exploratory | 3 topologies, 44 runs | RQ3 | latency, partitions: independent; crashes: shared |
| Three standalone applications (Table 8) | Exploratory | 4, 7 and 7 containers | RQ3 | latency, partitions: independent; crashes: shared |

**Simulator arms.** We compare four versions of the $I_{\mathrm{dyn}}$ simulator:

- **S0** is the baseline engine, without broker stations or host-CPU pools.
- **S1** adds DDS deadline semantics and replica awareness. Each application is an independent service station.
- **S2** adds broker stations and host-CPU pools shared by co-located applications. The pools are non-preemptive.
- **S3** is calibrated on a separate counterpart trace. S3$_{\mathrm{S1}}$ and S3$_{\mathrm{S2}}$ calibrate S1 and S2. On MQTT, S3$_{\mathrm{abstain}}$ leaves the broker service time uncalibrated, whereas S3$_{\mathrm{transit}}$ estimates it with Eq. (3).

**Confirmatory study (Part V).** Part V comprises 124 Docker runs on 16 topologies: eight generated for this study and not used during development, and eight existing ones run with fresh seeds. It has three blocks (Table 6). C-H1 and C-H2 test simulator timing on independent mechanisms. C-H3 tests the drift detector. The detector compares counterpart runs with other counterpart runs, so C-H3 evaluates our monitor (C2) and is not evidence of simulator fidelity.

**Table 6.** Confirmatory design (Part V). All runs last 35 s with a 5 s warm-up; calibration and evaluation runs are disjoint. C-H1 and C-H2 use the median of five simulator seeds; the raw comparator in C-H3 uses seed 42 only (see text). HL: Hodges–Lehmann estimate

| Block | Question | $n$ (runs) | Setup | Decision rule |
| --- | --- | --- | --- | --- |
| **C-H1** | Do shared host-CPU pools (S2) reduce latency error compared with independent stations (S1)? | 8 (32) | Brokerless DDS; CPU-burning stubs; one CPU core per host ($u \approx 0.75$); 1 calibration and 3 evaluation runs. Secondary: S3$_{\mathrm{S1}}$ vs. S3$_{\mathrm{S2}}$ | C-H1a (primary, p50, one-sided): Holm-adjusted $p < 0.05$, HL $> 0$ and $\ge 6/8$ wins. C-H1b (secondary, p95): two-sided. Exact Wilcoxon tests |
| **C-H2** | Does transit-based broker calibration (S3$_{\mathrm{transit}}$) reduce latency error? | 8 (32) | Native Mosquitto; sleep stubs; 1 calibration and 3 evaluation runs. Compared with S2 and S3$_{\mathrm{abstain}}$ | Four one-sided exact Wilcoxon tests (p50 and p95): Holm-adjusted $p < 0.05$, HL $> 0$ and median delivery error $\le 0.05$ |
| **C-H3** | Does nominal-relative drift detection avoid false alarms and detect a global $1.50\times$ slowdown? | 12 (60) | 6 DDS and 6 MQTT topologies; per topology, 3 nominal fitting runs, 1 held-out nominal run and 1 run with all application service times slowed | C-H3a: false positives $\le 1/12$ and median p50 tolerance $\le 0.30$. C-H3b: recall $\ge 10/12$ (binomial $p < 0.02$ vs. 0.50), at least the raw recall, and p50 tolerances narrower than raw (Wilcoxon $p < 0.01$) |

One detail departs from the protocol. The protocol specifies five-seed simulator medians throughout, but the raw comparator in C-H3 was computed with seed 42 only. This affects the raw tolerances used for comparison in C-H3b, not the nominal-relative detector itself. Part VI repeated the comparison with five seeds and gave the same conclusion (§6.2).

**Earlier and follow-up studies.** Study 1 was inconclusive on whether S2 ranks publisher crashes better than S0 (one-sided $p = 0.098$); its archived traces provide the crash benchmark in Fig. 4. Study 2 had four protocol deviations. We repeated its latency and calibration hypotheses with full safeguards as H2.1-rep and H2.3-rep. Its crash hypotheses (H2.2) also met their thresholds, but we did not repeat them and do not count them as fidelity evidence (§6.3). An ablation of H2.1-rep then showed that most of the apparent S2 latency gain came from sleep times in our emulated DDS broker relays, not from real middleware behaviour (Table S21). For this reason, Part V uses only brokerless DDS and native Mosquitto. Part VI was designed after the Part V results were known and reuses the same topologies, so we report it only descriptively. Among other changes, it adds a version of S2 in which co-located applications share the CPU by exact processor sharing. Table S5b lists every hypothesis and outcome, including the inconclusive and negative ones.

**Protocol registration.** All protocols are kept in one file in our public Git repository [18], not in an external registry. The scenario is the unit of analysis. H2.3-rep and Part V were specified locally before execution but committed only afterwards, about 20 hours and 6 hours after the runs. Neither therefore has an independent timestamp from before execution. The reported Part V sweep is also the second one. A first complete sweep of 124 runs was discarded because a path error had left all its trace archives empty. The analysis stopped on the empty traces, so no simulator comparison was obtained. Before repeating the sweep, we fixed the error and changed one validity rule, which had rejected all nine runs of one MQTT topology because native brokers write no trace records. Table S5c gives the full timeline, commits and file digests.

**Blinding and testbed.** The Part V sweep runner contains no simulator, calibration or statistics code, which a unit test checks. It shuffles the run order, but keeps the five C-H3 runs of each topology in one session. It checks container liveness and requires a topic-rate error of at most 10%. The analysis can start only after all traces have been sealed with SHA-256 checksums. All runs used one Linux workstation (Intel Core i7-1370P, 20 logical CPUs, 30 GiB RAM, Docker 29.1.3). Peak CPU is the highest 95th percentile of any container, sampled at 1 Hz, where 100% is one logical core.

## Evaluation

The evaluation uses 33 architecture models and three standalone applications [18]. The models are a synthetic ATM system at five sizes (29–444 components; 74 in the default version) and its two-tier switch variant (`atm_two_tier`), twelve generated domain topologies, two generated topologies for size tests (29 and 960 components), five hand-curated models inspired by open-source systems (Autoware, EdgeX, Home Assistant, Train-Ticket and cloud microservices), and the eight topologies generated for Part V. We wrote the three standalone applications ourselves, without using the SaG code (§6.3).

### RQ1: Consistency across twin artefacts

We check consistency with 156 automated tests rather than a formal proof (Online Resource 1, Table S6). The tests cover five areas:

- the well-formedness rules WF1–WF3 on all 33 models, plus malformed graphs that must be rejected;
- rule-by-rule agreement of the derived `depends_on` edges between the simulators and the graph repositories;
- the separation of raw and derived relations, and byte-identical regeneration of the generated models;
- the M2S properties P1–P4 on DDS and Mosquitto (44 tests); and
- the hybrid-verification, drift-detection and blinding logic.

During development, these tests exposed three silent defects. The change simulator re-derived only one of the seven rules, which set all $I_M$ scores to zero. Rule 1 counted a topic twice when it was reachable both directly and through a library, which shifted weights by up to $\Delta w = 0.374$. An unrecognised `trigger_policy` key silently turned `all_of` into `any_of` in one standalone application and caused a false stall mismatch ($J = 0.50$). All three are fixed and covered by tests.

### RQ2: Parameter recovery and drift detection

**Which parameters can be recovered?** On synthetic ATM traces, S2M recovered topic rates within 3%, service means and CVs within 1%, and all observable trigger policies. It abstained on staleness windows and on periodic burstiness, as intended. H2.3-rep then tested recovery through real Cyclone DDS. We shifted 40% of the topic rates by $+50\%$ or $-35\%$ and doubled the service time on the busiest host. Calibration (S3) reduced delivery error on separate evaluation traces in all 14 topologies. The median error fell from 6.2% to 1.8% (HL $+0.078$, 95% CI [$+0.021$, $+0.174$], two-sided exact Wilcoxon $p = 0.00012$; Table S20). The perturbed values are shared-plan parameters (Table 4). The result therefore shows that S2M recovers known parameters; it is not fidelity evidence.

**Does drift detection work without false alarms? (Confirmatory C-H3.)** A detector that compares observed latency with simulated latency has to tolerate the constant offset between the two. With the default tolerances, it raised an alarm on every nominal run (Table S11c). Widening the tolerances to the observed noise removes these alarms, but the median p50 tolerance then grows to 56.0% (range 46.5–184.9%; Table S28c). The nominal-relative detector avoids the offset by comparing new runs with earlier nominal runs (§4.2).

Both criteria were met on the 12 topologies (60 of 60 runs valid; Table 9):

- **C-H3a, false alarms:** none of the 12 held-out nominal runs raised an alarm (95% CI [0.0%, 26.5%]). The tolerances stayed at the declared 25% (p50) and 35% (p95) on every topology.
- **C-H3b, detection:** all 12 global $1.50\times$ slowdowns were detected (95% CI [73.5%, 100%], one-sided binomial $p = 0.00024$). The p50 tolerances were narrower than the raw ones (25.0% vs. 56.0%, one-sided exact Wilcoxon $p = 0.00024$).

Three limits apply. First, the raw detector also found all 12 slowdowns. C-H3 therefore confirms narrower tolerances at equal recall, not better recall. The raw tolerances come from a single simulator seed; with five seeds in Part VI, the raw median was 59.4% and the conclusion did not change. Second, evidence for milder or local slowdowns is only exploratory. In Part VI, the detector found 12 of 12 cases, against 10 of 12 for the raw detector, both for a $1.50\times$ slowdown of one host and for a global $1.25\times$ slowdown; the difference is not significant (one-sided McNemar $p = 0.25$). Third, the nominal runs must reflect the current host load. In one exploratory test, week-old nominal runs caused a false alarm on a saturated host (Table S24).

### RQ3: Agreement, divergence and shared construction

**Do shared host-CPU pools improve timing on DDS? (Confirmatory C-H1.)** No. We expected S2, which lets co-located applications compete for one CPU pool, to reduce median latency error compared with the independent stations of S1. The opposite trend appeared on eight brokerless topologies with one CPU core per host (32 of 32 runs valid; Fig. 3, Table S28a):

- **C-H1a, median latency:** S2 improved only 1 of 8 topologies. The median p50 error rose from 0.349 to 0.677 (HL $-0.246$, 95% CI [$-0.541$, $+0.058$], one-sided $p_{\mathrm{Holm}} = 0.980$).
- **C-H1b, tail latency:** S2 improved no topology. The median p95 error rose from 0.244 to 0.861 (HL $-0.650$, 95% CI [$-1.222$, $-0.247$], two-sided $p_{\mathrm{Holm}} = 0.0156$).

Calibration did not rescue the shared pools. Calibrated independent stations (S3$_{\mathrm{S1}}$) reached a median p95 error of 0.119, with 7 of 8 topologies inside the 35% tolerance. Their median p50 error remained 0.286, with only 4 of 8 inside 25%. Calibrated shared pools (S3$_{\mathrm{S2}}$) had larger median errors of 1.193 (p50) and 1.727 (p95).

We have not established the cause. For the calibrated pools, one possible explanation is that measured service times already contain the waiting caused by CPU contention, so that a shared pool counts it twice. This cannot explain the C-H1 result itself, because S2 uses planned service times.

In Part VI, we also tested exact processor sharing. With planned service times, it did not improve significantly on the non-preemptive pool ($p_{\mathrm{Holm}} = 0.594$ for p50 and $0.148$ for p95; Table S5b). With fitted CPU times, it reduced p95 error on 7 of 8 topologies (HL $+0.197$, uncorrected one-sided $p = 0.012$) but made no clear difference for p50 (4 of 8, $p = 0.156$). Its errors remained larger than those of S3$_{\mathrm{S1}}$ on all 8 topologies for both metrics. The comparisons with fitted CPU times are secondary analyses (Table S29).

In addition, the simulator does not model the DDS and operating-system transport floor of 0.65–3.36 ms (Table S18). We conclude only that the CPU-pool models tested here do not represent single-core container execution on this testbed.

![Figure 3](figures/fig3_ch1_cpu.png)

**Figure 3.** C-H1 on eight brokerless DDS topologies with one CPU core per host. Arrows lead from independent stations S1 (open circle) to shared host-CPU pools S2 (filled circle). Triangles show calibrated independent stations S3$_{\mathrm{S1}}$. Dashed lines mark the declared tolerances. $^{\star}$Generated for Part V

**Can black-box broker times be calibrated on Mosquitto? (Confirmatory C-H2.)** Not reliably. S3$_{\mathrm{transit}}$ estimates the broker service time from observed transit times (Eq. (3)). On eight brokered topologies (32 of 32 runs valid; Table 7), it kept every simulated queue stable, with a median delivery error of 0.007, and had the lowest median p50 error (0.300, against 0.351 for S2 and 0.358 for S3$_{\mathrm{abstain}}$). It was not consistently better, however. It improved p50 on 4 of 8 topologies (HL $+0.044$, $p_{\mathrm{Holm}} = 0.922$) and p95 on 3 of 8 ($p_{\mathrm{Holm}} = 1.000$). For p95, S3$_{\mathrm{transit}}$ had the highest median error (0.320), and the baseline engine S0 the lowest (0.247).

After seeing these results, we noticed that all four p50 improvements were on existing models and none on the four new ones. We had not planned to compare these groups, and we cannot explain the difference. In Part VI, neither S3$_{\mathrm{transit}}$ nor a simpler fixed-delay estimate was confirmed, even when broker times were deliberately misspecified (Table S5b). We therefore keep abstention as the default and treat broker calibration as exploratory.

**Table 7.** C-H2: relative latency errors on eight Mosquitto topologies (Online Resource 1, Table S28b). Bold marks the lowest error among S2, S3$_{\mathrm{abstain}}$ (abs) and S3$_{\mathrm{transit}}$ (trn)

| Topology (CPU p95) | Plan / Obs. ms | p50: S2 / S3$_{\mathrm{abs}}$ / S3$_{\mathrm{trn}}$ | p95: S2 / S3$_{\mathrm{abs}}$ / S3$_{\mathrm{trn}}$ | Deliv. err |
| --- | --- | --- | --- | --- |
| `conf_mqtt_building`$^{\star}$ (18.0%) | 5.0–9.3 / 15.2–16.2 | .321 / **.310** /.385 | **.287** /.307 /.373 | .002 |
| `conf_mqtt_grid`$^{\star}$ (13.7%) | 9.3–9.8 / 6.6–12.9 | .254 / **.245** /.288 | .218 / **.198** /.327 | .005 |
| `conf_mqtt_warehouse`$^{\star}$ (17.3%) | 6.1–10.9 / 8.8–15.5 | **.162** /.183 /.250 | .202 / **.198** /.251 | .008 |
| `conf_mqtt_clinic`$^{\star}$ (14.0%) | 9.5–11.3 / 6.8–12.5 | .120 / **.103** /.312 | .219 / **.196** /.313 | .006 |
| `homeassistant` (37.0%) | 2.1–6.1 / 3.0–10.1 | .449 /.416 / **.314** | .343 / **.306** /.353 | .007 |
| `edgex` (47.1%) | 1.9–7.7 / 1.4–29.3 | .694 /.680 / **.428** | .523 /.599 / **.436** | .010 |
| `healthcare` (7.1%) | 50.0–59.1 / 8.6–14.6 | .467 /.406 / **.247** | .269 /.268 / **.210** | .032 |
| `integration_hub` (14.3%) | 5.8–11.6 / 2.7–14.7 | .381 /.415 / **.242** | .326 /.378 / **.239** | .032 |
| **Median ($n = 8$)** | — | .351 /.358 / **.300** | **.278** /.287 /.320 | **.007** |

*$^{\star}$Generated for Part V; the other four are existing models. S0 medians: 0.356 (p50) and 0.247 (p95). Delivery error is shown for S3$_{\mathrm{transit}}$.*

**How does the simulator behave under Mosquitto broker and host crashes?** In 13 exploratory crash probes on three brokered topologies, simulated and observed stall sets matched exactly ($J = 1.000$; Table S26). The closed-form baseline $\mathbf{R}_{\mathrm{infra}}$ gave the same stall sets and predicted the observed impacts about as well (median absolute error 0.014, against 0.011 for the simulator). Under Step 3, we therefore do not count this agreement as fidelity evidence. The simulated impact diverged in two situations:

- **Uncalibrated standby broker.** On `homeassistant`, killing the active broker moved traffic to a standby that had carried none before. S2M had therefore abstained on its service time. The planned value saturated the simulated queue (impact 0.899, against 0.179 observed). The baseline, which has no queues, gave 0.180.
- **Replica split-brain.** On `healthcare`, replica heartbeats travel through the data broker. When it failed, all 20 standby replicas became active at once and duplicated deliveries (impact 0.235 simulated, $-0.142$ observed). The impact also differed when the host of this broker failed (0.552 simulated, 0.353 observed). The baseline missed this effect as well (0.161 and 0.570). The heartbeat dependency comes from our generator, not from MQTT, and neither $\mathcal{G}$ nor $I_{\mathrm{dyn}}$ represents it.

**What happens during network partitions?** In exploratory tests, we cut the network for ten seconds on seven DDS topologies and, for three of them, also on Mosquitto (Tables S13, S26). Two effects worked in opposite directions. Reconnection added delay: 0.21–4.39 s median lag for peer rediscovery on DDS, and 0.68–2.14 s for reconnection on Mosquitto. Reliable delivery shortened outages, because buffered messages were replayed after the cut. Adding a single rediscovery delay of 0.59 s to $I_{\mathrm{dyn}}$ improved impact error on only 3 of 5 held-out topologies. A single delay is thus not sufficient; a model would need to combine rediscovery with buffering.

**Is agreement on crash rankings fidelity evidence?** No. We compared all model tiers with the crashes observed in Study 1 ($n = 8$ topologies; 2,738 observed runs and 10,950 simulator runs; Table S23). For publisher crashes, the closed-form baseline $\mathbf{R}$ ranked impact about as well as the simulator (median $\rho = 0.931$ against 0.916 for S2). For infrastructure crashes, $\mathbf{R}_{\mathrm{infra}}$ matched or exceeded S2 on ranking in 6 of 8 topologies (median $\rho = 0.993$ against 0.984) and on stall sets in all 8 (median $J = 1.000$ against 0.939; Fig. 4). A formula that uses only the deployment plan thus explains these crashes as well as simulation does. Following Step 3 of our method, we classify the agreement as shared construction.

Study 2 crashed all brokers and hosts on 14 topologies, including the eight of Study 1. S2 again ranked the impacts well (median $\rho = 0.979$; Table S10), but the observed impact of each target was not saved. We can therefore only bound the correlation between $\mathbf{R}_{\mathrm{infra}}$ and the observations: it is at least 0.910 at the median and at least 0.689 on every topology (Table S11b). This does not show that $\mathbf{R}_{\mathrm{infra}}$ is as accurate as S2. Because we cannot rule out shared construction, we do not count this agreement as fidelity evidence.

Static and graph-based tiers correlated less with observed message loss ($\rho = 0.40$–$0.65$). They rank components by QoS-weighted criticality $w(t)$, whereas message loss depends on the raw rate $r_t$.

![Figure 4](figures/fig5_infra.png)

**Figure 4.** Infrastructure crashes in Study 1 (8 topologies, 172 targets, observed repetition 0 only; Online Resource 1, Table S11): simulator S2 (circle) and closed-form baseline $\mathbf{R}_{\mathrm{infra}}$ (diamond), each compared with the observed counterpart. Both axes start at 0.88, not at zero

**Do the cascades hold in applications without generated stubs?** The generated stubs share their trigger logic with the simulator. To test cascades without them, we wrote two DDS robotics applications and one MQTT building-automation mesh. They use no SaG code and perform real CPU work (Table 8; Tables S15, S25, S27). The simulator predicted the stall set of all 15 injected crashes exactly. It also separated crashes that stop both branches of a pipeline from crashes that a redundant input survives.

This agreement depends on the design, because we also wrote the models and declared the trigger policies in them. It shows that $I_{\mathrm{dyn}}$ executes declared policies correctly, not that it discovers them. Because the simulator and the applications follow the same declared policies, we classify this agreement as shared construction and do not count it as fidelity evidence. The closed-form baseline supports this. $\mathbf{R}_{\mathrm{infra}}$ alone ignores trigger policies and matched only 7 of the 15 stall sets (median absolute impact error 0.025, against 0.001 for the simulator). With the declared policies added, it matched all 15, with a median error of 0.001 (Table S30). We defined this extension after seeing the results.

A partial check comes from S2M, which does not read the declared policies. The applications declare eight any-of or all-of policies. From crash traces, S2M recovered four of them and gave no result for three. For one all-of service with a single input, it returned any-of; with one input, the two policies are equivalent.

Calibrated latency was mixed. The MQTT mesh reached both tolerances (p50 error 0.214, p95 error 0.238). The two DDS applications kept p50 errors of 0.368 and 0.468.

**Table 8.** Exploratory results on three standalone applications written by the authors (Online Resource 1, Tables S15, S25 and S27). Arrows show errors before and after calibration, or before and after adding a reconnection delay

| Application | Cal. error (deliv. / p50 / p95) | Crash $\rho$ | Stall $J$ (max res.) | Recovered any-of / all-of policies | 10 s partition err |
| --- | --- | --- | --- | --- | --- |
| 4-container DDS pipeline (4 hosts, 3 faulted) | 0.000 / $20.3\!\to\!0.368$ / $28.9\!\to\!0.096$ | —<sup>a</sup> | 3/3, $1.000$ ($\le 0.004$) | `planner` $\to$ `all_of` (1 of 2) | $1.70\!\to\!1.10$ s (lag 2.26 s) |
| 7-container DDS mesh (7 hosts, 6 faulted) | 0.000 / $8.35\!\to\!0.468$ / $33.0\!\to\!0.389$ | **1.000** | **6/6, 1.000** ($\le 0.013$) | `planner_node` $\to$ `all_of`; `safety_node` $\to$ `any_of` (2 of 4)<sup>e</sup> | $1.37\!\to\!0.77$ s<sup>b</sup> (lag 2.46 s) |
| 7-container MQTT IoT mesh (2 brokers + 5 app hosts, 6 faulted) | 0.000 / $7.81\!\to\!\mathbf{0.214}$ / $3.89\!\to\!\mathbf{0.238}$ | **1.000** | **6/6, 1.000** ($\le 0.008$) | `hvac_controller` $\to$ `all_of` (1 of 2; `env_aggregator` abstained<sup>c</sup>) | $0.86\!\to\!0.03$ s<sup>d</sup> (lag 1.18 s) |

*<sup>a</sup>Spearman $\rho$ omitted for $n < 5$ (§5.1). <sup>b</sup>Cross-loss error drops $0.046 \to 0.026$. <sup>c</sup>No single crash enters both partial- and total-staleness states for `any_of`. <sup>d</sup>Out-of-sample transfer of 3-topology MQTT median lag ($\hat\tau_{\mathrm{mqtt}} = 0.89$ s; rel-loss error $0.029 \to 0.001$; in-sample $\hat\tau = 1.18$ s gives 0.32 s). <sup>e</sup>`vision_node`, an all-of service with one input, was inferred as `any_of`, which is equivalent; `tracker_node` gave no result.*

Table 9 summarises the outcomes of Part V and H2.3-rep.

**Table 9.** Outcomes of the Part V hypotheses and of the replication H2.3-rep (Online Resource 1, Tables S5b, S20 and S28)

| Hypothesis | Wins | Effect and 95% CI | $p$ | Outcome | What it tests |
| --- | --- | --- | --- | --- | --- |
| C-H1a: S2 vs. S1, DDS p50 | 1/8 | HL $-0.246$ [$-0.541, +0.058$] | 0.980<sup>a</sup> | not confirmed | simulator fidelity |
| C-H1b (secondary): S2 vs. S1, DDS p95 | 0/8 | HL $-0.650$ [$-1.222, -0.247$] | 0.0156<sup>a</sup> | S2 is worse | simulator fidelity |
| C-H2a/b: S3$_{\mathrm{transit}}$ vs. S2 / S3$_{\mathrm{abstain}}$, MQTT p50 | 4/8 | HL $+0.044$ [$-0.113, +0.203$] | 0.922<sup>b</sup> | not confirmed | simulator fidelity |
| C-H2c/d: S3$_{\mathrm{transit}}$ vs. S2 / S3$_{\mathrm{abstain}}$, MQTT p95 | 3/8 | HL $-0.011$ [$-0.095, +0.073$] | 1.000<sup>b</sup> | not confirmed | simulator fidelity |
| C-H3a: false alarms | 0/12 | [0.0%, 26.5%]; median tolerance 25% | —<sup>c</sup> | **confirmed** | drift monitor (C2) |
| C-H3b: recall at $1.50\times$ | 12/12 | [73.5%, 100%] | 0.00024<sup>d</sup> | **confirmed** | drift monitor (C2) |
| H2.3-rep: S3 vs. S2, delivery error | 14/14 | HL $+0.078$ [$+0.021, +0.174$] | 0.00012<sup>e</sup> | **confirmed** | parameter recovery |

*Positive HL values favour the first-named arm. <sup>a</sup>Exact Wilcoxon, Holm-adjusted over C-H1a (one-sided) and C-H1b (two-sided). <sup>b</sup>One-sided exact Wilcoxon, Holm-adjusted over four tests. Effects are shown for the comparison with S2; for S3$_{\mathrm{abstain}}$, the CIs are [$-0.126, +0.177$] (p50) and [$-0.098, +0.111$] (p95). <sup>c</sup>Decided by thresholds, not by a test. <sup>d</sup>One-sided binomial test against 0.50; the second criterion, narrower tolerances than the raw detector, also gave $p = 0.00024$ (one-sided exact Wilcoxon). <sup>e</sup>Two-sided exact Wilcoxon.*

### RQ4: Cost of twin services and counterpart

Costs range from under a second to many hours on one machine (Table 10). On `atm`, `hybrid-verify` screened 39 faults in simulation and tested only 8 shortlisted ones on Docker. This took 107.4 min, with roughly one fifth of the Docker probes that exhaustive testing would need. These costs suggest a staged use: graph checks for each commit, simulation for each change set, shortlisted Docker probes at milestones, and full sweeps offline.

**Table 10.** Measured single-machine cost of twin services and containerised counterpart sweeps

| Artefact | Workload | Cost |
| --- | --- | --- |
| Change gate (analysis + checks) | ATM scale family, 29–444 components | 0.01–1.01 s |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152) | 0.06–0.45 s |
| Queue-flow simulator ($I_{\mathrm{dyn}}$) | per fault (`atm`/`av`) | 1.5–4.3 s |
| Hybrid verification (in-process / Docker) | `tiny_system` (17); `atm` (39 screened, 8 probed $\times$ 3) | 54.2 s; 107.4 min |
| Confirmatory suite (DDS + Mosquitto) | C-H1 (32) + C-H2 (32) + C-H3 (60) = 124 runs | 95.3 min ($\approx$46 s/run) |
| Fault, standalone & preliminary sweeps | MQTT faults (44); IoT mesh (18); H2.3-rep (28); Study 1 (2,738 obs. runs) | 36.4 m; 12.9 m; 34.9 m; $\approx$56 h |

## Discussion and Threats to Validity

### Lessons from applying the method

**Classifying mechanisms first changed our conclusions.** Without the classification and the closed-form baselines, the crash rankings would have looked like strong evidence of fidelity ($\rho > 0.9$). Where we could compare them directly, closed-form baselines explained them about as well. Similarly, an ablation showed that most of an earlier latency improvement came from sleep times in our own emulated broker relays (§5.2). In both cases, agreement would have been over-interpreted if we had only compared traces.

What remains as fidelity evidence? The clearest evidence concerns tail latency: calibrated independent stations reproduced p95 latency within 35% on 7 of 8 DDS topologies (§6.3). This was a secondary result, and it did not extend to median latency (within 25% on 4 of 8).

**When is discrete-event simulation worth its cost?** For open-loop crashes it was not needed, because $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ predicted them about as well at almost no cost. The simulator can add value only for dynamic behaviour, where our evidence differs by phenomenon:

- **Reactive cascades:** matched in three single-host applications, but by shared construction, because the simulator and the applications follow the same declared trigger policies. A closed-form baseline with these policies did about as well.
- **Steady-state timing:** on single-core DDS hosts, calibrated independent stations tracked tail latency best among the arms we tested, but median latency remained inaccurate. The shared-CPU models increased error; we have not established why, and the result applies only to the models we tested. Broker calibration on Mosquitto is unconfirmed: it gave no reliable improvement under our workloads and model assumptions, which does not rule out other calibration approaches.
- **Network partitions:** only partly modelled, because a single delay does not capture reliable replay.
- **Queue overflow and back-pressure:** not triggered in our nominal full-rate runs, and therefore not validated.

**The drift detector is usable within limits.** Comparing new runs with earlier nominal runs removes the constant simulator offset. The confirmed result covers same-session comparisons and a global $1.50\times$ slowdown on this testbed. Its demonstrated benefit is narrower tolerance at the same observed recall, rather than improved recall. The result supports the use of the detector as a monitor and says nothing about the fidelity of the simulator.

**Static tiers serve a different purpose.** $G_{\mathrm{an}}$, $I^*$ and $I_{\mathrm{comp}}$ rank components by QoS-weighted criticality and support design-time review. They are not designed to predict message loss, for which the rate-based baselines are the better choice.

**Implications for model-driven twin engineering.** Consistency between artefacts derived from one model should not be treated as sufficient evidence of fidelity. A model-driven workflow should record which counterpart mechanisms are independent of the model, which inherit its assumptions, and which are stubbed. A generated counterpart remains useful for checking consistency and executing declared policies, even where it cannot validate the simulator. We applied the method only to publish–subscribe systems, but the question it asks arises wherever both sides of a comparison are generated from one model.

### From prototype to deployed twin instance

Four artefacts are intended for reuse in a deployed digital twin instance (DTI): the metamodel, the trace schema, the calibrator with its drift detector, and the assessment method. We have not tested this transfer. A DTI would replace the generated stubs with instrumented production services. It would also need three capabilities that we have only designed: continuous telemetry ingestion, detection of topology changes with model repairs reviewed by an engineer, and actuation approved by an engineer. Once real services run, the classification in Table 4 would have to be repeated, because mechanisms that are stubbed today would become independent.

### Threats to validity

**Construct validity.** Observed impact $I_{\mathrm{obs}}$ uses the same delivery-loss definition as $I_{\mathrm{dyn}}$, and Jaccard similarity ignores partial stalls. The classification in Table 4 is our own judgement; other analysts might draw some boundaries differently. Step 3 uses no predefined equivalence margin, so “about as well” is our judgement; future applications should set a margin in advance. Latency combines shared service times with independent scheduling and transport, so part of the latency agreement may also be due to shared construction. We assess timing using p50 and p95 at fixed planned loads, not by jitter or behaviour under varying load. The five models inspired by open-source systems use documented component names, but we chose their rates, QoS and placement. The ATM model and the eight topologies generated for Part V are synthetic.

**Internal validity.** H2.3-rep and Part V have no independent timestamp from before execution (§5.2, Table S5c). Blinding and sealing protect the analysis but cannot replace such a timestamp. Part V was also repeated in full after a first sweep with empty traces, and one validity rule was changed in between. The first sweep was deleted, so our account of it rests on a local session log. The causes of the two unconfirmed results in C-H1 and C-H2 remain open. The difference between existing and new models in C-H2 was noticed after the fact and remains unexplained. Generated mechanisms can also introduce dependencies that the model lacks, as the `healthcare` split-brain showed.

**External validity.** All Docker experiments ran on one Linux workstation over a local bridge. Physical network cards, propagation delay, switches and clock skew between hosts are therefore not covered. Injected faults were limited to kills, pauses and packet drops with `tc`. The three standalone applications are small, run on a single host, were instrumented by hand, and were written by us together with their models. Kafka, C++ and ROS 2 back-ends were not tested, and Rule 7 is exercised only on `atm_two_tier`.

**Conclusion validity.** The topologies were generated or selected by hand, not sampled at random, so $p$-values describe this corpus only. The confirmatory blocks have 8 to 12 topologies. Intervals are therefore wide: zero false alarms in 12 runs is compatible with a true rate of up to 26.5%. An unconfirmed hypothesis in such a small sample is not proof that no effect exists.

## Conclusion

In a pre-deployment setting, a digital twin prototype may be assessed against an executable counterpart generated from the same architecture model. Agreement between the two is therefore not automatically evidence of fidelity. Our main contribution is an *independence-aware fidelity assessment method* (**C3**) that makes this distinction explicit. It classifies counterpart mechanisms as independent, shared or stubbed before comparison, counts agreement only on independent mechanisms as fidelity evidence, and checks crash results against closed-form baselines. The method builds on a single typed graph metamodel that feeds all analysis and simulation views (**C1**) and on the generation of DDS and MQTT counterparts with trace-based calibration (**C2**).

Applying the method changed what we can claim. Crash results appeared to show strong agreement, but closed-form baselines predicted them about as well. This includes the cascades in three standalone applications we wrote ourselves, once the declared trigger policies were added to the baseline. We therefore do not count this agreement as evidence of fidelity. Regarding independent timing behaviour, neither simulator hypothesis was confirmed: the tested shared-CPU model increased tail-latency error on single-core DDS hosts, and queueing-based broker calibration did not reliably reduce error on Mosquitto. In a secondary analysis, calibrated independent stations kept p95 latency error within 35% on 7 of 8 DDS topologies, although median latency remained inaccurate. Separately, the drift detector met its criteria for same-session, global $1.50\times$ slowdowns, with narrower tolerances than a detector based on simulator residuals at the same recall.

These findings are limited to a single workstation and to models that are either generated or hand-curated. Future work will extend the evaluation to multi-host networks and additional middleware, improve the host-CPU, broker and partition models, and study the transition from a prototype to a deployed twin instance (§7.2). More generally, when a model and its counterpart share the same origin, their agreement should be assessed for independence before it is reported as fidelity.

## Declarations

**Funding.** No funds, grants or other support were received.

**Competing interests.** The authors have no relevant financial or non-financial competing interests to declare.

**Ethics approval and consent to participate/publish.** Not applicable.

**Author contributions.** **Ibrahim Onuralp Yigit:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Visualization. **Feza Buzluca:** Conceptualization, Methodology, Validation, Writing – review and editing, Supervision.

**Data and code availability.** The SaG framework is available at https://github.com/onuralpyigit/software-as-a-graph [18], release `edt-sosym-submission-v1`. The repository contains Online Resource 1 (`docs/research/edt-sosym/SUPPLEMENT.md`), the study protocols (`docs/research/fidelity/PREREGISTRATION.md`), the topologies generated for Part V (`data/scenarios_confirmatory/`), the run manifests, logs and result summaries of Parts III–VI, the result summaries of Study 2, the Mosquitto experiments, the standalone applications and the post hoc analyses (`results/`; `results/README.md` maps each folder to its study and tables), the source code of the three standalone applications (`examples/independent_*`) and the reproduction scripts (`reproduce/`). The sealed traces of Parts III–VI (606 MiB) are archived on Zenodo (**[TBD: Zenodo DOI]**). **[TBD: State where the Study 1 traces are available.]**

**Prior and concurrent work.** This paper extends the graph model of Yigit & Buzluca [16]. A companion manuscript is under review at the Journal of Systems and Software [17]. It compares analytical and learned rankings of critical components against simulator labels. The two manuscripts share the graph model and its two views, dependency Rules 1–6, topic weights, basic versions of three simulators, one closed-form baseline and models from the same corpus. They address different research questions and report no common experimental result (§1). A separate tool paper in preparation covers modelling, diagnosis and refactoring; it does not include the counterpart generation, calibration or fidelity assessment presented here.

**Use of generative AI.** During the preparation of this work, the authors used Anthropic's Claude (including Claude Opus 5.5 and 5.6) and Google's Gemini (including Gemini Neon and Hydrogen) to draft and revise manuscript text, for LaTeX typesetting and formatting, for internal peer-review checks, and to develop reproduction and analysis scripts. In the confirmatory study (Part V), the authors proposed the hypotheses and approved the experiment plan before execution. Working from that plan, a Gemini-based coding assistant drafted the protocol text, wrote the study scripts, and launched the container runs and the analysis. It also diagnosed the fault in the discarded first sweep and made the corrections described in Table S5c. The authors reviewed, edited and verified the AI-assisted text, code, figures and reported numbers against archived experimental artefacts and automated tests. The research questions, the interpretation of results and all scientific claims are the authors' own, and the authors take full responsibility for the content of the publication.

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
15. ISO. ISO 23247-1:2021 automation systems and integration –- digital twin framework for manufacturing –- part 1: Overview and general principles. Technical report, International Organization for Standardization, 2021.
16. Ibrahim Onuralp Yigit and Feza Buzluca. A graph-based dependency analysis method for identifying critical components in distributed publish–subscribe systems. In *Proc. IEEE Int. Conf. on Recent Advances in Systems Science and Engineering (RASSE)*, pages 1–9, 2025. https://doi.org/10.1109/RASSE64831.2025.11315354.
17. Ibrahim Onuralp Yigit and Feza Buzluca. Software-as-a-Graph: When does graph learning improve cascade-impact ranking in publish–subscribe systems? Manuscript under review at the Journal of Systems and Software, 2026\natexlaba.
18. Ibrahim Onuralp Yigit and Feza Buzluca. Software-as-a-Graph [software]. GitHub, https://github.com/onuralpyigit/software-as-a-graph (accessed 20 December 2026), 2026\natexlabb. Release edt-sosym-submission-v1; protocol commits and execution dates are listed in Online Resource 1, Table S5c.
19. Werner Kritzinger, Matthias Karner, Georg Traar, Jan Henjes, and Wilfried Sihn. Digital twin in manufacturing: A categorical literature review and classification. *IFAC-PapersOnLine*, 51 (11): 1016–1022, 2018. https://doi.org/10.1016/j.ifacol.2018.08.474.
20. Nikolai Striffler and Tobias Voigt. Concepts and trends of virtual commissioning – A comprehensive review. *Journal of Manufacturing Systems*, 71: 664–680, 2023. https://doi.org/10.1016/j.jmsy.2023.10.013.
21. Douglas C. Schmidt. Model-driven engineering. *IEEE Computer*, 39 (2): 25–31, 2006. https://doi.org/10.1109/MC.2006.58.
22. Romina Eramo, Francis Bordeleau, Benoit Combemale, Mark van den Brand, Manuel Wimmer, and Andreas Wortmann. Conceptualizing digital twins. *IEEE Software*, 39 (2): 39–46, 2022. https://doi.org/10.1109/MS.2021.3130755.
23. Daniel Lehner, Jérôme Pfeiffer, Erik-Felix Tinsel, Matthias Milan Strljic, Sabine Sint, Michael Vierhauser, Andreas Wortmann, and Manuel Wimmer. Digital twin platforms: Requirements, capabilities, and future prospects. *IEEE Software*, 39 (2): 53–61, 2022. https://doi.org/10.1109/MS.2021.3133795.
24. Jörg Christian Kirchhof, Judith Michael, Bernhard Rumpe, Simon Varga, and Andreas Wortmann. Model-driven digital twin construction: Synthesizing the integration of cyber-physical systems with their information systems. In *Proc. ACM/IEEE 23rd Int. Conf. on Model Driven Engineering Languages and Systems (MODELS)*, pages 90–101. ACM, 2020. https://doi.org/10.1145/3365438.3410941.
25. Pascal Bibow, Manuela Dalibor, Christian Hopmann, Benjamin Mainz, Bernhard Rumpe, Daniel Schmalzing, Markus Schmitz, and Andreas Wortmann. Model-driven development of a digital twin for injection molding. In *Proc. 32nd Int. Conf. on Advanced Information Systems Engineering (CAiSE)*, volume 12127 of *LNCS*, pages 85–100. Springer, 2020. https://doi.org/10.1007/978-3-030-49435-3_6.
26. Jérôme Hugues, Anton Hristozov, John Hudak, and Joe Yankel. TwinOps: DevOps meets model-based engineering and digital twins for the engineering of CPS. In *Proc. 23rd ACM/IEEE Int. Conf. on Model Driven Engineering Languages and Systems: Companion Proceedings (MODELS-C)*, pages 94:1–94:5. ACM, 2020. https://doi.org/10.1145/3417990.3421446.
27. Hao Feng, Cláudio Gomes, Casper Thule, Kenneth Lausdahl, Alexandros Iosifidis, and Peter Gorm Larsen. Introduction to digital twin engineering. In *Proc. Annual Modeling and Simulation Conference (ANNSIM)*, pages 1–12. IEEE, 2021. https://doi.org/10.23919/ANNSIM52504.2021.9552135.
28. Jingxi Zhang, Carsten Ellwein, Malte Heithoff, Judith Michael, and Andreas Wortmann. Digital twin and the asset administration shell: An analysis of the three types of AASs and their feasibility for digital twin engineering. *Software and Systems Modeling*, 24: 771–793, 2025. https://doi.org/10.1007/s10270-024-01255-0.
29. Joost Mertens, Stefan Klikovits, Francis Bordeleau, Joachim Denil, and Øystein Haugen. Continuous evolution of digital twins using the DarTwin notation. *Software and Systems Modeling*, 24 (5): 1405–1426, 2025. https://doi.org/10.1007/s10270-024-01216-7.
30. Cláudio Gomes, Casper Thule, David Broman, Peter Gorm Larsen, and Hans Vangheluwe. Co-simulation: A survey. *ACM Computing Surveys*, 51 (3): 49:1–49:33, 2018. https://doi.org/10.1145/3179993.
31. Man Zhang, Shaukat Ali, Tao Yue, Roland Norgren, and Oscar Okariz. Uncertainty-wise cyber-physical system test modeling. *Software and Systems Modeling*, 18 (2): 1379–1418, 2019. https://doi.org/10.1007/s10270-017-0609-6.
32. Julien Deantoni, Paula Muñoz, Cláudio Gomes, Clark Verbrugge, Rakshit Mittal, Robert Heinrich, Stijn Bellis, and Antonio Vallecillo. Quantifying and combining uncertainty for improving the behavior of digital twin systems. *at – Automatisierungstechnik*, 73 (2): 81–99, 2025. https://doi.org/10.1515/auto-2024-0036.
33. Philipp Gritsch, Deniz Pierer, Luca Berardinelli, Michael Felderer, and Sashko Ristov. Twin2Clouds: Cost-aware digital twin engineering and deployment across federated clouds. In *2025 ACM/IEEE 28th International Conference on Model Driven Engineering Languages and Systems Companion (MODELS-C)*, pages 264–275. IEEE, 2025. https://doi.org/10.1109/MODELS-C68889.2025.00045.
34. Kérian Fiter, Louis Malassigné-Onfroy, and Bentley Oakes. DTInsight: A tool for explicit, interactive, and continuous digital twin reporting. In *2025 ACM/IEEE 28th International Conference on Model Driven Engineering Languages and Systems Companion (MODELS-C)*, pages 139–143. IEEE, 2025. https://doi.org/10.1109/MODELS-C68889.2025.00030.
35. Cláudio Gomes, Thomas Wright, Peter Gorm Larsen, Lukas Esterle, Philipp Zech, Ana Cavalcanti, James Woodcock, Bentley Oakes, and Hans Vangheluwe. BRIC-DT: Building reliable interfaces for composable digital twins. In *Proceedings of the ACM/IEEE 29th International Conference on Model Driven Engineering Languages and Systems Companion (MODELS Companion '26)*, pages 480–484. ACM, 2026. https://doi.org/10.1145/3837062.3839083.
36. Krzysztof Czarnecki, J. Nathan Foster, Zhenjiang Hu, Ralf Lämmel, Andy Schürr, and James F. Terwilliger. Bidirectional transformations: A cross-discipline perspective. In *Theory and Practice of Model Transformations (ICMT 2009)*, volume 5563 of *LNCS*, pages 260–283. Springer, 2009. https://doi.org/10.1007/978-3-642-02408-5_19.
37. Perdita Stevens. Bidirectional model transformations in QVT: semantic issues and open questions. *Software and Systems Modeling*, 9 (1): 7–20, 2010. https://doi.org/10.1007/s10270-008-0109-9.
38. Gordon Blair, Nelly Bencomo, and Robert B. France. Models@run.time. *IEEE Computer*, 42 (10): 22–27, 2009. https://doi.org/10.1109/MC.2009.326.
39. Nelly Bencomo, Sebastian Götz, and Hui Song. Models@run.time: a guided tour of the state of the art and research challenges. *Software and Systems Modeling*, 18 (5): 3049–3082, 2019. https://doi.org/10.1007/s10270-018-00712-x.
40. Katerina Goseva-Popstojanova and Kishor S. Trivedi. Architecture-based approach to reliability assessment of software systems. *Performance Evaluation*, 45 (2–3): 179–204, 2001. https://doi.org/10.1016/S0166-5316(01)00034-7.
41. Julien Delange and Peter Feiler. Architecture fault modeling with the AADL Error-Model Annex. In *Proc. 40th EUROMICRO Conf. on Software Engineering and Advanced Applications (SEAA)*, pages 361–368, 2014. https://doi.org/10.1109/SEAA.2014.20.
42. Object Management Group. UML profile for MARTE: Modeling and analysis of real-time embedded systems, version 1.2. Technical Report formal/19-04-01, Object Management Group, 2019.
43. Steffen Becker, Heiko Koziolek, and Ralf Reussner. The Palladio component model for model-driven performance prediction. *Journal of Systems and Software*, 82 (1): 3–22, 2009. https://doi.org/10.1016/j.jss.2008.03.066.
44. Christopher S. Timperley, Tobias Dürschmid, Bradley Schmerl, David Garlan, and Claire Le Goues. ROSDiscover: Statically detecting run-time architecture misconfigurations in robotics systems. In *2022 IEEE 19th International Conference on Software Architecture (ICSA)*, pages 112–123, 2022. https://doi.org/10.1109/ICSA53651.2022.00019.
45. André Santos, Alcino Cunha, and Nuno Macedo. The high-assurance ROS framework. In *Proc. IEEE/ACM 3rd Int. Workshop on Robotics Software Engineering (RoSE)*, pages 37–40. IEEE, 2021. https://doi.org/10.1109/RoSE52553.2021.00013.
46. Christoph Rathfelder, Benjamin Klatt, Kai Sachs, and Samuel Kounev. Modeling event-based communication in component-based software architectures for performance predictions. *Software and Systems Modeling*, 13 (4): 1291–1317, 2014. https://doi.org/10.1007/s10270-013-0316-x.
47. Yuya Maruyama, Shinpei Kato, and Takuya Azumi. Exploring the performance of ROS2. In *Proc. 13th Int. Conf. on Embedded Software (EMSOFT)*, pages 5:1–5:10. ACM, 2016. https://doi.org/10.1145/2968478.2968502.
48. Tobias Kronauer, Joshwa Pohlmann, Maximilian Matthé, Till Smejkal, and Gerhard P. Fettweis. Latency analysis of ROS2 multi-node systems. In *Proc. IEEE Int. Conf. on Multisensor Fusion and Integration for Intelligent Systems (MFI)*, pages 1–7. IEEE, 2021. https://doi.org/10.1109/MFI52462.2021.9591166.
49. Daniel Casini, Tobias Blaß, Ingo Lütkebohle, and Björn B. Brandenburg. Response-time analysis of ROS 2 processing chains under reservation-based scheduling. In *Proc. 31st Euromicro Conf. on Real-Time Systems (ECRTS)*, volume 133 of *LIPIcs*, pages 6:1–6:23, 2019. https://doi.org/10.4230/LIPIcs.ECRTS.2019.6.
50. Harun Teper, Mario Günzel, Niklas Ueter, Georg von der Brüggen, and Jian-Jia Chen. End-to-end timing analysis in ROS2. In *Proc. IEEE Real-Time Systems Symposium (RTSS)*, pages 53–65. IEEE, 2022. https://doi.org/10.1109/RTSS55097.2022.00015.
51. Jürgen Walter, Christian Stier, Heiko Koziolek, and Samuel Kounev. An expandable extraction framework for architectural performance models. In *Companion Proc. 8th ACM/SPEC International Conference on Performance Engineering (ICPE)*, pages 165–170. ACM, 2017. https://doi.org/10.1145/3053600.3053634.
52. Manar Mazkatli, Martin Armbruster, David Monschein, Robert Heinrich, and Anne Koziolek. Continuous integration of architectural performance models with parametric dependencies – the CIPM approach. *Automated Software Engineering*, 32 (2): 54, 2025. https://doi.org/10.1007/s10515-025-00521-9.
53. Bob Lantz, Brandon Heller, and Nick McKeown. A network in a laptop: rapid prototyping for software-defined networks. In *Proc. 9th ACM SIGCOMM Workshop on Hot Topics in Networks (HotNets-IX)*, pages 19:1–19:6. ACM, 2010. https://doi.org/10.1145/1868447.1868466.
54. Manuel Peuster, Holger Karl, and Steven van Rossem. MeDICINE: Rapid prototyping of production-ready network services in multi-PoP environments. In *Proc. IEEE Conference on Network Function Virtualization and Software Defined Networks (NFV-SDN)*, pages 148–153. IEEE, 2016. https://doi.org/10.1109/NFV-SDN.2016.7919490.
55. Ali Basiri, Niosha Behnam, Ruud de Rooij, Lorin Hochstein, Luke Kosewski, Justin Reynolds, and Casey Rosenthal. Chaos engineering. *IEEE Software*, 33 (3): 35–41, 2016. https://doi.org/10.1109/MS.2016.60.
56. Christopher S. Meiklejohn, Andrea Estrada, Yiwen Song, Heather Miller, and Rohan Padhye. Service-level fault injection testing. In *Proc. ACM Symposium on Cloud Computing (SoCC)*, pages 388–402. ACM, 2021. https://doi.org/10.1145/3472883.3487005.
57. Paula Muñoz, Manuel Wimmer, Javier Troya, and Antonio Vallecillo. Measuring the fidelity of a physical and a digital twin using trace alignments. *IEEE Transactions on Software Engineering*, 50 (12): 3122–3145, 2024. https://doi.org/10.1109/TSE.2024.3462978.
58. Robert G. Sargent. Verification and validation of simulation models. *Journal of Simulation*, 7 (1): 12–24, 2013. https://doi.org/10.1057/jos.2012.20.
59. Jack P. C. Kleijnen. *Design and Analysis of Simulation Experiments*. Springer, 2nd edition, 2015. https://doi.org/10.1007/978-3-319-18087-8.
60. Marc C. Kennedy and Anthony O'Hagan. Bayesian calibration of computer models. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 63 (3): 425–464, 2001. https://doi.org/10.1111/1467-9868.00294.
61. Beno\^it Combemale, Steffen Zschaler, Jean-Michel Bruel, Christopher Burr, Adelaide De Vecchi, Aidan Dures, Sophie Ebersold, Rym M'Hallah, Pascale Vicat-Blanc, and Bofan Zhang. A dual-lens conceptual framework for digital twin V&V. In *Proceedings of the ACM/IEEE 29th International Conference on Model Driven Engineering Languages and Systems Companion (MODELS Companion '26)*, pages 460–464. ACM, 2026. https://doi.org/10.1145/3837062.3839091.
62. Corentin Friedrich, Andrés Lombana, Jérôme Fasquel, Charlie Schlick, Nora Bennani, and Mouhcine Mendil. CoFMPy: A python framework for rapid prototyping of FMI-based digital twins. In *2025 ACM/IEEE 28th International Conference on Model Driven Engineering Languages and Systems Companion (MODELS-C)*. IEEE, 2025. https://doi.org/10.1109/MODELS-C68889.2025.00027.
63. Team SimPy. Simpy: Discrete event simulation for Python [software]. Version 4.1.1, https://pypi.org/project/simpy/4.1.1/ (accessed 9 September 2026), 2023.
