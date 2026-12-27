# Independence-Aware Fidelity Assessment of Digital Twin Prototypes: A Model-Driven Approach for Publish–Subscribe Systems

---

**Authors:** Ibrahim Onuralp Yigit and Feza Buzluca  
**Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins*  
*KaTeX-safe Markdown mirror generated directly from `latex/sections/*.tex` (28-page manuscript, 5 figures, 10 tables, 63 references).*

## Abstract

Before a publish–subscribe system is deployed, a digital twin prototype (DTP) can often be compared only with an executable counterpart generated from the same architecture model. Agreement may then reflect shared assumptions rather than fidelity. This paper presents an independence-aware method that separates the two. It classifies each counterpart mechanism as independent of the model, shared with it, or stubbed. It accepts only agreement on independent mechanisms as fidelity evidence, and checks simulator results against closed-form baselines. In the supporting toolchain, one graph model yields the simulators and containerised counterparts on Data Distribution Service (DDS) or Message Queuing Telemetry Transport (MQTT) middleware, whose traces calibrate the simulator. Applying the method changed our conclusions. Closed-form baselines predicted crashes about as well as the simulator. The calibrated simulator reproduced tail latency within 35% on 7 of 8 DDS topologies, but so did a formula that uses only service times. We therefore count neither result as fidelity evidence. For median latency, the simulator beat this formula on all 8 topologies but met the 25% tolerance on only four. On MQTT, there was limited evidence for tail latency. Both tests were post hoc. In a blinded study of 124 container runs, neither proposed timing improvement was confirmed: modelling shared CPUs increased tail-latency error, and broker calibration gave no reliable gain. A separate drift detector raised no false alarms on 12 topologies and detected all 12 tested slowdowns. Comparing a twin with its own generated counterpart can thus overstate fidelity unless independence is checked first.

**Keywords:** Digital twin engineering; Model-driven engineering; Multi-view modelling; Publish–subscribe middleware; Fidelity assessment; Calibration

## Introduction

Suppose that a simulator predicts which components stop when a host fails, and that a containerised copy of the system confirms the prediction. This looks like evidence that the simulator is faithful. If both were generated from the same deployment plan, however, they would agree on component placement whether or not the simulator captures runtime behaviour. The agreement is built in.

This situation is typical before deployment. Mission-critical systems in air traffic management (ATM), autonomous driving and industrial control rely on publish–subscribe middleware such as OMG DDS [1], ROS 2 [2], Kafka [3] and MQTT [4]. Decoupling producers from consumers eases system evolution [5], but it also hides failure cascades that surface only at runtime. Teams rarely maintain a full staging environment for every change [6], so architectural risk is often judged without executable evidence.

Digital twins address this gap by pairing a virtual model with a physical counterpart [7, 8]. Mapping studies report three recurring weaknesses: twin engineering remains ad hoc [9, 10], synchronisation between model and system is rarely formalised [11, 12], and fidelity claims are seldom bounded [13, 14]. This paper addresses the third weakness.

**The problem: agreement by shared construction.** Before deployment, a digital twin prototype (DTP) has no physical system to be compared with. An executable counterpart can be generated from the same architecture model, but their agreement may then merely reflect shared assumptions. We call this *agreement by shared construction* and distinguish it from *fidelity evidence*, that is, agreement on behaviour that the model does not prescribe, such as middleware delivery and operating-system scheduling. The distinction matters for model-driven engineering in particular, because generators make it easy to derive both sides of a comparison from one model.

**Scope.** We assess a pre-deployment architectural DTP against a generated, containerised counterpart that takes the physical role. We do not claim a deployed digital twin instance (DTI) [7, 15]. The counterpart runs on real middleware (Cyclone DDS and Eclipse Mosquitto) and a real operating system. This setup does not validate production business logic or wide-area network behaviour.

**Contributions.** The paper makes three contributions, all implemented in the open-source Software-as-a-Graph (SaG ) framework [16]. C3 is the central one; C1 and C2 provide the basis on which it is built and evaluated.

- **C1: Unified model-based engineering of architectural DTPs (§3).** One typed graph metamodel with well-formedness rules provides both the structural view used for simulation and the derived dependency view used for analysis. New here, compared with our earlier work [17, 18], are network devices, the well-formedness rules and dependency Rule 7.
- **C2: Model-to-System generation and System-to-Model calibration (§4).** The same model is compiled into executable DDS or MQTT counterparts. Simulator parameters are estimated from their traces, with explicit abstention when they are not identifiable. A drift detector compares new runs with nominal ones.
- **C3: Independence-aware fidelity assessment (§5).** The method classifies mechanisms as independent, shared or stubbed, accepts only agreement on independent mechanisms as fidelity evidence, and tests simulator results against closed-form baselines.

**Main findings.** We applied the method in a blinded study of 124 container runs, together with earlier crash experiments and exploratory tests.

- **Crashes:** closed-form baselines predicted them about as well as the simulator did, so crash agreement is not fidelity evidence here.
- **Tail latency:** on DDS, the calibrated simulator came within 35% on 7 of 8 topologies, but a formula that uses only service times did so as well. This is not fidelity evidence either. On MQTT, the simulator beat a similar formula. We count this as limited evidence, for the 7 of 8 topologies within the tolerance.
- **Median latency:** on DDS, the simulator beat that formula on all 8 topologies, but came within 25% on only 4. We count it as fidelity evidence only for those four. All latency baselines are post hoc.
- **Proposed improvements:** neither shared CPU pools on DDS nor broker calibration on MQTT was confirmed.
- **Monitoring:** the drift detector raised no false alarm on 12 topologies and detected all 12 tested slowdowns. This does not concern simulator fidelity.

**Relation to our other work.** A conference paper introduced the basic publish–subscribe graph and its first dependency rule [17]. A companion manuscript, under review at the Journal of Systems and Software, asks when graph learning ranks critical components better than simple formulas, and uses our simulators as given reference labels [18]. Here, the simulator itself is under test. The two manuscripts share background, which we restate only as far as needed: the graph model and its two views, dependency Rules 1–6, the topic weights, basic versions of three simulators, the publisher baseline $\mathbf{R}$, and models from the same corpus. No experimental result is reported in both, and no learned model is used here.

**Research questions and structure.** Section 7 answers four questions:

- **RQ1:** Are the generated twin artefacts consistent with the architecture model and with each other, as far as automated tests can check?
- **RQ2:** Which simulator parameters can be recovered from traces, and how accurately is drift detected?
- **RQ3:** Where does the simulator agree with, or diverge from, independent middleware and operating-system behaviour, and which agreement is explained by shared construction?
- **RQ4:** What do the twin services and the counterpart cost to run?

Section 2 reviews related work. Sections 3, 4 and 5 present C1, C2 and C3. Section 6 describes the study design. Section 8 discusses implications and threats to validity, and Section 9 concludes. Detailed tables, study protocols and reproduction commands are in Online Resource 1 (Tables S1–S32) and [16].

## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] separate digital twins into three forms: the pre-deployment *prototype* (DTP), the deployed *instance* (DTI) and the *aggregate* (DTA). Along a complementary integration axis, Kritzinger et al. [19] distinguish a *digital model* (manual exchange), a *digital shadow* (automated observation) and a *digital twin* (automated actuation). In these terms, our implementation is a *batch digital shadow* of an emulated counterpart. Traces flow automatically from the counterpart to the simulator, but they are processed after each run, and live actuation is not implemented. Across these taxonomies, Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [15] converge on two requirements: a twin needs an independent counterpart and explicitly bounded fidelity. Pre-deployment twins are already established in manufacturing, where virtual commissioning validates real control software against a simulated plant before physical installation [20]. Our setting inverts these roles: we run real middleware and operating-system mechanisms with stubbed application logic to measure the limits of the simulator itself.

Model-driven engineering (MDE) coordinates heterogeneous artefacts through metamodels and transformations [21]. Surveys of MDE for digital twins highlight four persistent challenges: multi-view consistency, formalised synchronisation, uncertainty handling and quantified fidelity [9–12, 22, 23]. Existing work falls into three groups:

- *Twin synthesis and evolution* generates or evolves twins of deployed cyber-physical systems, for example with MontiArc and UML/P [24, 25], TwinOps [26], the incubator study [27], Asset Administration Shells (AAS) [28] or DarTwin [29].
- *Co-simulation and uncertainty modelling* couple several simulators [30] or represent uncertainty explicitly [31, 32].
- *Twin operation* covers cost-aware deployment [33], continuous reporting [34] and composable interfaces [35].

Our two transformations are not a symmetric bidirectional transformation [36, 37]: calibration only fits simulator parameters and never changes the model (§4).

*Gap.* These approaches generally assume a deployed system. Before deployment, the counterpart must itself be generated, and the question becomes what agreement with such a counterpart proves.

### Architectural dependability, DDS/ROS 2 timing and calibration

Unlike *models@run.time* approaches designed for online adaptation [38, 39], SaG targets offline architectural verification and batch calibration. Classical dependability and performance notations span architecture-based reliability prediction [40], AADL Error Model Annex v2 (EMV2) [41], UML MARTE [42], Palladio [43] and static ROS extractors such as ROSDiscover [44] and HAROS [45]. Closest to our domain, Rathfelder et al. [46] extend Palladio for event-based publish–subscribe performance prediction, though without compiling a middleware counterpart or validating live faults.

Empirical timing studies of ROS 2 and OMG DDS [1, 2] trace end-to-end latency to executor scheduling, WaitSet polling, serialisation and transport overhead. These studies range from QoS benchmarks [47, 48] to analytical response-time bounds on fixed chains [49, 50]. Our discrete-event simulator ($I_{\mathrm{dyn}}$) instead models delivery loss, cascades and latency for the full topology. Our experiments examine where it diverges from real transport, rediscovery and retransmission (§7.4). On calibration, Walter et al. [51] extract performance models from operational logs and Continuous Integration of Performance Models (CIPM) [52] updates Palladio models from production traces.

*Gap.* These approaches predict or calibrate performance, but they do not generate a middleware counterpart from the same model. Generating it raises two further questions: when calibration should abstain (§4.2), and how to avoid circular fidelity claims (§5).

### Emulation, fault injection and simulation fidelity

Container testbeds such as Mininet [53] and Containernet [54] emulate networks on a single host, while chaos engineering [55] and Filibuster [56] inject faults into running services. Our compiler combines the two by generating containers and timed fault actions from one typed graph.

For fidelity assessment, Muñoz et al. [57] measure physical–digital similarity through behavioural trace alignments. Drawing on simulation verification and validation [58, 59], we classify mechanisms as independent or shared before comparison and test simulator results against closed-form baselines. We report remaining divergence descriptively rather than fitting a Bayesian discrepancy model [60]. combemale2026duallens [61] similarly separate verification of the twin as software (our RQ1) from validation of how faithfully it represents its counterpart (our RQ3).

*Gap.* Trace alignment shows how closely two traces agree. It does not show whether the agreement was built in, which is the question this paper asks. Table 1 positions our work against representative approaches. We chose its criteria from the needs of a pre-deployment DTP, so they favour our setting. The last column shows the main capability that our work lacks.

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

*<sup>a</sup>No identifiability bounds. <sup>b</sup>Unsupported faults logged as caveats. <sup>c</sup>Single-host emulation (DDS + MQTT) + three standalone applications. <sup>d</sup>Production multi-host DTI integration designed only (§8.3).*

## Metamodel and Twin Architecture

This section presents **C1**. The idea is simple: one architecture model $\mathcal{G}$ is the only source for every other artefact (Fig. 1). The design follows requirements from publish–subscribe dependability [5, 46] and from MDE for digital twins [10–12]. It enforces five invariants:

1. One well-formed model feeds all views, simulators and generated artefacts.
2. Failure simulators read only raw structural relations ($G_{\mathrm{struct}}$). Derived dependencies ($G_{\mathrm{an}}$) serve analysis only and are checked for agreement across implementations.
3. $\mathcal{G}$ compiles deterministically into a containerised counterpart, and one fault vocabulary drives both sides.
4. Calibration abstains whenever traces lack identifying signal.
5. Fidelity reports are advisory and never change $\mathcal{G}$ silently.

**Running example.** We use a small robotics pipeline throughout the paper. It has four services on four hosts. The `sensor` publishes `lidar_scan` (10 Hz) and `imu_data` (20 Hz). The `perception` service reads both and publishes `object_tracks` (10 Hz). The `planner` reads `object_tracks` and `imu_data` and publishes `control_cmd` (10 Hz). The `monitor` reads `object_tracks` and `control_cmd`. In the model, each service is an `Application` that runs on a `Node` and exchanges messages through `Topic` vertices. From these raw relations, the twin derives dependencies, simulates faults and generates runnable DDS containers.

![Figure 1](figures/fig1_architecture.png)

**Figure 1.** Artefacts and transformations of the architectural digital twin prototype. Left: emulated counterpart (dashed); right: virtual side. Double border: single model; thick border: services. Calibration and fidelity comparison involve only $I_{\mathrm{dyn}}$

### Multi-view metamodel, well-formedness and derivation rules

An architecture model is a graph whose vertices are software and infrastructure elements and whose edges are the relations between them. Both carry types, attributes and weights.

> **Definition 1 (Architecture model).** An architecture model is a typed attributed graph $\mathcal{G} = (V, E, \tau_V, \tau_E, \alpha_V, \alpha_E, w_V, w_E)$ with vertex types $\tau_V : V \to \mathcal{T}_V = \{\mathsf{Application}, \mathsf{Library}, \mathsf{Topic}, \mathsf{Broker}, \mathsf{Node}, \mathsf{NetworkDevice}\}$; edges $E \subseteq V \times V \times \mathcal{T}_E$ partitioned into raw structural edges $E_s$ over $\mathcal{T}_s = \{\text{PUBLISHES\_TO}, \text{SUBSCRIBES\_TO}, \text{ROUTES}, \text{RUNS\_ON}, \text{CONNECTS\_TO}, \text{USES}\}$ and derived `depends_on` edges $E_d$; typed attribute maps $\alpha_V, \alpha_E$ (QoS, rates, host capacities, trigger policies and code metrics; Online Resource 1, Table S1); and normalised criticality weights $w_V, w_E \in [w_{\min}, 1]$ ($w_{\min} = 0.01$) keeping products and harmonic means well defined.

Figure 2 depicts the abstract syntax of $\mathcal{G}$. Both graph loaders check three well-formedness predicates on $G_{\mathrm{struct}} = (V, E_s)$ at import time:

- **WF1 (Structural typing):** Every vertex lies in $\mathcal{T}_V$, and every structural edge $(u, v, \tau) \in E_s$ carries $\tau \in \mathcal{T}_s$ (rejecting unknown labels and stray `depends_on` arcs) with endpoints matching $(\tau_V(u), \tau_V(v)) \in \mathrm{Sig}(\tau)$ in Fig. 2.
- **WF2 (Identity):** Every vertex has a non-empty identifier ($\mathrm{id}(v) \ne \varepsilon$), and every edge endpoint resolves to $V$.
- **WF3 (Static semantics):** The library graph $(V, E_{\text{USES}})$ is acyclic, every trigger policy parses under $\{\text{periodic}, \text{any\_of}, \text{all\_of}, \text{k\_of\_n:}K\}$ ($K \ge 1$), and every topic $t$ satisfies $\mathrm{freq}(t) \ge 0$ and $\mathrm{deadline}(t) \ge 0$.

Hosting multiplicities are intentional: `Library` vertices have no `runs_on` edge, placing an `Application` or `Broker` on $k > 1$ hosts models active/warm-standby replication (lowest host ID active), and unhosted applications receive a logical host during plan resolution.

**Lightweight executable MDE realisation.** We implement $\mathcal{G}$, WF1–WF3 and all transformations in Python and JSON rather than on Eclipse/EMF tooling, similar to CoFMPy [62]. All steps then share one runtime. The usual MDE concepts still apply: WF1–WF3 play the role of OCL invariants, Rules 1–7 form a declarative model-to-model transformation, and the generation of counterparts (M2S) is a model-to-text transformation. The price is the loss of EMF's graphical editors and OCL provers. We compensate in part by publishing the abstract syntax (Fig. 2, Table S1) and by testing the transformations automatically (RQ1).

![Figure 2](figures/fig2_metamodel.png)

**Figure 2.** Abstract syntax of $\mathcal{G}$. Solid boxes: concrete types; dashed boxes: abstract groupings for WF1; arrows: structural edges in $E_s$ with many-to-many (`*') multiplicities (`connects_to` undirected). Elements carry weights in $[w_{\min}, 1]$

**Criticality weights and derivation rules.** Weights express how critical a dependency is, not how likely it is to fail. The weight $w(t)$ of a topic combines its QoS settings, payload size and rate, and its publish, subscribe and route edges inherit it. The formula and a sensitivity check are in Online Resource 1 (§S1). The weights matter only for the analysis view and the graph simulators. The assessment of $I_{\mathrm{dyn}}$ does not use them.

Seven graph-pattern rules derive `depends_on` edges from $G_{\mathrm{struct}}$ (Table 2). The resulting analysis view $G_{\mathrm{an}}(\ell)$ covers one layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$ at a time. In the running example, Rule 1 derives that the `planner` depends on `perception`, because it reads a topic that `perception` publishes. The rules combine weights in different ways:

- Rules 1 and 2 combine parallel topics with noisy-OR and follow at most three `uses` hops ($U^{\le 3}$).
- Rules 3, 4 and 7 lift dependencies to hosts and to network devices that separate two hosts, and keep the maximum weight.
- Rule 5 uses the harmonic mean, which damps the coupling to low-criticality libraries.
- Rule 6 links brokers on the same host in both directions, because they share its fate.

The application-level form of Rule 1 was introduced in Yigit & Buzluca [17]. Rules 1–6 and the topic weights are also described in our companion manuscript [18]. Rule 7 is new here.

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

The twin supports four engineering tasks: what-if analysis of failures and changes, checking component placement against host crashes, advisory change gating in continuous integration, and hybrid verification. The last (`hybrid-verify`) calibrates $I_{\mathrm{dyn}}$, screens all candidate faults in simulation, and tests a shortlist on Docker.

Four simulators read the raw relations $G_{\mathrm{struct}}$. Three are fast graph simulators: $I^*$ propagates failures along publish–subscribe paths, $I_{\mathrm{comp}}$ adds the physical, network and library layers, and $I_M$ estimates how far a change ripples through dependencies. The fourth, $I_{\mathrm{dyn}}$, is a discrete-event queue-flow simulator built on SimPy [63]. It models publication schedules, broker stations, host CPU pools, bounded queues, DDS QoS and timed faults (Online Resource 1, §S1). Because only $I_{\mathrm{dyn}}$ emits message-level traces, the fidelity assessment concerns $I_{\mathrm{dyn}}$. The graph simulators appear only in one crash-ranking comparison (§7.5). Basic versions of $I^*$, $I_{\mathrm{comp}}$ and $I_{\mathrm{dyn}}$ are also used in [18]; the broker stations, host CPU pools, reactive triggers, timed faults and traces of $I_{\mathrm{dyn}}$ are specific to this paper.

**Measuring the impact of a fault.** The impact of a fault is the drop in the fraction of expected messages that surviving readers receive on time. For a fault $v$ injected at time $t_f$, after warm-up $t_w$ and with horizon $T$:

$$
I_{\mathrm{dyn}}(v) = \frac{D_{\mathrm{pre}}}{E_{\mathrm{pre}}} - \frac{D_{\mathrm{post}}}{E_{\mathrm{post}}}. \tag{1}
$$

Here, $D$ counts deliveries within their deadline and $E$ counts expected deliveries, before the fault ($[t_w, t_f)$) and after it ($[t_f, T]$). Messages that a failed publisher would have sent still count as expected.

**Two closed-form baselines.** Some crash effects follow from the deployment plan $\mathcal{P}$ alone and need no simulation. Two formulas capture them. The first, $\mathbf{R}(a)$, is the message rate that readers lose when publisher $a$ stops. It is the rate-weighted reference of [18], without self-subscriptions:

$$
\mathbf{R}(a) = \sum_{t \in \mathrm{pub}(a)} \frac{r_t}{|\mathrm{pub}(t)|}\,|\mathrm{sub}(t)\setminus\{a\}|, \tag{2}
$$

where $r_t$ is the rate of topic $t$, and $\mathrm{pub}(\cdot)$ and $\mathrm{sub}(\cdot)$ are its publishers and subscribers. The second, $\mathbf{R}_{\mathrm{infra}}(x)$, is the share of deliveries lost when a host or broker $x$ crashes and takes down the set of components $F(x)$:

$$
\begin{aligned}
\mathbf{R}_{\mathrm{infra}}(x) &= \frac{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)| \cdot \ell_t(F(x))}{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)|}, \\
  \ell_t(F) &= \begin{cases} 1 & \text{if } \mathrm{routers}(t)\neq\emptyset \wedge \mathrm{routers}(t)\subseteq F, \\ |\mathrm{pub}(t)\cap F|/|\mathrm{pub}(t)| & \text{otherwise.} \end{cases}
\end{aligned} \tag{3}
$$

The loss share $\ell_t$ is 1 when all brokers that route topic $t$ have failed. Otherwise, it is the fraction of the topic's publishers that have failed. The publishers in $F(x)$ form the predicted stall set.

**Worked example.** Suppose that the `perception` host crashes. The topic `object_tracks` loses its only publisher, so its two readers lose $10 \times 2 = 20$ messages per second. The surviving readers expect 50 messages per second: 20 on `object_tracks`, 20 on `imu_data` and 10 on `control_cmd`. Hence $\mathbf{R}_{\mathrm{infra}} = 20/50 = 0.40$. The observed impact was 0.498 (Table S30). The difference is a cascade. The `planner` needs all of its inputs, so it falls silent too, and no message on `control_cmd` is expected any more. A baseline that also applies these declared trigger policies gives $20/40 = 0.50$.

## Model-to-System Generation and System-to-Model Calibration

This section presents **C2**, two transformations that connect the model to a running counterpart. *Model to system* (M2S) compiles $\mathcal{G}$ into containers. *System to model* (S2M) estimates a parameter profile $\hat\theta$ for $I_{\mathrm{dyn}}$ from observed traces and never modifies $\mathcal{G}$. Because the two directions do not form a bidirectional lens, we claim no round-trip laws. Instead, we test four properties of M2S and state when S2M must abstain.

### Model to system (M2S): generating dual-middleware counterparts

M2S takes a well-formed model $\mathcal{G}$, a fault list $\mathcal{F}$ and a transport mode. The mode is `dds`, `mqtt` or `auto`, which selects MQTT when the model has `Broker` vertices and peer-to-peer DDS otherwise. M2S deterministically produces three artefacts, $\mathcal{M}: (\mathcal{G}, \mathcal{F}) \mapsto (\mathcal{P}, \mathcal{C}, \mathcal{A})$:

- a resolved deployment plan $\mathcal{P}$ (`deployment.json`);
- a Docker bundle $\mathcal{C}$ with one container per modelled host on a shared bridge; and
- timed fault actions $\mathcal{A}$, with machine-readable caveats for features that the middleware cannot reproduce (Table 3; Online Resource 1, Tables S2–S3).

Compilation runs in three stages:

1. **Plan resolution:** Topic rates, QoS settings, broker routes, replica roles, trigger policies and mean service times (sized to target utilisation $u = 0.65$) are computed once into $\mathcal{P}$, using the simulators' own resolution functions. These values are therefore shared by both sides (§5).
2. **Middleware lowering:** The plan is realised on one of two stacks. With *DDS* (Cyclone DDS 11.0.1), brokerless models become peer-to-peer participants. If a model declares `Broker` vertices, M2S emulates them with relay workers (`BrokerRelay`) that sleep for the planned broker service time. This emulated mode is not used in the confirmatory study. With *MQTT* (Eclipse Mosquitto 2.0.21, MQTT 5.0), each modelled broker runs as one unmodified `mosquitto` daemon on port $1883 + i$, and clients use `paho-mqtt` 2.1.0. DDS features without an MQTT equivalent are reported as caveats. On both stacks, an application placed on several hosts runs one active replica (lowest host ID) and warm standbys with a 1 s lease. Timing stubs replace the application logic. They either sleep or burn CPU time with SHA-256 hashing, under Docker CPU limits that match `cpu_cores`.
3. **Packaging and chaos compilation:** M2S builds separate DDS and MQTT Docker images and compiles $\mathcal{F}$ into timed fault actions. Containers, middleware topics and trace attributes keep the element IDs of the model, which provides trace links by construction [11, 12].

**Table 3.** M2S mappings from $\mathcal{G}$ and `FaultSpec` to Cyclone DDS 11.0.1, Eclipse Mosquitto 2.0.21 (MQTT 5.0) and Docker chaos actions (Online Resource 1, Tables S2–S3, S26)

| Layer | Model / Fault Construct | Counterpart Realisation |
| --- | --- | --- |
| DDS QoS | `reliability`, `durability`, `history_depth`, `deadline`, `priority`, liveliness | `Reliable` (100 ms max blocking) / `BestEffort`; `Volatile`–`Persistent`; `KeepLast`($d$); `Deadline`; `TransportPriority` (0–3); `Liveliness.Automatic`(1 s) |
| MQTT QoS | `reliability`, `durability`, `deadline`, liveliness | QoS 1 / QoS 0; `retain` (latest 1 sample); `MessageExpiryInterval` ($\ge 1$ s); TCP keepalive ($\ge 2$ s); `priority` and `KeepLast` enforced locally + logged as caveats |
| Topology | Broker, replica, workload mode | Peer-to-peer DDS or emulated `BrokerRelay`; one native `mosquitto` daemon per broker; warm-standby replicas; stubs that sleep or burn CPU time |
| Faults | Host, application, broker and network faults | `docker kill`/`start`/`pause`; polled control files (0.1 s); `tc` ingress drops between disconnected hosts |
| Caveats | Unsupported faults and QoS gaps | Logged as machine-readable `caveats`, never skipped silently |

**Correctness properties.** Forty-four automated tests (34 DDS, 10 MQTT; Table S6) check four properties:

- **P1, plan preservation:** resolved topics, routes, residents and replicas match the simulator's resolution on both stacks.
- **P2, QoS and caveat mapping:** the generated settings match Table 3.
- **P3, fault compilation:** supported faults target the same elements as in the model, and unsupported ones produce caveats.
- **P4, in-process parity:** without Docker, the stub runtime reproduces the simulator's stall sets and DDS status counters.

### System to model (S2M): calibration and identifiability

$I_{\mathrm{dyn}}$ and both counterparts write the same OpenTelemetry-shaped JSONL trace format (Online Resource 1, §S3), so one parser serves both sides. From traces after warm-up, S2M fits the parameters in Table 4. The guiding rule is that a parameter without a signature in the trace is not guessed: S2M abstains and keeps the planned value.

**Table 4.** Parameters that S2M estimates, the signal each one needs, and when S2M abstains (thresholds: Online Resource 1, §S3)

| Parameter | Signal used | Abstains when |
| --- | --- | --- |
| Publication rate | Publish events, after removing silent periods | No publish events |
| Service time (mean, CV) of applications | Delivery and deadline-miss events | Too few samples |
| Service time of instrumented brokers | Forward events | No forward events, as with unmodified brokers |
| Arrival burstiness (Poisson or two-state MMPP) | Gaps between messages | The stream is periodic |
| Trigger policy (periodic, any-of, all-of, $k$-of-$n$) | Input outages that discriminate between policies | The trace is fault-free |
| Recovery lag after a partition | Resumed streams after a healed partition | No partition occurred |
| Staleness windows | None | Always |

**Optional estimate for unmodified brokers.** An unmodified broker does not report its internal service time. An optional estimator infers it from the mean transit time $\bar{W}_b$ that clients observe between publishing and receiving, before any subscriber queueing. It treats the broker as an M/M/1 queue with arrival rate $\lambda_b$ and solves for the service time:

$$
S_b = \min\!\left(\frac{\bar{W}_b}{1 + \lambda_b \bar{W}_b},\; \frac{0.80}{\lambda_b}\right). \tag{4}
$$

The cap keeps utilisation $\rho_b = \lambda_b S_b$ at or below 0.80, so that the simulated queue stays stable. Using $\bar{W}_b$ directly as the service time would make the queue unstable whenever $\lambda_b \bar{W}_b \ge 1$.

**When do simulator and trace agree?** We compare four steady-state metrics per topic or reader: topic rate, delivery rate, median latency (p50) and tail latency (p95). In words, a simulated trace is consistent with an observed one if at least 80% of the entities fall within tolerance on every metric and the overall share of missed deadlines is similar:

$$
\mathrm{Cons}(\theta, \tau; \varepsilon) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau; \varepsilon_m\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le \varepsilon_{\mathrm{miss}}. \tag{5}
$$

Here, $\sigma$ is the simulated trace, $\tau$ the observed one, and $s_m$ the fraction of shared entities whose relative error on metric $m$ is at most $\varepsilon_m$. The default tolerances are 5% (topic rate), 10% (delivery rate), 25% (p50), 35% (p95) and $\varepsilon_{\mathrm{miss}} = 0.05$ (Table S4). Calibration fits $\hat\theta$ on one trace and is always evaluated on a separate one.

### Drift detection

Drift detection asks a different question: has the running system changed? We compare two detectors:

- The *raw* detector compares new runs with the simulator. A constant transport offset alone can exceed the default latency tolerance. The tolerances are therefore widened to $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$, where $q_{0.85}$ is the 85th percentile of the errors in three nominal runs.
- The *nominal-relative* detector compares new runs with the per-entity median of three nominal observed runs. The simulator is not involved, so its constant offset plays no role. Tolerances stay at their defaults unless the variation between nominal runs requires more.

Equation (5) thus assesses the simulator, whereas the nominal-relative detector monitors the system and signals when S2M should recalibrate.

## Independence-Aware Fidelity Assessment

This section presents our main contribution (**C3**): a method for deciding how much of the agreement between a DTP and its generated counterpart counts as fidelity evidence. Because the counterpart is compiled from $\mathcal{G}$, treating every agreement as fidelity would be circular [58]. The method asks three questions, one per step (Fig. 3). Only agreement that passes all three counts.

![Figure 3](figures/fig3_decision.png)

**Figure 3.** The assessment method as a decision path for one compared quantity, such as crash impact or p95 latency. Only agreement that passes all three steps counts as fidelity evidence

### Step 1: classify mechanisms before comparing traces

Each counterpart mechanism is assigned to one of three classes (Table 5):

- *Independent:* the behaviour comes from real middleware or the operating system, and the model does not prescribe it.
- *Shared:* the simulator and the counterpart read the same value or rule from the deployment plan.
- *Stubbed:* the counterpart replaces the real mechanism with a placeholder.

Some quantities combine classes. Latency is the main case: scheduling and transport are independent, but service times come from the shared plan or from calibration. Agreement on such a quantity is only a candidate for fidelity evidence, and Step 3 decides.

**Table 5.** Classification of counterpart mechanisms (C3)

| Counterpart part | Class | What agreement means | Evaluated by |
| --- | --- | --- | --- |
| Middleware delivery, discovery, liveliness, forwarding and reconnection; Linux networking and CPU scheduling; elapsed time; process kills and network cuts | Independent | Candidate for fidelity evidence | C-H1, C-H2, partitions |
| Topic rates, service times, emulated DDS broker relays, queue bounds, failover rule, placement | Shared (same plan) | Agreement by shared construction | Crashes; parameter recovery |
| Trigger policies and handling of late messages | Shared (same configuration) | Agreement by shared construction | Cascades in the standalone applications |
| Application logic | Stubbed | Nothing: real business logic is not tested | Standalone applications, in part |
| End-to-end latency | Independent and shared | Candidate, subject to Step 3 | C-H1, C-H2, latency baseline |

### Step 2: compare one simulated and one observed trace

Each report compares an $I_{\mathrm{dyn}}$ trace with a counterpart trace in three dimensions:

1. **Steady state:** relative errors per topic or reader, checked against the tolerances of Eq. (5).
2. **Fault response:** the observed impact $I_{\mathrm{obs}}(v)$ applies Eq. (1) to counterpart traces. Rankings are compared with Spearman's $\rho$ (only for $n \ge 5$ targets). The sets of publishers that fall silent, called stall sets, are compared with Jaccard similarity $J$. A publisher counts as stalled when it stays silent until the end of the run for at least $\max(1\,\text{s}, 3/\hat r, 1.5\cdot\text{max pre-fault gap})$, where $\hat r$ is its own rate before the fault.
3. **Middleware status:** the number of entities that report liveliness, deadline or sample-loss events. Mosquitto exposes no equivalent counters, so this dimension covers DDS only.

### Step 3: test the agreement against closed-form baselines

A closed-form baseline answers the question “could we have known this without simulating?” It may use the same inputs as the simulator version it is compared with, but no simulated time and no queues. If the baseline predicts the observations about as well as the simulator does, the agreement is not counted as fidelity evidence. We use one baseline per quantity:

- **Crashes:** $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ (Eqs. (2) and (3)). For applications with reactive triggers, we also apply the declared trigger policies, which $\mathbf{R}_{\mathrm{infra}}$ ignores.
- **Latency:** a *service-time baseline*. It predicts the p50 and p95 latency of a topic as quantiles of its subscribers' service-time distributions, weighted equally. On MQTT, it adds the service time of the broker. It ignores queueing and transport.

Both extensions, the trigger policies and the service-time baseline, were added after the main results were known.

“About as well” needs a margin. For latency, we fixed the rule before computing the baseline. The simulator adds value only if it lowers the median relative error by more than 0.05 (Hodges–Lehmann estimate over topologies) and a one-sided exact Wilcoxon test gives $p < 0.05$. A difference of at most 0.05 is not counted as added value; it does not prove equivalence. This test covers all topologies of a block together, whereas the tolerance of Step 2 is checked for each topology. A result can therefore count for some topologies only. For crashes, we had set no margin, so the comparison there is our judgement. We recommend that future studies fix baselines and margins in their protocol. A margin should be small compared with the tolerance of Step 2.

Our companion manuscript uses related formulas to check whether a *ranker* merely restates a simulator [18]. Here, the *simulator* itself is tested against observations.

### The method applied to the running example

Consider again the crash of the `perception` host. The simulator predicts an impact of 0.498, and 0.498 was observed. A plain comparison would call this excellent fidelity. Under our method, the crash result depends on placement and trigger policies, which are *shared* (Step 1). Step 3 confirms this: the baseline with the declared policies gives 0.500. The agreement shows that both sides execute the same plan, and no more.

The latency of the same pipeline is a different case. After calibration, its p95 error was 0.096, well within the 35% tolerance (Step 2). Latency includes independent transport and scheduling, so it is a candidate (Step 1). For Step 3, we had to repeat the runs, because the original traces had been overwritten. In the repeat, the p95 error was 0.153 for the simulator and 0.197 for the service-time baseline. This advantage is below our margin of 0.05, so the result is not counted. Calibrated service times alone would have given a similar estimate.

## Study Design

Table 6 lists all evidence to which we apply the method. Only the first two rows, the confirmatory study, are reported as confirmatory.

**Table 6.** Evidence sources. Tables S*n* are in Online Resource 1

| Evidence source | Status | Scale | RQ | What it can show |
| --- | --- | --- | --- | --- |
| C-H1 and C-H2: DDS host CPU, MQTT calibration (Table 7) | Confirmatory | 16 topologies, 64 runs | RQ3 | simulator timing |
| C-H3: drift detection (Table 7) | Confirmatory | 12 topologies, 60 runs | RQ2 | monitor performance |
| Automated tests (S6) | Verification | 33 models, 156 tests | RQ1 | consistency |
| H2.3-rep: recovery of perturbed parameters (S20) | Replication | 14 topologies, 28 runs | RQ2 | parameter recovery |
| H2.1-rep and ablation of emulated relays (S16, S21) | Replication | 13 topologies, 39 runs | RQ3 | confounded |
| Study 1: crashes (S9, S11, S23) | Preliminary, inconclusive | 8 topologies, 2,738 observed runs | RQ3 | shared construction |
| Study 2: larger DDS sweep (S10–S12) | Preliminary, 4 deviations | 14 topologies, 853 runs | RQ3 | superseded |
| Service-time baseline for latency (S31) | Post hoc | the 64 runs of C-H1 and C-H2; 12 standalone runs | RQ3 | Step 3 for latency |
| Follow-up study (S5b, S5c, S29) | Exploratory | 16 topologies, 160 runs | RQ2, RQ3 | descriptive only |
| DDS drift at $1.25\times$–$3.00\times$ (S19, S24) | Exploratory | 6 topologies, 5 levels | RQ2 | monitor performance |
| Network partitions and latency floor (S13, S18, S26) | Exploratory | 7 DDS and 3 MQTT topologies | RQ3 | independent behaviour |
| Mosquitto crashes (S26) | Exploratory | 3 topologies, 13 crashes | RQ3 | shared construction |
| Three standalone applications (Table 10) | Exploratory | 4, 7 and 7 containers | RQ3 | crashes: shared; latency: descriptive |

### Versions of the simulator

We compare several versions of $I_{\mathrm{dyn}}$. The labels in parentheses are those used in the protocols and in Online Resource 1.

- **Baseline engine** (S0): no broker stations and no host-CPU model.
- **Independent stations** (S1): adds DDS deadline semantics and replica awareness. Each application is served independently of the others on its host.
- **Shared CPU pool** (S2): applications on one host compete for a non-preemptive CPU pool. Brokers are stations with their planned service time, so we call this version *planned broker times* in the MQTT experiments.
- **Calibrated versions** (S3), fitted on a separate counterpart trace. On DDS, these are *calibrated independent stations* (S3$_{\mathrm{S1}}$) and the *calibrated shared pool* (S3$_{\mathrm{S2}}$). On MQTT, *abstaining calibration* (S3$_{\mathrm{abstain}}$) leaves the broker time at its planned value, whereas *transit calibration* (S3$_{\mathrm{transit}}$) estimates it with Eq. (4).

### Confirmatory study

The pre-specified confirmatory study (Part V of the protocol file) comprises 124 Docker runs in three blocks (Table 7). The topology is the unit of analysis: repeated runs of a topology are not counted as separate observations. C-H1 and C-H2 test two proposed improvements of simulator timing. C-H3 tests the drift detector, which compares counterpart runs only and is therefore not evidence of simulator fidelity.

**Topologies.** The study uses 16 topologies. Eight were generated for it and not used during development. The other eight are existing models that were run with fresh seeds. They come from only six base models, because EdgeX and Home Assistant appear both in C-H1 and in C-H2. For C-H1, we removed the brokers from the four existing models (ATM, Autoware, EdgeX and Home Assistant) so that they run as peer-to-peer DDS.

**Table 7.** Design of the confirmatory study. All runs last 35 s with a 5 s warm-up. Calibration and evaluation runs are separate. HL: Hodges–Lehmann estimate

| Block | Question | $n$ (runs) | Setup | Decision rule |
| --- | --- | --- | --- | --- |
| **C-H1** | Does a shared CPU pool reduce latency error compared with independent stations? | 8 (32) | Brokerless DDS; stubs that burn CPU time; one CPU core per host; planned load of the busiest host $u \approx 0.75$; 1 calibration and 3 evaluation runs | C-H1a (primary, p50, one-sided): Holm-adjusted $p < 0.05$, HL $> 0$ and $\ge 6/8$ wins. C-H1b (secondary, p95): two-sided. Exact Wilcoxon tests |
| **C-H2** | Does transit calibration of the broker reduce latency error? | 8 (32) | Native Mosquitto; stubs that sleep; 1 calibration and 3 evaluation runs | Four one-sided exact Wilcoxon tests (p50 and p95, against planned broker times and abstaining calibration): Holm-adjusted $p < 0.05$, HL $> 0$ and median delivery error $\le 0.05$ |
| **C-H3** | Does nominal-relative drift detection avoid false alarms and detect a global $1.50\times$ slowdown? | 12 (60) | 6 DDS and 6 MQTT topologies; per topology, 3 nominal fitting runs, 1 held-out nominal run and 1 run with all application service times slowed | C-H3a: false positives $\le 1/12$ and median p50 tolerance $\le 0.30$. C-H3b: recall $\ge 10/12$ (binomial $p < 0.02$ vs. 0.50), at least the raw recall, and p50 tolerances narrower than raw (Wilcoxon $p < 0.01$) |

**Blinding and testbed.** The program that ran the containers contains no simulator, calibration or statistics code, which a unit test checks. It shuffles the run order, but keeps the five C-H3 runs of each topology in one session. A run is valid only if its containers stay alive and its topic rates are within 10% of the plan. The analysis can start only after all traces have been sealed with SHA-256 checksums. Simulator results are medians over five seeds. All runs used one Linux workstation (Intel Core i7-1370P, 20 logical CPUs, 30 GiB RAM, Docker 29.1.3).

**Protocol specification and deviations.** All protocols are kept in one file in our public Git repository [16]. They were not registered in an external registry, so we do not claim formal preregistration. Readers should know four facts, which Table S5c documents in full:

- The protocols of the confirmatory study and of H2.3-rep were written before the runs but committed only afterwards, by about 6 and 20 hours. They have no independent timestamp from before execution.
- The reported sweep is the second one. A path error had left all trace archives of the first sweep empty. It was discarded before any simulator comparison was possible.
- Between the two sweeps, one validity rule was changed. It had rejected all nine runs of one MQTT topology because native brokers write no trace records.
- In C-H3, the raw comparator used one simulator seed instead of five. The follow-up study repeated this comparison with five seeds and reached the same conclusion.

### Earlier and follow-up studies

Study 1 was inconclusive on whether the shared CPU pool ranks publisher crashes better than the baseline engine (one-sided $p = 0.098$). Its archived traces provide the crash benchmark in Fig. 5. Study 2 had four protocol deviations, so we repeated its latency and calibration hypotheses with full safeguards as H2.1-rep and H2.3-rep. An ablation of H2.1-rep showed that most of the apparent latency gain came from sleep times in our own emulated DDS broker relays (Table S21). For this reason, the confirmatory study uses only brokerless DDS and native Mosquitto.

The follow-up study (Part VI) was designed after the confirmatory results were known and reuses the same topologies. We therefore report it only descriptively. Table S5b lists every hypothesis and outcome of all studies, including the inconclusive and negative ones.

## Evaluation

The evaluation uses 33 architecture models and three standalone applications [16]. The models are a synthetic ATM system at five sizes (29–444 components; 74 in the default version) and its two-tier switch variant (`atm_two_tier`), twelve generated domain topologies, two generated topologies for size tests (29 and 960 components), five hand-curated models inspired by open-source systems (Autoware, EdgeX, Home Assistant, Train-Ticket and cloud microservices), and the eight topologies generated for the confirmatory study. We wrote the three standalone applications ourselves, without using the SaG code.

### Overview of outcomes

Table 8 summarises the hypothesis tests. Neither proposed improvement of the simulator was confirmed, whereas the drift detector and parameter recovery met their criteria. The last column matters most: none of the confirmed results is evidence of simulator fidelity.

**Table 8.** Outcomes of the confirmatory hypotheses and of the replication H2.3-rep (Online Resource 1, Tables S5b, S20 and S28)

| Hypothesis | Wins | Effect and 95% CI | $p$ | Outcome | What it tests |
| --- | --- | --- | --- | --- | --- |
| C-H1a: shared CPU pool lowers DDS p50 error | 1/8 | HL $-0.246$ [$-0.541, +0.058$] | 0.980<sup>a</sup> | not confirmed | simulator timing |
| C-H1b (secondary): shared CPU pool changes DDS p95 error | 0/8 | HL $-0.650$ [$-1.222, -0.247$] | 0.0156<sup>a</sup> | error increased | simulator timing |
| C-H2a/b: transit calibration lowers MQTT p50 error | 4/8 | HL $+0.044$ [$-0.113, +0.203$] | 0.922<sup>b</sup> | not confirmed | simulator timing |
| C-H2c/d: transit calibration lowers MQTT p95 error | 3/8 | HL $-0.011$ [$-0.095, +0.073$] | 1.000<sup>b</sup> | not confirmed | simulator timing |
| C-H3a: no false alarms | 0/12 | [0.0%, 26.5%] | —<sup>c</sup> | **confirmed** | drift monitor |
| C-H3b: detects $1.50\times$ slowdowns | 12/12 | [73.5%, 100%] | 0.00024<sup>d</sup> | **confirmed** | drift monitor |
| H2.3-rep: calibration lowers delivery error | 14/14 | HL $+0.078$ [$+0.021, +0.174$] | 0.00012<sup>e</sup> | **confirmed** | parameter recovery |

*Positive HL values mean that the error decreased. <sup>a</sup>Exact Wilcoxon, Holm-adjusted over C-H1a (one-sided) and C-H1b (two-sided). <sup>b</sup>One-sided exact Wilcoxon, Holm-adjusted over four tests. Effects are shown against planned broker times; against abstaining calibration, the CIs are [$-0.126, +0.177$] (p50) and [$-0.098, +0.111$] (p95). <sup>c</sup>Decided by thresholds, not by a test. <sup>d</sup>One-sided binomial test against 0.50; the second criterion, narrower tolerances than the raw detector, also gave $p = 0.00024$. <sup>e</sup>Two-sided exact Wilcoxon.*

### RQ1: Consistency across twin artefacts

We check consistency with 156 automated tests rather than a formal proof (Table S6). They cover the well-formedness rules on all 33 models, including malformed graphs that must be rejected; the agreement of derived dependencies between implementations, rule by rule; the separation of raw and derived relations; the four M2S properties (44 tests); and the hybrid-verification, drift-detection and blinding logic.

During development, these tests exposed three silent defects. The change simulator applied only one of the seven rules, which set all of its scores to zero. Rule 1 counted a topic twice when it was reachable both directly and through a library. A misspelled configuration key silently turned an all-of trigger into any-of in one standalone application. All three are fixed and covered by tests.

### RQ2: Parameter recovery and drift detection

**Which parameters can be recovered?** On synthetic ATM traces, S2M recovered topic rates within 3%, service times within 1%, and all observable trigger policies. It abstained on staleness windows and on periodic burstiness, as intended. H2.3-rep then tested recovery through real Cyclone DDS. We shifted 40% of the topic rates by $+50\%$ or $-35\%$ and doubled the service time on the busiest host. Calibration reduced the delivery error on separate traces in all 14 topologies, from a median of 6.2% to 1.8%. Because the perturbed values belong to the shared plan, this shows that S2M recovers known parameters, not that the simulator is faithful.

**Does drift detection work without false alarms? (Confirmatory C-H3.)** Yes, within limits. A detector that compares observed with simulated latency must tolerate the constant offset between the two. With default tolerances, it raised an alarm on every nominal run (Table S11c). Wider tolerances remove these alarms, but the median p50 tolerance then grows to 56.0%. The nominal-relative detector avoids the offset (§4.3):

- **False alarms (C-H3a):** none of the 12 held-out nominal runs raised an alarm. The tolerances stayed at the declared 25% (p50) and 35% (p95) on every topology.
- **Detection (C-H3b):** all 12 global $1.50\times$ slowdowns were detected.

Three limits apply. First, the raw detector also found all 12 slowdowns. The benefit is narrower tolerances, not better recall. Second, evidence for milder or local slowdowns is only exploratory. In the follow-up study, the detector found all 12 cases of a $1.50\times$ slowdown of one host and all 12 of a global $1.25\times$ slowdown, against 10 of 12 each for the raw detector. Third, the nominal runs must reflect the current host load. In one exploratory test, week-old nominal runs caused a false alarm on a saturated host (Table S24).

### RQ3, part 1: Behaviour with independent mechanisms

**Do shared CPU pools improve timing on DDS? (Confirmatory C-H1.)** No. We expected the shared CPU pool to reduce the median latency error, because co-located applications do compete for one core. The opposite trend appeared (Fig. 4). The p50 error improved on only 1 of 8 topologies, and its median rose from 0.349 to 0.677. The p95 error increased on all 8, and its median rose from 0.244 to 0.861.

CPU saturation does not explain this. On Autoware, EdgeX and Home Assistant, the busiest container reached about 101% of its core, although we had planned a load of about 75% (Table S28a). On the five other topologies, however, the shared pool also increased the p95 error every time. Saturation did affect the independent stations: without calibration, their p95 error stayed within 35% on all five unsaturated topologies and on none of the three saturated ones.

Calibration did not rescue the shared pool either: its median errors grew to 1.193 (p50) and 1.727 (p95). One possible reason is that measured service times already contain the waiting caused by CPU contention, so that the pool counts it twice. This is not a full explanation. The pool without calibration uses planned service times, and it failed as well. In the follow-up study, we fitted a pool with exact processor sharing to measured CPU time, which excludes waiting. It was still worse than calibrated independent stations on all 8 topologies (Table S29). We have not established the cause. We conclude only that the CPU-pool models tested here do not represent single-core container execution on this testbed.

![Figure 4](figures/fig4_ch1_cpu.png)

**Figure 4.** Latency errors on the eight DDS topologies of C-H1. Arrows lead from independent stations to the shared CPU pool. Crosses show the service-time baseline, computed from the same calibration run as the triangles. Dashed lines mark the tolerances. $^{\star}$Generated for this study. †Busiest container saturated its core (about 101% CPU)

**Does calibrated simulation reproduce latency? (Post hoc.)** At first sight, yes for tail latency. Calibrated independent stations reached a median p95 error of 0.119, with 7 of 8 topologies within the 35% tolerance. Step 3 changes this picture. The service-time baseline uses the same calibration data, but no queueing and no simulation (Table 9).

**Table 9.** Step 3 for latency: simulator against service-time baseline on the eight topologies each of C-H1 (DDS, calibrated independent stations) and C-H2 (MQTT, planned broker times). A positive HL value favours the simulator (Online Resource 1, Table S31)

| Metric |  |  | HL and 95% CI | Verdict (margin 0.05) |  |  |
| --- | --- | --- | --- | --- | --- | --- |
|  | Simulator | Baseline | Simulator | Baseline |  |  |
| DDS p95 | 0.119 | 0.166 | 7/8 | 7/8 | $+0.040$ [$+0.017, +0.064$] | advantage below margin; not counted |
| DDS p50 | 0.286 | 0.401 | 4/8 | 2/8 | $+0.077$ [$+0.049, +0.138$] | simulator adds value |
| MQTT p95 | 0.278 | 0.363 | 7/8 | 3/8 | $+0.121$ [$+0.019, +0.159$] | simulator adds value |
| MQTT p50 | 0.351 | 0.485 | 2/8 | 1/8 | $+0.109$ [$-0.068, +0.236$] | simulator adds value |

*Median error*

*Within tolerance*

- **Tail latency (p95): not counted as fidelity evidence.** The baseline is also within 35% on 7 of 8 topologies. The simulator had the lower error on 7 of 8 ($p = 0.008$), so it is not useless, but its median advantage of 0.040 is below our margin. Without calibration, the comparison was inconclusive (Table S31). This does not mean that the agreement was built in. It means that calibrated service times alone predict tail latency almost as well.
- **Median latency (p50): evidence on four topologies only.** The simulator had the lower error on all 8 topologies ($p = 0.004$), and the advantage of 0.077 exceeds the margin (Step 3). Simulated queueing thus appears to add information. However, only 4 of 8 topologies met the 25% tolerance (Step 2). We therefore count this agreement only as limited fidelity evidence, and only for those four.

Two further comparisons put these errors in context. A second counterpart run predicts the evaluation runs far better than the simulator does: its median errors are 0.033 (p50) and 0.045 (p95). Much of the remaining error is therefore not random variation. Part of it may be the transport floor of 0.65–3.36 ms, which the simulator does not model (Table S18).

**Can the times of unmodified brokers be calibrated on Mosquitto? (Confirmatory C-H2.)** Not reliably. Transit calibration kept every simulated queue stable and had the lowest median p50 error (0.300, against 0.351 with planned broker times and 0.358 with abstaining calibration). Its median p95 error, however, was the highest (0.320, against 0.278 and 0.287). The baseline engine, which has no broker stations, had the lowest (0.247). Transit calibration improved p50 on 4 of 8 topologies and p95 on 3 of 8 (Table S28b).

A possible reason is a mismatch between the queueing model and the broker. Mosquitto probably forwards a message within microseconds, so that most of the observed transit time is a fixed offset in the network stack and the client. An M/M/1 queue describes such an offset poorly. We have not established this as the cause. A simpler fixed-delay estimate in the follow-up study was not confirmed either (Table S5b). After seeing the results, we noticed that all four p50 improvements were on existing models and none on the new ones, which we cannot explain. We therefore keep abstention as the default.

**Does simulated latency on Mosquitto pass Step 3? (Post hoc.)** For tail latency, yes, but the evidence is limited. With planned broker times and no calibration, the simulator was within 35% on 7 of 8 topologies. The baseline adds the same broker times to the service times, without queueing; we committed its rule before computing the result. The simulator had the lower p95 error on 7 of 8 topologies ($p = 0.012$), and the advantage of 0.121 exceeds the margin (Table 9). We therefore count this agreement as limited fidelity evidence, and only for the seven topologies within the tolerance. Two findings weaken it. With either calibrated version, the same comparison was inconclusive ($p = 0.074$ each). The baseline engine had a lower median error without any broker stations, so the result does not support our broker model. For p50, the simulator also beat the baseline, but only 2 of 8 topologies met the tolerance.

**What happens during network partitions?** The simulator models partitions only partly. In exploratory tests, we cut the network for ten seconds on seven DDS topologies and, for three of them, also on Mosquitto (Tables S13, S26). Two effects worked in opposite directions. Reconnection added delay: a median lag of 0.21–4.39 s on DDS and 0.68–2.14 s on Mosquitto. Reliable delivery shortened outages, because buffered messages were replayed after the cut. Adding a single reconnection delay of 0.59 s to $I_{\mathrm{dyn}}$ improved the impact error on only 3 of 5 held-out topologies. A better model would need to combine reconnection with buffering.

### RQ3, part 2: Agreement by shared construction

Crash effects depend mainly on placement, routing and trigger policies, which both sides read from the same plan.

**Is agreement on crash rankings fidelity evidence?** No. The simulator ranked the crashes of Study 1 very well, but so did the closed-form baselines:

- **Publisher crashes:** $\mathbf{R}$ reached a median $\rho$ of 0.931, against 0.916 for the simulator.
- **Broker and host crashes:** $\mathbf{R}_{\mathrm{infra}}$ reached a median $\rho$ of 0.993, against 0.984. It also matched the stall sets at least as well on all 8 topologies (Fig. 5).

A formula that uses only the deployment plan thus explains these crashes as well as simulation does. In Study 2, the simulator again ranked the impacts well (median $\rho = 0.979$), but the observed impact of each target was not saved. The baseline can therefore only be bounded (Table S11b). Because we cannot rule out shared construction, we do not count this agreement either.

The dependency view and the graph simulators correlated less with observed message loss ($\rho = 0.40$–$0.65$; Table S23). They rank components by QoS-weighted criticality, whereas message loss depends on the raw message rate.

![Figure 5](figures/fig5_infra.png)

**Figure 5.** Infrastructure crashes in Study 1 (8 topologies, 172 targets, observed repetition 0 only; Online Resource 1, Table S11): simulator (circle) and closed-form baseline $\mathbf{R}_{\mathrm{infra}}$ (diamond), each compared with the observed counterpart. Both axes start at 0.88, not at zero

**Do Mosquitto crashes give a different picture?** No. In 13 exploratory crash tests on three brokered topologies, the simulator matched all observed stall sets, and so did $\mathbf{R}_{\mathrm{infra}}$. Their median impact errors were 0.011 and 0.014 (Table S26). Two cases are still instructive, because the simulated impact was clearly wrong:

- **Uncalibrated standby broker.** On Home Assistant, killing the active broker moved traffic to a standby that had carried none before, so S2M had abstained on its service time. The planned value saturated the simulated queue (impact 0.899, against 0.179 observed).
- **Replica split-brain.** On Healthcare, replica heartbeats travel through the data broker. When it failed, all 20 standby replicas became active at once and duplicated deliveries (impact 0.235 simulated, $-0.142$ observed). This dependency comes from our generator, not from MQTT, and neither $\mathcal{G}$ nor $I_{\mathrm{dyn}}$ represents it.

**Do the cascades hold in applications without generated stubs?** The generated stubs share their trigger logic with the simulator. To test cascades without them, we wrote two DDS robotics applications, one of which is the running example, and one MQTT building-automation application. They use no SaG code and perform real CPU work. The simulator predicted the stall sets of all 15 crashes exactly (Table 10).

This is still shared construction, because we also declared the trigger policies in the models. $\mathbf{R}_{\mathrm{infra}}$ alone ignores these policies and matched only 7 of 15 stall sets. With the policies added, it matched all 15, with the same median impact error as the simulator (0.001; Table S30). The simulator therefore executes declared policies correctly, but it does not discover them.

S2M provides a partial check, because it does not read the declared policies. Of the eight any-of or all-of policies, it recovered four from crash traces and gave no result for three. For the eighth, an all-of service with a single input, it returned any-of, which is equivalent in this case.

**Table 10.** Exploratory results on three standalone applications written by the authors: latency errors after calibration, and crashes whose stall set was predicted exactly (Online Resource 1, Tables S15, S25, S27 and S30)

| Application | p50 error | p95 error | Stall sets: simulator | Stall sets: $\mathbf{R}_{\mathrm{infra}}$ | Stall sets: $\mathbf{R}_{\mathrm{infra}}$ + policies |
| --- | --- | --- | --- | --- | --- |
| DDS pipeline (4 containers) | 0.368 | 0.096 | 3/3 | 1/3 | 3/3 |
| DDS mesh (7 containers) | 0.468 | 0.389 | 6/6 | 3/6 | 6/6 |
| MQTT building automation (7 containers) | 0.214 | 0.238 | 6/6 | 3/6 | 6/6 |

Calibrated latency was mixed. Only the MQTT application met both tolerances. We also computed the service-time baseline (Table S31). For p95, the simulator's advantage was below the margin on the DDS pipeline and above it on the other two applications, but the DDS mesh missed the tolerance. For p50, the baseline was more accurate than the simulator on the MQTT application. A single application allows no statistical test, so we do not count any of these results.

### RQ4: Cost of twin services and counterpart

Costs range from under a second to many hours on one machine (Table S32):

- **Graph checks and simulators:** at most 1.01 s for the change gate on models with 29–444 components.
- **Queue-flow simulation:** 1.5–4.3 s per fault.
- **Hybrid verification:** 107.4 min on `atm`. It screened 39 faults in simulation and tested only 8 of them on Docker, about one fifth of an exhaustive test.
- **Confirmatory study:** 95.3 min for 124 runs.

This suggests a staged use: graph checks for each commit, simulation for each change set, a Docker shortlist at milestones, and full sweeps offline.

## Discussion and Threats to Validity

### Implications for model-driven twin engineering

**Consistency is not fidelity.** Generators make it easy to derive a simulator and a running counterpart from one model. Their agreement then shows that the generators are consistent. It does not show that the simulator is faithful. A model-driven workflow should therefore record which counterpart mechanisms are independent of the model, which inherit its assumptions, and which are stubbed. This applies wherever both sides of a comparison come from one model.

**Simple baselines should be routine.** Three of our strongest-looking results became weaker when we looked for a simpler explanation. Crash rankings with $\rho > 0.9$ were matched by formulas over the deployment plan. An earlier latency gain came mostly from sleep times in our own emulated brokers (§6.3). Tail latency on DDS was predicted almost as well by service times alone. We found the last one only because we applied our own Step 3 to our best result. We recommend choosing baselines and margins before the experiments, which we did not do.

**What remains as fidelity evidence?** For this simulator and this testbed, limited evidence for median latency on DDS and for tail latency on MQTT. For median latency on DDS, simulation clearly beat its baseline, but the error exceeded our tolerance on half of the topologies. The method therefore accepts this agreement on the other four topologies only. For tail latency on MQTT, it accepts seven of eight topologies, but the result does not support our broker model. Both tests were post hoc. This is still a useful outcome, because it prevents a claim that a plain comparison would have supported. The counterpart also remains useful: it checks that declared policies are executed correctly, and it exposes mechanisms that the model lacks, such as reconnection lag, message replay and the split-brain of replicas.

### When is discrete-event simulation worth its cost?

- **Crashes:** the closed-form baselines suffice, at almost no cost. If components react to missing inputs, the declared trigger policies must be included.
- **Tail latency:** on DDS, calibrated service times alone give a similar estimate. On MQTT, simulation helps.
- **Median latency:** simulation helps, but its accuracy must be checked for each system.
- **Network partitions:** modelled only partly, because a single delay does not capture message replay.
- **Queue overflow and back-pressure:** not triggered in our runs, and therefore not validated.

The drift detector can be used as a monitor, but it is confirmed only within one session and for a global $1.50\times$ slowdown on this testbed.

### From prototype to deployed twin instance

Four artefacts are intended for reuse in a deployed digital twin instance: the metamodel, the trace format, the calibrator with its drift detector, and the assessment method. We have not tested this transfer. An instance would replace the stubs with instrumented production services. It would also need continuous telemetry, detection of topology changes, and actuation approved by an engineer, which we have only designed. The classification in Table 5 would then have to be repeated, because mechanisms that are stubbed today would become independent.

### Threats to validity

**Construct validity.** The classification in Table 5 is our own judgement, and other analysts might draw some boundaries differently. For crashes, “about as well” has no predefined margin. For latency, the verdict depends on the margin: the confidence interval for p95 on DDS ([$+0.017, +0.064$]) includes values above 0.05, and the one on MQTT ([$+0.019, +0.159$]) includes values below it. Another margin could have led to different verdicts. Observed impact $I_{\mathrm{obs}}$ uses the same definition of delivery loss as $I_{\mathrm{dyn}}$, and Jaccard similarity ignores partial stalls. We assess timing by p50 and p95 at fixed planned loads, not by jitter or under varying load. The five models inspired by open-source systems use documented component names, but we chose their rates, QoS and placement. The ATM model and the topologies generated for the confirmatory study are synthetic.

**Internal validity.** H2.3-rep and the confirmatory study have no independent timestamp from before execution (§6.2, Table S5c). Blinding and sealing protect the analysis but cannot replace such a timestamp. The first sweep of the confirmatory study was deleted, so our account of it rests on a local session log. The service-time baseline was defined after the confirmatory results were known, although its rule was fixed before it was computed. The rule and the result were committed together, so this order cannot be verified independently. For MQTT and the standalone applications, the rule was committed and pushed before the results. We offer possible reasons for the unconfirmed results in C-H1 and C-H2, but we have not established them. In C-H1, three topologies ran at a higher load than planned.

**External validity.** All Docker experiments ran on one Linux workstation over a local bridge. Physical network cards, propagation delay, switches and clock skew between hosts are therefore not covered. Injected faults were limited to kills, pauses and dropped packets. The three standalone applications are small, run on a single host, were instrumented by hand, and were written by us together with their models. Kafka, C++ and ROS 2 back-ends were not tested, and Rule 7 is exercised only on `atm_two_tier`.

**Conclusion validity.** The topologies were generated or selected by hand, not sampled at random, so $p$-values describe this corpus only. The 16 topologies of the confirmatory study come from 14 base models and are therefore not fully independent. Its blocks have only 8 to 12 topologies, and intervals are wide: zero false alarms in 12 runs is compatible with a true rate of up to 26.5%. An unconfirmed hypothesis in such a small sample is not proof that no effect exists.

## Conclusion

Before deployment, a digital twin prototype can often be compared only with a counterpart generated from the same model. For this situation, we presented an *independence-aware fidelity assessment method* (**C3**). It classifies mechanisms as independent, shared or stubbed, and tests simulator results against closed-form baselines. The method builds on a single graph metamodel (**C1**) and on generated DDS and MQTT counterparts with trace-based calibration (**C2**).

The method changed what we can claim. Crash results and tail latency on DDS both appeared to show strong agreement, but simple baselines predicted them about as well. Median latency showed a clear benefit of simulation, with insufficient accuracy on half of the DDS topologies. We therefore accept this agreement as fidelity evidence only on the other half. On MQTT, there was limited evidence for tail latency. Both tests were post hoc. Neither proposed improvement of simulator timing was confirmed. The drift detector met its criteria, but it is a monitor, not fidelity evidence.

These findings are limited to a single workstation and to generated or hand-curated models. Future work will extend the evaluation to several hosts and further middleware, improve the CPU, broker and partition models, and study the transition to a deployed twin instance. More generally, when a model and its counterpart share the same origin, their agreement should be assessed for independence before it is reported as fidelity.

## Declarations

**Funding.** No funds, grants or other support were received.

**Competing interests.** The authors have no relevant financial or non-financial interests to disclose.

**Ethics approval and consent to participate/publish.** Not applicable.

**Author contributions.** **Ibrahim Onuralp Yigit:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Visualization. **Feza Buzluca:** Conceptualization, Methodology, Validation, Writing – review and editing, Supervision.

**Data and code availability.** The SaG framework is available at https://github.com/onuralpyigit/software-as-a-graph [16], release `edt-sosym-submission-v1`. The repository contains Online Resource 1 (`docs/research/edt-sosym/SUPPLEMENT.md`), the study protocols (`docs/research/fidelity/PREREGISTRATION.md`), the topologies generated for the confirmatory study (Part V) (`data/scenarios_confirmatory/`), the run manifests, logs and result summaries of Parts III–VI, the result summaries of Study 2, the Mosquitto experiments, the standalone applications and the post hoc analyses (`results/`; `results/README.md` maps each folder to its study and tables), the source code of the three standalone applications (`examples/independent_*`) and the reproduction scripts (`reproduce/`). The sealed traces of Parts III–VI (606 MiB) are archived on Zenodo (https://doi.org/10.5281/zenodo.25668453). The Study 1 traces (about 12 GB) are archived there separately (https://doi.org/10.5281/zenodo.25668455).

**Prior and concurrent work.** This paper extends the graph model of Yigit & Buzluca [17]. A companion manuscript is under review at the Journal of Systems and Software [18]. Section 1 lists the shared background; the two manuscripts report no common experimental result. A separate tool paper in preparation covers modelling, diagnosis and refactoring. It does not include the twin method or experiments presented here.

**Use of generative AI.** During the preparation of this work, the authors used Anthropic's Claude (including Claude Opus 5.5 and 5.6) and Google's Gemini (including Gemini Neon and Hydrogen) to draft and revise manuscript text, for LaTeX typesetting and formatting, for internal peer-review checks, and to develop reproduction and analysis scripts. The hypotheses of the confirmatory study were developed with AI assistance. The authors reviewed them and approved the experiment plan before execution. Working from that plan, a Gemini-based coding assistant drafted the protocol text, wrote the study scripts, and launched the container runs and the analysis. It also diagnosed the fault in the discarded first sweep and made the corrections described in Table S5c. The authors reviewed, edited and verified the AI-assisted text, code, figures and reported numbers against archived experimental artefacts and automated tests. The research questions, the interpretation of results and all scientific claims are the authors' own, and the authors take full responsibility for the content of the publication.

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
16. Ibrahim Onuralp Yigit and Feza Buzluca. Software-as-a-Graph [software]. GitHub, https://github.com/onuralpyigit/software-as-a-graph (accessed 20 December 2026), 2026\natexlaba. Release edt-sosym-submission-v1; protocol commits and execution dates are listed in Online Resource 1, Table S5c.
17. Ibrahim Onuralp Yigit and Feza Buzluca. A graph-based dependency analysis method for identifying critical components in distributed publish–subscribe systems. In *Proc. IEEE Int. Conf. on Recent Advances in Systems Science and Engineering (RASSE)*, pages 1–9, 2025. https://doi.org/10.1109/RASSE64831.2025.11315354.
18. Ibrahim Onuralp Yigit and Feza Buzluca. Software-as-a-Graph: When does graph learning improve cascade-impact ranking in publish–subscribe systems? Manuscript under review at the Journal of Systems and Software, 2026\natexlabb.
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
