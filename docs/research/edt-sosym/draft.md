# Independence-Aware Fidelity Assessment of Digital Twin Prototypes: A Model-Driven Approach for Publish–Subscribe Systems

---

**Authors:** Ibrahim Onuralp Yigit and Feza Buzluca  
**Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins*  
*KaTeX-safe Markdown mirror generated directly from `latex/sections/*.tex` (24-page manuscript, 5 figures, 10 tables, 63 references).*

## Abstract

Before a publish–subscribe system is deployed, a digital twin prototype can often be compared only with an executable counterpart generated from the same architecture model, and their agreement may reflect shared assumptions rather than fidelity. This paper presents an independence-aware method that separates the two. It classifies each counterpart mechanism as independent of the model, shared with it, or stubbed; accepts only agreement on independent mechanisms as fidelity evidence; and tests whether simulation adds value over closed-form baselines. In the supporting toolchain, one graph model yields the simulators and containerised counterparts on Data Distribution Service (DDS) or Message Queuing Telemetry Transport (MQTT) middleware, whose traces calibrate the simulator. Applying the method changed our conclusions. Crash agreement came from shared placement and policies, and closed-form baselines matched it. On 7 of 8 DDS topologies, the calibrated simulator reproduced tail latency within 35%, but a service-time formula did nearly as well, so simulation showed no clear added value. For median latency, the simulator beat this formula on all 8 topologies but met the 25% tolerance on only four; on MQTT, evidence for tail latency was limited. Both latency tests were post hoc. In a blinded study of 124 container runs, neither proposed timing improvement was confirmed: shared CPUs increased tail-latency error, and broker calibration gave no reliable gain. A separate drift detector raised no false alarms on 12 topologies and detected all 12 slowdowns. Agreement between a twin and its counterpart can thus overstate fidelity and what simulation adds.

**Keywords:** Digital twin engineering; Model-driven engineering; Multi-view modelling; Publish–subscribe middleware; Fidelity assessment; Calibration

## Introduction

Suppose that a simulator predicts which components stop when a host fails, and that a containerised copy of the system confirms the prediction. This looks like evidence that the simulator is faithful. If both were generated from the same deployment plan, however, they would agree on component placement whether or not the simulator captures runtime behaviour. The agreement is built in.

This situation is typical before deployment. Mission-critical systems in air traffic management (ATM), autonomous driving and industrial control rely on publish–subscribe middleware such as OMG DDS [1], ROS 2 [2], Kafka [3] and MQTT [4]. Decoupling producers from consumers eases system evolution [5], but it also hides failure cascades that surface only at runtime, and teams rarely maintain a full staging environment for every change [6]. Digital twins address this gap by pairing a virtual model with a physical counterpart [7, 8]. Yet mapping studies report that twin engineering remains ad hoc [9, 10], that synchronisation between model and system is rarely formalised [11, 12], and that fidelity claims are seldom bounded [13, 14]. This paper addresses the third weakness.

**Problem and scope.** A digital twin prototype (DTP) has no physical system to be compared with before deployment, and an executable counterpart generated from the same architecture model may agree with it merely because both share assumptions. We call this *agreement by shared construction* and distinguish it from *fidelity evidence*, that is, agreement on behaviour that the model does not prescribe, such as middleware delivery and operating-system scheduling. The distinction matters most in model-driven engineering, where generators make it easy to derive both sides of a comparison from one model.

The counterpart we assess runs on real middleware and a real operating system, but it does not validate production business logic or wide-area network behaviour, and we do not claim a deployed digital twin instance (DTI) [7, 15].

**Contributions.** The paper makes three contributions, all implemented in the open-source Software-as-a-Graph (SaG ) framework [16]. C3 is the central one; C1 and C2 provide its basis.

- **C1: Unified model-based engineering of architectural DTPs (§3).** One typed graph metamodel provides both the structural view used for simulation and the derived dependency view used for analysis. New here, compared with our earlier work [17, 18], are network devices, the well-formedness rules and dependency Rule 7.
- **C2: Model-to-System generation and System-to-Model calibration (§4).** The model is compiled into executable DDS or MQTT counterparts. Their traces calibrate the simulator, with explicit abstention when a parameter is not identifiable, and feed a drift detector.
- **C3: Independence-aware fidelity assessment (§5).** Mechanisms are classified as independent, shared or stubbed to isolate fidelity evidence, and simulator results are tested against closed-form baselines for added value.

**Main findings.** In a blinded 124-run study and earlier tests, crash agreement reflected the shared plan and matched closed-form baselines, so it is not fidelity evidence. On DDS, calibrated tail latency met the 35% tolerance on seven of eight topologies, but a service-time formula did nearly as well, so this agreement is not counted either. The fidelity evidence that remains is limited and post hoc: median latency on four of eight DDS topologies, and tail latency on seven of eight MQTT topologies. Neither timing improvement was confirmed, and the drift detector concerns monitoring, not fidelity.

**Relation to our other work.** A conference paper introduced the basic publish–subscribe graph and its first dependency rule [17]. A companion manuscript, under review at the Journal of Systems and Software, asks when graph learning ranks critical components better than simple formulas, and uses our simulators as given reference labels [18]. Here, the simulator itself is under test, and no learned model is used. The two manuscripts share the graph model and its two views, dependency Rules 1–6, the topic weights, basic versions of three simulators, the publisher baseline $\mathbf{R}$, and models from the same corpus, which we restate only as far as needed. No experimental result is reported in both.

**Research questions.** The evaluation (§7) answers four questions, with detailed tables and protocols in Online Resource 1 (Tables S1–S32) and [16]:

- **RQ1:** Are the generated twin artefacts consistent with the architecture model and with each other, as far as automated tests can check?
- **RQ2:** Which simulator parameters can be recovered from traces, and how accurately is drift detected?
- **RQ3:** Where does the simulator agree with, or diverge from, independent middleware and operating-system behaviour, and which agreement is explained by shared construction?
- **RQ4:** What do the twin services and the counterpart cost to run?

## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] separate digital twins into the pre-deployment *prototype* (DTP), the deployed *instance* (DTI) and the *aggregate* (DTA). Along a complementary integration axis, Kritzinger et al. [19] distinguish a *digital model* (manual exchange), a *digital shadow* (automated observation) and a *digital twin* (automated actuation). In these terms, our implementation is a *batch digital shadow* of an emulated counterpart: traces flow to the simulator automatically, but only after each run, and live actuation is not implemented. Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [15] converge on two requirements, namely an independent counterpart and explicitly bounded fidelity. Virtual commissioning in manufacturing validates real control software against a simulated plant [20]; we invert these roles and run real middleware with stubbed application logic to measure the limits of the simulator itself.

Model-driven engineering (MDE) coordinates heterogeneous artefacts through metamodels and transformations [21]. Surveys of MDE for digital twins highlight multi-view consistency, formalised synchronisation, uncertainty handling and quantified fidelity as persistent challenges [9–12, 22, 23]. Much existing work generates or evolves twins of deployed cyber-physical systems, for example with MontiArc and UML/P [24, 25], TwinOps [26], the incubator study [27], Asset Administration Shells (AAS) [28] or DarTwin [29]. Other approaches couple several simulators [30], represent uncertainty explicitly [31, 32], or support twin operation through cost-aware deployment [33], continuous reporting [34] and composable interfaces [35]. They generally assume a deployed system. Before deployment, the counterpart must itself be generated, and the question becomes what agreement with such a counterpart proves.

### Architectural dependability, DDS/ROS 2 timing and calibration

Unlike *models@run.time* approaches [36, 37], SaG targets offline architectural verification and batch calibration. Classical dependability and performance notations span architecture-based reliability prediction [38], AADL Error Model Annex v2 (EMV2) [39], UML MARTE [40], Palladio [41] and static ROS extractors such as ROSDiscover [42] and HAROS [43]. Closest to our domain, Rathfelder et al. [44] extend Palladio for event-based publish–subscribe performance prediction, though without compiling a middleware counterpart or validating live faults.

Empirical timing studies of ROS 2 and OMG DDS [1, 2] trace end-to-end latency to executor scheduling, WaitSet polling, serialisation and transport overhead. They range from quality-of-service (QoS) benchmarks [45, 46] to analytical response-time bounds on fixed chains [47, 48]. Our discrete-event simulator ($I_{\mathrm{dyn}}$) instead models delivery loss, cascades and latency for the full topology. On calibration, Walter et al. [49] extract performance models from operational logs, and Continuous Integration of Performance Models (CIPM) [50] updates Palladio models from production traces. None of these approaches generates a middleware counterpart from the same model. Doing so raises two further questions: when calibration should abstain (§4.2), and how to avoid circular fidelity claims (§5).

### Emulation, fault injection and simulation fidelity

Container testbeds such as Mininet [51] and Containernet [52] emulate networks on a single host, while chaos engineering [53] and Filibuster [54] inject faults into running services. Our compiler generates both the containers and the timed fault actions from one typed graph.

For fidelity assessment, Muñoz et al. [55] measure physical–digital similarity through behavioural trace alignments. Such an alignment shows how closely two traces agree, but not whether the agreement was built in. Drawing on simulation verification and validation [56, 57], we therefore classify mechanisms before comparison and test simulator results against closed-form baselines. Remaining divergence is reported descriptively rather than fitted with a Bayesian discrepancy model [58]. combemale2026duallens [59] similarly separate verification of the twin as software (our RQ1) from validation of how faithfully it represents its counterpart (our RQ3).

Table 1 positions our work against representative approaches. Its criteria reflect the needs of a pre-deployment DTP and thus favour our setting; the last column shows the main capability that we lack.

**Table 1.** Comparison with representative related work across six pre-deployment DTP capabilities. *Views*: checked derived views; *M2S*: generated middleware counterpart; *Faults*: unified fault vocabulary; *S2M+Id*: calibration with identifiability limits; *Fidelity*: independence-aware assessment (independent vs. shared/stubbed); *Deployed*: live production/physical integration. $\bullet$ supported; $\circ$ partial; – not addressed

| Approach | Primary focus | Views | M2S | Faults | S2M+Id | Fidelity | Deployed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPS MDE-DT & AAS [24–26, 28, 29] | DT synthesis and evolution | $\circ$ | – | – | – | – | $\bullet$ |
| DT fidelity & uncertainty [10, 22, 32, 55] | Trace alignment, uncertainty | $\circ$ | – | – | $\circ$ | $\circ$ | $\circ$ |
| Co-sim & CPS testing [30, 31] | Coupled simulation, testing | $\circ$ | – | $\circ$ | – | $\circ$ | $\circ$ |
| Palladio events / CIPM [41, 44, 50] | Performance, calibration | $\circ$ | – | – | $\circ$<sup>a</sup> | – | $\bullet$ |
| AADL EMV2 [39] | Architectural error models | $\circ$ | – | $\circ$ | – | – | $\circ$ |
| ROS 2 timing [47, 48] | Response-time bounds | – | – | – | – | $\circ$ | $\bullet$ |
| ROSDiscover / HAROS [42, 43] | Static recovery of ROS models | $\circ$ | – | – | – | – | $\bullet$ |
| Containernet / Filibuster [52, 54] | Emulation, fault injection | – | $\bullet$ | $\circ$ | – | – | $\bullet$ |
| **This work (SaG )** | **Pre-deployment pub–sub DTP** | $\bullet$ | $\bullet$ | $\circ$<sup>b</sup> | $\bullet$ | $\bullet^{c}$ | –<sup>d</sup> |

*<sup>a</sup>No identifiability bounds. <sup>b</sup>Unsupported faults logged as caveats. <sup>c</sup>Single-host emulation (DDS + MQTT) + three standalone applications. <sup>d</sup>Production multi-host DTI integration designed only (§8.2).*

## Metamodel and Twin Architecture

The first contribution (**C1**) rests on a simple idea: one architecture model $\mathcal{G}$ is the only source for every other artefact (Fig. 1). Four further invariants follow from the requirements of publish–subscribe dependability [5, 44] and of MDE for digital twins [10–12]. Failure simulators read only the raw structural relations ($G_{\mathrm{struct}}$), never the derived dependencies ($G_{\mathrm{an}}$), which serve analysis. The model compiles deterministically into a containerised counterpart, and one fault vocabulary drives both sides. Calibration abstains whenever traces lack an identifying signal, and advisory fidelity reports never change $\mathcal{G}$ silently.

**Running example.** A small robotics pipeline with four services on four hosts serves as our example throughout. The `sensor` publishes `lidar_scan` (10 Hz) and `imu_data` (20 Hz). From both, `perception` computes `object_tracks` (10 Hz). The `planner` reads `object_tracks` and `imu_data` and publishes `control_cmd` (10 Hz), and the `monitor` reads `object_tracks` and `control_cmd`.

![Figure 1](figures/fig1_architecture.png)

**Figure 1.** Artefacts and transformations of the architectural digital twin prototype. Left: emulated counterpart (dashed); right: virtual side. Double border: single model; thick border: services. Calibration and fidelity comparison involve only $I_{\mathrm{dyn}}$

### Multi-view metamodel, well-formedness and derivation rules

> **Definition 1 (Architecture model).** An architecture model is a typed attributed graph $\mathcal{G} = (V, E, \tau_V, \tau_E, \alpha_V, \alpha_E, w_V, w_E)$ with vertex types $\tau_V : V \to \mathcal{T}_V = \{\mathsf{Application}, \mathsf{Library}, \mathsf{Topic}, \mathsf{Broker}, \mathsf{Node}, \mathsf{NetworkDevice}\}$; edges $E \subseteq V \times V \times \mathcal{T}_E$ partitioned into raw structural edges $E_s$ over $\mathcal{T}_s = \{\text{PUBLISHES\_TO}, \text{SUBSCRIBES\_TO}, \text{ROUTES}, \text{RUNS\_ON}, \text{CONNECTS\_TO}, \text{USES}\}$ and derived `depends_on` edges $E_d$; typed attribute maps $\alpha_V, \alpha_E$ (quality of service (QoS), rates, host capacities, trigger policies and code metrics; Online Resource 1, Table S1); and normalised criticality weights $w_V, w_E \in [w_{\min}, 1]$ ($w_{\min} = 0.01$) keeping products and harmonic means well defined.

At import, both graph loaders check three predicates on $G_{\mathrm{struct}} = (V, E_s)$ (abstract syntax: Fig. 2):

- **WF1 (Structural typing):** Every vertex lies in $\mathcal{T}_V$, and every structural edge $(u, v, \tau) \in E_s$ carries $\tau \in \mathcal{T}_s$ (rejecting unknown labels and `depends_on` arcs), with endpoint types $(\tau_V(u), \tau_V(v)) \in \mathrm{Sig}(\tau)$ in Fig. 2.
- **WF2 (Identity):** Every vertex has a non-empty identifier ($\mathrm{id}(v) \ne \varepsilon$), and every edge endpoint is in $V$.
- **WF3 (Static semantics):** The library graph $(V, E_{\text{USES}})$ is acyclic, every trigger policy parses under $\{\text{periodic}, \text{any\_of}, \text{all\_of}, \text{k\_of\_n:}K\}$ ($K \ge 1$), and every topic $t$ satisfies $\mathrm{freq}(t) \ge 0$ and $\mathrm{deadline}(t) \ge 0$.

An `Application` or `Broker` placed on $k > 1$ hosts models active/warm-standby replication (lowest host ID active). `Library` vertices have no `runs_on` edge, and unhosted applications receive a logical host.

The model and all transformations are implemented in Python and JSON rather than on Eclipse/EMF tooling, similar to CoFMPy [60]. In MDE terms, WF1–WF3 play the role of OCL invariants, Rules 1–7 form a declarative model-to-model transformation, and the generation of counterparts is a model-to-text transformation. The loss of EMF's graphical editors and OCL provers is only partly offset by automated tests (RQ1).

![Figure 2](figures/fig2_metamodel.png)

**Figure 2.** Abstract syntax of $\mathcal{G}$. Solid boxes: concrete types; dashed boxes: abstract groupings for WF1; arrows: structural edges in $E_s$ with many-to-many (`*') multiplicities (`connects_to` undirected). Elements carry weights in $[w_{\min}, 1]$

Weights express how critical a dependency is, not how likely it is to fail. The weight $w(t)$ of a topic combines its QoS settings, payload size and rate (Online Resource 1, §S1), and its publish, subscribe and route edges inherit it. The assessment of $I_{\mathrm{dyn}}$ does not use these weights.

Seven graph-pattern rules derive `depends_on` edges from $G_{\mathrm{struct}}$ (Table 2), and the resulting analysis view $G_{\mathrm{an}}(\ell)$ covers one layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$ at a time. In the running example, the `planner` depends on `perception` by Rule 1, because it reads a topic that `perception` publishes. Parallel topics are combined with noisy-OR, whereas dependencies lifted to hosts and network devices keep the maximum weight. The harmonic mean in Rule 5 damps the coupling to low-criticality libraries, and Rule 6 links brokers that share the fate of one host. Rule 1 was introduced at application level in Yigit & Buzluca [17], and Rules 1–6 and the topic weights also appear in Yigit & Buzluca [18]. Rule 7 is new here.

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

The twin supports what-if analysis of failures and changes, checks of component placement against host crashes, advisory change gating in continuous integration, and hybrid verification, which calibrates $I_{\mathrm{dyn}}$, screens all candidate faults in simulation, and tests a shortlist on Docker.

Four simulators read the raw relations $G_{\mathrm{struct}}$. Three are fast graph simulators: $I^*$ propagates failures along publish–subscribe paths, $I_{\mathrm{comp}}$ adds the physical, network and library layers, and $I_M$ estimates how far a change ripples through dependencies. The fourth, $I_{\mathrm{dyn}}$, is a discrete-event queue-flow simulator built on SimPy [61], which models publication schedules, broker stations, host CPU pools, bounded queues, DDS QoS and timed faults. Only $I_{\mathrm{dyn}}$ emits message-level traces, so the fidelity assessment concerns $I_{\mathrm{dyn}}$. Basic versions of $I^*$, $I_{\mathrm{comp}}$ and $I_{\mathrm{dyn}}$ are also used in [18]; the broker stations, host CPU pools, reactive triggers, timed faults and traces of $I_{\mathrm{dyn}}$ are specific to this paper.

The impact of a fault is the drop in the fraction of expected messages that surviving readers receive on time. For a fault $v$ injected at time $t_f$, after warm-up $t_w$ and with horizon $T$:

$$
I_{\mathrm{dyn}}(v) = \frac{D_{\mathrm{pre}}}{E_{\mathrm{pre}}} - \frac{D_{\mathrm{post}}}{E_{\mathrm{post}}}. \tag{1}
$$

Here, $D$ counts deliveries within their deadline and $E$ expected deliveries, before ($[t_w, t_f)$) and after the fault ($[t_f, T]$). Messages that a publisher removed by the fault would have sent still count as expected, at its rate before the fault. A publisher that falls silent only because its inputs stop (a cascade) is treated differently: its unsent messages do not count as expected. $I_{\mathrm{dyn}}$ can therefore understate long cascades, which is one reason why we also compare the sets of silent publishers (§5.2).

Some crash effects follow from the deployment plan $\mathcal{P}$ alone and need no simulation. The first baseline, $\mathbf{R}(a)$, is the message rate that readers lose when publisher $a$ stops. It is the rate-weighted reference of [18], without self-subscriptions:

$$
\mathbf{R}(a) = \sum_{t \in \mathrm{pub}(a)} \frac{r_t}{|\mathrm{pub}(t)|}\,|\mathrm{sub}(t)\setminus\{a\}|, \tag{2}
$$

where $r_t$ is the rate of topic $t$, and $\mathrm{pub}(\cdot)$ and $\mathrm{sub}(\cdot)$ are its publishers and subscribers. The second, $\mathbf{R}_{\mathrm{infra}}(x)$, is the share of deliveries lost when a host or broker $x$ crashes and takes down components $F(x)$:

$$
\begin{aligned}
\mathbf{R}_{\mathrm{infra}}(x) &= \frac{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)| \cdot \ell_t(F(x))}{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)|}, \\
  \ell_t(F) &= \begin{cases} 1 & \text{if } \mathrm{routers}(t)\neq\emptyset \wedge \mathrm{routers}(t)\subseteq F, \\ |\mathrm{pub}(t)\cap F|/|\mathrm{pub}(t)| & \text{otherwise.} \end{cases}
\end{aligned} \tag{3}
$$

The loss share $\ell_t$ is thus 1 when all brokers that route topic $t$ have failed, and otherwise the fraction of its publishers that have failed. Its predicted stall set consists of the publishers in $F(x)$.

**Worked example.** Suppose that the `perception` host crashes. The topic `object_tracks` loses its only publisher, so its two readers lose $10 \times 2 = 20$ of the 50 messages per second that surviving readers expect (20 on `object_tracks`, 20 on `imu_data` and 10 on `control_cmd`). Hence $\mathbf{R}_{\mathrm{infra}} = 20/50 = 0.40$, whereas the observed impact was 0.498 (Table S30). The difference is a cascade: the `planner` needs all of its inputs and falls silent too, so that no message on `control_cmd` is expected any more. A baseline that also applies these declared trigger policies gives $20/40 = 0.50$.

## Model-to-System Generation and System-to-Model Calibration

Two transformations (**C2**) connect the model to a running counterpart. *Model to system* (M2S) compiles $\mathcal{G}$ into containers; *system to model* (S2M) estimates a parameter profile $\hat\theta$ for $I_{\mathrm{dyn}}$ from observed traces and never modifies $\mathcal{G}$. The pair is not a symmetric bidirectional transformation [62, 63], and we claim no round-trip laws.

### Model to system (M2S): generating dual-middleware counterparts

M2S takes a well-formed model $\mathcal{G}$, a fault list $\mathcal{F}$ and a transport mode: `dds`, `mqtt` or `auto`, which selects MQTT when the model has `Broker` vertices and peer-to-peer DDS otherwise. It is deterministic and produces three artefacts, $\mathcal{M}: (\mathcal{G}, \mathcal{F}) \mapsto (\mathcal{P}, \mathcal{C}, \mathcal{A})$: a resolved deployment plan $\mathcal{P}$, a Docker bundle $\mathcal{C}$ with one container per modelled host, and timed fault actions $\mathcal{A}$. Features that the middleware cannot reproduce are reported as machine-readable caveats (Table 3).

Topic rates, QoS settings, broker routes, replica roles, trigger policies and mean service times (sized to target utilisation $u = 0.65$) are resolved into $\mathcal{P}$ by the simulators' own functions; both sides thus share them (§5).

The plan is then realised on one of two stacks. On *DDS* (Cyclone DDS 11.0.1), brokerless models become peer-to-peer participants. If a model declares `Broker` vertices, M2S emulates them with relay workers (`BrokerRelay`) that sleep for the planned broker service time, a mode that the confirmatory study does not use. On *MQTT* (Eclipse Mosquitto 2.0.21, MQTT 5.0), each modelled broker runs as one unmodified `mosquitto` daemon. On both stacks, replicated applications run one active replica and warm standbys with a 1 s lease, and timing stubs that either sleep or burn CPU time replace the application logic, under Docker CPU limits that match `cpu_cores`. Containers, middleware topics and trace attributes keep the element IDs of the model, which provides trace links by construction [11, 12].

**Table 3.** M2S mappings from $\mathcal{G}$ and `FaultSpec` to Cyclone DDS 11.0.1, Eclipse Mosquitto 2.0.21 (MQTT 5.0) and Docker chaos actions (Online Resource 1, Tables S2–S3, S26)

| Layer | Model / Fault Construct | Counterpart Realisation |
| --- | --- | --- |
| DDS QoS | `reliability`, `durability`, `history_depth`, `deadline`, `priority`, liveliness | `Reliable` (100 ms max blocking) / `BestEffort`; `Volatile`–`Persistent`; `KeepLast`($d$); `Deadline`; `TransportPriority` (0–3); `Liveliness.Automatic`(1 s) |
| MQTT QoS | `reliability`, `durability`, `deadline`, liveliness | QoS 1 / QoS 0; `retain` (latest 1 sample); `MessageExpiryInterval` ($\ge 1$ s); TCP keepalive ($\ge 2$ s); `priority` and `KeepLast` enforced locally + logged as caveats |
| Topology | Broker, replica, workload mode | Peer-to-peer DDS or emulated `BrokerRelay`; one native `mosquitto` daemon per broker; warm-standby replicas; stubs that sleep or burn CPU time |
| Faults | Host, application, broker and network faults | `docker kill`/`start`/`pause`; polled control files (0.1 s); `tc` ingress drops between disconnected hosts |
| Caveats | Unsupported faults and QoS gaps | Logged as machine-readable `caveats`, never skipped silently |

Forty-four automated tests (Table S6) check four properties. *Plan preservation* (P1): resolved topics, routes, residents and replicas match the simulator's resolution on both stacks. *QoS and caveat mapping* (P2): the generated settings match Table 3. *Fault compilation* (P3): supported faults target the same elements as in the model, and unsupported ones produce caveats. *In-process parity* (P4): without Docker, the stub runtime reproduces the simulator's stall sets and DDS status counters.

### System to model (S2M): calibration and identifiability

$I_{\mathrm{dyn}}$ and both counterparts write the same OpenTelemetry-shaped JSONL trace format (Online Resource 1, §S3), so one parser serves both sides. From traces after warm-up, S2M fits the parameters in Table 4. A parameter without a signature in the trace is not guessed: S2M abstains and keeps the planned value.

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

**Optional estimate for unmodified brokers.** An unmodified broker does not report its internal service time. An optional estimator infers it from the mean transit time $\bar{W}_b$ that clients observe before any subscriber queueing, treating the broker as an M/M/1 queue with arrival rate $\lambda_b$:

$$
S_b = \min\!\left(\frac{\bar{W}_b}{1 + \lambda_b \bar{W}_b},\; \frac{0.80}{\lambda_b}\right). \tag{4}
$$

The cap keeps utilisation $\rho_b = \lambda_b S_b$ at or below 0.80. Using $\bar{W}_b$ directly as the service time would make the simulated queue unstable whenever $\lambda_b \bar{W}_b \ge 1$.

**When do simulator and trace agree?** We compare topic rate, delivery rate, median latency (p50) and tail latency (p95) per topic or reader. A simulated trace is consistent with an observed one if at least 80% of the entities fall within tolerance on every metric and the overall share of missed deadlines is similar:

$$
\mathrm{Cons}(\theta, \tau; \varepsilon) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau; \varepsilon_m\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le \varepsilon_{\mathrm{miss}}. \tag{5}
$$

Here, $\sigma$ is the simulated trace, $\tau$ the observed one, and $s_m$ the fraction of shared entities whose relative error on metric $m$ is at most $\varepsilon_m$. The default tolerances are 5% (topic rate), 10% (delivery rate), 25% (p50), 35% (p95) and $\varepsilon_{\mathrm{miss}} = 0.05$ (Table S4). Calibration and evaluation always use separate traces.

### Drift detection

Drift detection asks not whether the simulator is accurate but whether the running system has changed and S2M should recalibrate. We compare two detectors. The *raw* detector compares new runs with the simulator. Since a constant transport offset alone can exceed the default latency tolerance, its tolerances are widened to $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$, where $q_{0.85}$ is the 85th percentile of the errors in three nominal runs. The *nominal-relative* detector instead compares new runs with the per-entity median of three nominal observed runs. The simulator's constant offset then plays no role, and tolerances stay at their defaults unless the variation between nominal runs requires more.

## Independence-Aware Fidelity Assessment

Because the counterpart is compiled from $\mathcal{G}$, treating every agreement with it as fidelity would be circular [56]. Our main contribution (**C3**) is a method that decides in three steps which agreement counts as fidelity evidence for the simulator (Fig. 3). Steps 1 and 2 ask whether the agreement concerns behaviour that the model does not prescribe, and whether it is close enough. Step 3 asks a different question: does the simulator add predictive value over a simple formula? We count only agreement that passes all three steps. A result that fails only Step 3 does not show that the simulator is unfaithful. It shows that the agreement cannot be credited to the simulated dynamics, because a formula without them does about as well.

![Figure 3](figures/fig3_decision.png)

**Figure 3.** The assessment method as a decision path for one compared quantity, such as crash impact or p95 latency. Only agreement that passes all three steps is counted. Step 3 tests added predictive value; failing it does not show that the simulator is unfaithful

### Step 1: classify mechanisms before comparing traces

Each counterpart mechanism is assigned to one of three classes before any traces are compared (Table 5). A mechanism is *independent* if its behaviour comes from real middleware or the operating system and the model does not prescribe it. It is *shared* if the simulator and the counterpart read the same value or rule from the deployment plan, and *stubbed* if the counterpart replaces the real mechanism with a placeholder.

Some quantities combine classes. In latency, scheduling and transport are independent, whereas service times come from the shared plan or from calibration. Step 2 can still show agreement on such a quantity, and Step 3 then tests whether simulation adds value beyond the service times alone.

**Table 5.** Classification of counterpart mechanisms (C3)

| Counterpart part | Class | What agreement means | Evaluated by |
| --- | --- | --- | --- |
| Middleware delivery, discovery, liveliness, forwarding and reconnection; Linux networking and CPU scheduling; elapsed time; process kills and network cuts | Independent | Candidate for fidelity evidence | C-H1, C-H2, partitions |
| Topic rates, service times, emulated DDS broker relays, queue bounds, failover rule, placement | Shared (same plan) | Agreement by shared construction | Crashes; parameter recovery |
| Trigger policies and handling of late messages | Shared (same configuration) | Agreement by shared construction | Cascades in the standalone applications |
| Application logic | Stubbed | Nothing: real business logic is not tested | Standalone applications, in part |
| End-to-end latency | Independent and shared | Candidate, subject to Step 3 | C-H1, C-H2, latency baseline |

### Step 2: compare one simulated and one observed trace

Each report compares an $I_{\mathrm{dyn}}$ trace with a counterpart trace in three dimensions. For the *steady state*, relative errors per topic or reader are checked against the tolerances of Eq. (5). Eq. (5) is a strict criterion for a whole trace. In Section 7, we use a weaker summary for each latency metric: a topology is within tolerance if the median relative error over its topics (then the median over simulator seeds and evaluation runs) is at most $\varepsilon_m$. Up to half of its topics may therefore exceed the tolerance, and we do not claim that such a topology satisfies Eq. (5). For the *fault response*, the observed impact $I_{\mathrm{obs}}(v)$ applies Eq. (1) to counterpart traces. Impact rankings are compared with Spearman's $\rho$ (only for $n \ge 5$ targets), and the sets of publishers that fall silent, called stall sets, with Jaccard similarity $J$. A publisher counts as stalled when it stays silent until the end of the run for at least $\max(1\,\text{s}, 3/\hat r, 1.5\cdot\text{max pre-fault gap})$, where $\hat r$ is its own rate before the fault. The *middleware status*, for DDS only, counts the entities that report liveliness, deadline or sample-loss events.

### Step 3: test the agreement against closed-form baselines

A closed-form baseline asks “could we have known this without simulating?” It may use the same inputs as the simulator version it is compared with, but no simulated time and no queues. If it predicts the observations about as well as the simulator, the agreement is not counted. On mixed quantities like latency, Step 3 separates simulated dynamics from service times alone; on crashes, a plan-only baseline confirms that the shared plan suffices.

For crashes, the baselines are $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ (Eqs. (2) and (3)); for applications with reactive triggers, we also apply the declared trigger policies, which $\mathbf{R}_{\mathrm{infra}}$ ignores. For latency, a *service-time baseline* predicts the p50 and p95 latency of a topic as quantiles of its subscribers' service-time distributions, weighted equally. On MQTT, it adds the service time of the broker. Both the policy extension and this baseline were added after the main results were known.

“About as well” needs a margin. For latency, we fixed the rule before computing the baseline: the simulator adds value only if it lowers the median relative error by more than 0.05 (Hodges–Lehmann estimate over topologies) and a one-sided exact Wilcoxon test gives $p < 0.05$. A difference of at most 0.05 is not counted as added value, which does not prove equivalence. This test covers all topologies of a block together, whereas the tolerance of Step 2 is checked for each topology, so a result can count for some topologies only. For crashes, we had set no margin, and the comparison there is our judgement. In future studies, baselines and margins should be fixed in the protocol, and the margin should be small compared with the tolerance of Step 2.

Our companion manuscript uses related formulas to check whether a *ranker* merely restates a simulator [18]; here, the *simulator* is tested.

### The method applied to the running example

Consider again the crash of the `perception` host, for which the simulator predicts an impact of 0.498 and 0.498 was observed. A plain comparison would call this excellent fidelity, but the result depends on placement and trigger policies, which are *shared* (Step 1), and the baseline with the declared policies gives 0.500 (Step 3). The agreement shows only that both sides execute the same plan.

Latency in the same pipeline includes independent transport and scheduling, so it is a candidate (Step 1). After calibration, the p95 error was 0.096, well within the 35% tolerance (Step 2). For Step 3, we had to repeat the runs, because the original traces had been overwritten. In the repeat, the p95 error was 0.153 for the simulator and 0.197 for the service-time baseline. This advantage is below our margin of 0.05, so the result is not counted.

## Study Design

Table 6 lists all evidence to which we apply the method. Only its first two rows are confirmatory.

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
| Three standalone applications (Table 10) | Exploratory | 4, 7 and 7 containers | RQ3 | descriptive; crashes shared |

### Versions of the simulator

We compare several versions of $I_{\mathrm{dyn}}$, labelled as in the protocols and in Online Resource 1.

- **Baseline engine** (S0): no broker stations and no host-CPU model.
- **Independent stations** (S1): adds DDS deadlines and replica awareness; no competition within a host.
- **Shared CPU pool** (S2): applications on one host compete for a non-preemptive CPU pool, and brokers are stations with their planned service time. On MQTT, we call it *planned broker times*.
- **Calibrated versions** (S3), fitted on a separate counterpart trace. On DDS, these are *calibrated independent stations* (S3$_{\mathrm{S1}}$) and the *calibrated shared pool* (S3$_{\mathrm{S2}}$). On MQTT, *abstaining calibration* (S3$_{\mathrm{abstain}}$) leaves the broker time at its planned value, whereas *transit calibration* (S3$_{\mathrm{transit}}$) estimates it with Eq. (4).

### Confirmatory study

The pre-specified confirmatory study (Part V of the protocol file) comprises 124 Docker runs in three blocks (Table 7). C-H1 and C-H2 test two proposed improvements of simulator timing. C-H3 tests the drift detector and, because it compares counterpart runs only, is not evidence of simulator fidelity. The topology is the unit of analysis: repeated runs of a topology are not counted as separate observations.

**Table 7.** Design of the confirmatory study. All runs last 35 s with a 5 s warm-up. Calibration and evaluation runs are separate. HL: Hodges–Lehmann estimate

| Block | Question | $n$ (runs) | Setup | Decision rule |
| --- | --- | --- | --- | --- |
| **C-H1** | Does a shared CPU pool reduce latency error compared with independent stations? | 8 (32) | Brokerless DDS; stubs that burn CPU time; one CPU core per host; planned load of the busiest host $u \approx 0.75$; 1 calibration and 3 evaluation runs | C-H1a (primary, p50, one-sided): Holm-adjusted $p < 0.05$, HL $> 0$ and $\ge 6/8$ wins. C-H1b (secondary, p95): two-sided. Exact Wilcoxon tests |
| **C-H2** | Does transit calibration of the broker reduce latency error? | 8 (32) | Native Mosquitto; stubs that sleep; 1 calibration and 3 evaluation runs | Four one-sided exact Wilcoxon tests (p50 and p95, against planned broker times and abstaining calibration): Holm-adjusted $p < 0.05$, HL $> 0$ and median delivery error $\le 0.05$ |
| **C-H3** | Does nominal-relative drift detection avoid false alarms and detect a global $1.50\times$ slowdown? | 12 (60) | 6 DDS and 6 MQTT topologies; per topology, 3 nominal fitting runs, 1 held-out nominal run and 1 run with all application service times slowed | C-H3a: false positives $\le 1/12$ and median p50 tolerance $\le 0.30$. C-H3b: recall $\ge 10/12$ (binomial $p < 0.02$ vs. 0.50), at least the raw recall, and p50 tolerances narrower than raw (Wilcoxon $p < 0.01$) |

Eight of the 16 topologies were generated for this study and not used during development. The other eight are existing models run with fresh seeds, from only six base models, because EdgeX and Home Assistant appear in both C-H1 and C-H2. For C-H1, we removed the brokers from the four existing models (ATM, Autoware, EdgeX and Home Assistant) so that they run as peer-to-peer DDS.

The program that ran the containers contains no simulator, calibration or statistics code, which a unit test checks. It shuffles the run order but keeps the five C-H3 runs of each topology in one session. A run is valid only if its containers stay alive and its topic rates are within 10% of the plan, and analysis can start only after all traces have been sealed with SHA-256 checksums. Simulator results are medians over five seeds. All runs used one Linux machine (Intel Core i7-1370P, 20 logical CPUs, 30 GiB RAM, Docker 29.1.3).

**Protocol specification and deviations.** All protocols are kept in one file in our public Git repository [16]. No external registry was used, so we do not claim formal preregistration. Table S5c documents four facts that bear on how the results should be read. (i) The protocols of the confirmatory study and of H2.3-rep were written before the runs but committed only afterwards, by about 6 and 20 hours, and have no independent timestamp from before execution. (ii) The reported sweep is the second one. A path error had left all trace archives of the first sweep empty, and it was discarded before any simulator comparison was possible. (iii) Between the two sweeps, one validity rule was changed, because it had rejected all nine runs of one MQTT topology on the grounds that native brokers write no trace records. (iv) The raw comparator in C-H3 used one simulator seed instead of five; the follow-up study repeated this comparison with five seeds and reached the same conclusion.

### Earlier and follow-up studies

Study 1 was inconclusive on whether the shared CPU pool ranks publisher crashes better than the baseline engine (one-sided $p = 0.098$), but its archived traces provide the crash benchmark in Fig. 5. Study 2 had four protocol deviations, so we repeated its latency and calibration hypotheses with full safeguards as H2.1-rep and H2.3-rep. An ablation of H2.1-rep then showed that most of the apparent latency gain came from sleep times in our own emulated DDS broker relays (Table S21), which is why the confirmatory study uses only brokerless DDS and native Mosquitto. The follow-up study (Part VI) was designed after the confirmatory results were known and reuses the same topologies, so we report it only descriptively. Table S5b lists every hypothesis and outcome of all studies, including the inconclusive and negative ones.

## Evaluation

The evaluation uses 33 architecture models and three standalone applications [16]. The models are a synthetic ATM system at five sizes (29–444 components; 74 in the default version) and its two-tier switch variant (`atm_two_tier`), twelve generated domain topologies, two generated topologies for size tests (29 and 960 components), five hand-curated models inspired by open-source systems (Autoware, EdgeX, Home Assistant, Train-Ticket and cloud microservices), and the eight topologies generated for the confirmatory study. We wrote the three standalone applications ourselves, without using the SaG code.

### Overview of outcomes

Neither proposed improvement of the simulator was confirmed, whereas the drift detector and parameter recovery met their criteria (Table 8). None of these confirmed results is evidence of simulator fidelity.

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

We check consistency with 156 automated tests rather than a formal proof (Table S6). They cover the well-formedness rules on all 33 models and on malformed graphs, the rule-by-rule agreement of derived dependencies between implementations, the separation of raw and derived relations, the M2S properties, and the hybrid-verification, drift-detection and blinding logic. During development, these tests exposed three silent defects, all now fixed. The change simulator applied only one of the seven rules, which set all of its scores to zero. Rule 1 counted a topic twice when it was reachable both directly and through a library. In one standalone application, a misspelled key turned an all-of trigger into any-of.

### RQ2: Parameter recovery and drift detection

**Parameter recovery.** On synthetic ATM traces, S2M recovered topic rates within 3%, service times within 1%, and all observable trigger policies, and it abstained on staleness windows and periodic burstiness, as intended. H2.3-rep then tested recovery through real Cyclone DDS, with 40% of the topic rates shifted by $+50\%$ or $-35\%$ and the service time on the busiest host doubled. On separate traces, calibration reduced the delivery error in all 14 topologies, from a median of 6.2% to 1.8%. Because the perturbed values belong to the shared plan, this shows parameter recovery, not simulator fidelity.

**Drift detection (confirmatory, C-H3).** With default tolerances, the raw detector raised an alarm on every nominal run, because of the constant offset between observed and simulated latency (Table S11c). Wider tolerances remove these alarms, but the median p50 tolerance then grows to 56.0%. The nominal-relative detector avoids the offset. Its tolerances stayed at the declared 25% (p50) and 35% (p95) on every topology. It raised no alarm on 12 held-out nominal runs (C-H3a) and found all 12 global $1.50\times$ slowdowns (C-H3b).

Three limits apply. The raw detector also found all 12 slowdowns, so the benefit is narrower tolerances, not better recall. Evidence for milder or local slowdowns is only exploratory (in the follow-up study, 12 of 12 detected for a $1.50\times$ slowdown of one host and for a global $1.25\times$ slowdown, against 10 of 12 each for the raw detector). Finally, the nominal runs must reflect the current host load, since week-old runs caused a false alarm on a saturated host in one exploratory test (Table S24).

### RQ3, part 1: Behaviour with independent mechanisms

**Shared CPU pools on DDS (confirmatory, C-H1).** Co-located applications compete for one core, so we expected the shared CPU pool to reduce the median latency error. The opposite trend appeared (Fig. 4). The p50 error improved on only 1 of 8 topologies, and its median rose from 0.349 to 0.677; the p95 error increased on all 8, with a median rising from 0.244 to 0.861.

CPU saturation does not explain this. The busiest container did reach about 101% of its core on three topologies, although we had planned a load of about 75% (Table S28a), but the shared pool also increased the p95 error on each of the five others. Saturation did affect the independent stations: their uncalibrated p95 error stayed within 35% on all five unsaturated topologies and on none of the three saturated ones.

Calibration did not rescue the shared pool either: its median errors grew to 1.193 (p50) and 1.727 (p95). Measured service times may already contain the waiting caused by CPU contention, which the pool would then count twice, but the pool with planned service times failed as well. In the follow-up study, a pool with exact processor sharing, fitted to CPU time without waiting, was still worse than calibrated independent stations on all 8 topologies (Table S29). We have not established the cause, only that the tested CPU-pool models do not represent single-core container execution here.

![Figure 4](figures/fig4_ch1_cpu.png)

**Figure 4.** Latency errors on the eight DDS topologies of C-H1. Arrows lead from independent stations to the shared CPU pool. Crosses show the service-time baseline, computed from the same calibration run as the triangles. Dashed lines mark the tolerances. $^{\star}$Generated for this study. †Busiest container saturated its core (about 101% CPU)

**Calibrated latency on DDS (post hoc).** Calibrated independent stations reached a median p95 error of 0.119, with 7 of 8 topologies within the 35% tolerance. Step 3 qualifies this apparent success. The service-time baseline, which uses the same calibration data but no queueing and no simulation, is also within 35% on 7 of 8 topologies (Table 9). The simulator had the lower error on 7 of 8 ($p = 0.008$), but its median advantage of 0.040 is below our margin, so we do not count the p95 result as fidelity evidence. This does not mean that the simulator is unfaithful or that the agreement was built in, only that calibrated service times alone predict tail latency almost as well. Without calibration, the comparison was inconclusive (Table S31).

**Table 9.** Step 3 for latency: simulator against service-time baseline on the eight topologies each of C-H1 (DDS, calibrated independent stations) and C-H2 (MQTT, planned broker times). A positive HL value favours the simulator. Verdicts use one-sided tests, whereas the confidence intervals are two-sided (Online Resource 1, Table S31)

| Metric |  |  | HL and 95% CI | Verdict (margin 0.05) |  |  |
| --- | --- | --- | --- | --- | --- | --- |
|  | Simulator | Baseline | Simulator | Baseline |  |  |
| DDS p95 | 0.119 | 0.166 | 7/8 | 7/8 | $+0.040$ [$+0.017, +0.064$] | advantage below margin; not counted |
| DDS p50 | 0.286 | 0.401 | 4/8 | 2/8 | $+0.077$ [$+0.049, +0.138$] | simulator adds value |
| MQTT p95 | 0.278 | 0.363 | 7/8 | 3/8 | $+0.121$ [$+0.019, +0.159$] | simulator adds value |
| MQTT p50 | 0.351 | 0.485 | 2/8 | 1/8 | $+0.109$ [$-0.068, +0.236$] | simulator adds value |

*Median error*

*Within tolerance*

Median latency gave the reverse pattern. The simulator had the lower p50 error on all 8 topologies ($p = 0.004$), and the advantage of 0.077 exceeds the margin, so simulated queueing appears to add information. However, only 4 of 8 topologies met the 25% tolerance of Step 2. We count this as limited fidelity evidence, and only for those four.

A second counterpart run predicts the evaluation runs far better, with median errors of 0.033 (p50) and 0.045 (p95), so much of the remaining error is not random variation. Part of it may be the transport floor of 0.65–3.36 ms, which the simulator does not model (Table S18).

**Broker calibration on Mosquitto (confirmatory, C-H2).** Transit calibration did not improve latency reliably. It improved p50 on 4 of 8 topologies and p95 on 3 of 8, and although its median p50 error was the lowest of all versions (0.300, against 0.351 with planned broker times), its median p95 error was the highest (0.320, against 0.278). The baseline engine had the lowest p95 error (0.247; Table S28b).

Mosquitto probably forwards a message within microseconds, so that most of the observed transit time is a fixed offset, which an M/M/1 queue describes poorly. We have not established this as the cause, and a simpler fixed-delay estimate in the follow-up study was not confirmed either (Table S5b). All four p50 improvements were on existing models and none on the new ones, a pattern we noticed after seeing the results and cannot explain. Abstention therefore remains the default.

**Latency on Mosquitto against the baseline (post hoc).** With planned broker times and no calibration, the simulator was within 35% on 7 of 8 topologies for p95. The baseline adds the same broker times to the service times, without queueing; we committed its rule before computing the result. The simulator had the lower error on 7 of 8 topologies ($p = 0.012$, uncorrected), and the advantage of 0.121 exceeds the margin (Table 9). We count this as limited fidelity evidence, and only for those seven topologies. Two findings weaken it: with either calibrated version, the same comparison was inconclusive ($p = 0.074$ each), and the baseline engine had a lower median error without any broker stations, so the result does not support our broker model. For p50, the simulator also beat the baseline, but only 2 of 8 met the tolerance.

The $p$-values of these post hoc tests are uncorrected. The p50 result on DDS also holds after a Holm correction over all four DDS comparisons in Table S31 ($p = 0.016$). The p95 result on MQTT does not hold after a correction over all six MQTT comparisons ($p = 0.059$), although the comparison with planned broker times had been named as the deciding one before the result was computed. The evidence for MQTT is therefore the weaker of the two.

**Network partitions (exploratory).** We cut the network for ten seconds on seven DDS topologies and, for three of them, also on Mosquitto (Tables S13, S26). Reconnection added a median lag of 0.21–4.39 s on DDS and 0.68–2.14 s on Mosquitto, whereas reliable delivery shortened outages by replaying buffered messages. These effects work in opposite directions, so the simulator models partitions only partly: adding a single reconnection delay to $I_{\mathrm{dyn}}$ improved the impact error on only 3 of 5 held-out topologies.

### RQ3, part 2: Agreement by shared construction

**Crash rankings.** Crash effects depend mainly on placement, routing and trigger policies, which both sides read from the same plan. The simulator ranked the crashes of Study 1 very well, but so did the closed-form baselines. For publisher crashes, $\mathbf{R}$ reached a median $\rho$ of 0.931, against 0.916 for the simulator. For broker and host crashes, $\mathbf{R}_{\mathrm{infra}}$ reached 0.993, against 0.984, and matched the stall sets at least as well on all 8 topologies (Fig. 5). Since crashes follow shared placement and routing and a plan-only formula matches simulation, this agreement is shared construction, not fidelity evidence.

In Study 2, the simulator again ranked the impacts well (median $\rho = 0.979$), but the observed impact of each target was not saved, so the baseline can only be bounded (Table S11b) and we do not count this agreement either. The dependency view and the graph simulators correlated less with observed message loss ($\rho = 0.40$–$0.65$; Table S23), because they rank by QoS-weighted criticality, not by message rate.

![Figure 5](figures/fig5_infra.png)

**Figure 5.** Infrastructure crashes in Study 1 (8 topologies, 172 targets, observed repetition 0 only; Online Resource 1, Table S11): simulator (circle) and closed-form baseline $\mathbf{R}_{\mathrm{infra}}$ (diamond), each compared with the observed counterpart. Both axes start at 0.88, not at zero

**Mosquitto crashes (exploratory).** In 13 crash tests on three brokered topologies, the simulator and $\mathbf{R}_{\mathrm{infra}}$ both matched all observed stall sets, with median impact errors of 0.011 and 0.014 (Table S26). The simulated impact was clearly wrong twice. On Home Assistant, traffic moved to a standby broker that S2M had not been able to calibrate, and its planned service time saturated the simulated queue (impact 0.899, against 0.179 observed). On Healthcare, the failed broker also carried the replica heartbeats, so that all 20 standby replicas became active at once and duplicated deliveries (0.235 simulated, $-0.142$ observed). This split-brain comes from our generator, not from MQTT, and $\mathcal{G}$ does not represent it.

**Cascades in standalone applications (exploratory).** The generated stubs share their trigger logic with the simulator. To test cascades without them, we wrote two DDS robotics applications, one of which is the running example, and one MQTT building-automation application. The simulator predicted the stall sets of all 15 crashes exactly (Table 10). This is still shared construction, because we also declared the trigger policies in the models. $\mathbf{R}_{\mathrm{infra}}$ alone, which ignores these policies, matched only 7 of 15 stall sets; with the policies added, it matched all 15, with the same median impact error as the simulator (0.001; Table S30). The simulator therefore executes declared policies correctly, but it does not discover them. S2M, which does not read them, recovered four of eight any-of or all-of policies from crash traces, gave no result for three, and returned an equivalent policy for one (Tables S15, S25, S27).

**Table 10.** Exploratory results on three standalone applications written by the authors: latency errors after calibration, and crashes whose stall set was predicted exactly (Online Resource 1, Tables S15, S25, S27 and S30)

| Application | p50 error | p95 error | Stall sets: simulator | Stall sets: $\mathbf{R}_{\mathrm{infra}}$ | Stall sets: $\mathbf{R}_{\mathrm{infra}}$ + policies |
| --- | --- | --- | --- | --- | --- |
| DDS pipeline (4 containers) | 0.368 | 0.096 | 3/3 | 1/3 | 3/3 |
| DDS mesh (7 containers) | 0.468 | 0.389 | 6/6 | 3/6 | 6/6 |
| MQTT building automation (7 containers) | 0.214 | 0.238 | 6/6 | 3/6 | 6/6 |

Calibrated latency was mixed, and only the MQTT application met both tolerances; with one application, no baseline test of added value is possible (Table S31).

### RQ4: Cost of twin services and counterpart

Graph checks and graph simulators took at most 1.01 s, reached by the change gate on models with 29–444 components, and queue-flow simulation took 1.5–4.3 s per fault (Table S32). Hybrid verification of `atm` took 107.4 min, screening 39 faults in simulation and testing only 8 of them on Docker, about one fifth of an exhaustive test. The 124 runs of the confirmatory study took 95.3 min. This suggests a staged use: graph checks for each commit, simulation for each change set, a Docker shortlist at milestones, and full sweeps offline.

## Discussion and Threats to Validity

### Implications for model-driven twin engineering

When a simulator and a running counterpart are derived from one model, their agreement shows that the generators are consistent, not that the simulator is faithful. A model-driven workflow should therefore record which counterpart mechanisms are independent of the model, shared with it, or stubbed.

Simple baselines should be part of that routine, because three strong-looking results weakened when we checked for a simpler explanation. Formulas over the deployment plan matched crash rankings with $\rho > 0.9$. An earlier latency gain came mostly from sleep times in our emulated brokers (§6.3). Tail latency on DDS was predicted almost as well by service times alone, as we found only by applying Step 3 to our best result. Both baselines and margins should be fixed beforehand, which we did not do.

These results also indicate when discrete-event simulation is worth its cost. For crashes, the closed-form baselines suffice when declared trigger policies are included for reactive components. For tail latency on DDS, calibrated service times alone give a similar estimate. Simulation helps for tail latency on MQTT and for median latency on DDS, but this evidence is limited and post hoc, and accuracy must be checked per system. Queue overflow and back-pressure were not triggered and remain unvalidated. The drift detector is confirmed only within one session and for a global $1.50\times$ slowdown on this testbed.

The fidelity evidence that remains for this simulator and this testbed is therefore limited. For tail latency on DDS, the simulator was within tolerance on most topologies, but calibrated service times alone did nearly as well. A plain comparison would have led us to a stronger claim. The counterpart remains useful to check declared policies and expose missing mechanisms such as reconnection lag, message replay and replica split-brain.

### From prototype to deployed twin instance

The metamodel, the trace format, the calibrator with its drift detector, and the assessment method are intended for reuse in a deployed digital twin instance, but we have not tested this transfer. An instance would need instrumented production services in place of the stubs, continuous telemetry, detection of topology changes, and actuation approved by an engineer, which we have only designed. The classification in Table 5 would then have to be repeated, because stubbed mechanisms would become independent.

### Threats to validity

**Construct validity.** The classification in Table 5 is our own judgement, and other analysts might classify some mechanisms differently. For crashes, “about as well” has no predefined margin. For latency, the added-value verdict depends on the margin: the confidence interval for p95 on DDS ([$+0.017, +0.064$]) includes values above 0.05, and those for p50 on DDS ([$+0.049, +0.138$]) and p95 on MQTT ([$+0.019, +0.159$]) include values below it, so another margin could change the verdict. Observed impact $I_{\mathrm{obs}}$ uses the same definition of delivery loss as $I_{\mathrm{dyn}}$, and Jaccard similarity ignores partial stalls. We assess timing by p50 and p95 at fixed planned loads, not by jitter or under varying load. The five models inspired by open-source systems use documented component names, but we chose their rates, QoS and placement. The ATM model and the topologies generated for the confirmatory study are synthetic.

**Internal validity.** H2.3-rep and the confirmatory study have no independent timestamp from before execution (§6.2, Table S5c), and blinding and sealing cannot replace one. The first sweep of the confirmatory study was deleted, so our account of it rests on a local session log. The service-time baseline was defined after the confirmatory results were known. Its rule was fixed before it was computed, but for DDS the rule and the result were committed together, so this order cannot be verified independently; for MQTT and the standalone applications, the rule was committed and pushed first. We offer possible reasons for the unconfirmed results in C-H1 and C-H2, but we have not established them. In C-H1, three topologies ran at a higher load than planned.

**External validity.** All Docker experiments ran on one Linux workstation over a local bridge, without physical network cards, propagation delay, switches or clock skew between hosts. Injected faults were limited to kills, pauses and dropped packets. The three standalone applications are small, run on a single host, were instrumented by hand, and were written by us together with their models. Kafka, C++ and ROS 2 back-ends were not tested, and Rule 7 is exercised only on `atm_two_tier`.

**Conclusion validity.** The topologies were generated or selected by hand, not sampled at random, so $p$-values describe this corpus only. The 16 topologies of the confirmatory study come from 14 base models and are therefore not fully independent. Its blocks have only 8 to 12 topologies, and intervals are wide: zero false alarms in 12 runs is compatible with a true rate of up to 26.5%. An unconfirmed hypothesis in such a small sample is not proof that no effect exists.

## Conclusion

Before deployment, a digital twin prototype can often be compared only with a counterpart generated from the same model. For this situation, we presented an *independence-aware fidelity assessment method* (**C3**), which classifies mechanisms as independent, shared or stubbed and tests simulator results against closed-form baselines. It builds on a graph metamodel (**C1**) and on generated DDS and MQTT counterparts with trace-based calibration (**C2**).

The method changed what we can claim. Crash agreement reflected shared construction and matched closed-form baselines. On DDS, calibrated tail latency met tolerance on seven of eight topologies, but a service-time formula did nearly as well, showing no clear added value. The fidelity evidence that remains is limited and post hoc: median latency on four of eight DDS topologies and tail latency on seven of eight MQTT topologies. Neither timing improvement was confirmed, and drift detection is monitoring, not fidelity.

These findings are limited to a single workstation and to generated or hand-curated models. Future work will extend the evaluation to several hosts and further middleware, improve the CPU, broker and partition models, and study the transition to a deployed twin instance. When a model and its counterpart share an origin, their agreement should be assessed for independence before it is called fidelity.

## Declarations

**Funding.** No funds, grants or other support were received.

**Competing interests.** I. O. Yigit is employed by HAVELSAN, which had no role in the design, conduct or reporting of this study. The authors have no other relevant financial or non-financial interests to disclose.

**Ethics approval and consent to participate/publish.** Not applicable.

**Author contributions.** **Ibrahim Onuralp Yigit:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Visualization. **Feza Buzluca:** Conceptualization, Methodology, Validation, Writing – review and editing, Supervision.

**Data and code availability.** The SaG framework is available at https://github.com/onuralpyigit/software-as-a-graph [16], release `edt-sosym-submission-v1`. The repository contains Online Resource 1 (`docs/research/edt-sosym/SUPPLEMENT.md`), the study protocols (`docs/research/fidelity/PREREGISTRATION.md`), the topologies generated for the confirmatory study (`data/scenarios_confirmatory/`), the run manifests, logs and result summaries (`results/`, mapped to studies and tables in `results/README.md`), the three standalone applications (`examples/independent_*`) and the reproduction scripts (`reproduce/`). The sealed traces of Parts III–VI (606 MiB) are archived on Zenodo (https://doi.org/10.5281/zenodo.25668453). The Study 1 traces (about 12 GB) are archived there separately (https://doi.org/10.5281/zenodo.25668455).

**Prior and concurrent work.** This paper extends the graph model of Yigit & Buzluca [17]. A companion manuscript is under review at the Journal of Systems and Software [18]. Section 1 lists the shared background; the two manuscripts report no common experimental result. A separate tool paper in preparation covers modelling, diagnosis and refactoring. It does not include the twin method or experiments presented here.

**Use of generative AI.** During the preparation of this work, the authors used Anthropic's Claude (including Claude Opus 5.5 and 5.6) and Google's Gemini (including Gemini Neon and Hydrogen) to draft and revise manuscript text, for LaTeX typesetting and formatting, for internal peer-review checks, and to develop reproduction and analysis scripts. The authors proposed the hypotheses of the confirmatory study and approved the experiment plan before execution. The hypotheses were tested with AI assistance. Working from that plan, a Gemini-based coding assistant drafted the protocol text, wrote the study scripts, and launched the container runs and the analysis. It also diagnosed the fault in the discarded first sweep and made the corrections described in Table S5c. The authors reviewed, edited and verified the AI-assisted text, code, figures and reported numbers against archived experimental artefacts and automated tests. The research questions, the interpretation of results and all scientific claims are the authors' own, and the authors take full responsibility for the content of the publication.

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
16. Ibrahim Onuralp Yigit and Feza Buzluca. Software-as-a-Graph [software]. GitHub, https://github.com/onuralpyigit/software-as-a-graph (accessed 20 December 2026), 2026a. Release edt-sosym-submission-v1; protocol commits and execution dates are listed in Online Resource 1, Table S5c.
17. Ibrahim Onuralp Yigit and Feza Buzluca. A graph-based dependency analysis method for identifying critical components in distributed publish–subscribe systems. In *Proc. IEEE Int. Conf. on Recent Advances in Systems Science and Engineering (RASSE)*, pages 1–9, 2025. https://doi.org/10.1109/RASSE64831.2025.11315354.
18. Ibrahim Onuralp Yigit and Feza Buzluca. Software-as-a-Graph: When does graph learning improve cascade-impact ranking in publish–subscribe systems? Manuscript under review at the Journal of Systems and Software, 2026b.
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
36. Gordon Blair, Nelly Bencomo, and Robert B. France. Models@run.time. *IEEE Computer*, 42 (10): 22–27, 2009. https://doi.org/10.1109/MC.2009.326.
37. Nelly Bencomo, Sebastian Götz, and Hui Song. Models@run.time: a guided tour of the state of the art and research challenges. *Software and Systems Modeling*, 18 (5): 3049–3082, 2019. https://doi.org/10.1007/s10270-018-00712-x.
38. Katerina Goseva-Popstojanova and Kishor S. Trivedi. Architecture-based approach to reliability assessment of software systems. *Performance Evaluation*, 45 (2–3): 179–204, 2001. https://doi.org/10.1016/S0166-5316(01)00034-7.
39. Julien Delange and Peter Feiler. Architecture fault modeling with the AADL Error-Model Annex. In *Proc. 40th EUROMICRO Conf. on Software Engineering and Advanced Applications (SEAA)*, pages 361–368, 2014. https://doi.org/10.1109/SEAA.2014.20.
40. Object Management Group. UML profile for MARTE: Modeling and analysis of real-time embedded systems, version 1.2. Technical Report formal/19-04-01, Object Management Group, 2019.
41. Steffen Becker, Heiko Koziolek, and Ralf Reussner. The Palladio component model for model-driven performance prediction. *Journal of Systems and Software*, 82 (1): 3–22, 2009. https://doi.org/10.1016/j.jss.2008.03.066.
42. Christopher S. Timperley, Tobias Dürschmid, Bradley Schmerl, David Garlan, and Claire Le Goues. ROSDiscover: Statically detecting run-time architecture misconfigurations in robotics systems. In *2022 IEEE 19th International Conference on Software Architecture (ICSA)*, pages 112–123, 2022. https://doi.org/10.1109/ICSA53651.2022.00019.
43. André Santos, Alcino Cunha, and Nuno Macedo. The high-assurance ROS framework. In *Proc. IEEE/ACM 3rd Int. Workshop on Robotics Software Engineering (RoSE)*, pages 37–40. IEEE, 2021. https://doi.org/10.1109/RoSE52553.2021.00013.
44. Christoph Rathfelder, Benjamin Klatt, Kai Sachs, and Samuel Kounev. Modeling event-based communication in component-based software architectures for performance predictions. *Software and Systems Modeling*, 13 (4): 1291–1317, 2014. https://doi.org/10.1007/s10270-013-0316-x.
45. Yuya Maruyama, Shinpei Kato, and Takuya Azumi. Exploring the performance of ROS2. In *Proc. 13th Int. Conf. on Embedded Software (EMSOFT)*, pages 5:1–5:10. ACM, 2016. https://doi.org/10.1145/2968478.2968502.
46. Tobias Kronauer, Joshwa Pohlmann, Maximilian Matthé, Till Smejkal, and Gerhard P. Fettweis. Latency analysis of ROS2 multi-node systems. In *Proc. IEEE Int. Conf. on Multisensor Fusion and Integration for Intelligent Systems (MFI)*, pages 1–7. IEEE, 2021. https://doi.org/10.1109/MFI52462.2021.9591166.
47. Daniel Casini, Tobias Blaß, Ingo Lütkebohle, and Björn B. Brandenburg. Response-time analysis of ROS 2 processing chains under reservation-based scheduling. In *Proc. 31st Euromicro Conf. on Real-Time Systems (ECRTS)*, volume 133 of *LIPIcs*, pages 6:1–6:23, 2019. https://doi.org/10.4230/LIPIcs.ECRTS.2019.6.
48. Harun Teper, Mario Günzel, Niklas Ueter, Georg von der Brüggen, and Jian-Jia Chen. End-to-end timing analysis in ROS2. In *Proc. IEEE Real-Time Systems Symposium (RTSS)*, pages 53–65. IEEE, 2022. https://doi.org/10.1109/RTSS55097.2022.00015.
49. Jürgen Walter, Christian Stier, Heiko Koziolek, and Samuel Kounev. An expandable extraction framework for architectural performance models. In *Companion Proc. 8th ACM/SPEC International Conference on Performance Engineering (ICPE)*, pages 165–170. ACM, 2017. https://doi.org/10.1145/3053600.3053634.
50. Manar Mazkatli, Martin Armbruster, David Monschein, Robert Heinrich, and Anne Koziolek. Continuous integration of architectural performance models with parametric dependencies – the CIPM approach. *Automated Software Engineering*, 32 (2): 54, 2025. https://doi.org/10.1007/s10515-025-00521-9.
51. Bob Lantz, Brandon Heller, and Nick McKeown. A network in a laptop: rapid prototyping for software-defined networks. In *Proc. 9th ACM SIGCOMM Workshop on Hot Topics in Networks (HotNets-IX)*, pages 19:1–19:6. ACM, 2010. https://doi.org/10.1145/1868447.1868466.
52. Manuel Peuster, Holger Karl, and Steven van Rossem. MeDICINE: Rapid prototyping of production-ready network services in multi-PoP environments. In *Proc. IEEE Conference on Network Function Virtualization and Software Defined Networks (NFV-SDN)*, pages 148–153. IEEE, 2016. https://doi.org/10.1109/NFV-SDN.2016.7919490.
53. Ali Basiri, Niosha Behnam, Ruud de Rooij, Lorin Hochstein, Luke Kosewski, Justin Reynolds, and Casey Rosenthal. Chaos engineering. *IEEE Software*, 33 (3): 35–41, 2016. https://doi.org/10.1109/MS.2016.60.
54. Christopher S. Meiklejohn, Andrea Estrada, Yiwen Song, Heather Miller, and Rohan Padhye. Service-level fault injection testing. In *Proc. ACM Symposium on Cloud Computing (SoCC)*, pages 388–402. ACM, 2021. https://doi.org/10.1145/3472883.3487005.
55. Paula Muñoz, Manuel Wimmer, Javier Troya, and Antonio Vallecillo. Measuring the fidelity of a physical and a digital twin using trace alignments. *IEEE Transactions on Software Engineering*, 50 (12): 3122–3145, 2024. https://doi.org/10.1109/TSE.2024.3462978.
56. Robert G. Sargent. Verification and validation of simulation models. *Journal of Simulation*, 7 (1): 12–24, 2013. https://doi.org/10.1057/jos.2012.20.
57. Jack P. C. Kleijnen. *Design and Analysis of Simulation Experiments*. Springer, 2nd edition, 2015. https://doi.org/10.1007/978-3-319-18087-8.
58. Marc C. Kennedy and Anthony O'Hagan. Bayesian calibration of computer models. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 63 (3): 425–464, 2001. https://doi.org/10.1111/1467-9868.00294.
59. Beno\^it Combemale, Steffen Zschaler, Jean-Michel Bruel, Christopher Burr, Adelaide De Vecchi, Aidan Dures, Sophie Ebersold, Rym M'Hallah, Pascale Vicat-Blanc, and Bofan Zhang. A dual-lens conceptual framework for digital twin V&V. In *Proceedings of the ACM/IEEE 29th International Conference on Model Driven Engineering Languages and Systems Companion (MODELS Companion '26)*, pages 460–464. ACM, 2026. https://doi.org/10.1145/3837062.3839091.
60. Corentin Friedrich, Andrés Lombana, Jérôme Fasquel, Charlie Schlick, Nora Bennani, and Mouhcine Mendil. CoFMPy: A python framework for rapid prototyping of FMI-based digital twins. In *2025 ACM/IEEE 28th International Conference on Model Driven Engineering Languages and Systems Companion (MODELS-C)*. IEEE, 2025. https://doi.org/10.1109/MODELS-C68889.2025.00027.
61. Team SimPy. Simpy: Discrete event simulation for Python [software]. Version 4.1.1, https://pypi.org/project/simpy/4.1.1/ (accessed 9 September 2026), 2023.
62. Krzysztof Czarnecki, J. Nathan Foster, Zhenjiang Hu, Ralf Lämmel, Andy Schürr, and James F. Terwilliger. Bidirectional transformations: A cross-discipline perspective. In *Theory and Practice of Model Transformations (ICMT 2009)*, volume 5563 of *LNCS*, pages 260–283. Springer, 2009. https://doi.org/10.1007/978-3-642-02408-5_19.
63. Perdita Stevens. Bidirectional model transformations in QVT: semantic issues and open questions. *Software and Systems Modeling*, 9 (1): 7–20, 2010. https://doi.org/10.1007/s10270-008-0109-9.
