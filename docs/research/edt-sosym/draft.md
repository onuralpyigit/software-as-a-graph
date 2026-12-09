# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Container Counterpart

---

**Authors:** Ibrahim Onuralp Yigit and Feza Buzluca  
**Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins*  
*KaTeX-safe Markdown mirror generated directly from `latex/sections/*.tex` (19-page manuscript, 4 figures, 7 tables, 54 references).*

## Abstract

Distributed publish–subscribe systems, such as OMG Data Distribution Service (DDS) deployments, fail through cascades visible only at runtime. We present a model-driven method for a pre-deployment architectural digital twin prototype built around one typed graph metamodel with enforced structural and static semantic checks. One model yields a structural view for four failure and change simulators, a dependency view derived by seven formalised rules, and a generated Docker + Cyclone DDS counterpart. A system-to-model calibrator maps a shared trace schema back to a discrete-event queue-flow simulator and abstains on unidentifiable parameters. Because the counterpart shares the model, we separate independent from shared mechanisms and count only independent agreement as fidelity evidence. Across 13 full-rate topologies, a blinded, randomised replication confirmed median-latency error reduction on 11 of 13 (36% to 23%; 4 above 25%). A five-arm ablation showed broker-relay stations drove 97% of that sleep-stub gain, whereas 1-core CPU-capped controls isolated host-CPU contention, cutting 95th-percentile (p95) error on 3 of 4 topologies and median error on the 2 most contended. Partitions exposed unmodelled rediscovery lag and reliable retransmission, while crash rankings matched closed-form references (consistency, not fidelity). Blinded calibration cut delivery error on 14 of 14 perturbed topologies (6.2% to 1.8%); noise-calibrated tolerances eliminated drift false positives (0/11) while detecting slowdowns from 1.25$\times$. On an independent four-container DDS pipeline, calibration cut p95 error to 9.6%, matched reactive stalls and recovered trigger policies.

**Keywords:** Digital twin engineering; Model-driven engineering; Multi-view modelling; Publish–subscribe middleware; Simulation fidelity; Calibration

## Introduction

Publish–subscribe middleware—including OMG DDS [1], ROS 2 [2], Kafka [3] and MQTT [4]—underlies mission-critical systems such as air traffic management (ATM), autonomous vehicles and industrial control. Decoupling producers from consumers in space, time and synchronisation [5] aids evolution but hides non-local failure modes whose cascades emerge only in deployment. Because continuous delivery rarely maintains a full staging environment for every change [6], architectural risk is often assessed without executable evidence.

Digital twins couple a virtual model with a physical counterpart [7, 8], yet mapping studies report that digital-twin engineering remains ad hoc [9, 10], synchronisation is rarely formalised [11, 12], and fidelity is seldom bounded [13, 14].

**Problem and contributions.** We present a model-driven method for a *pre-deployment architectural digital twin prototype* (DTP) in the open-source Software-as-a-Graph (SaG ) framework [15]. Following Grieves & Vickers [7], a DTP precedes any physical instance; its physical role is played by a generated Docker + Cyclone DDS 11.0.1 counterpart, complemented by one independently written four-container Cyclone DDS pipeline (§6.3). On Kritzinger et al. [16]'s ladder, the built prototype reaches a batch digital-shadow level against that generated counterpart; live actuation on a deployed instance is designed only (§3.2, §7.2). Our contributions are:

- **C1: Multi-view graph metamodel (§3).** One typed graph with import-time well-formedness checks (WF1–WF3) yields a structural view ($G_{\mathrm{struct}}$) for four simulators and a dependency view ($G_{\mathrm{an}}$) derived by seven formalised rules, verified by parity tests.
- **C2: Model-to-system (M2S) generator (§4.1).** Compiles architecture, QoS and unified faults into a Docker + Cyclone DDS counterpart with trace links by construction and four tested properties (P1–P4).
- **C3: System-to-model (S2M) calibration and drift (§4.2).** Maps a shared trace schema to discrete-event simulator parameters under tolerance-based consistency, abstaining on unidentifiable parameters and calibrating drift thresholds to baseline noise.
- **C4: Independence-bounded validation (§5).** Classifies counterpart mechanisms as independent or shared, checks crash outcomes against closed-form references, and separates independent fidelity, shared-construction consistency and parameter recovery across registered studies, blinded replications, ablations and an independent DDS pipeline.

**Research questions and artefacts.** We evaluate (§6): **RQ1** (cross-artefact semantic consistency), **RQ2** (parameter identifiability, calibration recovery and drift sensitivity), **RQ3** (independent middleware fidelity, latency mechanisms and divergence) and **RQ4** (service cost per delivery stage). Dependency derivation extends a reduced subset in Yigit & Buzluca [17]; a companion manuscript under review uses the simulators as ranking oracles without sharing results. Full tables, audits and reproduction scripts appear in Online Resource 1 (Tables S1–S21) and [15].

## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] distinguish the digital twin *prototype* (DTP, preceding any physical instance) from the deployed *instance* (DTI) and *aggregate* (DTA). Kritzinger et al. [16] grade integration by data-flow automation—from *digital model* (manual) through *digital shadow* (automated observation) to *digital twin* (automated actuation)—while Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [18] emphasise a distinct counterpart and explicitly bounded fidelity.

Model-driven engineering (MDE) connects artefacts via metamodels and transformations [19]. MDE-for-DT surveys identify persistent open challenges: multi-view consistency, precise synchronisation, uncertainty and quantified fidelity [9–12, 20, 21]. Existing MDE-for-DT frameworks typically bind to deployed cyber-physical assets—e.g., MontiArc/UML/P synthesis [22, 23], TwinOps [24], the incubator reference study [25] and DarTwin [26]—alongside co-simulation [27] and uncertainty-wise CPS testing [28].

In our pre-deployment setting, no physical instance exists yet, so MDE must generate both virtual views and an executable middleware counterpart. Unlike bidirectional transformation (BX) lenses [29, 30], our M2S generator and S2M calibrator are intentionally asymmetric: M2S compiles $\mathcal{G}$ one-way into containers and chaos actions without inverting traces into topology rewrites, while S2M estimates simulator parameters under a tolerance-based consistency relation (§4).

### Architectural dependability, DDS/ROS 2 timing and calibration

Unlike *models@run.time* for online self-adaptation [31, 32], our twin targets offline pre-deployment verification and batch calibration. Architectural dependability and performance modelling spans reliability analysis [33], AADL EMV2 [34], UML MARTE [35], Palladio [36] and static ROS extractors such as ROSDiscover [37] and HAROS [38]. Closest in domain, Rathfelder et al. [39] extend Palladio for event-based pub–sub performance prediction without compiling a middleware counterpart or validating live DDS faults.

Real-time studies of ROS 2 and OMG DDS [1, 2] show that end-to-end latency is shaped by executor scheduling, WaitSet polling, serialisation and transport overhead—from QoS and multi-node latency benchmarks [40, 41] to analytical response-time and cause–effect bounds [42, 43]. Rather than worst-case bounds for fixed chains, our queue-flow simulator ($I_{\mathrm{dyn}}$) models system-wide delivery loss, fault cascades and median/tail latency across pub–sub topologies, while our evaluation quantifies where DDS/OS transport floors, SPDP rediscovery and RTPS retransmission diverge (§6.3).

For calibration, Walter et al. [44] extract performance models from logs and CIPM [45] continuously calibrates Palladio models from production traces. Because our counterpart is model-generated, S2M additionally states identifiability limits (§4.2) and guards against circular fidelity claims (§5.1).

### Emulation, fault injection and simulation validation

Container and network testbeds such as Mininet [46] and Containernet [47] emulate topologies on one host, while chaos engineering [48] and Filibuster [49] inject faults into deployed services. Our M2S stage compiles a typed architecture graph and unified fault vocabulary directly into Docker + Cyclone DDS containers and timed chaos actions. Drawing on simulation V&V [50, 51], we separate shared from independent mechanisms before comparison and benchmark against closed-form structural references, reporting residuals descriptively rather than fitting a Bayesian discrepancy surface [52]. Table 1 positions our work across six author-chosen capabilities, including integration with a deployed system (*Deployed*).

**Table 1.** Scope comparison with representative related work. *Views*: derived views with checked consistency; *M2S*: generated middleware counterpart; *Faults*: unified fault vocabulary; *S2M+Id*: calibration with identifiability limits; *Fidelity*: separates independent from shared agreement; *Deployed*: integration with an existing production/physical system. $\bullet$ supported; $\circ$ partial; – not addressed

| Approach | Primary focus | Views | M2S | Faults | S2M+Id | Fidelity | Deployed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPS MDE-DT [22–24, 26] | Model-driven DT synthesis, TwinOps & evolution | $\circ$ | – | – | – | – | $\bullet$ |
| MDE-for-DT surveys [10, 20] | Conceptual frameworks & roadmaps | $\circ$ | – | – | $\circ$ | $\circ$ | $\circ$ |
| Co-sim & CPS testing [27, 28] | Coupled simulation & uncertainty testing | $\circ$ | – | $\circ$ | – | $\circ$ | $\circ$ |
| Palladio events / CIPM [36, 39, 45] | Pub–sub performance & continuous calibration | $\circ$ | – | – | $\circ$<sup>a</sup> | – | $\bullet$ |
| AADL EMV2 [34] | Architecture-level fault & error modelling | $\circ$ | – | $\circ$ | – | – | $\circ$ |
| ROS 2 timing [42, 43] | Analytical response-time bounds on chains | – | – | – | – | $\circ$ | $\bullet$ |
| ROSDiscover / HAROS [37, 38] | Static recovery & checking of ROS models | $\circ$ | – | – | – | – | $\bullet$ |
| Containernet / Filibuster [47, 49] | Container emulation; microservice fault injection | – | $\bullet$ | $\circ$ | – | – | $\bullet$ |
| **This work (SaG )** | **Pre-deployment architectural DTP for pub–sub** | $\bullet$ | $\bullet$ | $\circ$<sup>b</sup> | $\bullet$ | $\circ$<sup>c</sup> | $\circ$<sup>d</sup> |

*<sup>a</sup>No identifiability bounds. <sup>b</sup>Unsupported faults logged as caveats. <sup>c</sup>Single-host emulation + one 4-container standalone DDS pipeline. <sup>d</sup>Production multi-host DTI integration designed only (§7.2).*

## Metamodel and Twin Architecture

Figure 1 illustrates the artefacts and transformations centred on one architecture model instance $\mathcal{G}$. Guided by publish–subscribe dependability [5, 39] and MDE-for-DT challenges [10–12], the twin enforces five requirements: (1) a *single typed source of truth* $\mathcal{G}$; (2) *view and substrate separation*, where derived dependencies ($G_{\mathrm{an}}$) are parity-checked across implementations while failure simulators read only raw structural edges ($G_{\mathrm{struct}}$); (3) an *executable counterpart* compiled from $\mathcal{G}$ under one fault vocabulary; (4) *identifiable calibration* that abstains when traces lack signal; and (5) *advisory fidelity and batch drift detection* against declared or noise-calibrated tolerances. Compiling the counterpart from $\mathcal{G}$ creates a circular-validation risk that requires explicit independence bounding (§5.1), and calibration requires disjoint fitting and evaluation traces (§5.2).

![Figure 1](figures/fig1_architecture.png)

**Figure 1.** Artefacts and transformations of the architectural digital twin prototype. Left: generated counterpart (dashed); right: virtual side. Double border: single model; thick border: services. Calibration and fidelity comparison involve only $I_{\mathrm{dyn}}$

### Multi-view metamodel, well-formedness and derivation rules

> **Definition 1 (Architecture model).** An architecture model is a typed attributed graph $\mathcal{G} = (V, E, \tau_V, \tau_E, \alpha_V, \alpha_E, w_V, w_E)$ where $\tau_V : V \to \mathcal{T}_V = \{\mathsf{Application}, \mathsf{Library}, \mathsf{Topic}, \mathsf{Broker}, \mathsf{Node}, \mathsf{NetworkDevice}\}$ types vertices; $E \subseteq V \times V \times \mathcal{T}_E$ partitions into structural edges $E_s$ ($\mathcal{T}_s = \{\text{PUBLISHES\_TO}, \text{SUBSCRIBES\_TO}, \text{ROUTES}, \text{RUNS\_ON}, \text{CONNECTS\_TO}, \text{USES}\}$) and derived `depends_on` edges $E_d$; $\alpha_V, \alpha_E$ attach typed attributes (QoS, rates, capacities, trigger policies, code metrics; Table S1); and $w_V, w_E \in [w_{\min}, 1]$ ($w_{\min} = 0.01$) assign normalised criticality weights so products and harmonic means stay well defined.

Figure 2 depicts the abstract syntax of $\mathcal{G}$. At import time, both loaders enforce three well-formedness families on $G_{\mathrm{struct}}$: **WF1 (typing)** rejects unknown vertex/edge types, stray `depends_on` edges in $E_s$, and endpoint violations of Figure 2; **WF2 (identity)** requires non-empty identifiers; and **WF3 (static semantics)** enforces acyclic `uses`, strict trigger-policy parsing ($\{\text{periodic}, \text{any\_of}, \text{all\_of}, \text{k\_of\_n:}K\}$, $K \ge 1$), and non-negative rates and deadlines.

![Figure 2](figures/fig2_metamodel.png)

**Figure 2.** Abstract syntax of $\mathcal{G}$. Solid boxes: concrete types; dashed boxes: abstract groupings for WF1; arrows: structural edges in $E_s$ with many-to-many (`*') multiplicities (`connects_to` undirected). Elements carry weights in $[w_{\min}, 1]$

**Weight semantics and derivation rules.** Weights $w_V, w_E \in [0.01, 1]$ represent normalised *dependency criticality* (not failure probabilities): $w(t) = \mathrm{clamp}_{[0.01,1]}(\beta\,q(t) + \alpha\,\tilde{s}(t) + \psi\,\tilde{f}(t))$ combines QoS score $q(t)$, normalised payload $\tilde{s}(t)$ and rate $\tilde{f}(t)$, and incident pub/sub/route edges inherit $w(t)$. From $G_{\mathrm{struct}} = (V, E_s)$, the **analysis view** $G_{\mathrm{an}}(\ell)$ projects derived `depends_on` edges onto layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$ via seven graph-pattern rules (Table 2; Rules 1–5 extend Yigit & Buzluca [17]): *noisy-OR* (Rules 1–2) aggregates parallel mediating topics monotonically while bounding transitive `uses` chains to $U^{\le 3}$; *worst-case maximum* (Rules 3, 4, 7) lifts dependencies onto hosts and $(h_1, h_2)$-vertex separators in `connects_to` without noisy-OR saturation; *harmonic mean* (Rule 5) damps asymmetric coupling to low-criticality libraries; and *Rule 6* links co-hosted brokers, while workload-dependent co-hosted app interference and replica failover are resolved dynamically in simulation.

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

Over $G_{\mathrm{struct}}$ and $G_{\mathrm{an}}$, the twin provides four services: *what-if failure/change analysis* (four simulators reading $G_{\mathrm{struct}}$ only), *placement verification* under host crashes, *advisory CI change gating* (blocking only on structural defects), and *hybrid two-tier verification* (`hybrid-verify`), which calibrates $I_{\mathrm{dyn}}$, screens all faults in simulation and probes only shortlisted top-$K$, disagreement and control faults on Docker.

The four simulators span complementary abstractions: **$I^*$** (wave-based pub–sub BFS cascades), **$I_{\mathrm{comp}}$** (multi-layer physical, logical, network and library failure propagation), **$I_M$** (development-time change ripple over transposed Rules 1–7 dependencies), and **$I_{\mathrm{dyn}}$** (SimPy [53] discrete-event queue-flow simulator modelling schedules, broker relays, host CPU pools, bounded queues, DDS QoS and timed faults; opt-in extensions in §S1). For a fault $v$ at $t_f$ (warm-up $t_w$, horizon $T$), $I_{\mathrm{dyn}}$ scores delivery loss across surviving readers as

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

with structural stall set $S_{\mathrm{infra}}(x) = \{a \in F(x)\setminus\{x\} : \mathrm{pub}(a)\neq\emptyset\}$.

Fidelity validation (§5–§6) targets $I_{\mathrm{dyn}}$—the only simulator emitting message-level traces comparable to Cyclone DDS—while $I^*, I_{\mathrm{comp}}$ and $I_M$ participate in consistency (RQ1) and cost checks (RQ4). On Kritzinger et al. [16]'s ladder, the built prototype spans the *digital model*, the *generated DTP counterpart* (automated M2S), and a *batch emulated digital shadow* (automated S2M calibration, fidelity reports and batch drift with engineer-triggered runs); the *live digital twin* rung on a deployed DTI is designed only (§7.2).

## Round-Trip Engineering: M2S Generation and S2M Calibration

M2S and S2M are intentionally asymmetric: M2S compiles $\mathcal{G}$ one-way into a container counterpart, while S2M statistically estimates a parameter profile $\hat\theta$ for $I_{\mathrm{dyn}}$ from traces without rewriting $\mathcal{G}$. Neither claims classical BX round-trip laws [29, 30]; instead we check four M2S correctness properties and define a tolerance-based S2M consistency relation with identifiability bounds.

### Model to system (M2S): generating the executable counterpart

M2S compiles $\mathcal{G}$ into a Docker + Cyclone DDS 11.0.1 deployment (one container per host on a shared bridge) in three stages (Table 3; full attributes in Tables S2–S3):

1. **Deployment plan resolution:** Resolves topic rates, QoS, broker routes, replicas, trigger policies and mean service times (sized to target utilisation $u = 0.65$) once into `deployment.json` via the simulators' own resolution functions.
2. **Middleware mapping and stub runtime:** Maps QoS to Cyclone DDS policies (1 s `AUTOMATIC` liveliness), compiles brokers into ingress/egress relay processes across DDS partitions (1 s failover) and multi-hosted apps into lowest-ID active / 1 s warm-standby replicas. Application logic is replaced by timing stubs (publisher threads, one priority worker on bounded queues, WaitSet poller avoiding Python GIL callback stalls) supporting `service_work="sleep"` (default) and `service_work="cpu"` (GIL-releasing SHA-256 burn under Docker `cpus` caps matching `cpu_cores`, §6.3).
3. **Build context, unified faults and trace links:** Emits a Dockerfile/Compose bundle and compiles one `FaultSpec` list into timed chaos actions (Table 3); unsupported modes log machine-readable `caveats`. Carrying modelled element IDs into containers, topics and trace attributes builds trace links by construction [11, 12].

**Table 3.** Summary of M2S mappings from $\mathcal{G}$ and `FaultSpec` to Cyclone DDS 11.0.1 and Docker chaos actions (full detail in Online Resource 1, Tables S2–S3)

| Layer | Model / Fault Construct | Counterpart Realisation |
| --- | --- | --- |
| QoS | `reliability`, `durability`, `history_depth` | `Reliable` (100 ms max blocking) / `BestEffort`; `Volatile`–`Persistent`; `KeepLast`($d$, default 100) |
| QoS | `deadline`, `transport_priority`, liveliness | `Deadline` (when declared); `TransportPriority` (0–3); plan-wide `Liveliness.Automatic`(1 s) |
| Topology | Broker, replica, `service_work` | Ingress/egress relay (1 s failover); warm-standby host replicas (1 s takeover); `sleep` or CPU-capped `burn_cpu` |
| Faults | Host crash / transient / freeze / slowdown | `docker kill` (and `start`); `docker pause`/`unpause`; resident slowdown control files |
| Faults | App/broker faults; link flap / switch crash | Polled control files (0.1 s); `tc` ingress unicast+multicast drops over disconnected `connects_to` pairs |
| Caveats | Buffer leak, redelivery storm, host omission | Logged as machine-readable `caveats` (never silently skipped) |

**Correctness properties.** Thirty-four automated tests (Table S6) check four executable properties: **P1 (plan preservation)**—resolved topics, routes, residents and replicas match the simulators; **P2 (QoS mapping)**—data-only mappings match Table 3; **P3 (fault compilation)**—supported faults target identical elements and unsupported modes emit caveats; and **P4 (in-process parity)**—without Docker, the stub runtime matches simulator stall sets and DDS-status counters (real-DDS behaviour is tested in §5).

### System to model (S2M): telemetry, calibration and identifiability

Both $I_{\mathrm{dyn}}$ and the counterpart emit one shared OpenTelemetry-shaped JSONL trace schema (`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`, `health`; §S3), preventing dual-parser drift. From post-warm-up traces, S2M fits six parameter groups into $\hat\theta$ and abstains when traces lack signal (thresholds in §S3): (1) *outage-robust topic rates* (excising long silence gaps; within 3% median error on synthetic ATM); (2) *app/broker service-time distributions* from `deliver`, `deadline_miss` (avoiding survivor bias) and `forward` events (within 1% on ATM); (3) *workload burstiness* (periodic, MMPP or Poisson; abstains on periodic runs); (4) *observable trigger policies* (*periodic*, *any-of*, *all-of*, `k_of_n:$K$` under discriminating outages; 100% accuracy on ATM, abstains when fault-free); (5) *post-partition rediscovery lag* (`rediscovery_delay_s`; abstains when fault-free); and (6) *incremental EMA blending* for rolling re-calibration. Staleness windows, latent burstiness and fault-free rediscovery lag remain explicitly abstained.

**Consistency relation and baseline-calibrated tolerances.** Over steady-state metrics $m \in \{\text{topic\_rate}, \text{delivery\_rate}, \text{latency\_p50}, \text{latency\_p95}\}$ comparing simulated trace $\sigma(\mathcal{G}, \theta)$ against observed $\tau$, let $s_m(\sigma,\tau;\varepsilon_m) = |\mathcal{E}_m|^{-1}\sum_{k\in\mathcal{E}_m}\mathbb{I}[|s_k-o_k|/|o_k|\le\varepsilon_m]$ be the share of shared entities within tolerance $\varepsilon_m$ (with error $0$ when $s_k=o_k=0$ and $\infty$ when $o_k=0<s_k$). Tolerance-based consistency is

$$
\mathrm{Cons}(\theta, \tau; \varepsilon) \iff \forall m:\ s_m\big(\sigma(\mathcal{G}, \theta), \tau; \varepsilon_m\big) \ge 0.8 \ \wedge\ |\mathrm{miss}_\sigma - \mathrm{miss}_\tau| \le \varepsilon_{\mathrm{miss}}, \tag{3}
$$

with defaults $\varepsilon^{\mathrm{def}} = (0.05, 0.10, 0.25, 0.35)$ and $\varepsilon_{\mathrm{miss}}^{\mathrm{def}} = 0.05$ (Table S4). Calibration fits $\hat\theta$ on $\tau_{\mathrm{cal}}$ and evaluates on disjoint $\tau_{\mathrm{eval}}$. Batch drift flags $\neg\mathrm{Cons}(\hat\theta, \tau_{\mathrm{new}}; \hat\varepsilon)$ separately for delivery and latency families; because baseline single-machine latency errors routinely exceed 25%, `calibrate_tolerances` optionally sets $\hat\varepsilon_m = \max(\varepsilon_m^{\mathrm{def}}, 1.25\,q_{0.85})$ from three nominal baselines, trading latency sensitivity for false-positive suppression (§6.2).

## Fidelity Assessment and Empirical Design

We operationalise fidelity across three trace dimensions (§5.1), separate independent evidence from shared construction (§5.1), and evaluate $I_{\mathrm{dyn}}$ across registered studies, blinded replications, causal ablations and contention controls (§5.2).

### Fidelity dimensions and independence analysis

Each advisory fidelity report compares one simulated ($I_{\mathrm{dyn}}$) and one observed trace across three dimensions: (1) **steady state** (per-entity relative errors against Eq. (3)); (2) **fault response**, where $I_{\mathrm{obs}}(v)$ applies Eq. (1) to observed traces (reproducing $I_{\mathrm{dyn}}$ within $2\times 10^{-4}$), rankings use Spearman's $\rho$ (reported only for $n \ge 5$ targets) and stall sets use Jaccard $J$ (a publisher stalls if silent for $\max(1\,\text{s}, 3/\hat r, 1.5\cdot\text{max pre-fault gap})$ until run end); and (3) **middleware status** (entities with non-zero DDS liveliness, deadline or sample-loss counters, excluding unmodelled relays).

Because the counterpart is compiled from $\mathcal{G}$, reporting agreement that holds by construction as fidelity would be circular [50]. Table 4 classifies counterpart mechanisms prior to comparison; only the independent row counts as fidelity evidence, and every `hybrid-verify` report logs this scope bound. Steady-state latency is only *partially* independent: shared plan parameters set 85–99% of nominal scale under sleep stubs, whereas Cyclone DDS transport, Linux bridge networking, OS/CFS scheduling and contention are independent—separated in §6.3 via a five-arm ablation, 1-core CPU-burning controls, P-core pinning and a near-zero service-time control.

**Table 4.** Independence analysis of the generated counterpart. Only the independent row counts as fidelity evidence

| Counterpart part | Independent? | Consequence | Hypotheses / controls |
| --- | --- | --- | --- |
| DDS delivery, discovery and liveliness; Linux bridge and CFS scheduling; elapsed time; kills and `tc` partitions | yes | what fidelity results can speak to | H2.1-rep (partial); CPU control; partitions; jitter in H2.3-rep |
| Topic rates, service times, broker relays, queue bounds, failover rule, placement | no (same plan) | not independent fidelity evidence | H2.2a/b, H2.3-rep, H1; baseline scale & hops of H2.1 |
| Trigger policies and late-drop handling | no (shared config) | stub reactive agreement is circular | O-react (non-stub checked in E3) |
| Application logic | no (stubs) | excludes real business logic | all stub studies (checked on E3) |

### Registered studies, blinded replications and environment

Protocols were frozen in our public repository [15] (not an external registry) prior to simulator comparison (claim tables and amendments in §S4, Table S5). The unit of analysis is the *scenario*. Topic rates scale by $\kappa \le 1$ so the busiest host stays within pilot capacity $B_h = 3{,}033$ msg/s, and latency is compared only at $\kappa = 1$. Core arms are **S0** (published $I_{\mathrm{dyn}}$), **S1** (+ DDS deadlines), **S2$_{\mathrm{brokers}}$** (+ per-process RNG, replicas, broker relays), **S2** (+ shared host-CPU pools) and **S3** (disjoint-calibrated S2), alongside closed-form $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ (Eq. (2)).

**Registered studies and Study 2 deviation disclosure.** **Study 1** ($n = 8$ full-rate scenarios) tested whether S2 ranks open-loop publisher crashes better than S0 (**H1**; one-sided exact Wilcoxon [54], $\alpha = 0.05$, Hodges–Lehmann (HL) shift, Holm-corrected secondary H2–H5). **Study 2** ($n = 14$, designed after Study 1's outcomes were known, adding one restored and five hand-curated OSS-inspired topologies, one at $\kappa = 0.74$ excluded from latency) tested S2 vs. S0 on p50 latency (**H2.1**, $n = 13$), infrastructure crash ranking/stalls against 0.85 (**H2.2a/b**), perturbed calibration (**H2.3**) and publisher omissions (**H2.4**). Because Study 2's runner departed from its frozen protocol in four ways—fixed run order, omitted validity checks/reruns, unblinded per-scenario analysis and no trace archiving (plus an 853-run / 18 h overrun and three skipped descriptive analyses; Table S12)—all unreplicated Study 2 rows in Table 6 are qualified as *deviated execution*.

**Faithful blinded replications, controls and environment.** To ensure no headline claim rests on deviated execution, we re-executed both load-bearing positive hypotheses under strict two-phase blinding (zero simulator/analysis imports during sweeps; SHA-256 verification on sealed gzip trace archives), globally shuffled schedules, validity checks with reruns and 5-seed simulator aggregation: **H2.1-rep** ($n = 13$, 39/39 valid runs, 0 reruns; followed by a five-arm causal ablation over the same 39 archived traces and a 12-run `service_work="cpu"` control with `cpu_cores=1` caps) and **H2.3-rep** ($n = 14$, 28/28 valid runs, 0 reruns; disjoint `cal`/`eval` under Study 2's $+50\%/-35\%$ rate and $2\times$ service-time shift). All Docker runs used one Linux workstation (Intel Core i7-1370P, 14 cores, 30 GiB RAM, Cyclone DDS 11.0.1) under `service_work="sleep"` except in P-core and CPU controls, logging Peak CPU p95 descriptively. Automated `git worktree` regression verified bit-exact S0/S2 latency and zero core testbed changes between Study 2 and H2.1-rep (exact commits, seeds and audits in Tables S16–S21).

## Evaluation

We evaluate RQ1–RQ4 with provenance tags: **[P]** (prototype tests/runs), **[S1]** (registered Study 1), **[S2]** (Study 2, deviated; §5.2), **[S2-rep]** (blinded replications H2.1-rep, H2.3-rep; Tables S16, S20), **[PH]** (post-hoc analyses; Table S11) and **[F]** (Docker follow-ups, ablations and controls; Tables S13–S15, S17–S19, S21). Our byte-reproducible corpus [15] spans a synthetic 74-component ATM model, a two-tier switch variant (`atm_two_tier`), a 5-member ATM scale family (29–444 components), eleven generated domain topologies, two excluded pilots (`tiny_system`, integration hub), five hand-curated OSS-inspired topologies (Autoware, EdgeX, Home Assistant, Train-Ticket, cloud microservices; §7.3) and one standalone four-container Cyclone DDS robotics pipeline (§6.3).

### RQ1: Consistency across twin artefacts

Consistency is *tested*, not formally proved: **132 CI tests** [P] (Table S6) check WF1–WF3 enforcement across all 49 committed JSON files (40,164 structural edges), malformed-graph/cyclic-`uses` rejection, rule-by-rule `depends_on` parity across simulator and repositories, substrate separation, byte-identical scenario regeneration, M2S P1–P4 (34 tests), `hybrid-verify` contracts and blinding guards. These checks caught and pin **three silent defects**: (1) a simulator re-derivation covering only one of seven rules (zeroing $I_M$); (2) an in-memory Rule 1 double count on topics reachable directly and via a library ($\Delta w = 0.374$ on `av`); and (3) a `trigger_policy` schema mismatch on the standalone DDS pipeline that silently defaulted `all_of` to `any_of`, causing a spurious $J = 0.50$ stall mismatch (§6.3).

### RQ2: Calibration identifiability, recovery and drift sensitivity

**Identifiability and blinded recovery [P, S1, S2, S2-rep].** On synthetic ATM, S2M recovers topic rates within 3%, service means/CVs within 1% and observable trigger policies at 100%, abstaining on staleness windows and periodic burstiness [P]; Study 1's unperturbed runs already had zero delivery error on 7/8 scenarios (H5 n.s.) [S1]. Under misspecification ($+50\%/-35\%$ on 40% of topic rates, $2\times$ busiest-host service time), calibration on three Docker counterparts cut delivery error by 77–96% with monotonic three-window EMA convergence (Table S8) [P]. Superseding Study 2's deviated H2.3 ($8.2\% \to 1.8\%$ [S2]), blinded **H2.3-rep** [S2-rep] (28/28 valid runs; Table S20) confirms S3 lowers disjoint delivery error on **14/14 topologies** (5-seed median $6.2\% \to 1.8\%$; HL $+0.078$ [$+0.021$, $+0.174$], $p = 0.00012$) while cutting p50 latency error $0.36 \to 0.28$. Because shifts act on shared-construction parameters (Table 4), H2.3-rep validates S2M as a parameter-recovery round trip through real Cyclone DDS rather than independent fidelity.

**Noise-calibrated drift and dose-response sensitivity [PH, F].** At declared defaults (Table S4), `detect_drift` flagged 100% of nominal baselines (Table S11c [PH]) because baseline p50 errors routinely exceed 25%. Fitting `calibrate_tolerances` on three nominal runs keeps rate tolerances near defaults (5–7%, 10%) while widening `latency_p50` to **57–105%** (median 72%) and `latency_p95` to **45–86%** (median 65%; Table S14b). Out of sample at the **scenario level** (no run-level pseudoreplication; Table S14) [F], calibrated tolerances achieve **0/11 unique-topology FP** (exact Clopper–Pearson 95% CI [0.0%, 28.5%]; 0/8 Study 1 CV, 0/4 fresh Docker) and **11/11 rate+service TP** ([71.5%, 100%]), though widened bounds reduce *latency-family* recall on H2.3's $2\times$ shift to 5/8 and 3/4. Sweeping pure service slowdowns ($1.25\times$–$3.00\times$ on subscribing apps of the two busiest hosts, zero rate shift, 4 Docker topologies, 0/4 nominal FP; Table S19) [F] shows: **2/4 pure latency-only** triggers at **1.25$\times$** (unsaturated $u = 0.81$, 0/4 delivery); **4/4 latency** at **1.50$\times$–2.00$\times$** (1/4 pure latency-only); and **4/4 both families** at **3.00$\times$** ($u = 1.95$, overload). Under a *periodic* $\to$ *all-of* shift, the residual diagnostic inferred *all-of* on 2/3 topologies and *any-of* on `atm` [P].

### RQ3: Agreement and divergence on independent behaviour

**Steady-state latency and controls [S1, S2, S2-rep, F].** Superseding Study 2's deviated run ($37.6\% \to 25.8\%$ [S2]), blinded **H2.1-rep** [S2-rep] (39/39 valid runs; Table S16) confirms S2 lowers p50 error on **11/13** full-rate topologies (median $35.8\% \to 22.6\%$; HL $+0.150$ [$+0.071$, $+0.228$], $p = 0.0012$), yet **4/13** remain above 25% and two worsen slightly (Figure 3). On p95 latency, S0 met 35% on 11/13 (29.1%) and S2 on **13/13** (24.1%). Excluding three topologies with Peak CPU p95 $> 80\%$ retains the gain on $n = 10$ unsaturated topologies (8/10 wins, HL $+0.141$, $p = 0.0068$). Dedicated P-core pinning kept Peak CPU at 101% (confirming intra-container GIL load, S2 winning 3/3), while a near-zero service-time control measured an unmodelled 0.65–3.36 ms DDS/OS transport floor (Table S18) [F].

![Figure 3](figures/fig4_latency.png)

**Figure 3.** Steady-state p50 latency error per topology in blinded H2.1-rep [S2-rep] (39/39 valid runs, 5-seed median), S0 (open) to S2 (filled); dashed line: 25% tolerance (4/13 above). †OSS-inspired; `cloud_microservices` ($\kappa = 0.74$) excluded

**Causal ablation and CPU-bound contention control [F].** Because S0 $\to$ S2 bundles four changes and default sleep stubs incur no inter-app CPU contention, Table 5 separates mechanisms (Table S21). On the 39 archived sleep-stub traces (Table 5a), S1 already meets 35% p95 on 13/13, RNG adds nothing, and **broker-relay stations alone (S2$_{\mathrm{brokers}}$) drive 97% of the p50 gain** ($p = 0.0017$), whereas host-CPU pools (S2$_{\mathrm{full}}$) add zero further sleep-stub benefit ($p = 0.632$). Under genuine 1-core CPU-burning caps (`service_work="cpu"`, `cpu_cores=1`; Table 5b), adding host-CPU stations cuts **p95 error on 3/4 topologies** and **p50 on the two most contended** (`realworld_edgex`, `realworld_trainticket`); at moderate load (`tiny_system`, `atm`), S2$_{\mathrm{brokers}}$ beats S2$_{\mathrm{full}}$ on p50 because Linux CFS time-shares preemptively whereas SimPy's `PriorityResource` serialises full service times.

**Table 5.** Causal decomposition of latency fidelity [F]: (a) five-arm ablation on archived sleep-stub H2.1-rep traces ($n = 13$, 5-seed median); (b) Docker `service_work="cpu"` contention control with `cpu_cores=1` caps (4 topologies $\times$ 3 reps; Table S21)

| Arm (cumulative additions) | Med p50 err | $\le 25\%$ | Med p95 err | $\le 35\%$ | Step p50 HL ($p$) |
| --- | --- | --- | --- | --- | --- |
| S0 (published $I_{\mathrm{dyn}}$) | 0.358 | 0/13 | 0.291 | 11/13 | — |
| S1 (+ DDS deadline semantics) | 0.335 | 1/13 | 0.220 | 13/13 | $+0.026$ ($0.0005$) |
| S1$_{\mathrm{rng}}$ (+ per-process RNG, replicas) | 0.361 | 0/13 | 0.226 | 13/13 | $-0.008$ ($0.849$) |
| **S2$_{\mathrm{brokers}}$ (+ broker-relay stations)** | **0.201** | 8/13 | **0.205** | 13/13 | **$+0.145$ ($0.0017$)** |
| S2$_{\mathrm{full}}$ (+ shared host-CPU pool) | 0.226 | 9/13 | 0.241 | 13/13 | $-0.004$ ($0.632$) |
| Topology (max stations/core; peak CPU) | S0 p50 | S2$_{\mathrm{brokers}}$ p50 | S2$_{\mathrm{full}}$ p50 | S2$_{\mathrm{brokers}}$ p95 | S2$_{\mathrm{full}}$ p95 |
| `tiny_system` (5/core; 82.1%) | 0.641 | **0.292** | 0.441 | 0.308 | **0.118** |
| `atm` (6/core; 91.4%) | 0.713 | **0.395** | 0.451 | **0.302** | 0.371 |
| `realworld_trainticket` (5/core; 104.7%) | 0.938 | 0.881 | **0.758** | 0.972 | **0.889** |
| `realworld_edgex` (8/core; 101.0%) | 0.741 | 0.516 | **0.227** | 0.801 | **0.661** |

*\**(a) Five-arm ablation on archived sleep-stub H2.1-rep traces ($n = 13$ full-rate topologies)***

*\**(b) Docker CPU-bound contention control (`service_work="cpu"`, `cpu_cores=1` per host, 3 reps)***

**Partitions, crashes vs. closed-form references and standalone DDS pipeline [S1, S2, PH, F].** Across seven Docker topologies (10 s `tc` host cuts plus a 10 s `SW0` switch crash on `atm_two_tier` exercising Rule 7; Table S13) [F], partitions exposed *two* competing unmodelled Cyclone DDS mechanisms: *SPDP peer rediscovery lag* (medians 0.21–4.39 s, extending `BEST_EFFORT` outages to 11.8–12.7 s) and *RTPS reliable retransmission on heal* (shortening `RELIABLE` outages below 10 s, down to zero loss on a 3 s cut). Adding calibrated scalar $\hat\tau_{\mathrm{redisc}} = 0.59$ s improved held-out impact error on 3/5 topologies and cross-loss on 2/5, showing both mechanisms must be modelled jointly.

On crashes, Study 1's publisher contrast (H1) was inconclusive (HL $+0.014$; all arms and $\mathbf{R}$ at the $\rho \approx 0.92$–$0.93$ ceiling) [S1]. In Study 2 [S2], S2 ranked infrastructure crashes at $\rho = 0.979$ and $J = 1.000$ (H2.2a/b), yet closed-form $\mathbf{R}_{\mathrm{infra}}$ matches or exceeds S2 on Study 1's archived observations (Figure 4: median $\rho$ 0.993 vs. 0.984 in 6/8; $J$ 1.000 vs. 0.939 in 8/8; 42/42 brokers stalling none) and on Study 2's simulated side ($\rho = 0.993, J = 0.964$; Table S11) [PH]—proving H2.2 is shared-construction consistency, not fidelity. Re-scoring Study 1 under Study 2's stall rule lifts `healthcare` $J$ from 0.28 to 0.90, and publisher omissions (H2.4) were not significant [S2].

![Figure 4](figures/fig5_infra.png)

**Figure 4.** Infrastructure crashes on Study 1 [S1, PH]: S2 (circle) vs. closed-form $\mathbf{R}_{\mathrm{infra}}$ (diamond) against observed counterpart; $\mathbf{R}_{\mathrm{infra}}$ matches or beats S2 on stalls in 8/8 and ranking in 6/8

To probe beyond timing stubs, we tested an independently authored four-container Cyclone DDS robotics pipeline (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`; real IDL structs, SHA-256 CPU work, zero SaG imports, manually instrumented; Table S15) [F]. Calibrating from one 35 s trace cut disjoint delivery error to 0.000, p50 error $20.3 \to 0.37$ (still $> 25\%$ because the DDS/OS floor dominates sub-2 ms CPU work) and p95 error $28.9 \to 0.096$ (9.6%, within 35%). After fixing the `trigger_policy` defect (§6.1), reactive $I_{\mathrm{dyn}}$ matched all three host-crash impacts within 0.004 and stall sets exactly ($J = 1.0$, capturing the downstream `planner` stall), while S2M recovered `planner` $\to$ `all_of` and `sensor` $\to$ `periodic` directly from the crash trace. A 10 s `tc` partition showed 2.26 s rediscovery lag; transferring $\hat\tau_{\mathrm{redisc}} = 0.59$ s cut outage error $1.70 \to 1.10$ s. Table 6 summarises all registered hypotheses and replications.

**Table 6.** Registered hypotheses, faithful replications and evidence classes [S1, S2, S2-rep]. With $n/n$ wins, exact Wilcoxon returns its minimum attainable $p$, adding no information beyond the sign count

| Hypothesis | Wins | Effect: HL [95% CI] | Decision | Evidence type |
| --- | --- | --- | --- | --- |
| H1: S2 vs. S0, publisher ranking [S1] | 6/8 | $+0.014$ [$-0.002$, $+0.094$] | inconclusive | shared construction |
| **H2.1-rep**: p50 error S0 $-$ S2 [S2-rep]<sup>a</sup> | **11/13** | **$+0.150$ [$+0.071$, $+0.228$]** | **better** | partially independent<sup>b</sup> |
| H2.2a: infrastructure $\rho - 0.85$ [S2]* | 14/14 | $+0.124$ [$+0.108$, $+0.139$] | favourable* | consistency |
| H2.2b: infrastructure $J - 0.85$ [S2]* | 14/14 | $+0.150$ [$+0.150$, $+0.150$] | favourable* | consistency |
| **H2.3-rep**: delivery S2 $-$ S3 [S2-rep]<sup>a</sup> | **14/14** | **$+0.078$ [$+0.021$, $+0.174$]** | **confirmed** | parameter recovery |
| H2.4: omission vs. crash ref [S2]* | – | $+0.0003$ [$-0.0006$, $+0.0021$] | not significant | independent |

*\*Study 2 ran with protocol deviations (Table S12); unreplicated rows remain qualified. <sup>a</sup>Supersedes Study 2's deviated runs (H2.1: 11/13, HL $+0.135$; H2.3: 14/14, HL $+0.096$) with full blinding, validity checks and archived traces (39/39 and 28/28 valid; $n=10$ unsaturated H2.1-rep: 8/10, HL $+0.141$, $p=0.0068$). <sup>b</sup>Broker relays drive 97% of sleep-stub gain; CPU-capped controls isolate host-CPU contention (Table 5).*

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

Drawn from Cyclone DDS (transfer to Kafka/MQTT remains untested), three engineering lessons stand out: (1) *generate the counterpart and share one trace schema*, yielding trace links by construction (§4.1), enumerable shared assumptions (Table 4) and zero parser drift; (2) *bound independence, ablate bundled changes and check closed-form references*, preventing shared-construction consistency ($J = 1.000$) from masquerading as fidelity and separating broker-relay gains from host-CPU contention (Table 5); and (3) *abstain explicitly, validate strictly and tier cost*, surfacing unidentifiable parameters (§4.2), catching three silent defects (§6.1) and matching service cost to delivery stage (Table 7).

Because $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ match $I_{\mathrm{dyn}}$ on open-loop crash ranking (§6.3), discrete-event simulation earns its keep strictly on dynamic questions, across four evidence levels: (1) *steady-state latency across broker hops and CPU contention*—**mechanistically separated and demonstrated** (broker relays under sleep stubs; host-CPU pools under 1-core CPU-burning caps, with a SimPy vs. CFS residual at moderate load); (2) *network partitions*—**partially demonstrated** (exposing SPDP lag and RTPS retransmission); (3) *reactive cascades*—**confirmed on one small non-stub pipeline** (larger non-linear systems remain open); and (4) *queue overflow/back-pressure*—**not demonstrated** under nominal full-rate operation.

### From batch digital shadow to live digital twin

The prototype reaches a batch-shadow level against its generated counterpart (§3.2). Extending it into a live DTI of a deployed system requires three designed-only capabilities: continuous telemetry ingestion via standard OpenTelemetry collectors, topology-drift diffing proposing engineer-reviewed repairs rather than silent rewrites, and engineer-in-the-loop actuation. Calibration and baseline noise measurement must precede live drift detection, balancing false-positive suppression against regression sensitivity.

### Threats to validity

**Construct validity.** $I_{\mathrm{obs}}$ adopts $I_{\mathrm{dyn}}$'s delivery-loss definition; Jaccard ignores partial stalls; counterpart validation covers $I_{\mathrm{dyn}}$ only. The five OSS-inspired topologies use documented names with author-chosen rates, QoS and placement (not live extractions), and ATM is synthetic. Widening drift tolerances (57–105% p50) suppresses baseline FPs at the cost of reduced moderate-regression sensitivity.

**Internal validity.** Shared assumptions are bounded by Table 4. Steady-state latency is only partially independent because shared service times set 85–99% of nominal scale above the 0.65–3.36 ms DDS/OS floor; our ablation and CPU controls isolate broker relays from host-CPU contention and expose SimPy vs. CFS residuals. Intra-container GIL saturation on three topologies was verified via P-core pinning and the $n = 10$ unsaturated exclusion ($p = 0.0068$). Study 2's deviations (Table S12) are mitigated by qualifying unreplicated rows in Table 6 and faithfully replicating H2.1 and H2.3 under verified code invariance (Table S17).

**External validity.** Containers share one host and Linux bridge (no physical propagation delay or clock skew; faults limited to kills, pauses and `tc` drops). Studies 1–2 use Python stubs; the standalone DDS pipeline adds real IDL structs and SHA-256 CPU work but remains small ($n = 3$ linear hosts) and manually instrumented. Brokers are relay-emulated in brokerless DDS, Kafka/MQTT/ROS 2 back-ends are unbuilt, and Rule 7 is exercised only on `atm_two_tier`.

**Conclusion validity.** Topologies are generated or author-curated rather than randomly sampled, so $p$-values describe this corpus only; at $n/n$ wins we lead with sign counts and HL intervals. Scenario-level drift CIs ($n = 11$ unique topologies) remain appropriately wide ([0.0%, 28.5%] FP), and H2.1-rep/H2.3-rep restore all registered safeguards on both headline claims.

## Conclusion

We presented a model-driven method for a pre-deployment architectural digital twin prototype of distributed publish–subscribe systems centred on one typed graph metamodel: WF1–WF3 validation, seven formalised derivation rules, four self-contained simulators and 132 parity tests (C1); an M2S generator compiling models and unified faults into a Docker + Cyclone DDS counterpart with tested properties P1–P4 (C2); an S2M calibrator with tolerance-based consistency, identifiability abstention and noise-calibrated drift detection (C3); and an independence-bounded validation method (C4).

Our evaluation demonstrates the value of separating independent fidelity, shared-construction consistency and parameter recovery—and of ablating bundled simulator changes rather than pooling all agreement as “fidelity”. Across blinded replications, ablations, contention controls, partition sweeps and a standalone Cyclone DDS pipeline, the method identifies where queue-flow simulation adds predictive value (broker-relay latency, CPU-capped contention, calibrated recovery, reactive stalls) and where real middleware diverges (DDS/OS transport floors, SPDP rediscovery, RTPS retransmission, preemptive CFS scheduling). Future work targets multi-host deployment, joint SPDP+RTPS modelling, production-scale C++/ROS 2 and brokered back-ends, and the live-twin capabilities of §7.2.

## Statements and Declarations

**Funding.** No funds, grants, or other support was received.

**Competing interests.** The authors have no competing interests to declare.

**Prior and concurrent work.** Dependency derivation extends a reduced subset in Yigit & Buzluca [17]. A companion manuscript under review at the Journal of Systems and Software uses the failure simulators as ranking oracles for learned criticality prediction (no results reused). A separate tool paper in preparation covers modelling, quality diagnosis and refactoring without sharing the twin method or results here.

**Data and code availability.** The SaG framework, Online Resource 1 (`docs/research/edt-sosym/SUPPLEMENT.md`, Tables S1–S21), frozen study protocols, archived traces, the standalone DDS pipeline and reproduction scripts are available at [15], release **[TBD: paper-release tag]**, and will be archived at **[TBD: repository URL]** with persistent identifier **[TBD: Zenodo DOI]**.

**Author contributions.** **[TBD: CRediT statement, also entered in the submission system]**.

**Use of generative AI.** **[TBD: Declare any generative-AI assistance beyond copy editing, as required by Springer Nature policy]**.

**Ethics approval.** Not applicable.

## References

1. Object Management Group. Data Distribution Service (DDS). Technical Report formal/2015-04-10, version 1.4, Object Management Group, 2015.
2. Steven Macenski, Tully Foote, Brian Gerkey, Chris Lalancette, and William Woodall. Robot operating system 2: Design, architecture, and uses in the wild. *Science Robotics*, 7 (66): eabm6074, 2022. https://doi.org/10.1126/scirobotics.abm6074.
3. Jay Kreps, Neha Narkhede, and Jun Rao. Kafka: A distributed messaging system for log processing. In *Proc. 6th Int. Workshop on Networking Meets Databases (NetDB)*, 2011.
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
26. Joost Mertens, Stefan Klikovits, Francis Bordeleau, Joachim Denil, and \Oystein Haugen. Continuous evolution of digital twins using the DarTwin notation. *Software and Systems Modeling*, 24 (5): 1405–1426, 2025. https://doi.org/10.1007/s10270-024-01216-7.
27. Cláudio Gomes, Casper Thule, David Broman, Peter Gorm Larsen, and Hans Vangheluwe. Co-simulation: A survey. *ACM Computing Surveys*, 51 (3): 49:1–49:33, 2018. https://doi.org/10.1145/3179993.
28. Man Zhang, Shaukat Ali, Tao Yue, Roland Norgren, and Oscar Okariz. Uncertainty-wise cyber-physical system test modeling. *Software and Systems Modeling*, 18 (2): 1379–1418, 2019. https://doi.org/10.1007/s10270-017-0609-6.
29. Krzysztof Czarnecki, J. Nathan Foster, Zhenjiang Hu, Ralf Lämmel, Andy Schürr, and James F. Terwilliger. Bidirectional transformations: A cross-discipline perspective. In *Theory and Practice of Model Transformations (ICMT 2009)*, volume 5563 of *LNCS*, pages 260–283. Springer, 2009. https://doi.org/10.1007/978-3-642-02408-5_19.
30. Perdita Stevens. Bidirectional model transformations in QVT: semantic issues and open questions. *Software and Systems Modeling*, 9 (1): 7–20, 2010. https://doi.org/10.1007/s10270-008-0109-9.
31. Gordon Blair, Nelly Bencomo, and Robert B. France. Models@run.time. *IEEE Computer*, 42 (10): 22–27, 2009. https://doi.org/10.1109/MC.2009.326.
32. Nelly Bencomo, Sebastian Götz, and Hui Song. Models@run.time: a guided tour of the state of the art and research challenges. *Software and Systems Modeling*, 18 (5): 3049–3082, 2019. https://doi.org/10.1007/s10270-018-00712-x.
33. Katerina Goseva-Popstojanova and Kishor S. Trivedi. Architecture-based approach to reliability assessment of software systems. *Performance Evaluation*, 45 (2–3): 179–204, 2001. https://doi.org/10.1016/S0166-5316(01)00034-7.
34. Julien Delange and Peter Feiler. Architecture fault modeling with the AADL Error-Model Annex. In *Proc. 40th EUROMICRO Conf. on Software Engineering and Advanced Applications (SEAA)*, pages 361–368, 2014. https://doi.org/10.1109/SEAA.2014.20.
35. Object Management Group. UML profile for MARTE: Modeling and analysis of real-time embedded systems, version 1.2. Technical Report formal/19-04-01, Object Management Group, 2019.
36. Steffen Becker, Heiko Koziolek, and Ralf Reussner. The Palladio component model for model-driven performance prediction. *Journal of Systems and Software*, 82 (1): 3–22, 2009. https://doi.org/10.1016/j.jss.2008.03.066.
37. Christopher S. Timperley, Tobias Dürschmid, Bradley Schmerl, David Garlan, and Claire Le Goues. ROSDiscover: Statically detecting run-time architecture misconfigurations in robotics systems. In *2022 IEEE 19th International Conference on Software Architecture (ICSA)*, pages 112–123, 2022. https://doi.org/10.1109/ICSA53651.2022.00019.
38. André Santos, Alcino Cunha, and Nuno Macedo. The high-assurance ROS framework. In *Proc.\ IEEE/ACM 3rd Int.\ Workshop on Robotics Software Engineering (RoSE)*. IEEE, 2021. https://doi.org/10.1109/RoSE52553.2021.00013.
39. Christoph Rathfelder, Benjamin Klatt, Kai Sachs, and Samuel Kounev. Modeling event-based communication in component-based software architectures for performance predictions. *Software and Systems Modeling*, 13 (4): 1291–1317, 2014. https://doi.org/10.1007/s10270-013-0316-x.
40. Yuya Maruyama, Shinpei Kato, and Takuya Azumi. Exploring the performance of ROS2. In *Proc.\ 13th Int.\ Conf.\ on Embedded Software (EMSOFT)*, pages 5:1–5:10. ACM, 2016. https://doi.org/10.1145/2968478.2968502.
41. Tobias Kronauer, Joshwa Pohlmann, Maximilian Matthé, Till Smejkal, and Gerhard P. Fettweis. Latency analysis of ROS2 multi-node systems. In *Proc.\ IEEE Int.\ Conf.\ on Multisensor Fusion and Integration for Intelligent Systems (MFI)*, pages 1–7. IEEE, 2021. https://doi.org/10.1109/MFI52462.2021.9591166.
42. Daniel Casini, Tobias Bla\ss, Ingo Lütkebohle, and Björn B. Brandenburg. Response-time analysis of ROS 2 processing chains under reservation-based scheduling. In *Proc.\ 31st Euromicro Conf.\ on Real-Time Systems (ECRTS)*, volume 133 of *LIPIcs*, pages 6:1–6:23, 2019. https://doi.org/10.4230/LIPIcs.ECRTS.2019.6.
43. Harun Teper, Mario Günzel, Niklas Ueter, Georg von der Brüggen, and Jian-Jia Chen. End-to-end timing analysis in ROS2. In *Proc.\ IEEE Real-Time Systems Symposium (RTSS)*, pages 53–65. IEEE, 2022. https://doi.org/10.1109/RTSS55097.2022.00015.
44. Jürgen Walter, Christian Stier, Heiko Koziolek, and Samuel Kounev. An expandable extraction framework for architectural performance models. In *Companion Proc. 8th ACM/SPEC International Conference on Performance Engineering (ICPE)*, pages 165–170. ACM, 2017. https://doi.org/10.1145/3053600.3053634.
45. Manar Mazkatli, Martin Armbruster, David Monschein, Robert Heinrich, and Anne Koziolek. Continuous integration of architectural performance models with parametric dependencies – the CIPM approach. *Automated Software Engineering*, 32 (2): 54, 2025. https://doi.org/10.1007/s10515-025-00521-9.
46. Bob Lantz, Brandon Heller, and Nick McKeown. A network in a laptop: rapid prototyping for software-defined networks. In *Proc.\ ACM SIGCOMM Workshop on Hot Topics in Networks (HotNets 2010)*. ACM, 2010. https://doi.org/10.1145/1868447.1868466.
47. Manuel Peuster, Holger Karl, and Steven van Rossem. MeDICINE: Rapid prototyping of production-ready network services in multi-PoP environments. In *Proc. IEEE Conference on Network Function Virtualization and Software Defined Networks (NFV-SDN)*, pages 148–153. IEEE, 2016. https://doi.org/10.1109/NFV-SDN.2016.7919490.
48. Ali Basiri, Niosha Behnam, Ruud de Rooij, Lorin Hochstein, Luke Kosewski, Justin Reynolds, and Casey Rosenthal. Chaos engineering. *IEEE Software*, 33 (3): 35–41, 2016. https://doi.org/10.1109/MS.2016.60.
49. Christopher S. Meiklejohn, Andrea Estrada, Yiwen Song, Heather Miller, and Rohan Padhye. Service-level fault injection testing. In *Proc. ACM Symposium on Cloud Computing (SoCC)*, pages 388–402. ACM, 2021. https://doi.org/10.1145/3472883.3487005.
50. Robert G. Sargent. Verification and validation of simulation models. *Journal of Simulation*, 7 (1): 12–24, 2013. https://doi.org/10.1057/jos.2012.20.
51. Jack P. C. Kleijnen. *Design and Analysis of Simulation Experiments*. Springer, 2nd edition, 2015. https://doi.org/10.1007/978-3-319-18087-8.
52. Marc C. Kennedy and Anthony O'Hagan. Bayesian calibration of computer models. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 63 (3): 425–464, 2001. https://doi.org/10.1111/1467-9868.00294.
53. Team SimPy. Simpy: Discrete event simulation for Python [software]. Version 4.1.1, https://pypi.org/project/simpy/4.1.1/ (accessed 9 September 2026), 2023.
54. Frank Wilcoxon. Individual comparisons by ranking methods. *Biometrics Bulletin*, 1 (6): 80–83, 1945. https://doi.org/10.2307/3001968.
