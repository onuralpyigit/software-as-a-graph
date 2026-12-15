## Metamodel and Twin Architecture

Figure 1 shows the artefacts and transformations centred on one architecture model $\mathcal{G}$. Guided by publish–subscribe dependability [5, 41] and MDE-for-DT challenges [10–12], the prototype enforces five invariants: one well-formed model feeds every view, simulator and generated artefact; derived dependencies ($G_{\mathrm{an}}$) are parity-checked across implementations while failure simulators read only raw relations ($G_{\mathrm{struct}}$); $\mathcal{G}$ compiles into a containerised emulation driven by one fault vocabulary; calibration abstains whenever traces lack identifying signal; and advisory fidelity reports never mutate $\mathcal{G}$ silently. Because compiling the counterpart from $\mathcal{G}$ risks circularity, mechanism independence is bounded upfront (§5.1) and calibration always uses disjoint fitting and evaluation traces (§5.2).

As a running example, consider a four-container robotics pipeline (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`) across four hosts. Each service is an `Application` running on a `Node` and exchanging messages through `Topic` vertices; from these raw relations, the twin derives end-to-end dependencies, simulates faults and compiles runnable Cyclone DDS containers.

![Figure 1](../../figures/fig1_architecture.png)

**Figure 1.** Artefacts and transformations of the architectural digital twin prototype. Left: emulated counterpart (dashed); right: virtual side. Double border: single model; thick border: services. Calibration and fidelity comparison involve only $I_{\mathrm{dyn}}$

### Multi-view metamodel, well-formedness and derivation rules

> **Definition 1 (Architecture model).** An architecture model is a typed attributed graph $\mathcal{G} = (V, E, \tau_V, \tau_E, \alpha_V, \alpha_E, w_V, w_E)$ with vertex types $\tau_V : V \to \mathcal{T}_V = \{\mathsf{Application}, \mathsf{Library}, \mathsf{Topic}, \mathsf{Broker}, \mathsf{Node}, \mathsf{NetworkDevice}\}$; edges $E \subseteq V \times V \times \mathcal{T}_E$ partitioned into raw structural edges $E_s$ over $\mathcal{T}_s = \{\text{PUBLISHES\_TO}, \text{SUBSCRIBES\_TO}, \text{ROUTES}, \text{RUNS\_ON}, \text{CONNECTS\_TO}, \text{USES}\}$ and derived `depends_on` edges $E_d$; typed attribute maps $\alpha_V, \alpha_E$ (QoS, rates, host capacities, trigger policies and code metrics; Online Resource 1, Table S1); and normalised criticality weights $w_V, w_E \in [w_{\min}, 1]$ ($w_{\min} = 0.01$) keeping products and harmonic means well defined.

Figure 2 shows the abstract syntax of $\mathcal{G}$. Both graph loaders enforce three well-formedness predicates on $G_{\mathrm{struct}} = (V, E_s)$ at import time:

- **WF1 (Structural typing):** Every vertex lies in $\mathcal{T}_V$, and every structural edge $(u, v, \tau) \in E_s$ carries $\tau \in \mathcal{T}_s$ (rejecting unknown labels and stray `depends_on` arcs) with endpoints matching $(\tau_V(u), \tau_V(v)) \in \mathrm{Sig}(\tau)$ in Fig. 2.
- **WF2 (Identity):** Every vertex has a non-empty identifier ($\mathrm{id}(v) \ne \varepsilon$), and every edge endpoint resolves to $V$.
- **WF3 (Static semantics):** The library graph $(V, E_{\text{USES}})$ is a directed acyclic graph (DAG), every trigger policy parses under $\{\text{periodic}, \text{any\_of}, \text{all\_of}, \text{k\_of\_n:}K\}$ ($K \ge 1$), and every topic $t$ satisfies $\mathrm{freq}(t) \ge 0$ and $\mathrm{deadline}(t) \ge 0$.

Hosting cardinalities are deliberate: `Library` vertices carry no `runs_on` edge, mapping an `Application` or `Broker` to $k > 1$ hosts models active/warm-standby replication (lowest host ID active), and unhosted applications receive a logical host during plan resolution.

![Figure 2](../../figures/fig2_metamodel.png)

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
