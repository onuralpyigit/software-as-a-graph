## Metamodel and Twin Architecture

Figure 1 shows the artefacts and transformations centred on a single architecture model instance $\mathcal{G}$. Guided by publish–subscribe dependability [5, 41] and MDE-for-DT challenges [10–12], our architectural twin enforces five core requirements:

1. **Single typed source of truth:** One well-formed model $\mathcal{G}$ drives every analysis view, simulator and generated artefact.
2. **View and substrate separation:** Derived dependencies ($G_{\mathrm{an}}$) are parity-checked across implementations, whereas failure simulators read only raw structural relations ($G_{\mathrm{struct}}$).
3. **Emulated counterpart:** $\mathcal{G}$ compiles directly into a containerised emulation controlled by one unified fault vocabulary.
4. **Identifiable calibration:** Calibration fits simulator parameters from traces and explicitly abstains whenever traces lack identifying signal.
5. **Advisory fidelity and batch drift detection:** Fidelity reports compare simulated and observed traces against declared or baseline-calibrated tolerances without silently rewriting the model.

Compiling the counterpart from $\mathcal{G}$ introduces a circular-validation risk, so we bound independence before comparing traces (§5.1). Likewise, calibration always uses disjoint fitting and evaluation traces (§5.2).

To keep concepts concrete, consider a four-container robotics pipeline (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`) deployed across four hosts. In $\mathcal{G}$, each service is an `Application` running on a `Node` and communicating through `Topic` vertices. From these raw relations, the twin derives end-to-end dependencies, simulates crashes or slowdowns, and compiles runnable containers on Cyclone DDS.

![Figure 1](../../figures/fig1_architecture.png)

**Figure 1.** Artefacts and transformations of the architectural digital twin prototype. Left: emulated counterpart (dashed); right: virtual side. Double border: single model; thick border: services. Calibration and fidelity comparison involve only $I_{\mathrm{dyn}}$

### Multi-view metamodel, well-formedness and derivation rules

> **Definition 1 (Architecture model).** An architecture model is a typed attributed graph $\mathcal{G} = (V, E, \tau_V, \tau_E, \alpha_V, \alpha_E, w_V, w_E)$ with four parts: \begin{itemize}[leftmargin=*,nosep] \item **Typed vertices:** $\tau_V : V \to \mathcal{T}_V = \{\mathsf{Application}, \mathsf{Library}, \mathsf{Topic}, \mathsf{Broker}, \mathsf{Node}, \mathsf{NetworkDevice}\}$. \item **Partitioned edges:** $E \subseteq V \times V \times \mathcal{T}_E$ separates raw structural edges $E_s$ ($\mathcal{T}_s = \{\text{PUBLISHES\_TO}, \text{SUBSCRIBES\_TO}, \text{ROUTES}, \text{RUNS\_ON}, \text{CONNECTS\_TO}, \text{USES}\}$) from derived `depends_on` edges $E_d$. \item **Typed attributes:** $\alpha_V$ and $\alpha_E$ attach QoS policies, publication rates, host capacities, trigger policies and code-quality metrics (Table S1). \item **Criticality weights:** $w_V, w_E \in [w_{\min}, 1]$ (with $w_{\min} = 0.01$) assign normalised criticality scores so products and harmonic means stay well defined. \end{itemize}

Figure 2 shows the abstract syntax of $\mathcal{G}$. At import time, both graph loaders enforce three formal well-formedness predicates on the structural view $G_{\mathrm{struct}} = (V, E_s)$:

- **WF1 (Structural typing):** Every vertex has a valid type in $\mathcal{T}_V$. Every edge $(u, v, \tau) \in E_s$ carries a structural label $\tau \in \mathcal{T}_s$ (rejecting unknown types and stray `depends_on` arcs) whose endpoint types satisfy the signature $(\tau_V(u), \tau_V(v)) \in \mathrm{Sig}(\tau)$ in Figure 2.
- **WF2 (Identity):** Every vertex has a non-empty identifier ($\mathrm{id}(v) \ne \varepsilon$), and every edge endpoint resolves to an existing vertex in $V$.
- **WF3 (Static semantics):** The library graph $(V, E_{\text{USES}})$ is acyclic (a DAG). Every declared trigger policy parses under $\{\text{periodic}, \text{any\_of}, \text{all\_of}, \text{k\_of\_n:}K\}$ with $K \ge 1$, and every topic $t$ satisfies $\mathrm{freq}(t) \ge 0$ and $\mathrm{deadline}(t) \ge 0$.

Hosting cardinalities are deliberate. `Library` vertices carry no `runs_on` host. An `Application` or `Broker` mapped to $k > 1$ hosts models active/warm-standby replication (with the lowest host ID active), whereas unhosted applications fall back to a logical host during deployment resolution.

![Figure 2](../../figures/fig2_metamodel.png)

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
