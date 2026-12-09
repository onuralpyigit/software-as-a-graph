## Metamodel and Twin Architecture

Figure 1 illustrates the artefacts and transformations centred on one architecture model instance $\mathcal{G}$. Guided by publish–subscribe dependability [5, 41] and MDE-for-DT challenges [10–12], the twin enforces five requirements: (1) a *single typed source of truth* $\mathcal{G}$; (2) *view and substrate separation*, where derived dependencies ($G_{\mathrm{an}}$) are parity-checked across implementations while failure simulators read only raw structural edges ($G_{\mathrm{struct}}$); (3) an *executable counterpart* compiled from $\mathcal{G}$ under one fault vocabulary; (4) *identifiable calibration* that abstains when traces lack signal; and (5) *advisory fidelity and batch drift detection* against declared or baseline-calibrated tolerances. Compiling the counterpart from $\mathcal{G}$ creates a circular-validation risk requiring explicit independence bounding (§5.1), and calibration requires disjoint fitting and evaluation traces (§5.2).

![Figure 1](../../figures/fig1_architecture.png)

**Figure 1.** Artefacts and transformations of the architectural digital twin prototype. Left: generated counterpart (dashed); right: virtual side. Double border: single model; thick border: services. Calibration and fidelity comparison involve only $I_{\mathrm{dyn}}$

### Multi-view metamodel, well-formedness and derivation rules

> **Definition 1 (Architecture model).** An architecture model is a typed attributed graph $\mathcal{G} = (V, E, \tau_V, \tau_E, \alpha_V, \alpha_E, w_V, w_E)$ where $\tau_V : V \to \mathcal{T}_V = \{\mathsf{Application}, \mathsf{Library}, \mathsf{Topic}, \mathsf{Broker}, \mathsf{Node}, \mathsf{NetworkDevice}\}$ types vertices; $E \subseteq V \times V \times \mathcal{T}_E$ partitions into structural edges $E_s$ ($\mathcal{T}_s = \{\text{PUBLISHES\_TO}, \text{SUBSCRIBES\_TO}, \text{ROUTES}, \text{RUNS\_ON}, \text{CONNECTS\_TO}, \text{USES}\}$) and derived `depends_on` edges $E_d$; $\alpha_V, \alpha_E$ attach typed attributes (QoS, rates, capacities, trigger policies, code metrics; Table S1); and $w_V, w_E \in [w_{\min}, 1]$ ($w_{\min} = 0.01$) assign normalised criticality weights so products and harmonic means stay well defined.

Figure 2 depicts the abstract syntax of $\mathcal{G}$. At import time, both graph loaders enforce three formal well-formedness invariants on $G_{\mathrm{struct}} = (V, E_s)$:

- **WF1 (Structural typing):** $\forall v \in V,\ \tau_V(v) \in \mathcal{T}_V$; $\forall (u, v, \tau) \in E_s,\ \tau \in \mathcal{T}_s$ (rejecting unknown types and stray `depends_on` arcs) and $(\tau_V(u), \tau_V(v)) \in \mathrm{Sig}(\tau)$ matching Figure 2.
- **WF2 (Identity):** $\forall v \in V,\ \mathrm{id}(v) \ne \varepsilon$ and every edge endpoint resolves to an existing vertex in $V$.
- **WF3 (Static semantics):** $(V, E_{\text{USES}})$ is acyclic (DAG); every declared trigger policy parses under $\{\text{periodic}, \text{any\_of}, \text{all\_of}, \text{k\_of\_n:}K\}$ ($K \ge 1$); and for every topic $t$, $\mathrm{freq}(t) \ge 0$ and $\mathrm{deadline}(t) \ge 0$.

Hosting cardinalities are intentional: `Library` vertices have no `runs_on` host; an `Application` or `Broker` with $k > 1$ `runs_on` hosts models active/warm-standby replication (lowest host ID active), while unhosted applications default to a fallback logical host during deployment resolution.

![Figure 2](../../figures/fig2_metamodel.png)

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
