## Metamodel and Twin Architecture

This section presents **C1**. Figure 1 shows how every artefact in the prototype originates from one architecture model $\mathcal{G}$. The design follows requirements from publish–subscribe dependability [5, 46] and from MDE for digital twins [10–12]. It enforces five invariants:

1. one well-formed model feeds all views, simulators and generated artefacts;
2. derived dependencies ($G_{\mathrm{an}}$) are parity-checked across implementations, whereas failure simulators read only raw structural relations ($G_{\mathrm{struct}}$);
3. $\mathcal{G}$ compiles deterministically into a containerised counterpart driven by one fault vocabulary;
4. calibration abstains whenever traces lack identifying signal; and
5. advisory fidelity reports never rewrite $\mathcal{G}$ silently.

Because the counterpart is compiled from $\mathcal{G}$, we also declare in advance which mechanisms are independent (§5.1) and keep calibration traces separate from evaluation traces (§5.2).

As a running example, consider a four-container robotics pipeline (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`) deployed across four hosts. Each service is an `Application` running on a `Node` and exchanging messages through `Topic` vertices. From these raw relations alone, the twin derives end-to-end dependencies, simulates faults and compiles runnable Cyclone DDS containers.

![Figure 1](../../figures/fig1_architecture.png)

**Figure 1.** Artefacts and transformations of the architectural digital twin prototype. Left: emulated counterpart (dashed); right: virtual side. Double border: single model; thick border: services. Calibration and fidelity comparison involve only $I_{\mathrm{dyn}}$

### Multi-view metamodel, well-formedness and derivation rules

> **Definition 1 (Architecture model).** An architecture model is a typed attributed graph $\mathcal{G} = (V, E, \tau_V, \tau_E, \alpha_V, \alpha_E, w_V, w_E)$ with vertex types $\tau_V : V \to \mathcal{T}_V = \{\mathsf{Application}, \mathsf{Library}, \mathsf{Topic}, \mathsf{Broker}, \mathsf{Node}, \mathsf{NetworkDevice}\}$; edges $E \subseteq V \times V \times \mathcal{T}_E$ partitioned into raw structural edges $E_s$ over $\mathcal{T}_s = \{\text{PUBLISHES\_TO}, \text{SUBSCRIBES\_TO}, \text{ROUTES}, \text{RUNS\_ON}, \text{CONNECTS\_TO}, \text{USES}\}$ and derived `depends_on` edges $E_d$; typed attribute maps $\alpha_V, \alpha_E$ (QoS, rates, host capacities, trigger policies and code metrics; Online Resource 1, Table S1); and normalised criticality weights $w_V, w_E \in [w_{\min}, 1]$ ($w_{\min} = 0.01$) keeping products and harmonic means well defined.

Figure 2 depicts the abstract syntax of $\mathcal{G}$. Both graph loaders check three well-formedness predicates on $G_{\mathrm{struct}} = (V, E_s)$ at import time:

- **WF1 (Structural typing):** Every vertex lies in $\mathcal{T}_V$, and every structural edge $(u, v, \tau) \in E_s$ carries $\tau \in \mathcal{T}_s$ (rejecting unknown labels and stray `depends_on` arcs) with endpoints matching $(\tau_V(u), \tau_V(v)) \in \mathrm{Sig}(\tau)$ in Fig. 2.
- **WF2 (Identity):** Every vertex has a non-empty identifier ($\mathrm{id}(v) \ne \varepsilon$), and every edge endpoint resolves to $V$.
- **WF3 (Static semantics):** The library graph $(V, E_{\text{USES}})$ is acyclic, every trigger policy parses under $\{\text{periodic}, \text{any\_of}, \text{all\_of}, \text{k\_of\_n:}K\}$ ($K \ge 1$), and every topic $t$ satisfies $\mathrm{freq}(t) \ge 0$ and $\mathrm{deadline}(t) \ge 0$.

Hosting multiplicities are intentional: `Library` vertices have no `runs_on` edge, placing an `Application` or `Broker` on $k > 1$ hosts models active/warm-standby replication (lowest host ID active), and unhosted applications receive a logical host during plan resolution.

**Lightweight executable MDE realisation.** We implement $\mathcal{G}$, WF1–WF3 and all transformations directly in Python and JSON rather than on Eclipse/EMF tooling, similar to recent Python-based DT frameworks such as CoFMPy [62]. Modelling, graph analysis, simulation, code generation and calibration then share one runtime, with no conversion between tools. The usual MDE concepts still apply. WF1–WF3 play the role of OCL invariants on Fig. 2, Rules 1–7 form a declarative model-to-model transformation, and M2S is a model-to-text and deployment generator. The price is the loss of EMF's graphical editors and OCL provers. We compensate in part by publishing the abstract syntax (Fig. 2, Table S1) and by checking the transformations with automated tests (RQ1).

![Figure 2](../../figures/fig2_metamodel.png)

**Figure 2.** Abstract syntax of $\mathcal{G}$. Solid boxes: concrete types; dashed boxes: abstract groupings for WF1; arrows: structural edges in $E_s$ with many-to-many (`*') multiplicities (`connects_to` undirected). Elements carry weights in $[w_{\min}, 1]$

**Criticality weights and derivation rules.** Weights $w_V, w_E \in [0.01, 1]$ capture normalised *dependency criticality* rather than failure probabilities. Each topic $t$ combines QoS policies $q(t) \in [0, 1]$ (reliability, durability, priority, deadline), normalised payload $\tilde{s}(t) = \min(1, \log_2(1 + \mathrm{bytes})/20)$ against a 1 MiB envelope, and normalised rate $\tilde{f}(t) = \min(1, \log_{10}(1 + \mathrm{Hz})/3)$ against 1 kHz:

$$
w(t) = \mathrm{clamp}_{[0.01,1]}\!\big(\beta\,q(t) + \alpha\,\tilde{s}(t) + \psi\,\tilde{f}(t)\big), \qquad (\beta, \alpha, \psi) = (0.75, 0.15, 0.10).
$$

Incident publish, subscribe and route edges inherit $w(t)$. Across the 375 topics of the seven core domain topologies, shifting $(\beta, \alpha, \psi)$ from QoS-only $(1,0,0)$ to equal weights $(1/3,1/3,1/3)$ preserves topic rankings at Spearman $\rho \in [0.85, 0.97]$.

From $G_{\mathrm{struct}}$, the analysis view $G_{\mathrm{an}}(\ell)$ projects derived `depends_on` edges onto a layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$ via seven graph-pattern rules (Table 2). The application-level form of Rule 1 was introduced in Yigit & Buzluca [18]. Rules 1–6 and the topic weights are also described in our companion manuscript [19]; Rule 7 is new here. Rules 1 and 2 aggregate parallel mediating topics with noisy-OR while bounding transitive `uses` chains to three hops ($U^{\le 3}$). Rules 3, 4 and 7 lift dependencies onto hosts and $(h_1, h_2)$-vertex separators in `connects_to` by worst-case maxima; Rule 5 uses the harmonic mean to damp low-criticality library coupling; and Rule 6 links co-hosted brokers symmetrically for shared host fate, leaving workload contention and replica failover to dynamic simulation.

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

Four simulators read the raw relations $G_{\mathrm{struct}}$ (Fig. 1). Three are fast graph simulators: $I^*$ propagates failures along publish–subscribe paths, $I_{\mathrm{comp}}$ adds the physical, network and library layers, and $I_M$ estimates how far a change ripples through dependencies. The fourth, $I_{\mathrm{dyn}}$, is a discrete-event queue-flow simulator built on SimPy [63]. It models publication schedules, broker stations, host CPU pools, bounded queues, DDS QoS and timed faults (Online Resource 1, §S1). It is the only simulator that emits message-level traces. Basic versions of $I^*$, $I_{\mathrm{comp}}$ and $I_{\mathrm{dyn}}$ are also used in [19]; the broker stations, host CPU pools, reactive triggers, timed faults and traces of $I_{\mathrm{dyn}}$ are specific to this paper.

For a fault $v$ injected at $t_f$ after warm-up $t_w$ over horizon $T$, $I_{\mathrm{dyn}}$ measures the drop in the fraction of expected messages delivered on time to surviving readers:

$$
I_{\mathrm{dyn}}(v) = \frac{D_{\mathrm{pre}}}{E_{\mathrm{pre}}} - \frac{D_{\mathrm{post}}}{E_{\mathrm{post}}}, \tag{1}
$$

where $D_w$ and $E_w$ count in-deadline and expected deliveries in $[t_w, t_f)$ and $[t_f, T]$, keeping scaled pre-fault demand of failed publishers in $E_{\mathrm{post}}$. Some crash effects follow from the deployment plan $\mathcal{P}$ alone and need no simulation. To identify them, we compare $I_{\mathrm{dyn}}$ with two closed-form baselines (§6.3). $\mathbf{R}(a)$ is the message rate lost by readers when publisher $a$ stops; it is the rate-weighted reference of [19], without self-subscriptions. $\mathbf{R}_{\mathrm{infra}}(x)$ is the share of deliveries lost when an infrastructure crash $x$ removes the set $F(x)$, that is, all routing brokers or some publishers of a topic:

$$
\begin{aligned}
\mathbf{R}(a) &= \sum_{t \in \mathrm{pub}(a)} \frac{r_t}{|\mathrm{pub}(t)|}\,|\mathrm{sub}(t)\setminus\{a\}|, \qquad
  \mathbf{R}_{\mathrm{infra}}(x) = \frac{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)| \cdot \ell_t(F(x))}{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)|}, \\
  \ell_t(F) &= \begin{cases} 1 & \text{if } \mathrm{routers}(t)\neq\emptyset \wedge \mathrm{routers}(t)\subseteq F, \\ |\mathrm{pub}(t)\cap F|/|\mathrm{pub}(t)| & \text{otherwise,} \end{cases}
\end{aligned} \tag{2}
$$

where $r_t$ is topic $t$'s rate, $\mathrm{pub}(\cdot)$ and $\mathrm{sub}(\cdot)$ are its publisher and subscriber sets, $\mathrm{routers}(t)$ are its routing brokers, and $S_{\mathrm{infra}}(x) = \{a \in F(x)\setminus\{x\} : \mathrm{pub}(a)\neq\emptyset\}$ is the structural stall set. The fidelity assessment in §5 and §6 concerns $I_{\mathrm{dyn}}$. The other tiers are included only in the crash-ranking benchmark.
