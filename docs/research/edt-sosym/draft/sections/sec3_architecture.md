## Metamodel and Twin Architecture

Figure 1 outlines how every artefact and transformation in the prototype originates from one architecture model $\mathcal{G}$. Shaped by publish–subscribe dependability [5, 45] and MDE-for-DT requirements [10–12], the design enforces five invariants:

1. one well-formed model feeds all views, simulators and generated artefacts;
2. derived dependencies ($G_{\mathrm{an}}$) are parity-checked across implementations, whereas failure simulators read only raw structural relations ($G_{\mathrm{struct}}$);
3. $\mathcal{G}$ compiles deterministically into a containerised counterpart driven by one fault vocabulary;
4. calibration abstains whenever traces lack identifying signal; and
5. advisory fidelity reports never rewrite $\mathcal{G}$ silently.

To avoid circularity when compiling the counterpart from $\mathcal{G}$, mechanism independence is declared upfront (§5.1) and calibration strictly separates fitting traces from evaluation traces (§5.2).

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

**Lightweight executable MDE realisation.** Rather than building on heavyweight Eclipse/EMF tooling (Ecore/OCL, ATL or dedicated graph-transformation engines), we implement $\mathcal{G}$, WF1–WF3 and all transformations as a lightweight, directly executable Python and JSON stack—echoing recent Python-first DT prototyping frameworks such as CoFMPy [61]. Keeping modelling, NetworkX graph analysis, SimPy discrete-event simulation, Docker/DDS/Mosquitto code generation and SciPy calibration inside one runtime avoids cross-runtime serialisation glue (such as JVM–Python XMI round-trips) and supports sub-second CI change gating (Table 10). The conceptual MDE artefacts still map directly onto standard equivalents: WF1–WF3 (enforced at import in `validate_well_formedness`) correspond to OCL invariants on Fig. 2—structural typing, endpoint signatures and exclusion of derived `depends_on` arcs from $E_s$ (WF1); non-empty identifiers and referential closure $V.\mathrm{includes}(e.\mathrm{source})$ (WF2); and library acyclicity (`uses->closure(uses)->excludes(self)`), trigger-policy syntax and non-negative numeric bounds (WF3)—while Rules 1–7 act as a declarative M2M transformation and M2S acts as a model-to-text and deployment generator. Trading EMF for Python sacrifices built-in graphical editors and formal OCL provers; we mitigate this by publishing the explicit abstract syntax (Fig. 2, Table S1) and checking semantic parity through 156 automated tests (RQ1).

![Figure 2](../../figures/fig2_metamodel.png)

**Figure 2.** Abstract syntax of $\mathcal{G}$. Solid boxes: concrete types; dashed boxes: abstract groupings for WF1; arrows: structural edges in $E_s$ with many-to-many (`*') multiplicities (`connects_to` undirected). Elements carry weights in $[w_{\min}, 1]$

**Criticality weights and derivation rules.** Weights $w_V, w_E \in [0.01, 1]$ capture normalised *dependency criticality* rather than failure probabilities. Each topic $t$ combines QoS policies $q(t) \in [0, 1]$ (reliability, durability, priority, deadline), normalised payload $\tilde{s}(t) = \min(1, \log_2(1 + \mathrm{bytes})/20)$ against a 1 MiB envelope, and normalised rate $\tilde{f}(t) = \min(1, \log_{10}(1 + \mathrm{Hz})/3)$ against 1 kHz:

$$
w(t) = \mathrm{clamp}_{[0.01,1]}\!\big(\beta\,q(t) + \alpha\,\tilde{s}(t) + \psi\,\tilde{f}(t)\big), \qquad (\beta, \alpha, \psi) = (0.75, 0.15, 0.10).
$$

Incident publish, subscribe and route edges inherit $w(t)$. Across the 375 topics of the seven core domain topologies, shifting $(\beta, \alpha, \psi)$ from QoS-only $(1,0,0)$ to equal weights $(1/3,1/3,1/3)$ preserves topic rankings at Spearman $\rho \in [0.85, 0.97]$.

From $G_{\mathrm{struct}}$, the analysis view $G_{\mathrm{an}}(\ell)$ projects derived `depends_on` edges onto a layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$ via seven graph-pattern rules (Table 2; Rules 1–5 extend Yigit & Buzluca [18]). Rules 1 and 2 aggregate parallel mediating topics with noisy-OR while bounding transitive `uses` chains to three hops ($U^{\le 3}$). Rules 3, 4 and 7 lift dependencies onto hosts and $(h_1, h_2)$-vertex separators in `connects_to` by worst-case maxima; Rule 5 uses the harmonic mean to damp low-criticality library coupling; and Rule 6 links co-hosted brokers symmetrically for shared host fate, leaving workload contention and replica failover to dynamic simulation.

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

The twin exposes four engineering services over $G_{\mathrm{struct}}$ and $G_{\mathrm{an}}$: what-if failure and change analysis, host-crash placement verification, advisory change gating in continuous integration (blocking only on structural defects), and hybrid two-tier verification (`hybrid-verify`), which calibrates $I_{\mathrm{dyn}}$, screens all candidate faults in simulation, and probes shortlisted top-$K$, disagreement and control targets on Docker. Four simulators read raw relations $G_{\mathrm{struct}}$ directly (Fig. 1): three fast graph simulators—wave-based publish–subscribe breadth-first search ($I^*$), multi-layer physical/logical/network/library propagation ($I_{\mathrm{comp}}$), and development-time change ripple over transposed Rules 1–7 dependencies ($I_M$)—alongside a discrete-event queue-flow simulator ($I_{\mathrm{dyn}}$) built on SimPy [62]. $I_{\mathrm{dyn}}$ models publication schedules, broker stations, host CPU pools, bounded queues, DDS QoS and timed faults (opt-in extensions appear in Online Resource 1, §S1) and is the only simulator that emits message-level traces.

For a fault $v$ injected at $t_f$ after warm-up $t_w$ over horizon $T$, $I_{\mathrm{dyn}}$ measures the drop in the fraction of expected messages delivered on time to surviving readers:

$$
I_{\mathrm{dyn}}(v) = \frac{D_{\mathrm{pre}}}{E_{\mathrm{pre}}} - \frac{D_{\mathrm{post}}}{E_{\mathrm{post}}}, \tag{1}
$$

where $D_w$ and $E_w$ count in-deadline and expected deliveries in $[t_w, t_f)$ and $[t_f, T]$, keeping scaled pre-fault demand of failed publishers in $E_{\mathrm{post}}$. To separate queueing dynamics from static topology arithmetic (§6.3), we benchmark $I_{\mathrm{dyn}}$ against two closed-form references derived directly from the deployment plan $\mathcal{P}$: publisher readership $\mathbf{R}(a)$ and infrastructure crash loss $\mathbf{R}_{\mathrm{infra}}(x)$ when failed set $F(x)$ removes all routing brokers or a fraction of publishers:

$$
\begin{aligned}
\mathbf{R}(a) &= \sum_{t \in \mathrm{pub}(a)} \frac{r_t}{|\mathrm{pub}(t)|}\,|\mathrm{sub}(t)\setminus\{a\}|, \qquad
  \mathbf{R}_{\mathrm{infra}}(x) = \frac{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)| \cdot \ell_t(F(x))}{\sum_{t} r_t\,|\mathrm{sub}(t) \setminus F(x)|}, \\
  \ell_t(F) &= \begin{cases} 1 & \text{if } \mathrm{routers}(t)\neq\emptyset \wedge \mathrm{routers}(t)\subseteq F, \\ |\mathrm{pub}(t)\cap F|/|\mathrm{pub}(t)| & \text{otherwise,} \end{cases}
\end{aligned} \tag{2}
$$

where $r_t$ is topic $t$'s rate, $\mathrm{pub}(\cdot)$ and $\mathrm{sub}(\cdot)$ are its publisher and subscriber sets, $\mathrm{routers}(t)$ are its routing brokers, and $S_{\mathrm{infra}}(x) = \{a \in F(x)\setminus\{x\} : \mathrm{pub}(a)\neq\emptyset\}$ is the structural stall set. Trace-level fidelity assessment (§5–§6) targets $I_{\mathrm{dyn}}$, while §6.3 also benchmarks $G_{\mathrm{an}}$, $I^*$ and $I_{\mathrm{comp}}$ on crash rankings and RQ1/RQ4 cover all four simulators.
