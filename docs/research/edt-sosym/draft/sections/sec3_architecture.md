## Metamodel and Twin Architecture

This section presents **C1**. The idea is simple: one architecture model $\mathcal{G}$ is the only source for every other artefact (Fig. 1). The design follows requirements from publish–subscribe dependability [5, 46] and from MDE for digital twins [10–12]. It enforces five invariants:

1. One well-formed model feeds all views, simulators and generated artefacts.
2. Failure simulators read only raw structural relations ($G_{\mathrm{struct}}$). Derived dependencies ($G_{\mathrm{an}}$) serve analysis only and are checked for agreement across implementations.
3. $\mathcal{G}$ compiles deterministically into a containerised counterpart, and one fault vocabulary drives both sides.
4. Calibration abstains whenever traces lack identifying signal.
5. Fidelity reports are advisory and never change $\mathcal{G}$ silently.

**Running example.** We use a small robotics pipeline throughout the paper. It has four services on four hosts. The `sensor` publishes `lidar_scan` (10 Hz) and `imu_data` (20 Hz). The `perception` service reads both and publishes `object_tracks` (10 Hz). The `planner` reads `object_tracks` and `imu_data` and publishes `control_cmd` (10 Hz). The `monitor` reads `object_tracks` and `control_cmd`. In the model, each service is an `Application` that runs on a `Node` and exchanges messages through `Topic` vertices. From these raw relations, the twin derives dependencies, simulates faults and generates runnable DDS containers.

![Figure 1](../../figures/fig1_architecture.png)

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

![Figure 2](../../figures/fig2_metamodel.png)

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
