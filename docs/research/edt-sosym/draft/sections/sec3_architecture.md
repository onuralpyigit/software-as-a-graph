## Metamodel and Twin Architecture

The first contribution (**C1**) rests on a simple idea: one architecture model $\mathcal{G}$ is the only source for every other artefact (Fig. 1). Four further invariants follow from the requirements of publish–subscribe dependability [5, 44] and of MDE for digital twins [10–12]. Failure simulators read only the raw structural relations ($G_{\mathrm{struct}}$), never the derived dependencies ($G_{\mathrm{an}}$), which serve analysis. The model compiles deterministically into a containerised counterpart, and one fault vocabulary drives both sides. Calibration abstains whenever traces lack an identifying signal, and advisory fidelity reports never change $\mathcal{G}$ silently.

**Running example.** A small robotics pipeline with four services on four hosts serves as our example throughout. The `sensor` publishes `lidar_scan` (10 Hz) and `imu_data` (20 Hz). From both, `perception` computes `object_tracks` (10 Hz). The `planner` reads `object_tracks` and `imu_data` and publishes `control_cmd` (10 Hz), and the `monitor` reads `object_tracks` and `control_cmd`.

![Figure 1](../../figures/fig1_architecture.png)

**Figure 1.** Artefacts and transformations of the architectural digital twin prototype. Left: emulated counterpart (dashed); right: virtual side. Double border: single model; thick border: services. Calibration and fidelity comparison involve only $I_{\mathrm{dyn}}$

### Multi-view metamodel, well-formedness and derivation rules

> **Definition 1 (Architecture model).** An architecture model is a typed attributed graph $\mathcal{G} = (V, E, \tau_V, \tau_E, \alpha_V, \alpha_E, w_V, w_E)$ with vertex types $\tau_V : V \to \mathcal{T}_V = \{\mathsf{Application}, \mathsf{Library}, \mathsf{Topic}, \mathsf{Broker}, \mathsf{Node}, \mathsf{NetworkDevice}\}$; edges $E \subseteq V \times V \times \mathcal{T}_E$ partitioned into raw structural edges $E_s$ over $\mathcal{T}_s = \{\text{PUBLISHES\_TO}, \text{SUBSCRIBES\_TO}, \text{ROUTES}, \text{RUNS\_ON}, \text{CONNECTS\_TO}, \text{USES}\}$ and derived `depends_on` edges $E_d$; typed attribute maps $\alpha_V, \alpha_E$ (quality of service (QoS), rates, host capacities, trigger policies and code metrics; Online Resource 1, Table S1); and normalised criticality weights $w_V, w_E \in [w_{\min}, 1]$ ($w_{\min} = 0.01$) keeping products and harmonic means well defined.

At import, both graph loaders check three predicates on $G_{\mathrm{struct}} = (V, E_s)$ (abstract syntax: Fig. 2):

- **WF1 (Structural typing):** Every vertex lies in $\mathcal{T}_V$, and every structural edge $(u, v, \tau) \in E_s$ carries $\tau \in \mathcal{T}_s$ (rejecting unknown labels and `depends_on` arcs), with endpoint types $(\tau_V(u), \tau_V(v)) \in \mathrm{Sig}(\tau)$ in Fig. 2.
- **WF2 (Identity):** Every vertex has a non-empty identifier ($\mathrm{id}(v) \ne \varepsilon$), and every edge endpoint is in $V$.
- **WF3 (Static semantics):** The library graph $(V, E_{\text{USES}})$ is acyclic, every trigger policy parses under $\{\text{periodic}, \text{any\_of}, \text{all\_of}, \text{k\_of\_n:}K\}$ ($K \ge 1$), and every topic $t$ satisfies $\mathrm{freq}(t) \ge 0$ and $\mathrm{deadline}(t) \ge 0$.

An `Application` or `Broker` placed on $k > 1$ hosts models active/warm-standby replication (lowest host ID active). `Library` vertices have no `runs_on` edge, and unhosted applications receive a logical host.

The model and all transformations are implemented in Python and JSON rather than on Eclipse/EMF tooling, similar to CoFMPy [60]. In MDE terms, WF1–WF3 play the role of OCL invariants, Rules 1–7 form a declarative model-to-model transformation, and the generation of counterparts is a model-to-text transformation. The loss of EMF's graphical editors and OCL provers is only partly offset by automated tests (RQ1).

![Figure 2](../../figures/fig2_metamodel.png)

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
