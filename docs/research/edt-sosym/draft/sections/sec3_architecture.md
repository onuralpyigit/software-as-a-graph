## 3. Requirements, Metamodel and Twin Architecture

Figure 1 shows the twin’s artefacts and transformations around a single architecture model instance. We state the engineering requirements (§3.1), define the multi-view metamodel and its derivation rules (§3.2), and outline the services and maturity level (§3.3).

![figure](../../figures/fig1_architecture.png)

**Fig. 1** Artefacts and transformations of the architectural digital twin prototype. Double border: the single model instance. Dashed border: artefacts of the executable counterpart, which plays the physical role. Thick solid border: engineering services. Dashed arrow: the calibrated profile $\hat\theta$, whose parameters override the declared ones in $I_{\mathrm{dyn}}$. Calibration and fidelity comparison apply to $I_{\mathrm{dyn}}$ only; one fault vocabulary drives both the simulators and the counterpart

### 3.1 Requirements and architectural tensions

The requirements were distilled from the pre-deployment verification requirements of an industrial ATM publish–subscribe programme (not publicly available) into seven domain-independent ones:

-   **R1 (Single source of truth):** every twin artefact is derived from one model instance by defined transformations (§3.2, §4.1).

-   **R2 (Semantic consistency):** all consumers of derived dependencies apply the same rules, checked by executable tests (§6.1).

-   **R3 (Substrate separation):** simulators read raw structural relations only, never derived analysis edges, so simulation cannot restate analysis inputs (§3.2).

-   **R4 (Executable counterpart):** when the real system is unavailable, the model compiles to a runnable middleware deployment under the same faults (§4.1).

-   **R5 (Calibration from telemetry):** pre-deployment guesses are re-estimated from traces, and non-identifiable parameters are disclosed (§4.2).

-   **R6 (Measured fidelity):** simulator–counterpart agreement is measured against declared tolerances and reported as advisory information; it never decides whether a build passes (§5).

-   **R7 (Drift detection):** model–system divergence triggers batch re-calibration or an engineer-reviewed model repair (§7.2; topology drift designed only).

These requirements create four tensions. **R1 vs. R3** requires a strict view boundary within one model instance. **R4 vs. R6**: a model-generated counterpart agrees with the model partly by construction, which requires an independence analysis (§5.2). **R5 vs. R6** requires calibration and evaluation traces to be disjoint (§5.3). **R7 depends on R5 and R6**, because drift is a fidelity breach on new data against a calibrated baseline with known noise.

### 3.2 Multi-view metamodel: one instance, two views

**Definition 1 (Architecture model).** An architecture model is a tuple $\mathcal{G} = (V, E, \tau_V, \tau_E, w_V, w_E)$ where $\tau_V : V \to \mathcal{T}_V = \{\textsf{Application}, \textsf{Library}, \textsf{Topic}, \textsf{Broker}, \textsf{Node}, \textsf{NetworkDevice}\}$ types the vertices and $E \subseteq V \times V \times \mathcal{T}_E$ is a set of typed edges, with $\mathcal{T}_E = \mathcal{T}_s \cup \{\textsc{depends\_on}\}$ and $\mathcal{T}_s = \{\textsc{publishes\_to}, \textsc{subscribes\_to}, \textsc{routes}, \textsc{runs\_on}, \textsc{connects\_to}, \textsc{uses}\}$. Parallel edges between two vertices therefore differ in type (derived edges additionally carry a rule label), and $\tau_E(u,v,k) = k$. $E$ is partitioned into structural edges $E_s = \{e : \tau_E(e) \in \mathcal{T}_s\}$ and derived edges $E_d = \{e : \tau_E(e) = \textsc{depends\_on}\}$. Weights $w_V : V \to [w_{\min}, 1]$ and $w_E : E \to [w_{\min}, 1]$ use a floor $w_{\min} = 0.01$, which keeps every weight positive so that the products and harmonic means below are always defined.

Table 2 gives the attributes and the well-formedness constraints. Only identifier presence and edge endpoints are checked at import; the typing signature (WF1) holds for all 20,741 structural edges of the scenarios in our corpus but is not yet enforced by a validator, so we state it as an assumption of the derivation rules.

**Table 2** Abstract syntax and well-formedness of the metamodel (full attribute list in Online Resource 1, Table S1). WF1 is assumed by the rules of Table 3; WF2 is enforced at import

| Element              | Attributes / constraint                                                                                                                                                                                                                                                                                                                                                   |
|:---------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Topic                | QoS contract: reliability, durability, history depth, deadline, transport priority; payload size; publication rate                                                                                                                                                                                                                                                        |
| Node, Broker         | capacity; brokers route topics and run on nodes                                                                                                                                                                                                                                                                                                                           |
| Application, Library | code-quality metrics; replicas run one instance per host                                                                                                                                                                                                                                                                                                                  |
| `CONNECTS_TO`        | undirected (stored as symmetric pairs); capacity, latency, optional interfaces                                                                                                                                                                                                                                                                                            |
| WF1 (typing)         | `PUBLISHES_TO`, `SUBSCRIBES_TO`: $\{\textsf{Application}, \textsf{Library}\} \to \textsf{Topic}$; `ROUTES`: $\textsf{Broker} \to \textsf{Topic}$; `RUNS_ON`: $\{\textsf{Application}, \textsf{Broker}\} \to \textsf{Node}$; `USES`: $\{\textsf{Application}, \textsf{Library}\} \to \textsf{Library}$; `CONNECTS_TO`: between $\{\textsf{Node}, \textsf{NetworkDevice}\}$ |
| WF2 (identity)       | every vertex has a non-empty identifier; every edge names both endpoints                                                                                                                                                                                                                                                                                                  |

Each instance gives rise to two views: the **structural view** $G_{\mathrm{struct}} = (V, E_s)$ and the **analysis view** $G_{\mathrm{an}}(\ell)$, the derived edges $E_d$ projected onto a layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$. Table 3 states the seven derivation rules as graph patterns; each match of a premise yields one `DEPENDS_ON` edge from the dependent to its dependency, against the direction of data flow. Rules 1–5 extend the reduced subset of Yigit and Buzluca [17]. Rule 7 fires only when the model declares NetworkDevices; none of the scenarios in our studies does, so Rule 7 is covered by unit tests but not by the evaluation.

**Table 3** The seven `DEPENDS_ON` derivation rules as graph patterns. $\xrightarrow{U^{\le 3}}$ is a possibly empty chain of at most three `USES` edges; $T_{uv}$ is the set of topics mediating $(u,v)$; $D_{xy}$ is the set of lower-level dependencies carried by a lifted edge

| Rule | Premise                                                                                                                      | Derived edge                 | Weight                                |
|:-----|:-----------------------------------------------------------------------------------------------------------------------------|:-----------------------------|:--------------------------------------|
| 1    | $s \xrightarrow{U^{\le 3}} s' \xrightarrow{\textsc{sub}} t \xleftarrow{\textsc{pub}} p' \xleftarrow{U^{\le 3}} p$, $s \ne p$ | $s \to p$                    | $1 - \prod_{t \in T_{sp}} (1 - w(t))$ |
| 2    | $a \xrightarrow{\textsc{pub} \mid \textsc{sub}} t \xleftarrow{\textsc{routes}} b$                                            | $a \to b$                    | $1 - \prod_{t \in T_{ab}} (1 - w(t))$ |
| 3    | $h_1 \xleftarrow{\textsc{runs\_on}} a \to x \xrightarrow{\textsc{runs\_on}} h_2$ (by Rule 1 or 2), $h_1 \ne h_2$             | $h_1 \to h_2$                | $\max_{d \in D_{h_1 h_2}} w_E(d)$     |
| 4    | $h \xleftarrow{\textsc{runs\_on}} a \to b$ (by Rule 2)                                                                       | $h \to b$                    | $\max_{d \in D_{hb}} w_E(d)$          |
| 5    | $c \xrightarrow{\textsc{uses}} l$                                                                                            | $c \to l$                    | $2 w(c) w(l) / (w(c) + w(l))$         |
| 6    | $b_1 \xrightarrow{\textsc{runs\_on}} h \xleftarrow{\textsc{runs\_on}} b_2$, $b_1 \ne b_2$                                    | $b_1 \to b_2$, $b_2 \to b_1$ | $\max_h w(h)$                         |
| 7    | $h_1 \to h_2$ (by Rule 3), and every `CONNECTS_TO` path from $h_1$ to $h_2$ crosses device $d$                               | $h_1 \to d$                  | $\max_{h_2} w_E(h_1, h_2)$            |

**Aggregation semantics.** Rules 1–2 combine the topics mediating a dependency by probabilistic union, which treats a failure of each topic as an independent event; adding a mediating topic can then only increase coupling. Rules 3, 4 and 7 lift application-level dependencies to hosts. There the independence assumption fails, because the lifted dependencies share hosted applications and topics, and the union saturates (91–100% of host–host edges reach $\ge 0.95$ on our corpus). We therefore use the worst case: a host is exposed to the most critical dependency it carries. Rule 6 makes co-hosted brokers share the fate of their host; the two opposite edges form a 2-cycle in $G_{\mathrm{an}}$.

Crucially, *analysis consumes $G_{\mathrm{an}}$ while simulation consumes $G_{\mathrm{struct}}$ only* (R3). Simulators that need dependency arcs ($I_M$ and library-chain fault injection) re-derive them from $G_{\mathrm{struct}}$; tests check that the re-derivation agrees with the analysis view arc for arc and weight for weight (§6.1).

### 3.3 Twin services and maturity

<span id="sec:maturity" label="sec:maturity">[sec:maturity]</span>

The twin offers four engineering services: (1) **what-if failure analysis** through four simulators on $G_{\mathrm{struct}}$—cascade reachability ($I^*$), multi-layer composite ($I_{\mathrm{comp}}$), discrete-event SimPy [45] queue-flow delivery loss ($I_{\mathrm{dyn}}$; opt-in extensions in Online Resource 1, §S1) and upstream change ripple ($I_M$); (2) **placement verification**, which re-scores optimiser placements by replica-aware failure simulation; (3) **change gating**, which blocks a build only on newly introduced structural defects and reports impact rankings as advisory information (fidelity results never gate, R6); and (4) **hybrid two-tier verification** (`saag-simulate hybrid-verify`): baseline calibration, calibrated $I_{\mathrm{dyn}}$ screening of all candidate faults, a deterministic shortlist of top-$K$ targets, disagreements and controls, and targeted counterpart probing of the shortlist, with machine-readable caveats.

Table 4 grades the data flow between the model and its counterpart on Kritzinger et al. [16]’s ladder. Before deployment the counterpart is the generated emulation, so the implemented system is a DTP in Grieves and Vickers [7]’s sense; the digital-twin rung refers to a deployed instance (a DTI) and is designed only. M2S and S2M are automated, but an engineer starts each run and acts on its report.

**Table 4** Maturity on the ladder of Kritzinger et al. [16]. Up to the shadow level the counterpart is the generated emulation of §4.1; the twin level requires a deployed system

| Level                                        | Model $\to$ counterpart                                                           | Counterpart $\to$ model                                                                                                                                                 | Status        |     |
|:---------------------------------------------|:----------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------|:----|
| Digital model                                | Model authored or generated; analysis and simulation run on it                    | None                                                                                                                                                                    | built         |     |
| Generated counterpart (DTP)                  | Model compiled automatically into a Docker + DDS deployment and chaos plan (§4.1) | None                                                                                                                                                                    | built         |     |
| Digital shadow (batch, emulated counterpart) | As above                                                                          | Automated trace calibration and fidelity reports, invoked per run (§4.2–§5); batch drift detection implemented but not usable at its declared latency tolerances (§6.2) | built, partly |     |
| Digital twin (deployed instance)             | Engineer-approved decisions pushed to the deployed system                         | Continuous ingestion; topology-drift diffing and repair proposals (§7.2)                                                                                                | designed      |     |

---

← [sec2_background](sec2_background.md) | [Index](../draft.md) | [sec4_transformations](sec4_transformations.md) →
