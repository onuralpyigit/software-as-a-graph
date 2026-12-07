## Requirements, Metamodel and Twin Architecture

Figure 1 shows the artefacts and transformations around one architecture model instance.

![Figure 1](../../figures/fig1_architecture.png)

**Figure 1.** Artefacts and transformations of the architectural digital twin prototype. Left lane: generated counterpart playing the physical role (dashed borders); right lane: virtual side. Double border: single model instance; thick border: engineering services. Calibration and fidelity comparison involve only $I_{\mathrm{dyn}}$; one fault vocabulary drives both sides, and hybrid verification probes only shortlisted faults

### Requirements and architectural tensions

From publish–subscribe dependability [5, 35] and MDE-for-DT challenges [10–12], we distil seven requirements: **R1 (Single source of truth)**—all artefacts derive from one model instance (§3.2, §4.1); **R2 (Semantic consistency)**—derived-dependency consumers share identical rules checked by tests (§6.1); **R3 (Substrate separation)**—simulators read raw structural edges only, never derived analysis edges; **R4 (Executable counterpart)**—the model compiles to a runnable middleware deployment under the same faults (§4.1); **R5 (Calibration)**—parameters are re-estimated from traces and non-identifiable ones disclosed (§4.2); **R6 (Measured fidelity)**—agreement is measured against declared tolerances and reported as advisory only (§5); and **R7 (Drift detection)**—divergence triggers batch re-calibration or engineer-reviewed repair (§7.2). These induce four tensions: R1 vs. R3 demands a strict view boundary; R4 vs. R6 requires an independence analysis (§5.2); R5 vs. R6 requires disjoint calibration and evaluation traces (§5.3); and R7 presupposes R5 and R6 because drift is a fidelity breach above known baseline noise.

### Multi-view metamodel: one instance, two views

> **Definition 1 (Architecture model).** An architecture model is a tuple $\mathcal{G} = (V, E, \tau_V, \tau_E, w_V, w_E)$ where $\tau_V : V \to \{\mathsf{Application}, \mathsf{Library}, \mathsf{Topic}, \mathsf{Broker}, \mathsf{Node}, \mathsf{NetworkDevice}\}$ types vertices and $E \subseteq V \times V \times \mathcal{T}_E$ is a set of typed edges partitioned into structural edges $E_s$ (types `publishes_to`, `subscribes_to`, `routes`, `runs_on`, `connects_to` and `uses`) and derived edges $E_d$ (`depends_on`, carrying a rule label). Weights $w_V, w_E \in [w_{\min}, 1]$ use $w_{\min} = 0.01$ so products and harmonic means stay well defined.

Figure 2 shows the abstract syntax (full attribute list in Online Resource 1, Table S1). Import-time validation (`validate_well_formedness`) enforces **WF1** (every structural edge connects the typed endpoints of Figure 2) and **WF2** (non-empty vertex IDs and valid edge endpoints), checked across all 49 committed JSON files (40,164 structural edges, §6.1).

![Figure 2](../../figures/fig2_metamodel.png)

**Figure 2.** Abstract syntax of the architecture metamodel. Solid boxes: concrete vertex types; dashed boxes: abstract groupings for WF1; arrows: the six structural edge types of $E_s$ (all many-to-many; `connects_to` is undirected). Every vertex and edge carries a weight in $[w_{\min}, 1]$

One instance yields two views: the **structural view** $G_{\mathrm{struct}} = (V, E_s)$ and the **analysis view** $G_{\mathrm{an}}(\ell)$ projecting derived `depends_on` edges onto layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$ via seven rules (Table 2; Rules 1–5 extend Yigit & Buzluca [17]; Rule 7 is exercised on `atm_two_tier`, §6.3). Rules 1–2 combine mediating topics by probabilistic union (treating topics as independent), whereas host-lifted Rules 3, 4 and 7 take the maximum because shared apps/topics saturate unions (91–100% reach $\ge 0.95$); Rule 6 creates a 2-cycle between co-hosted brokers. By R3, analysis consumes $G_{\mathrm{an}}$ while simulators read $G_{\mathrm{struct}}$ only (re-deriving dependencies where needed, checked arc-for-arc by parity tests, §6.1).

**Table 2.** The seven `depends_on` derivation rules as graph patterns. $\xrightarrow{U^{\le 3}}$ is a chain of at most three `uses` edges; $T_{uv}$ is the set of topics mediating $(u,v)$; $D_{xy}$ is the set of lower-level dependencies carried by a lifted edge

| Rule | Premise | Derived edge | Weight |
| --- | --- | --- | --- |
| 1 | $s \xrightarrow{U^{\le 3}} s' \xrightarrow{\text{SUB}} t \xleftarrow{\text{PUB}} p' \xleftarrow{U^{\le 3}} p$, $s \ne p$ | $s \to p$ | $1 - \prod_{t \in T_{sp}} (1 - w(t))$ |
| 2 | $a \xrightarrow{\text{PUB} \mid \text{SUB}} t \xleftarrow{\text{ROUTES}} b$ | $a \to b$ | $1 - \prod_{t \in T_{ab}} (1 - w(t))$ |
| 3 | $h_1 \xleftarrow{\text{RUNS\_ON}} a \to x \xrightarrow{\text{RUNS\_ON}} h_2$ (by Rule 1 or 2), $h_1 \ne h_2$ | $h_1 \to h_2$ | $\max_{d \in D_{h_1 h_2}} w_E(d)$ |
| 4 | $h \xleftarrow{\text{RUNS\_ON}} a \to b$ (by Rule 2) | $h \to b$ | $\max_{d \in D_{hb}} w_E(d)$ |
| 5 | $c \xrightarrow{\text{USES}} l$ | $c \to l$ | $2 w(c) w(l) / (w(c) + w(l))$ |
| 6 | $b_1 \xrightarrow{\text{RUNS\_ON}} h \xleftarrow{\text{RUNS\_ON}} b_2$, $b_1 \ne b_2$ | $b_1 \to b_2$, $b_2 \to b_1$ | $\max_h w(h)$ |
| 7 | $h_1 \to h_2$ (by Rule 3), and every `connects_to` path from $h_1$ to $h_2$ crosses device $d$ | $h_1 \to d$ | $\max_{h_2} w_E(h_1, h_2)$ |

### Twin services and maturity

The twin provides four services: (1) **what-if failure analysis** via four simulators on $G_{\mathrm{struct}}$—cascade reachability ($I^*$), multi-layer composite ($I_{\mathrm{comp}}$), discrete-event SimPy [45] queue-flow delivery loss ($I_{\mathrm{dyn}}$; extensions in Online Resource 1, §S1) and change ripple ($I_M$)—always reported alongside closed-form structural references (**R** for publisher crashes and **$R_{\mathrm{infra}}$** for infrastructure crashes, §5.3) so dynamic effects are separated from static plan structure; (2) **placement verification** by replica-aware simulation; (3) **change gating**, blocking builds only on new structural defects while reporting rankings and fidelity as advisory (R6); and (4) **hybrid two-tier verification** (`hybrid-verify`), which calibrates $I_{\mathrm{dyn}}$, screens all candidate faults, shortlists top-$K$/disagreement/control targets, and probes only the shortlist on the counterpart with machine-readable caveats. Table 3 grades maturity on Kritzinger et al. [16]'s ladder against the generated emulation; M2S and S2M are automated, but an engineer triggers runs and acts on reports.

**Table 3.** Maturity on Kritzinger et al. [16]'s ladder. Up to the shadow level the counterpart is the generated emulation (§4.1); the twin level requires a deployed system

| Level | Model $\to$ counterpart | Counterpart $\to$ model | Status |
| --- | --- | --- | --- |
| Digital model | Analysis and simulation on $\mathcal{G}$ | None | built |
| Generated counterpart (DTP) | Compiled into Docker + DDS deployment and chaos plan (§4.1) | None | built |
| Digital shadow (batch, emulated) | As above | Calibration, fidelity reports and baseline-calibrated batch drift (§4.2–§6.2) | built |
| Digital twin (deployed DTI) | Engineer-approved actuation pushed to deployment | Continuous ingestion; topology-drift diff and repair proposals (§7.2) | designed |
