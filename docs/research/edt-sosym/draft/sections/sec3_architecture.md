## 3. Requirements, Metamodel and Twin Architecture

Figure 1 summarises the twin's artefacts and bidirectional transformations around a single architecture model instance, which is the central artefact of our approach. Below, we distil the engineering requirements (§3.1), formalise the multi-view metamodel (§3.2), outline the twin services and state the maturity level (§3.3).

```mermaid
flowchart TD
    M["Architecture model instance G<br/>(scenario JSON, metamodel of §3.2)"]
    PLAN["Deployment plan<br/>hosts, QoS, policies"]
    FAULTS["Fault specs<br/>one vocabulary"]
    GS["Structural view G_struct<br/>raw relations"]
    GA["Analysis view G_an(l)<br/>derived depends_on"]
    TB["Executable counterpart<br/>Docker + Cyclone DDS"]
    CAL["Calibrated profile"]
    SIM["Simulators<br/>I*, I_comp, I_dyn, I_M"]
    SVC["Twin services<br/>what-if, placement, gating, hybrid verification"]
    TEL["Telemetry<br/>OTel-shaped traces"]
    FID["Fidelity report<br/>steady state, fault response, DDS status"]

    M -->|M2S| PLAN
    M -->|import| GS
    M -->|"derive (7 rules)"| GA
    PLAN -->|compose| TB
    FAULTS --> TB
    FAULTS --> SIM
    GS --> SIM
    GA --> SVC
    SIM --> SVC
    TB --> TEL
    TEL -->|S2M| CAL
    CAL -.->|I_dyn| SIM
    TEL --> FID
    SIM -->|I_dyn| FID
```

**Figure 1:** Artefacts and transformations of the architectural digital twin. The single model instance drives the executable counterpart (playing the physical role), the analysis and structural views, and the engineering services (including closed-batch hybrid verification). Calibration and fidelity comparison apply to $I_{\mathrm{dyn}}$; one fault vocabulary drives both simulation and the counterpart.

### 3.1 Requirements and architectural tensions

This work arose from an industrial ATM publish–subscribe programme whose 112-requirement baseline for pre-deployment verification covered model extraction, scenario generation, field telemetry, analytical preparation, the node–relationship core model and verification. We distilled that baseline into seven domain-independent MDE requirements:
- **R1 (Single source of truth):** every twin artefact is derived from a single model instance via defined transformations (§3.2, §4.1).
- **R2 (Semantic consistency):** all dependency consumers apply identical rules, verified mechanically in CI (§6.1).
- **R3 (Substrate separation):** simulators read raw structural relations only—never derived analysis edges—so tautological scoring is avoided (§3.2).
- **R4 (Executable counterpart):** when the real system is unavailable, the model compiles down to a runnable middleware deployment under the same faults (§4.1).
- **R5 (Calibration from telemetry):** pre-deployment guesses are re-estimated from traces while disclosing non-identifiable parameters (§4.2).
- **R6 (Measured fidelity):** simulator–counterpart agreement is measured against declared tolerances and reported without gating builds (§5).
- **R7 (Drift detection):** model–system divergence triggers batch re-calibration or engineer-reviewed model repair (§7.2; topology drift designed).

R1 through R7 together create four architectural tensions that shape our design. **R1 vs. R3** requires a strict view boundary within a single model instance. **R4 vs. R6** means that a model-generated counterpart guarantees partial agreement by construction, requiring an explicit independence analysis (§5.2). **R5 vs. R6** requires calibration and evaluation traces to be strictly disjoint (§5.3). **R7 depends on R5 and R6**, as drift is a fidelity breach on new data against a calibrated baseline with known noise.

### 3.2 Multi-view metamodel: one instance, two views

> **Definition 1 (Architecture model).** An architecture model is a typed, weighted, directed multigraph $\mathcal{G} = (V, E, \tau_V, \tau_E, w_V, w_E)$ with weights $w_V, w_E \in [0.01, 1]$, vertex types
> $$\tau_V : V \to \{\textsf{Application}, \textsf{Library}, \textsf{Topic}, \textsf{Broker}, \textsf{Node}, \textsf{NetworkDevice}\},$$
> and edges $E = E_s \cup E_d$ partitioned into derived edges $\tau_E(E_d) = \{\texttt{depends\_on}\}$ and structural relations
> $$\tau_E(E_s) \subseteq \{\texttt{publishes\_to}, \texttt{subscribes\_to}, \texttt{routes}, \texttt{runs\_on}, \texttt{connects\_to}, \texttt{uses}\}.$$
> Topics carry QoS contracts (reliability, durability, history depth, deadline, priority, payload size, rate); hosts carry capacities; undirected `connects_to` edges (modelled as symmetric pairs) carry link capacity and latency (full abstract-syntax table in [SUPPLEMENT.md](../../SUPPLEMENT.md) Table S1).

Each instance gives rise to two views: the **structural view** $G_{\mathrm{struct}} = (V, E_s)$ and the **analysis view** $G_{\mathrm{an}}(\ell)$, which holds `depends_on` edges derived by seven rules (extending the reduced subset of Yigit and Buzluca, 2025) and projected by layer $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$. The rules are: (1) a subscriber depends on the publishers of the topics it subscribes to, including via library chains; (2) an application depends on the broker routing its topics; (3) a subscriber's host depends on the publisher's host (Rule 1 lifted); (4) an application's host depends on the routing broker's host (Rule 2 lifted); (5) an application depends on the libraries it uses; (6) brokers on the same host share fate; and (7) a host depends on the network devices separating it from a host it depends on.

When multiple topics $T_{uv}$ mediate a dependency $(u,v)$ under Rules 1–2, weights are aggregated via probabilistic union. When application dependencies lift to hosting nodes $(h_1,h_2)$ under Rules 3–4, weights are aggregated via worst-case lift over resident pairs $R(h_1,h_2)$:
$$w_E(u, v) = 1 - \prod_{t \in T_{uv}} \bigl(1 - w(t)\bigr), \qquad w_E(h_1, h_2) = \max_{(a,b) \in R(h_1, h_2)} w_E(a, b).$$
Crucially, *analysis consumes $G_{\mathrm{an}}$ while simulation consumes $G_{\mathrm{struct}}$ only* (R3). Simulators requiring dependency arcs ($I_M$ and library-chain fault injection) re-derive them independently from $G_{\mathrm{struct}}$, protected against drift by CI invariants (§6.1).

### 3.3 Twin services and maturity positioning

The twin offers four engineering services, each assessed independently of the proposal generator: (1) **what-if failure analysis** via four simulators on $G_{\mathrm{struct}}$ (Yigit and Buzluca, 2026b)—cascade reachability ($I^*$), multi-layer composite ($I_{\mathrm{comp}}$), discrete-event SimPy queue-flow delivery loss ($I_{\mathrm{dyn}}$, Team SimPy, 2023; opt-in link-queue, SLA-degradation and LHS/Sobol uncertainty extensions in Supplement §S1) and upstream change ripple ($I_M$); (2) **placement verification**, re-scoring exact-optimiser placements on held-out replica-aware failure simulation above a measured noise bar; (3) **change gating**, which blocks only on *newly introduced* structural defects while leaving impact rankings advisory; and (4) **hybrid two-tiered verification** (`saag-simulate hybrid-verify`), chaining baseline calibration (Step 0), calibrated Tier-1 $I_{\mathrm{dyn}}$ screening with order-$k$ references (Step 1), deterministic shortlisting of top-$K$ targets, disagreements and controls (Step 2), and targeted Tier-2 counterpart probing (Step 3) with machine-readable caveats and ISO/IEC 25019 health summaries.

Table 2 adapts Kritzinger et al. (2018) with an additional rung for a *generated counterpart*. Present tense applies to built capabilities; designed live-twin capabilities appear in requirements voice in §7.2. M2S and S2M are automated, but an engineer still closes the loop on each run and the counterpart is an emulation, satisfying Wright and Davidson (2020) strictly for *middleware, timing and transport behaviour under declared application behaviour*.

**Table 2:** Maturity of the architectural twin on the ladder of Kritzinger et al. (2018). "Counterpart" is the emulated system (§4.1) or, at the twin level, a deployed system.

| Level | Model → counterpart | Counterpart → model | Status |
|---|---|---|---|
| Digital model | Model authored/extracted; analysis and simulation run on it. | None. | built |
| Generated counterpart | Model compiled automatically into Docker + DDS deployment and chaos plan (§4.1). | None. | built |
| Digital shadow (batch) | As above. | Automated trace calibration and fidelity reports (§§4.2–5) via standalone or `hybrid-verify` runs; batch drift detection, EMA re-calibration and residual feedback assessed on perturbed Docker counterparts (§6). Invoked per run by an engineer. | built |
| Digital twin | Engineer-approved decisions pushed to the deployed system. | Continuous ingestion; topology-drift graph diffing and repair proposals (§7.2). | designed |

---

← [§2 Background and Related Work](sec2_background.md) | [Index](../draft.md) | [§4 Bidirectional Transformations](sec4_transformations.md) →
