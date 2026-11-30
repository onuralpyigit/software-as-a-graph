# Requirements, Metamodel and Twin Architecture

Figure <a href="#fig:architecture" data-reference-type="ref" data-reference="fig:architecture">[fig:architecture]</a> shows the twin’s artefacts and transformations around a single architecture model instance. We state the engineering requirements (§<a href="#sec:requirements" data-reference-type="ref" data-reference="sec:requirements">1.1</a>), define the multi-view metamodel and its derivation rules (§<a href="#sec:metamodel" data-reference-type="ref" data-reference="sec:metamodel">1.2</a>), and outline the services and maturity level (§<a href="#sec:services" data-reference-type="ref" data-reference="sec:services">1.3</a>).

![image](../../figures/fig1_architecture.png)

**Fig. 1** Artefacts and transformations of the architectural digital twin prototype. Left lane: artefacts of the generated counterpart, which plays the physical role (dashed borders); right lane: the virtual side. Double border: the single model instance; thick border: engineering services. Solid arrows: generation and data flow; dashed arrow: calibrated parameters overriding the declared ones; dotted arrow: batch, engineer-triggered re-calibration when drift is detected. Calibration and fidelity comparison involve only the queue-flow simulator *I*<sub>*d**y**n*</sub>; one fault vocabulary drives both sides, and hybrid verification probes the counterpart only for shortlisted faults

## Requirements and architectural tensions

We distil seven domain-independent engineering requirements from publish–subscribe dependability challenges  and open challenges in model-driven digital-twin engineering :

-   **R1 (Single source of truth):** every twin artefact is derived from one model instance by defined transformations (§<a href="#sec:metamodel" data-reference-type="ref" data-reference="sec:metamodel">1.2</a>, §<a href="#sec:m2s" data-reference-type="ref" data-reference="sec:m2s">[sec:m2s]</a>).

-   **R2 (Semantic consistency):** all consumers of derived dependencies apply the same rules, checked by executable tests (§<a href="#sec:consistency" data-reference-type="ref" data-reference="sec:consistency">[sec:consistency]</a>).

-   **R3 (Substrate separation):** simulators read raw structural relations only, never derived analysis edges, so simulation cannot restate analysis inputs (§<a href="#sec:metamodel" data-reference-type="ref" data-reference="sec:metamodel">1.2</a>).

-   **R4 (Executable counterpart):** when the real system is unavailable, the model compiles to a runnable middleware deployment under the same faults (§<a href="#sec:m2s" data-reference-type="ref" data-reference="sec:m2s">[sec:m2s]</a>).

-   **R5 (Calibration from telemetry):** pre-deployment guesses are re-estimated from traces, and non-identifiable parameters are disclosed (§<a href="#sec:s2m" data-reference-type="ref" data-reference="sec:s2m">[sec:s2m]</a>).

-   **R6 (Measured fidelity):** simulator–counterpart agreement is measured against declared tolerances and reported as advisory information; it never decides whether a build passes (§<a href="#sec:fidelity" data-reference-type="ref" data-reference="sec:fidelity">[sec:fidelity]</a>).

-   **R7 (Drift detection):** model–system divergence triggers batch re-calibration or an engineer-reviewed model repair (§<a href="#sec:livetwin" data-reference-type="ref" data-reference="sec:livetwin">[sec:livetwin]</a>; topology drift designed only).

These requirements create four tensions. **R1 vs. R3** requires a strict view boundary within one model instance. **R4 vs. R6**: a model-generated counterpart agrees with the model partly by construction, which requires an independence analysis (§<a href="#sec:independence" data-reference-type="ref" data-reference="sec:independence">[sec:independence]</a>). **R5 vs. R6** requires calibration and evaluation traces to be disjoint (§<a href="#sec:protocol" data-reference-type="ref" data-reference="sec:protocol">[sec:protocol]</a>). **R7 depends on R5 and R6**, because drift is a fidelity breach on new data against a calibrated baseline with known noise.

## Multi-view metamodel: one instance, two views

<div class="definition">

An architecture model is a tuple 𝒢 = (*V*, *E*, *τ*<sub>*V*</sub>, *τ*<sub>*E*</sub>, *w*<sub>*V*</sub>, *w*<sub>*E*</sub>) where *τ*<sub>*V*</sub> : *V* → 𝒯<sub>*V*</sub> = {Application, Library, Topic, Broker, Node, NetworkDevice} types the vertices and *E* ⊆ *V* × *V* × 𝒯<sub>*E*</sub> is a set of typed edges, with $\\mathcal{T}\_E = \\mathcal{T}\_s \\cup \\{\\textsc{depends\\\_on}\\}$ and $\\mathcal{T}\_s = \\{\\textsc{publishes\\\_to}, \\textsc{subscribes\\\_to}, \\textsc{routes}, \\textsc{runs\\\_on}, \\textsc{connects\\\_to}, \\textsc{uses}\\}$. Parallel edges between two vertices therefore differ in type (derived edges additionally carry a rule label), and *τ*<sub>*E*</sub>(*u*, *v*, *k*) = *k*. *E* is partitioned into structural edges *E*<sub>*s*</sub> = {*e* : *τ*<sub>*E*</sub>(*e*) ∈ 𝒯<sub>*s*</sub>} and derived edges $E\_d = \\{e : \\tau\_E(e) = \\textsc{depends\\\_on}\\}$. Weights *w*<sub>*V*</sub> : *V* → \[*w*<sub>min</sub>, 1\] and *w*<sub>*E*</sub> : *E* → \[*w*<sub>min</sub>, 1\] use a floor *w*<sub>min</sub> = 0.01, which keeps every weight positive so that the products and harmonic means below are always defined.

</div>

Figure <a href="#fig:metamodel" data-reference-type="ref" data-reference="fig:metamodel">[fig:metamodel]</a> shows the abstract syntax as a class diagram, with the attributes of each vertex type (full list in Online Resource 1, Table S1). Two well-formedness constraints apply. **WF1 (typing)**: every structural edge connects the vertex types shown in Figure <a href="#fig:metamodel" data-reference-type="ref" data-reference="fig:metamodel">[fig:metamodel]</a>. **WF2 (identity)**: every vertex has a non-empty identifier and every edge names both endpoints. Both WF1 and WF2 are enforced at import by `validate_well_formedness`; automated tests check that all 49 committed scenario and network JSON files (40,164 structural edges) satisfy both constraints and that malformed graphs are rejected (§<a href="#sec:consistency" data-reference-type="ref" data-reference="sec:consistency">[sec:consistency]</a>).

![image](../../figures/fig2_metamodel.png)

**Fig. 2** Abstract syntax of the architecture metamodel as a class diagram. Solid boxes: vertex types; dashed boxes: abstract groupings introduced only to state WF1 compactly (*SoftwareComponent* for applications and libraries, *NetworkElement* for nodes and network devices). Open triangles: generalisation; arrows: the six structural relation types of *E*<sub>*s*</sub>, from source type to target type; <span class="smallcaps">connects\_to</span> is undirected. Multiplicities are omitted: every relation is many-to-many. Every vertex and edge also carries a weight in \[*w*<sub>min</sub>, 1\]

Each instance gives rise to two views: the **structural view** *G*<sub>*s**t**r**u**c**t*</sub> = (*V*, *E*<sub>*s*</sub>) and the **analysis view** *G*<sub>*a**n*</sub>(ℓ), the derived edges *E*<sub>*d*</sub> projected onto a layer ℓ ∈ {app, infra, mw, system}. Table <a href="#tab:rules" data-reference-type="ref" data-reference="tab:rules">[tab:rules]</a> states the seven derivation rules as graph patterns; each match of a premise yields one <span class="smallcaps">depends\_on</span> edge from the dependent to its dependency, against the direction of data flow. Rules 1–5 extend the reduced subset of . Rule 7 fires only when the model declares <span class="sans-serif">NetworkDevice</span>s; none of the scenarios in Studies 1–2 does, while our post-Study-2 partition evaluation exercises Rule 7 and switch crashes on `atm_two_tier` (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>).

<div class="tabularx">

@l Y l l@ Rule & Premise & Derived edge & Weight  
& $s \\xrightarrow{U^{\\le 3}} s' \\xrightarrow{\\textsc{sub}} t \\xleftarrow{\\textsc{pub}} p' \\xleftarrow{U^{\\le 3}} p$, *s* ≠ *p* & *s* → *p* & 1 − ∏<sub>*t* ∈ *T*<sub>*s**p*</sub></sub>(1 − *w*(*t*))  
2 & $a \\xrightarrow{\\textsc{pub} \\mid \\textsc{sub}} t \\xleftarrow{\\textsc{routes}} b$ & *a* → *b* & 1 − ∏<sub>*t* ∈ *T*<sub>*a**b*</sub></sub>(1 − *w*(*t*))  
3 & $h\_1 \\xleftarrow{\\textsc{runs\\\_on}} a \\to x \\xrightarrow{\\textsc{runs\\\_on}} h\_2$ (by Rule 1 or 2), *h*<sub>1</sub> ≠ *h*<sub>2</sub> & *h*<sub>1</sub> → *h*<sub>2</sub> & max<sub>*d* ∈ *D*<sub>*h*<sub>1</sub>*h*<sub>2</sub></sub></sub>*w*<sub>*E*</sub>(*d*)  
4 & $h \\xleftarrow{\\textsc{runs\\\_on}} a \\to b$ (by Rule 2) & *h* → *b* & max<sub>*d* ∈ *D*<sub>*h**b*</sub></sub>*w*<sub>*E*</sub>(*d*)  
5 & $c \\xrightarrow{\\textsc{uses}} l$ & *c* → *l* & 2*w*(*c*)*w*(*l*)/(*w*(*c*) + *w*(*l*))  
6 & $b\_1 \\xrightarrow{\\textsc{runs\\\_on}} h \\xleftarrow{\\textsc{runs\\\_on}} b\_2$, *b*<sub>1</sub> ≠ *b*<sub>2</sub> & *b*<sub>1</sub> → *b*<sub>2</sub>, *b*<sub>2</sub> → *b*<sub>1</sub> & max<sub>*h*</sub>*w*(*h*)  
7 & *h*<sub>1</sub> → *h*<sub>2</sub> (by Rule 3), and every <span class="smallcaps">connects\_to</span> path from *h*<sub>1</sub> to *h*<sub>2</sub> crosses device *d* & *h*<sub>1</sub> → *d* & max<sub>*h*<sub>2</sub></sub>*w*<sub>*E*</sub>(*h*<sub>1</sub>, *h*<sub>2</sub>)  

</div>

#### Aggregation semantics.

Rules 1–2 combine the topics mediating a dependency by probabilistic union, which treats a failure of each topic as an independent event; adding a mediating topic can then only increase coupling. Rules 3, 4 and 7 lift application-level dependencies to hosts. There the independence assumption fails, because the lifted dependencies share hosted applications and topics, and the union saturates (91–100% of host–host edges reach  ≥ 0.95 on our corpus). We therefore use the worst case: a host is exposed to the most critical dependency it carries. Rule 6 makes co-hosted brokers share the fate of their host; the two opposite edges form a 2-cycle in *G*<sub>*a**n*</sub>.

Crucially, *analysis consumes *G*<sub>*a**n*</sub> while simulation consumes *G*<sub>*s**t**r**u**c**t*</sub> only* (R3). Simulators that need dependency arcs (*I*<sub>*M*</sub> and library-chain fault injection) re-derive them from *G*<sub>*s**t**r**u**c**t*</sub>; tests check that the re-derivation agrees with the analysis view arc for arc and weight for weight (§<a href="#sec:consistency" data-reference-type="ref" data-reference="sec:consistency">[sec:consistency]</a>).

## Twin services and maturity

<span id="sec:maturity" label="sec:maturity">\[sec:maturity\]</span>

The twin offers four engineering services: (1) **what-if failure analysis** through four simulators on *G*<sub>*s**t**r**u**c**t*</sub>—cascade reachability (*I*<sup>\*</sup>), multi-layer composite (*I*<sub>*c**o**m**p*</sub>), discrete-event SimPy  queue-flow delivery loss (*I*<sub>*d**y**n*</sub>; opt-in extensions in Online Resource 1, §S1) and upstream change ripple (*I*<sub>*M*</sub>); (2) **placement verification**, which re-scores optimiser placements by replica-aware failure simulation; (3) **change gating**, which blocks a build only on newly introduced structural defects and reports impact rankings as advisory information (fidelity results never gate, R6); and (4) **hybrid two-tier verification** (`saag-simulate hybrid-verify`): baseline calibration, calibrated *I*<sub>*d**y**n*</sub> screening of all candidate faults, a deterministic shortlist of top-*K* targets, disagreements and controls, and targeted counterpart probing of the shortlist, with machine-readable caveats.

Table <a href="#tab:maturity" data-reference-type="ref" data-reference="tab:maturity">[tab:maturity]</a> grades the data flow between the model and its counterpart on ’s ladder. Before deployment the counterpart is the generated emulation, so the implemented system is a DTP in ’s sense; the digital-twin rung refers to a deployed instance (a DTI) and is designed only. M2S and S2M are automated, but an engineer starts each run and acts on its report.

<div class="tabularx">

@&gt;p0.2 Y Y l@ Level & Model → counterpart & Counterpart → model & Status  
Digital model & Model authored or generated; analysis and simulation run on it & None & built  
Generated counterpart (DTP) & Model compiled automatically into a Docker + DDS deployment and chaos plan (§<a href="#sec:m2s" data-reference-type="ref" data-reference="sec:m2s">[sec:m2s]</a>) & None & built  
Digital shadow (batch, emulated counterpart) & As above & Automated trace calibration, fidelity reports and noise-calibrated batch drift detection evaluated on held-out runs (§<a href="#sec:s2m" data-reference-type="ref" data-reference="sec:s2m">[sec:s2m]</a>–§<a href="#sec:rq2" data-reference-type="ref" data-reference="sec:rq2">[sec:rq2]</a>); declared latency tolerances fail without baseline noise calibration & built  
Digital twin (deployed instance) & Engineer-approved decisions pushed to the deployed system & Continuous ingestion; topology-drift diffing and repair proposals (§<a href="#sec:livetwin" data-reference-type="ref" data-reference="sec:livetwin">[sec:livetwin]</a>) & designed  

</div>

---

← [sec2_background](sec2_background.md) | [Index](../draft.md) | [sec4_transformations](sec4_transformations.md) →
