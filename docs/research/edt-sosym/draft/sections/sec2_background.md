## 2. Background and Related Work

### 2.1 Digital twins: maturity and model-driven engineering

Grieves and Vickers (2017) framed the digital twin as a virtual representation linked to a physical asset across its life cycle to expose emergent behaviour before deployment (Tao et al., 2019), while Jones et al. (2020) identified *fidelity* as a primary open gap. Two frameworks govern our scope. Kritzinger et al. (2018) separate *digital models* (manual both ways), *digital shadows* (automatic physical-to-virtual) and *digital twins* (automatic both ways); Wright and Davidson (2020) insist that a twin requires an existing physical counterpart. We adopt Kritzinger's ladder (§3.3) and address Wright and Davidson before deployment by generating an *executable real-middleware emulation* while explicitly bounding what it can prove (§5). ISO 23247-1 defines analogous manufacturing twin requirements (ISO, 2021).

Model-driven engineering treats models as primary artefacts linked by automated transformations (Schmidt, 2006). Bordeleau et al. (2020) and Eramo et al. (2022) highlight heterogeneous model management and bidirectional data-model synchronisation, while Lehner et al. (2022) document verification gaps in industrial twin platforms. Recent surveys reinforce these deficits: Dalibor et al. (2022) (356 studies) found scarce systematic methods and evaluations, Lehner et al. (2025) mapped MDE for digital twins in *Software and Systems Modeling* and highlighted unaddressed fidelity quantification and round-trip synchronisation, and Michael et al. (2025) emphasised traceability, uncertainty and consistency as grand challenges. Whereas Kirchhof et al. (2020) synthesise a twin's *information system* (MontiArc + UML/P) and TwinOps (Hugues et al., 2020) integrates AADL/Modelica with DevOps assuming an existing physical asset, we generate the twin's *physical stand-in* directly from the architecture model via auditable M2S/S2M transformations.

### 2.2 Runtime models, architectural analysis and emulation

*Models@run.time* maintains a causally connected self-representation for online adaptation (Blair et al., 2009; Bencomo et al., 2019), whereas our twin targets offline pre-deployment verification and batch calibration. Dependability and performance models—reliability modelling (Goseva-Popstojanova and Trivedi, 2001), AADL Error-Model Annex (Delange and Feiler, 2014), Palladio (Becker et al., 2009) and static ROS recovery in ROSDiscover (Timperley et al., 2022)—provide analytical models without generating a fault-driven middleware counterpart. Closest on calibration, Walter et al. (2017) extract performance models from logs and CIPM (Mazkatli et al., 2025) continuously calibrates Palladio models with parametric dependencies from live monitoring. Because our counterpart is synthesised from the architecture model itself, our S2M path must additionally establish *parameter identifiability* (§4.2) and isolate independent middleware evidence (§5.2).

On the execution side, Mininet (Lantz et al., 2010) and Containernet (Peuster et al., 2016) emulate distributed topologies on one machine, while chaos engineering (Basiri et al., 2016) and Filibuster (Meiklejohn et al., 2021) inject faults into running services. We couple model-generated container emulation with a unified fault vocabulary so the emulator acts as an observed reference for simulation. Following simulation-validation theory (Sargent, 2013; Kleijnen, 2015) and computer-model calibration (Kennedy and O'Hagan, 2001), we transfer non-circular validation and discrepancy disclosure into an independence table and pre-registered studies (§5).

### 2.3 Positioning against related work

Table 1 positions our method against nine representative approaches. Existing MDE-for-DT frameworks lack executable middleware counterpart generation and non-circular fidelity bounds; architectural dependability/performance tools lack unified fault-driven middleware synthesis and identifiability disclosure; and emulation/chaos tools lack a multi-view metamodel, S2M calibration and pre-registered validation.

**Table 1:** Comparison with representative MDE-for-DT, architectural analysis, and emulation/fault-injection works. Columns: *Views* (multi-view semantic consistency), *M2S* (model-generated executable middleware counterpart), *Faults* (unified fault vocabulary), *S2M+Id* (calibration with identifiability analysis), *Fidelity* (independence-bounded, pre-registered validation). Symbols: ● supported; ○ partial/conceptual; — not addressed.

| Approach | Primary modelling / engineering focus | Views | M2S | Faults | S2M+Id | Fidelity |
|---|---|---|---|---|---|---|
| Kirchhof et al. (2020) | MontiArc + UML/P DT info-system synthesis | ○ | — | — | — | — |
| TwinOps (Hugues et al., 2020) | AADL/Modelica + DevOps for CPS twins | ○ | — | — | — | — |
| Eramo et al. (2022) | Conceptual MDE + data life-cycle framework | ○ | — | — | ○ | — |
| Lehner et al. (2022, 2025) | DT platform requirements & MDE mapping study | ○ | — | — | ○ | ○ |
| Palladio + CIPM (Becker et al., 2009; Mazkatli et al., 2025) | Continuous calibration of architectural perf. models | ○ | — | — | ○\* | — |
| AADL EMV2 (Delange & Feiler, 2014) | Architecture-level fault & error modelling | ○ | — | ○ | — | — |
| ROSDiscover (Timperley et al., 2022) | Static recovery of ROS runtime misconfigurations | — | — | — | — | — |
| Containernet (Peuster et al., 2016) | Container-based network emulation testbed | — | ● | — | — | — |
| Filibuster (Meiklejohn et al., 2021) | Service-level fault injection in microservices | — | — | ○ | — | — |
| **This work (SaG)** | **Architectural DT for pub–sub middleware** | **●** | **●** | **●** | **●** | **●** |

*\*CIPM incrementally calibrates parametric performance models from live monitoring data but does not formalise parameter-identifiability limits or validate against a model-generated middleware counterpart.*

---

← [§1 Introduction](sec1_introduction.md) | [Index](../draft.md) | [§3 Requirements, Metamodel and Twin Architecture](sec3_architecture.md) →
