## 2. Background and Related Work

### 2.1 Digital twins: maturity and model-driven engineering

Grieves and Vickers [7] defined the digital twin as a virtual representation of a physical asset throughout its life cycle, aiming to expose emergent behaviour before deployment [8]. Jones et al. [17] identified *fidelity* as the key outstanding issue. We work within two frameworks. Kritzinger et al. [15] categorise *digital models* (both ways manual), *digital shadows* (automatic physical-to-virtual) and *digital twins* (automatic both ways). Wright and Davidson [13] argue that a digital twin must have a physical counterpart to be a twin. We adopt Kritzinger's ladder (§3.3) and, in relation to Wright and Davidson, generate an *executable real-middleware emulation* prior to deployment while being clear about what it can and cannot prove (§5). ISO 23247-1 contains the equivalent requirements for manufacturing twins [18].

Model-driven engineering treats the model as the primary artefact, with models linked through automated transformations [19]. Bordeleau et al. [11] and Eramo et al. [20] note the difficulty of managing heterogeneous models and the lack of bidirectional data–model synchronisation. Lehner et al. [21] report verification gaps in industrial twin platforms. Surveys more generally confirm these issues: Dalibor et al. [9] (356 studies) found very few systematic methods and evaluations; Lehner et al. [10] mapped MDE for digital twins in *Software and Systems Modeling* and identified the lack of methods for quantifying fidelity and round-trip synchronisation as key issues; and Michael et al. [12] identify traceability, uncertainty and consistency as grand challenges. Kirchhof et al. [22] synthesise the twin's *information system* (MontiArc + UML/P), and TwinOps [23] combines AADL/Modelica with DevOps assuming an existing physical asset. We take a different approach and generate the twin's *physical stand-in* directly from the architecture model via auditable M2S/S2M transformations.

### 2.2 Runtime models, architectural analysis and emulation

*Models@run.time* maintains a causally connected self-representation for online adaptation [24, 25], whereas our twin is used for offline pre-deployment verification and batch calibration. Dependability and performance models—including reliability modelling [26], the AADL Error-Model Annex [27], Palladio [28] and static ROS recovery in ROSDiscover [29]—provide analytical models but do not generate a fault-driven middleware counterpart. For calibration, Walter et al. [30] is closest, as they extract performance models from logs, and CIPM [31] continuously calibrates Palladio models with parametric dependencies derived from live monitoring. Because our counterpart is derived from the architecture model itself, our S2M path must establish *parameter identifiability* (§4.2) and isolate independent middleware evidence (§5.2).

On the execution side, Mininet [32] and Containernet [33] emulate distributed topologies on a single machine, while chaos engineering [34] and Filibuster [35] inject faults into running services. We combine model-generated container emulation with a common fault vocabulary so the emulator can act as an observed reference for simulation. We apply simulation-validation theory [36, 37] and computer-model calibration [38] to transfer non-circular validation and discrepancy disclosure into an independence table and pre-registered studies (§5).

### 2.3 Positioning against related work

Table 1 places our method in context against nine representative approaches. Existing MDE-for-DT frameworks do not produce an executable middleware counterpart or provide non-circular fidelity bounds. Architectural dependability and performance tools do not offer unified fault-driven middleware synthesis or identifiability disclosure. Emulation and chaos tools do not provide a multi-view metamodel, S2M calibration or pre-registered validation.

**Table 1:** Comparison with representative MDE-for-DT, architectural analysis and emulation/fault-injection work. Columns: *Views* (multi-view semantic consistency), *M2S* (model-generated executable middleware counterpart), *Faults* (unified fault vocabulary), *S2M+Id* (calibration with identifiability analysis), *Fidelity* (independence-bounded, pre-registered validation). Symbols: ● supported; ○ partial/conceptual; — not addressed.

| Approach | Primary modelling / engineering focus | Views | M2S | Faults | S2M+Id | Fidelity |
|---|---|---|---|---|---|---|
| Kirchhof et al. [22] | MontiArc + UML/P DT info-system synthesis | ○ | — | — | — | — |
| TwinOps [23] | AADL/Modelica + DevOps for CPS twins | ○ | — | — | — | — |
| Eramo et al. [20] | Conceptual MDE + data life-cycle framework | ○ | — | — | ○ | — |
| Lehner et al. [21, 10] | DT platform requirements & MDE mapping study | ○ | — | — | ○ | ○ |
| Palladio + CIPM [28, 31] | Continuous calibration of architectural perf. models | ○ | — | — | ○<sup>a</sup> | — |
| AADL EMV2 [27] | Architecture-level fault & error modelling | ○ | — | ○ | — | — |
| ROSDiscover [29] | Static recovery of ROS runtime misconfigurations | — | — | — | — | — |
| Containernet [33] | Container-based network emulation testbed | — | ● | — | — | — |
| Filibuster [35] | Service-level fault injection in microservices | — | — | ○ | — | — |
| **This work (SaG)** | **Architectural DT for pub–sub middleware** | **●** | **●** | **●** | **●** | **●** |

*<sup>a</sup>CIPM incrementally calibrates parametric performance models from live monitoring data without formalising parameter-identifiability limits or validating against a model-generated middleware counterpart.*

---

← [§1 Introduction](sec1_introduction.md) | [Index](../draft.md) | [§3 Requirements, Metamodel and Twin Architecture](sec3_architecture.md) →
