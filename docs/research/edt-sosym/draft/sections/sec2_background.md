## 2. Background and Related Work

### 2.1 Digital twins: maturity and model-driven engineering

Grieves and Vickers (2017) defined the digital twin as a virtual representation of a physical asset throughout its life cycle, aiming to expose emergent behaviour before deployment (Tao et al., 2019). Jones et al. (2020) identified *fidelity* as the key outstanding issue. We work within two frameworks. Kritzinger et al. (2018) categorise *digital models* (both ways manual), *digital shadows* (automatic physical-to-virtual) and *digital twins* (automatic both ways). Wright and Davidson (2020) argue that a digital twin must have a physical counterpart to be a twin. We adopt Kritzinger's ladder (§3.3) and, in relation to Wright and Davidson, generate an *executable real-middleware emulation* prior to deployment while being clear about what it can and cannot prove (§5). ISO 23247-1 contains the equivalent requirements for manufacturing twins (ISO, 2021).

Model-driven engineering treats the model as the primary artefact, with models linked through automated transformations (Schmidt, 2006). Bordeleau et al. (2020) and Eramo et al. (2022) note the difficulty of managing heterogeneous models and the lack of bidirectional data–model synchronisation. Lehner et al. (2022) report verification gaps in industrial twin platforms. Surveys more generally confirm these issues: Dalibor et al. (2022) (356 studies) found very few systematic methods and evaluations; Lehner et al. (2025) mapped MDE for digital twins in *Software and Systems Modeling* and identified the lack of methods for quantifying fidelity and round-trip synchronisation as key issues; and Michael et al. (2025) identify traceability, uncertainty and consistency as grand challenges. Kirchhof et al. (2020) synthesise the twin's *information system* (MontiArc + UML/P), and TwinOps (Hugues et al., 2020) combines AADL/Modelica with DevOps assuming an existing physical asset. We take a different approach and generate the twin's *physical stand-in* directly from the architecture model via auditable M2S/S2M transformations.

### 2.2 Runtime models, architectural analysis and emulation

*Models@run.time* maintains a causally connected self-representation for online adaptation (Blair et al., 2009; Bencomo et al., 2019), whereas our twin is used for offline pre-deployment verification and batch calibration. Dependability and performance models—including reliability modelling (Goseva-Popstojanova and Trivedi, 2001), the AADL Error-Model Annex (Delange and Feiler, 2014), Palladio (Becker et al., 2009) and static ROS recovery in ROSDiscover (Timperley et al., 2022)—provide analytical models but do not generate a fault-driven middleware counterpart. For calibration, Walter et al. (2017) is closest, as they extract performance models from logs, and CIPM (Mazkatli et al., 2025) continuously calibrates Palladio models with parametric dependencies derived from live monitoring. Because our counterpart is derived from the architecture model itself, our S2M path must establish *parameter identifiability* (§4.2) and isolate independent middleware evidence (§5.2).

On the execution side, Mininet (Lantz et al., 2010) and Containernet (Peuster et al., 2016) emulate distributed topologies on a single machine, while chaos engineering (Basiri et al., 2016) and Filibuster (Meiklejohn et al., 2021) inject faults into running services. We combine model-generated container emulation with a common fault vocabulary so the emulator can act as an observed reference for simulation. We apply simulation-validation theory (Sargent, 2013; Kleijnen, 2015) and computer-model calibration (Kennedy and O'Hagan, 2001) to transfer non-circular validation and discrepancy disclosure into an independence table and pre-registered studies (§5).

### 2.3 Positioning against related work

Table 1 places our method in context against nine representative approaches. Existing MDE-for-DT frameworks do not produce an executable middleware counterpart or provide non-circular fidelity bounds. Architectural dependability and performance tools do not offer unified fault-driven middleware synthesis or identifiability disclosure. Emulation and chaos tools do not provide a multi-view metamodel, S2M calibration or pre-registered validation.

**Table 1:** Comparison with representative MDE-for-DT, architectural analysis and emulation/fault-injection work. Columns: *Views* (multi-view semantic consistency), *M2S* (model-generated executable middleware counterpart), *Faults* (unified fault vocabulary), *S2M+Id* (calibration with identifiability analysis), *Fidelity* (independence-bounded, pre-registered validation). Symbols: ● supported; ○ partial/conceptual; — not addressed.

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

*\*CIPM incrementally calibrates parametric performance models from live monitoring data without formalising parameter-identifiability limits or validating against a model-generated middleware counterpart.*

---

← [§1 Introduction](sec1_introduction.md) | [Index](../draft.md) | [§3 Requirements, Metamodel and Twin Architecture](sec3_architecture.md) →
