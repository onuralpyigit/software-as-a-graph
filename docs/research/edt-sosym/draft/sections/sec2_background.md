## Background and Related Work

### Digital twins and model-driven engineering

Grieves & Vickers [7] distinguish the digital twin *prototype* (DTP, preceding any physical instance) from the *instance* (DTI) and *aggregate* (DTA), while Kritzinger et al. [16] grade model–object data flow from *digital model* (manual) through *digital shadow* (automated observation) to *digital twin* (automated actuation); Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [18] emphasise the need for a physical counterpart and bounded fidelity. We build a pre-deployment DTP whose physical role is played by a generated emulation and apply Kritzinger's ladder only to the data flow with that emulation (§3.3).

Model-driven engineering (MDE) links artefacts through automated transformations [19]. Surveys of MDE for digital twins identify heterogeneous-model consistency, data–model synchronisation, verification, uncertainty and quantified fidelity as persistent gaps [9–12, 20, 21]. Existing engineering efforts target an existing physical asset—such as Feng et al. [22]'s incubator case study, Kirchhof et al. [23]'s MontiArc/UML/P twin synthesis, or TwinOps [24] (AADL/Modelica + DevOps)—whereas we generate the physical stand-in from the architecture model. Unlike bidirectional transformation (BX) theory [25, 26], our M2S generator and S2M estimator are intentionally asymmetric: we state correctness properties for M2S and a tolerance-based consistency relation for S2M (§4) rather than claiming BX laws.

### Architectural analysis, runtime calibration and emulation

Unlike *models@run.time* for online adaptation [27, 28], our twin targets offline pre-deployment verification and batch calibration. Architectural dependability and performance approaches include reliability modelling [29], AADL EMV2 [30], MARTE [31], Palladio [32], and static ROS analysers (ROSDiscover [33], HAROS [34]). Closest in domain, Rathfelder et al. [35] extend Palladio for event-based publish–subscribe performance prediction analytically without generating an executable counterpart. For calibration, Walter et al. [36] extract performance models from logs and CIPM [37] continuously calibrates Palladio from monitoring; because our counterpart is generated from the model, our S2M path must additionally establish parameter identifiability (§4.2) and behavioural independence (§5.2).

On the execution side, Mininet [38] and Containernet [39] emulate topologies on one host, while chaos engineering [40] and Filibuster [41] inject faults into running services. We draw on simulation validation [42, 43] to avoid circular fidelity claims; unlike Bayesian discrepancy modelling [44], we report residual divergence descriptively.

Table 1 summarises scope differences across representative approaches on five capabilities chosen to reflect our contributions (partial marks for SaG record limits discussed in §7.3).

**Table 1.** Scope comparison with representative MDE-for-DT, architectural analysis and emulation/fault-injection work. *Views*: derived model views with checked consistency. *M2S*: generated executable middleware counterpart. *Faults*: unified fault vocabulary. *S2M+Id*: calibration with identifiability limits. *Fidelity*: separates independent from shared-construction agreement. $\bullet$ supported; $\circ$ partial; – not addressed

| Approach | Primary focus | Views | M2S | Faults | S2M+Id | Fidelity |
| --- | --- | --- | --- | --- | --- | --- |
| Kirchhof et al. [23] | MontiArc + UML/P DT information-system synthesis | $\circ$ | – | – | – | – |
| TwinOps [24] | AADL/Modelica + DevOps for CPS twins | $\circ$ | – | – | – | – |
| Eramo et al. [20] | Conceptual MDE + data life-cycle framework | $\circ$ | – | – | $\circ$ | – |
| Lehner et al. [10, 21] | DT platform requirements & MDE mapping study | $\circ$ | – | – | $\circ$ | $\circ$ |
| Palladio events [35] | Performance models of event-based architectures | $\circ$ | – | – | – | – |
| Palladio + CIPM [32, 37] | Continuous calibration of architectural performance models | $\circ$ | – | – | $\circ$<sup>a</sup> | – |
| AADL EMV2 [30] | Architecture-level fault & error modelling | $\circ$ | – | $\circ$ | – | – |
| ROSDiscover / HAROS [33, 34] | Static recovery and checking of ROS architectures | $\circ$ | – | – | – | – |
| Containernet [39] | Container-based network emulation testbed | – | $\bullet$ | – | – | – |
| Filibuster [41] | Service-level fault injection in microservices | – | – | $\circ$ | – | – |
| **This work (SaG )** | **Pre-deployment architectural DTP for pub–sub middleware** | $\bullet$ | $\bullet$ | $\circ$<sup>b</sup> | $\bullet$ | $\circ$<sup>c</sup> |

*<sup>a</sup>Calibrates from monitoring without stating identifiability limits. <sup>b</sup>Unsupported faults (buffer leaks, redelivery storms, host-level omissions) are logged as caveats. <sup>c</sup>Single-host emulation plus one small independent DDS pipeline, not a multi-host production deployment.*
