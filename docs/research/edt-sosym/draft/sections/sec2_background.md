## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] distinguish the digital twin *prototype* (DTP, preceding any physical instance) from the deployed *instance* (DTI) and *aggregate* (DTA). Kritzinger et al. [16] grade integration by data-flow automation—from *digital model* (manual) through *digital shadow* (automated observation) to *digital twin* (automated actuation)—while Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [18] emphasise a distinct counterpart and explicitly bounded fidelity.

Model-driven engineering (MDE) connects artefacts via metamodels and transformations [19]. MDE-for-DT surveys identify persistent open challenges: multi-view consistency, precise synchronisation, uncertainty and quantified fidelity [9–12, 20, 21]. Existing MDE-for-DT frameworks typically bind to deployed cyber-physical assets—e.g., MontiArc/UML/P synthesis [22, 23], TwinOps [24], the incubator reference study [25] and DarTwin [26]—alongside co-simulation [27] and uncertainty-wise CPS testing [28].

In our pre-deployment setting, no physical instance exists yet, so MDE must generate both virtual views and an executable middleware counterpart. Unlike bidirectional transformation (BX) lenses [29, 30], our M2S generator and S2M calibrator are intentionally asymmetric: M2S compiles $\mathcal{G}$ one-way into containers and chaos actions without inverting traces into topology rewrites, while S2M estimates simulator parameters under a tolerance-based consistency relation (§4).

### Architectural dependability, DDS/ROS 2 timing and calibration

Unlike *models@run.time* for online self-adaptation [31, 32], our twin targets offline pre-deployment verification and batch calibration. Architectural dependability and performance modelling spans reliability analysis [33], AADL EMV2 [34], UML MARTE [35], Palladio [36] and static ROS extractors such as ROSDiscover [37] and HAROS [38]. Closest in domain, Rathfelder et al. [39] extend Palladio for event-based pub–sub performance prediction without compiling a middleware counterpart or validating live DDS faults.

Real-time studies of ROS 2 and OMG DDS [1, 2] show that end-to-end latency is shaped by executor scheduling, WaitSet polling, serialisation and transport overhead—from QoS and multi-node latency benchmarks [40, 41] to analytical response-time and cause–effect bounds [42, 43]. Rather than worst-case bounds for fixed chains, our queue-flow simulator ($I_{\mathrm{dyn}}$) models system-wide delivery loss, fault cascades and median/tail latency across pub–sub topologies, while our evaluation quantifies where DDS/OS transport floors, SPDP rediscovery and RTPS retransmission diverge (§6.3).

For calibration, Walter et al. [44] extract performance models from logs and CIPM [45] continuously calibrates Palladio models from production traces. Because our counterpart is model-generated, S2M additionally states identifiability limits (§4.2) and guards against circular fidelity claims (§5.1).

### Emulation, fault injection and simulation validation

Container and network testbeds such as Mininet [46] and Containernet [47] emulate topologies on one host, while chaos engineering [48] and Filibuster [49] inject faults into deployed services. Our M2S stage compiles a typed architecture graph and unified fault vocabulary directly into Docker + Cyclone DDS containers and timed chaos actions. Drawing on simulation V&V [50, 51], we separate shared from independent mechanisms before comparison and benchmark against closed-form structural references, reporting residuals descriptively rather than fitting a Bayesian discrepancy surface [52]. Table 1 positions our work across six author-chosen capabilities, including integration with a deployed system (*Deployed*).

**Table 1.** Scope comparison with representative related work. *Views*: derived views with checked consistency; *M2S*: generated middleware counterpart; *Faults*: unified fault vocabulary; *S2M+Id*: calibration with identifiability limits; *Fidelity*: separates independent from shared agreement; *Deployed*: integration with an existing production/physical system. $\bullet$ supported; $\circ$ partial; – not addressed

| Approach | Primary focus | Views | M2S | Faults | S2M+Id | Fidelity | Deployed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPS MDE-DT [22–24, 26] | Model-driven DT synthesis, TwinOps & evolution | $\circ$ | – | – | – | – | $\bullet$ |
| MDE-for-DT surveys [10, 20] | Conceptual frameworks & roadmaps | $\circ$ | – | – | $\circ$ | $\circ$ | $\circ$ |
| Co-sim & CPS testing [27, 28] | Coupled simulation & uncertainty testing | $\circ$ | – | $\circ$ | – | $\circ$ | $\circ$ |
| Palladio events / CIPM [36, 39, 45] | Pub–sub performance & continuous calibration | $\circ$ | – | – | $\circ$<sup>a</sup> | – | $\bullet$ |
| AADL EMV2 [34] | Architecture-level fault & error modelling | $\circ$ | – | $\circ$ | – | – | $\circ$ |
| ROS 2 timing [42, 43] | Analytical response-time bounds on chains | – | – | – | – | $\circ$ | $\bullet$ |
| ROSDiscover / HAROS [37, 38] | Static recovery & checking of ROS models | $\circ$ | – | – | – | – | $\bullet$ |
| Containernet / Filibuster [47, 49] | Container emulation; microservice fault injection | – | $\bullet$ | $\circ$ | – | – | $\bullet$ |
| **This work (SaG )** | **Pre-deployment architectural DTP for pub–sub** | $\bullet$ | $\bullet$ | $\circ$<sup>b</sup> | $\bullet$ | $\circ$<sup>c</sup> | $\circ$<sup>d</sup> |

*<sup>a</sup>No identifiability bounds. <sup>b</sup>Unsupported faults logged as caveats. <sup>c</sup>Single-host emulation + one 4-container standalone DDS pipeline. <sup>d</sup>Production multi-host DTI integration designed only (§7.2).*
