## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] distinguish three digital-twin forms: the digital twin *prototype* (DTP), which precedes any physical instance; the deployed *instance* (DTI); and the *aggregate* (DTA). Kritzinger et al. [16] classify integration by data-flow automation, moving from *digital model* (manual exchange) through *digital shadow* (automated observation) to *digital twin* (automated actuation). Complementing these taxonomies, Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [18] stress the need for a distinct counterpart and explicitly bounded fidelity.

Model-driven engineering (MDE) connects engineering artefacts through metamodels and transformations [19]. Surveys of MDE for digital twins highlight four recurring open challenges: multi-view consistency, precise synchronisation, uncertainty handling and quantified fidelity [9–12, 20, 21]. Existing MDE-for-DT frameworks typically connect to already-deployed cyber-physical assets. Examples include MontiArc/UML/P synthesis [22, 23], TwinOps [24], the incubator reference study [25], Asset Administration Shell (AAS) feasibility analyses [26] and DarTwin for continuous evolution [27]. Related lines address coupled co-simulation [28] and uncertainty-aware DT/CPS modelling [29, 30].

Our pre-deployment setting differs because no physical instance exists yet. Consequently, MDE must generate both the virtual analysis views and an executable middleware counterpart. Unlike classical bidirectional transformation (BX) lenses [31, 32], our M2S generator and S2M calibrator are intentionally asymmetric: M2S compiles $\mathcal{G}$ one-way into containers and chaos actions without inverting traces into topology rewrites, whereas S2M estimates simulator parameters under a tolerance-based consistency relation (§4).

### Architectural dependability, DDS/ROS 2 timing and calibration

Unlike *models@run.time* frameworks targeting online self-adaptation [33, 34], our twin targets offline pre-deployment verification and batch calibration. Classical architectural dependability and performance modelling spans reliability analysis [35], AADL EMV2 [36], UML MARTE [37] and Palladio [38], alongside static ROS extractors such as ROSDiscover [39] and HAROS [40]. Closest to our domain, Rathfelder et al. [41] extend Palladio for event-based publish–subscribe performance prediction, but do not compile a middleware counterpart or validate live DDS faults.

Real-time studies of ROS 2 and OMG DDS [1, 2] show that end-to-end latency depends on executor scheduling, WaitSet polling, serialisation and transport overhead. Prior work ranges from QoS and multi-node latency benchmarks [42, 43] to analytical response-time and cause–effect bounds on fixed chains [44, 45]. Rather than computing worst-case bounds for single chains, our discrete-event simulator ($I_{\mathrm{dyn}}$) models system-wide delivery loss, fault cascades and median/tail latency across full topologies. Our evaluation then quantifies where real DDS/OS transport floors, peer rediscovery and reliable retransmission diverge from the simulation (§6.3).

In performance calibration, Walter et al. [46] extract models from operational logs and CIPM [47] continuously calibrates Palladio models from production traces. Because our counterpart is generated from the model itself, our S2M stage goes further by stating explicit identifiability limits (§4.2) and guarding against circular fidelity claims (§5.1).

### Emulation, fault injection and simulation fidelity

Container testbeds such as Mininet [48] and Containernet [49] emulate network topologies on a single host, while chaos engineering [50] and Filibuster [51] inject faults into deployed services. Our M2S compiler bridges these worlds by turning a typed architecture graph and a single fault vocabulary directly into a containerised emulation with timed chaos actions.

On fidelity assessment, Muñoz et al. [52] measure physical–digital twin similarity via trace alignments over behavioural sequences. Drawing on simulation verification and validation [53, 54], our approach is complementary: we separate shared from independent counterpart mechanisms, benchmark crash rankings against closed-form structural references, and report residual divergence descriptively rather than fitting a Bayesian discrepancy surface [55].

To position our contribution clearly, Table 1 compares representative approaches across six author-chosen capabilities essential to a pre-deployment DTP, including whether each integrates with a deployed production system (*Deployed*).

**Table 1.** Scope comparison with representative related work. *Views*: derived views with checked consistency; *M2S*: generated middleware counterpart; *Faults*: unified fault vocabulary; *S2M+Id*: calibration with identifiability limits; *Fidelity*: separates independent from shared agreement; *Deployed*: integration with an existing production/physical system. $\bullet$ supported; $\circ$ partial; – not addressed

| Approach | Primary focus | Views | M2S | Faults | S2M+Id | Fidelity | Deployed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPS MDE-DT & AAS [22–24, 26, 27] | Model-driven DT synthesis, AAS, TwinOps & evolution | $\circ$ | – | – | – | – | $\bullet$ |
| DT fidelity & uncertainty [10, 20, 30, 52] | Trace-alignment fidelity, uncertainty & MDE roadmaps | $\circ$ | – | – | $\circ$ | $\circ$ | $\circ$ |
| Co-sim & CPS testing [28, 29] | Coupled simulation & uncertainty testing | $\circ$ | – | $\circ$ | – | $\circ$ | $\circ$ |
| Palladio events / CIPM [38, 41, 47] | Pub–sub performance & continuous calibration | $\circ$ | – | – | $\circ$<sup>a</sup> | – | $\bullet$ |
| AADL EMV2 [36] | Architecture-level fault & error modelling | $\circ$ | – | $\circ$ | – | – | $\circ$ |
| ROS 2 timing [44, 45] | Analytical response-time bounds on chains | – | – | – | – | $\circ$ | $\bullet$ |
| ROSDiscover / HAROS [39, 40] | Static recovery & checking of ROS models | $\circ$ | – | – | – | – | $\bullet$ |
| Containernet / Filibuster [49, 51] | Container emulation; microservice fault injection | – | $\bullet$ | $\circ$ | – | – | $\bullet$ |
| **This work (SaG )** | **Pre-deployment architectural DTP for pub–sub** | $\bullet$ | $\bullet$ | $\circ$<sup>b</sup> | $\bullet$ | $\circ$<sup>c</sup> | $\circ$<sup>d</sup> |

*<sup>a</sup>No identifiability bounds. <sup>b</sup>Unsupported faults logged as caveats. <sup>c</sup>Single-host emulation (DDS + MQTT) + three standalone apps. <sup>d</sup>Production multi-host DTI integration designed only (§7.2).*
