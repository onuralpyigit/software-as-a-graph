## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] distinguish three digital-twin forms: the digital twin *prototype* (DTP) built prior to physical deployment, the deployed *instance* (DTI) and the *aggregate* (DTA). Along a complementary axis, Kritzinger et al. [17] classify integration by data-flow automation, from *digital model* (manual exchange) through *digital shadow* (automated observation) to *digital twin* (automated actuation). Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [16] all stress that twin engineering requires a distinct counterpart and explicitly bounded fidelity.

Model-driven engineering (MDE) coordinates software artefacts via metamodels and transformations [19]. Surveys of MDE for digital twins highlight four open challenges: multi-view consistency, formalised synchronisation, uncertainty handling and quantified fidelity [9–12, 20, 21]. Existing MDE-for-DT approaches—including MontiArc/UML/P synthesis [22, 23], TwinOps [24], the incubator reference study [25], Asset Administration Shell (AAS) studies [26] and DarTwin [27]—typically attach to deployed cyber-physical systems (CPS), alongside work on coupled co-simulation [28] and uncertainty-aware modelling [29, 30]. Because no physical system exists yet in our pre-deployment setting, MDE must synthesise both the analysis views and an executable counterpart. Unlike classical bidirectional transformation (BX) lenses [31, 32], our M2S compiler and S2M calibrator are deliberately asymmetric: M2S compiles $\mathcal{G}$ one-way into containers and chaos actions without mutating topology from traces, while S2M estimates simulator parameters under a tolerance-based consistency relation (§4).

### Architectural dependability, DDS/ROS 2 timing and calibration

Unlike *models@run.time* frameworks targeting online adaptation [33, 34], our prototype supports offline verification and batch calibration. Classical dependability and performance formalisms span reliability prediction [35], Architecture Analysis and Design Language Error Model Annex v2 (AADL EMV2) [36], Unified Modeling Language Modeling and Analysis of Real-Time and Embedded systems (UML MARTE) [37], Palladio [38] and static ROS extractors such as ROSDiscover [39] and HAROS [40]. Closest to our domain, Rathfelder et al. [41] extend Palladio for event-based publish–subscribe performance prediction without compiling a middleware counterpart or validating live DDS faults.

Real-time studies of ROS 2 and OMG DDS [1, 2] attribute end-to-end latency to executor scheduling, WaitSet polling, serialisation and transport overhead, ranging from QoS benchmarks [42, 43] to analytical response-time bounds on fixed chains [44, 45]. Our discrete-event simulator ($I_{\mathrm{dyn}}$) instead predicts system-wide delivery loss, fault cascades and median/tail latencies across full topologies, while our evaluation quantifies where DDS and operating-system transport floors, peer rediscovery and reliable retransmission diverge (§6.3). On calibration, Walter et al. [46] extract performance models from operational logs and Continuous Integration of Performance Models (CIPM) [47] updates Palladio models continuously from production traces; because our counterpart is model-generated, S2M adds explicit identifiability abstention (§4.2) and guards against circular fidelity claims (§5.1).

### Emulation, fault injection and simulation fidelity

Container testbeds such as Mininet [48] and Containernet [49] emulate networks on one host, while chaos engineering [50] and Filibuster [51] inject faults into deployed services. Our M2S compiler links these traditions by generating both containers and timed chaos actions from one typed graph and fault vocabulary. For fidelity, Muñoz et al. [52] assess physical–digital similarity via behavioural trace alignments. Guided by simulation verification and validation [53, 54], we take a complementary path: we separate independent from shared mechanisms upfront, benchmark crash rankings against closed-form baselines, and report residual divergence descriptively rather than fitting a Bayesian discrepancy surface [55]. Table 1 compares representative approaches across six pre-deployment DTP capabilities.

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
