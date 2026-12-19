## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] separate digital twins into three forms: the pre-deployment *prototype* (DTP), the deployed *instance* (DTI) and the *aggregate* (DTA). Along a complementary integration axis, Kritzinger et al. [17] distinguish a *digital model* (manual exchange), a *digital shadow* (automated observation) and a *digital twin* (automated actuation). Across these taxonomies, Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [16] converge on two requirements: a twin needs an independent counterpart and explicitly bounded fidelity.

Model-driven engineering (MDE) coordinates heterogeneous artefacts through metamodels and transformations [19]. Surveys of MDE for digital twins identify four persistent challenges: multi-view consistency, formalised synchronisation, uncertainty handling and quantified fidelity [9–12, 20, 21]. Existing MDE-for-DT frameworks—including MontiArc and UML/P synthesis [22, 23], TwinOps [24], the incubator reference study [25], Asset Administration Shell (AAS) architectures [26] and DarTwin [27]—generally attach to deployed cyber-physical systems (CPS), alongside work on coupled co-simulation [28] and uncertainty-aware modelling [29, 30]. Recent EDTConf contributions likewise target cost-aware DT deployment (Twin2Clouds [31]), explicit continuous reporting (DTInsight [32]) and reliable composable interfaces (BRIC-DT [33]). Because no physical deployment exists yet in our setting, MDE must generate both the analysis views and an executable counterpart. Unlike symmetric bidirectional transformation (BX) lenses [34, 35], our M2S compiler and S2M calibrator are deliberately asymmetric: M2S compiles $\mathcal{G}$ one-way into containers and chaos actions without altering topology from traces, whereas S2M fits simulator parameters under a tolerance-based consistency relation (§4).

### Architectural dependability, DDS/ROS 2 timing and calibration

Unlike *models@run.time* approaches designed for online adaptation [36, 37], SaG targets offline architectural verification and batch calibration. Classical dependability and performance notations span architecture-based reliability prediction [38], AADL Error Model Annex v2 (EMV2) [39], UML MARTE [40], Palladio [41] and static ROS extractors such as ROSDiscover [42] and HAROS [43]. Closest to our domain, Rathfelder et al. [44] extend Palladio for event-based publish–subscribe performance prediction, though without compiling a middleware counterpart or validating live faults.

Empirical timing studies of ROS 2 and OMG DDS [1, 2] trace end-to-end latency to executor scheduling, WaitSet polling, serialisation and transport overhead, ranging from QoS benchmarks [45, 46] to analytical response-time bounds on fixed chains [47, 48]. Our discrete-event simulator ($I_{\mathrm{dyn}}$) instead models full-topology delivery loss, cascades and median/tail latencies, while our experiments isolate where DDS/OS transport floors, peer rediscovery and reliable retransmission diverge (§6.3). On calibration, Walter et al. [49] extract performance models from operational logs and Continuous Integration of Performance Models (CIPM) [50] updates Palladio models from production traces. Because our counterpart is model-generated, S2M adds explicit identifiability abstention (§4.2) and guards against circular fidelity claims (§5.1).

### Emulation, fault injection and simulation fidelity

Container testbeds such as Mininet [51] and Containernet [52] emulate networks on a single host, while chaos engineering [53] and Filibuster [54] inject faults into running services. Our M2S compiler bridges these two traditions by generating both containers and timed chaos actions from one typed graph and fault vocabulary. For fidelity, Muñoz et al. [55] assess physical–digital similarity through behavioural trace alignments. Drawing on simulation verification and validation [56, 57], we take a complementary path: we classify independent versus shared mechanisms upfront, compare crash rankings against closed-form baselines, and report residual divergence descriptively rather than fitting a Bayesian discrepancy surface [58]. This split mirrors combemale2026duallens [59]'s dual-lens view of DT V&V, distinguishing verification of the twin as software (our RQ1 checks) from validation of how faithfully it represents its counterpart (our RQ3 bounds). Table 1 positions our work against representative approaches.

**Table 1.** Comparison with representative related work across six pre-deployment DTP capabilities. *Views*: checked derived views; *M2S*: generated middleware counterpart; *Faults*: unified fault vocabulary; *S2M+Id*: calibration with identifiability limits; *Fidelity*: independent vs. shared separation; *Deployed*: live production/physical integration. $\bullet$ supported; $\circ$ partial; – not addressed

| Approach | Primary focus | Views | M2S | Faults | S2M+Id | Fidelity | Deployed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPS MDE-DT & AAS [22–24, 26, 27] | Model-driven DT synthesis, AAS, TwinOps & evolution | $\circ$ | – | – | – | – | $\bullet$ |
| DT fidelity & uncertainty [10, 20, 30, 55] | Trace-alignment fidelity, uncertainty & MDE roadmaps | $\circ$ | – | – | $\circ$ | $\circ$ | $\circ$ |
| Co-sim & CPS testing [28, 29] | Coupled simulation & uncertainty testing | $\circ$ | – | $\circ$ | – | $\circ$ | $\circ$ |
| Palladio events / CIPM [41, 44, 50] | Pub–sub performance & continuous calibration | $\circ$ | – | – | $\circ$<sup>a</sup> | – | $\bullet$ |
| AADL EMV2 [39] | Architecture-level fault & error modelling | $\circ$ | – | $\circ$ | – | – | $\circ$ |
| ROS 2 timing [47, 48] | Analytical response-time bounds on chains | – | – | – | – | $\circ$ | $\bullet$ |
| ROSDiscover / HAROS [42, 43] | Static recovery & checking of ROS models | $\circ$ | – | – | – | – | $\bullet$ |
| Containernet / Filibuster [52, 54] | Container emulation; microservice fault injection | – | $\bullet$ | $\circ$ | – | – | $\bullet$ |
| **This work (SaG )** | **Pre-deployment architectural DTP for pub–sub** | $\bullet$ | $\bullet$ | $\circ$<sup>b</sup> | $\bullet$ | $\circ$<sup>c</sup> | $\circ$<sup>d</sup> |

*<sup>a</sup>No identifiability bounds. <sup>b</sup>Unsupported faults logged as caveats. <sup>c</sup>Single-host emulation (DDS + MQTT) + three standalone apps. <sup>d</sup>Production multi-host DTI integration designed only (§7.2).*
