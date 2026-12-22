## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] separate digital twins into three forms: the pre-deployment *prototype* (DTP), the deployed *instance* (DTI) and the *aggregate* (DTA). Along a complementary integration axis, Kritzinger et al. [16] distinguish a *digital model* (manual exchange), a *digital shadow* (automated observation) and a *digital twin* (automated actuation). Across these taxonomies, Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [15] converge on two requirements: a twin needs an independent counterpart and explicitly bounded fidelity. Pre-deployment twins are already established in manufacturing, where virtual commissioning validates real control software against a simulated plant before physical installation [19]. Our setting inverts these roles: it runs real middleware and operating-system mechanisms against stubbed application logic in order to measure the fidelity limits of the architectural simulator itself.

Model-driven engineering (MDE) coordinates heterogeneous artefacts through metamodels and transformations [20]. Surveys of MDE for digital twins highlight four persistent challenges: multi-view consistency, formalised synchronisation, uncertainty handling and quantified fidelity [9–12, 21, 22]. Existing MDE-for-DT frameworks—including MontiArc and UML/P synthesis [23, 24], TwinOps [25], the incubator reference study [26], Asset Administration Shell (AAS) architectures [27] and DarTwin [28]—generally attach to deployed cyber-physical systems (CPS), alongside work on coupled co-simulation [29] and uncertainty-aware modelling [30, 31]. Recent EDTConf contributions likewise target cost-aware DT deployment (Twin2Clouds [32]), explicit continuous reporting (DTInsight [33]) and reliable composable interfaces (BRIC-DT [34]).

Because no physical deployment exists yet in our pre-deployment setting, MDE must generate both the analysis views and an executable counterpart. Unlike symmetric bidirectional transformation (BX) lenses [35, 36], our M2S compiler and S2M calibrator are deliberately asymmetric: M2S compiles $\mathcal{G}$ one-way into containers and chaos actions without altering topology from traces, whereas S2M fits simulator parameters under a tolerance-based consistency relation (§4).

### Architectural dependability, DDS/ROS 2 timing and calibration

Unlike *models@run.time* approaches designed for online adaptation [37, 38], SaG targets offline architectural verification and batch calibration. Classical dependability and performance notations span architecture-based reliability prediction [39], AADL Error Model Annex v2 (EMV2) [40], UML MARTE [41], Palladio [42] and static ROS extractors such as ROSDiscover [43] and HAROS [44]. Closest to our domain, Rathfelder et al. [45] extend Palladio for event-based publish–subscribe performance prediction, though without compiling a middleware counterpart or validating live faults.

Empirical timing studies of ROS 2 and OMG DDS [1, 2] trace end-to-end latency to executor scheduling, WaitSet polling, serialisation and transport overhead. These studies range from QoS benchmarks [46, 47] to analytical response-time bounds on fixed chains [48, 49]. Our discrete-event simulator ($I_{\mathrm{dyn}}$) instead models full-topology delivery loss, cascades and median/tail latencies, while our experiments isolate where DDS/OS transport floors, peer rediscovery and reliable retransmission diverge (§6.3). On calibration, Walter et al. [50] extract performance models from operational logs and Continuous Integration of Performance Models (CIPM) [51] updates Palladio models from production traces. Because our counterpart is model-generated, S2M adds explicit identifiability abstention (§4.2) and guards against circular fidelity claims (§5.1).

### Emulation, fault injection and simulation fidelity

Container testbeds such as Mininet [52] and Containernet [53] emulate networks on a single host, while chaos engineering [54] and Filibuster [55] inject faults into running services. Our M2S compiler bridges these two traditions by generating both containers and timed chaos actions from one typed graph and fault vocabulary.

For fidelity assessment, Muñoz et al. [56] measure physical–digital similarity through behavioural trace alignments. Drawing on simulation verification and validation [57, 58], we take a complementary path: we classify independent versus shared mechanisms upfront, compare crash rankings against closed-form baselines, and report residual divergence descriptively rather than fitting a Bayesian discrepancy surface [59]. This split mirrors combemale2026duallens [60]'s dual-lens view of DT V&V, separating verification of the twin as software (our RQ1 checks) from validation of how faithfully it represents its counterpart (our RQ3 bounds). Table 1 positions our work against representative approaches.

**Table 1.** Comparison with representative related work across six pre-deployment DTP capabilities. *Views*: checked derived views; *M2S*: generated middleware counterpart; *Faults*: unified fault vocabulary; *S2M+Id*: calibration with identifiability limits; *Fidelity*: independence-aware assessment (independent vs. shared/stubbed); *Deployed*: live production/physical integration. $\bullet$ supported; $\circ$ partial; – not addressed

| Approach | Primary focus | Views | M2S | Faults | S2M+Id | Fidelity | Deployed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPS MDE-DT & AAS [23–25, 27, 28] | Model-driven DT synthesis, AAS, TwinOps & evolution | $\circ$ | – | – | – | – | $\bullet$ |
| DT fidelity & uncertainty [10, 21, 31, 56] | Trace-alignment fidelity, uncertainty & MDE roadmaps | $\circ$ | – | – | $\circ$ | $\circ$ | $\circ$ |
| Co-sim & CPS testing [29, 30] | Coupled simulation & uncertainty testing | $\circ$ | – | $\circ$ | – | $\circ$ | $\circ$ |
| Palladio events / CIPM [42, 45, 51] | Pub–sub performance & continuous calibration | $\circ$ | – | – | $\circ$<sup>a</sup> | – | $\bullet$ |
| AADL EMV2 [40] | Architecture-level fault & error modelling | $\circ$ | – | $\circ$ | – | – | $\circ$ |
| ROS 2 timing [48, 49] | Analytical response-time bounds on chains | – | – | – | – | $\circ$ | $\bullet$ |
| ROSDiscover / HAROS [43, 44] | Static recovery & checking of ROS models | $\circ$ | – | – | – | – | $\bullet$ |
| Containernet / Filibuster [53, 55] | Container emulation; microservice fault injection | – | $\bullet$ | $\circ$ | – | – | $\bullet$ |
| **This work (SaG )** | **Pre-deployment architectural DTP for pub–sub** | $\bullet$ | $\bullet$ | $\circ$<sup>b</sup> | $\bullet$ | $\circ$<sup>c</sup> | $\circ$<sup>d</sup> |

*<sup>a</sup>No identifiability bounds. <sup>b</sup>Unsupported faults logged as caveats. <sup>c</sup>Single-host emulation (DDS + MQTT) + three standalone apps. <sup>d</sup>Production multi-host DTI integration designed only (§7.2).*
