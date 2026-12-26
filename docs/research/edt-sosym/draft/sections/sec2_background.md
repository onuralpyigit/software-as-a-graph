## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] separate digital twins into three forms: the pre-deployment *prototype* (DTP), the deployed *instance* (DTI) and the *aggregate* (DTA). Along a complementary integration axis, Kritzinger et al. [19] distinguish a *digital model* (manual exchange), a *digital shadow* (automated observation) and a *digital twin* (automated actuation). In these terms, our implementation is a *batch digital shadow* of an emulated counterpart: traces flow automatically from the counterpart to the simulator, but they are processed after each run, and live actuation is designed but not implemented. Across these taxonomies, Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [15] converge on two requirements: a twin needs an independent counterpart and explicitly bounded fidelity. Pre-deployment twins are already established in manufacturing, where virtual commissioning validates real control software against a simulated plant before physical installation [20]. Our setting inverts these roles. We run real middleware and operating-system mechanisms with stubbed application logic, in order to measure the fidelity limits of the architectural simulator itself.

Model-driven engineering (MDE) coordinates heterogeneous artefacts through metamodels and transformations [21]. Surveys of MDE for digital twins highlight four persistent challenges: multi-view consistency, formalised synchronisation, uncertainty handling and quantified fidelity [9–12, 22, 23]. Existing MDE-for-DT frameworks—including MontiArc and UML/P synthesis [24, 25], TwinOps [26], the incubator reference study [27], Asset Administration Shell (AAS) architectures [28] and DarTwin [29]—generally attach to deployed cyber-physical systems (CPS), alongside work on coupled co-simulation [30] and uncertainty-aware modelling [31, 32]. Recent EDTConf contributions likewise target cost-aware DT deployment (Twin2Clouds [33]), explicit continuous reporting (DTInsight [34]) and reliable composable interfaces (BRIC-DT [35]).

Because no physical deployment exists yet in our pre-deployment setting, MDE must generate both the analysis views and an executable counterpart. Unlike symmetric bidirectional transformation (BX) lenses [36, 37], our two directions are deliberately asymmetric. M2S compiles $\mathcal{G}$ into containers and chaos actions. S2M only fits simulator parameters and never changes the topology (§4).

### Architectural dependability, DDS/ROS 2 timing and calibration

Unlike *models@run.time* approaches designed for online adaptation [38, 39], SaG targets offline architectural verification and batch calibration. Classical dependability and performance notations span architecture-based reliability prediction [40], AADL Error Model Annex v2 (EMV2) [41], UML MARTE [42], Palladio [43] and static ROS extractors such as ROSDiscover [44] and HAROS [45]. Closest to our domain, Rathfelder et al. [46] extend Palladio for event-based publish–subscribe performance prediction, though without compiling a middleware counterpart or validating live faults.

Empirical timing studies of ROS 2 and OMG DDS [1, 2] trace end-to-end latency to executor scheduling, WaitSet polling, serialisation and transport overhead. These studies range from QoS benchmarks [47, 48] to analytical response-time bounds on fixed chains [49, 50]. Our discrete-event simulator ($I_{\mathrm{dyn}}$) instead models delivery loss, cascades and latency for the full topology. Our experiments examine where it diverges from real transport, rediscovery and retransmission (§6.3). On calibration, Walter et al. [51] extract performance models from operational logs and Continuous Integration of Performance Models (CIPM) [52] updates Palladio models from production traces. Our counterpart is generated from the model. S2M therefore abstains when a parameter is not identifiable (§4.2), and our assessment method guards against circular fidelity claims (§5.1).

### Emulation, fault injection and simulation fidelity

Container testbeds such as Mininet [53] and Containernet [54] emulate networks on a single host, while chaos engineering [55] and Filibuster [56] inject faults into running services. Our M2S compiler bridges these two traditions by generating both containers and timed chaos actions from one typed graph and fault vocabulary.

For fidelity assessment, Muñoz et al. [57] measure physical–digital similarity through behavioural trace alignments. Their measure shows how closely two traces agree. It does not ask whether the agreement was built in, which is the question that arises when the counterpart is generated from the same model. Drawing on simulation verification and validation [58, 59], we address that question by classifying mechanisms as independent or shared before comparison and by testing crash rankings against closed-form baselines. We report remaining divergence descriptively rather than fitting a Bayesian discrepancy model [60]. combemale2026duallens [61] similarly separate verification of the twin as software (our RQ1) from validation of how faithfully it represents its counterpart (our RQ3). Table 1 positions our work against representative approaches.

**Table 1.** Comparison with representative related work across six pre-deployment DTP capabilities. *Views*: checked derived views; *M2S*: generated middleware counterpart; *Faults*: unified fault vocabulary; *S2M+Id*: calibration with identifiability limits; *Fidelity*: independence-aware assessment (independent vs. shared/stubbed); *Deployed*: live production/physical integration. $\bullet$ supported; $\circ$ partial; – not addressed

| Approach | Primary focus | Views | M2S | Faults | S2M+Id | Fidelity | Deployed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPS MDE-DT & AAS [24–26, 28, 29] | Model-driven DT synthesis, AAS, TwinOps & evolution | $\circ$ | – | – | – | – | $\bullet$ |
| DT fidelity & uncertainty [10, 22, 32, 57] | Trace-alignment fidelity, uncertainty & MDE roadmaps | $\circ$ | – | – | $\circ$ | $\circ$ | $\circ$ |
| Co-sim & CPS testing [30, 31] | Coupled simulation & uncertainty testing | $\circ$ | – | $\circ$ | – | $\circ$ | $\circ$ |
| Palladio events / CIPM [43, 46, 52] | Pub–sub performance & continuous calibration | $\circ$ | – | – | $\circ$<sup>a</sup> | – | $\bullet$ |
| AADL EMV2 [41] | Architecture-level fault & error modelling | $\circ$ | – | $\circ$ | – | – | $\circ$ |
| ROS 2 timing [49, 50] | Analytical response-time bounds on chains | – | – | – | – | $\circ$ | $\bullet$ |
| ROSDiscover / HAROS [44, 45] | Static recovery & checking of ROS models | $\circ$ | – | – | – | – | $\bullet$ |
| Containernet / Filibuster [54, 56] | Container emulation; microservice fault injection | – | $\bullet$ | $\circ$ | – | – | $\bullet$ |
| **This work (SaG )** | **Pre-deployment architectural DTP for pub–sub** | $\bullet$ | $\bullet$ | $\circ$<sup>b</sup> | $\bullet$ | $\bullet^{c}$ | –<sup>d</sup> |

*<sup>a</sup>No identifiability bounds. <sup>b</sup>Unsupported faults logged as caveats. <sup>c</sup>Single-host emulation (DDS + MQTT) + three standalone applications. <sup>d</sup>Production multi-host DTI integration designed only (§7.2).*
