## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] separate digital twins into three forms: the pre-deployment *prototype* (DTP), the deployed *instance* (DTI) and the *aggregate* (DTA). Along a complementary integration axis, Kritzinger et al. [19] distinguish a *digital model* (manual exchange), a *digital shadow* (automated observation) and a *digital twin* (automated actuation). In these terms, our implementation is a *batch digital shadow* of an emulated counterpart. Traces flow automatically from the counterpart to the simulator, but they are processed after each run, and live actuation is not implemented. Across these taxonomies, Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [15] converge on two requirements: a twin needs an independent counterpart and explicitly bounded fidelity. Pre-deployment twins are already established in manufacturing, where virtual commissioning validates real control software against a simulated plant before physical installation [20]. Our setting inverts these roles: we run real middleware and operating-system mechanisms with stubbed application logic to measure the limits of the simulator itself.

Model-driven engineering (MDE) coordinates heterogeneous artefacts through metamodels and transformations [21]. Surveys of MDE for digital twins highlight four persistent challenges: multi-view consistency, formalised synchronisation, uncertainty handling and quantified fidelity [9–12, 22, 23]. Existing work falls into three groups:

- *Twin synthesis and evolution* generates or evolves twins of deployed cyber-physical systems, for example with MontiArc and UML/P [24, 25], TwinOps [26], the incubator study [27], Asset Administration Shells (AAS) [28] or DarTwin [29].
- *Co-simulation and uncertainty modelling* couple several simulators [30] or represent uncertainty explicitly [31, 32].
- *Twin operation* covers cost-aware deployment [33], continuous reporting [34] and composable interfaces [35].

Our two transformations are not a symmetric bidirectional transformation [36, 37]: calibration only fits simulator parameters and never changes the model (§4).

*Gap.* These approaches generally assume a deployed system. Before deployment, the counterpart must itself be generated, and the question becomes what agreement with such a counterpart proves.

### Architectural dependability, DDS/ROS 2 timing and calibration

Unlike *models@run.time* approaches designed for online adaptation [38, 39], SaG targets offline architectural verification and batch calibration. Classical dependability and performance notations span architecture-based reliability prediction [40], AADL Error Model Annex v2 (EMV2) [41], UML MARTE [42], Palladio [43] and static ROS extractors such as ROSDiscover [44] and HAROS [45]. Closest to our domain, Rathfelder et al. [46] extend Palladio for event-based publish–subscribe performance prediction, though without compiling a middleware counterpart or validating live faults.

Empirical timing studies of ROS 2 and OMG DDS [1, 2] trace end-to-end latency to executor scheduling, WaitSet polling, serialisation and transport overhead. These studies range from QoS benchmarks [47, 48] to analytical response-time bounds on fixed chains [49, 50]. Our discrete-event simulator ($I_{\mathrm{dyn}}$) instead models delivery loss, cascades and latency for the full topology. Our experiments examine where it diverges from real transport, rediscovery and retransmission (§7.4). On calibration, Walter et al. [51] extract performance models from operational logs and Continuous Integration of Performance Models (CIPM) [52] updates Palladio models from production traces.

*Gap.* These approaches predict or calibrate performance, but they do not generate a middleware counterpart from the same model. Generating it raises two further questions: when calibration should abstain (§4.2), and how to avoid circular fidelity claims (§5).

### Emulation, fault injection and simulation fidelity

Container testbeds such as Mininet [53] and Containernet [54] emulate networks on a single host, while chaos engineering [55] and Filibuster [56] inject faults into running services. Our compiler combines the two by generating containers and timed fault actions from one typed graph.

For fidelity assessment, Muñoz et al. [57] measure physical–digital similarity through behavioural trace alignments. Drawing on simulation verification and validation [58, 59], we classify mechanisms as independent or shared before comparison and test simulator results against closed-form baselines. We report remaining divergence descriptively rather than fitting a Bayesian discrepancy model [60]. combemale2026duallens [61] similarly separate verification of the twin as software (our RQ1) from validation of how faithfully it represents its counterpart (our RQ3).

*Gap.* Trace alignment shows how closely two traces agree. It does not show whether the agreement was built in, which is the question this paper asks. Table 1 positions our work against representative approaches. We chose its criteria from the needs of a pre-deployment DTP, so they favour our setting. The last column shows the main capability that our work lacks.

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

*<sup>a</sup>No identifiability bounds. <sup>b</sup>Unsupported faults logged as caveats. <sup>c</sup>Single-host emulation (DDS + MQTT) + three standalone applications. <sup>d</sup>Production multi-host DTI integration designed only (§8.3).*
