## Background and Related Work

### Digital twins, model-driven engineering and co-simulation

Grieves & Vickers [7] separate digital twins into the pre-deployment *prototype* (DTP), the deployed *instance* (DTI) and the *aggregate* (DTA). Along a complementary integration axis, Kritzinger et al. [19] distinguish a *digital model* (manual exchange), a *digital shadow* (automated observation) and a *digital twin* (automated actuation). In these terms, our implementation is a *batch digital shadow* of an emulated counterpart: traces flow to the simulator automatically, but only after each run, and live actuation is not implemented. Wright & Davidson [14], Jones et al. [13] and ISO 23247-1 [15] converge on two requirements, namely an independent counterpart and explicitly bounded fidelity. Virtual commissioning in manufacturing validates real control software against a simulated plant [20]; we invert these roles and run real middleware with stubbed application logic to measure the limits of the simulator itself.

Model-driven engineering (MDE) coordinates heterogeneous artefacts through metamodels and transformations [21]. Surveys of MDE for digital twins highlight multi-view consistency, formalised synchronisation, uncertainty handling and quantified fidelity as persistent challenges [9–12, 22, 23]. Much existing work generates or evolves twins of deployed cyber-physical systems, for example with MontiArc and UML/P [24, 25], TwinOps [26], the incubator study [27], Asset Administration Shells (AAS) [28] or DarTwin [29]. Other approaches couple several simulators [30], represent uncertainty explicitly [31, 32], or support twin operation through cost-aware deployment [33], continuous reporting [34] and composable interfaces [35]. They generally assume a deployed system. Before deployment, the counterpart must itself be generated, and the question becomes what agreement with such a counterpart proves.

### Architectural dependability, DDS/ROS 2 timing and calibration

Unlike *models@run.time* approaches [36, 37], SaG targets offline architectural verification and batch calibration. Classical dependability and performance notations span architecture-based reliability prediction [38], AADL Error Model Annex v2 (EMV2) [39], UML MARTE [40], Palladio [41] and static ROS extractors such as ROSDiscover [42] and HAROS [43]. Closest to our domain, Rathfelder et al. [44] extend Palladio for event-based publish–subscribe performance prediction, though without compiling a middleware counterpart or validating live faults.

Empirical timing studies of ROS 2 and OMG DDS [1, 2] trace end-to-end latency to executor scheduling, WaitSet polling, serialisation and transport overhead. They range from quality-of-service (QoS) benchmarks [45, 46] to analytical response-time bounds on fixed chains [47, 48]. Our discrete-event simulator ($I_{\mathrm{dyn}}$) instead models delivery loss, cascades and latency for the full topology. On calibration, Walter et al. [49] extract performance models from operational logs, and Continuous Integration of Performance Models (CIPM) [50] updates Palladio models from production traces. None of these approaches generates a middleware counterpart from the same model. Doing so raises two further questions: when calibration should abstain (§4.2), and how to avoid circular fidelity claims (§5).

### Emulation, fault injection and simulation fidelity

Container testbeds such as Mininet [51] and Containernet [52] emulate networks on a single host, while chaos engineering [53] and Filibuster [54] inject faults into running services. Our compiler generates both the containers and the timed fault actions from one typed graph.

For fidelity assessment, Muñoz et al. [55] measure physical–digital similarity through behavioural trace alignments. Such an alignment shows how closely two traces agree, but not whether the agreement was built in. Drawing on simulation verification and validation [56, 57], we therefore classify mechanisms before comparison and test simulator results against closed-form baselines. Remaining divergence is reported descriptively rather than fitted with a Bayesian discrepancy model [58]. combemale2026duallens [59] similarly separate verification of the twin as software (our RQ1) from validation of how faithfully it represents its counterpart (our RQ3).

Table 1 positions our work against representative approaches. Its criteria reflect the needs of a pre-deployment DTP and thus favour our setting; the last column shows the main capability that we lack.

**Table 1.** Comparison with representative related work across six pre-deployment DTP capabilities. *Views*: checked derived views; *M2S*: generated middleware counterpart; *Faults*: unified fault vocabulary; *S2M+Id*: calibration with identifiability limits; *Fidelity*: independence-aware assessment (independent vs. shared/stubbed); *Deployed*: live production/physical integration. $\bullet$ supported; $\circ$ partial; – not addressed

| Approach | Primary focus | Views | M2S | Faults | S2M+Id | Fidelity | Deployed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPS MDE-DT & AAS [24–26, 28, 29] | DT synthesis and evolution | $\circ$ | – | – | – | – | $\bullet$ |
| DT fidelity & uncertainty [10, 22, 32, 55] | Trace alignment, uncertainty | $\circ$ | – | – | $\circ$ | $\circ$ | $\circ$ |
| Co-sim & CPS testing [30, 31] | Coupled simulation, testing | $\circ$ | – | $\circ$ | – | $\circ$ | $\circ$ |
| Palladio events / CIPM [41, 44, 50] | Performance, calibration | $\circ$ | – | – | $\circ$<sup>a</sup> | – | $\bullet$ |
| AADL EMV2 [39] | Architectural error models | $\circ$ | – | $\circ$ | – | – | $\circ$ |
| ROS 2 timing [47, 48] | Response-time bounds | – | – | – | – | $\circ$ | $\bullet$ |
| ROSDiscover / HAROS [42, 43] | Static recovery of ROS models | $\circ$ | – | – | – | – | $\bullet$ |
| Containernet / Filibuster [52, 54] | Emulation, fault injection | – | $\bullet$ | $\circ$ | – | – | $\bullet$ |
| **This work (SaG )** | **Pre-deployment pub–sub DTP** | $\bullet$ | $\bullet$ | $\circ$<sup>b</sup> | $\bullet$ | $\bullet^{c}$ | –<sup>d</sup> |

*<sup>a</sup>No identifiability bounds. <sup>b</sup>Unsupported faults logged as caveats. <sup>c</sup>Single-host emulation (DDS + MQTT) + three standalone applications. <sup>d</sup>Production multi-host DTI integration designed only (§8.2).*
