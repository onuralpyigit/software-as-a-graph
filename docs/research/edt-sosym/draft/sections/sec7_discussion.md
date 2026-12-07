# Discussion and Threats to Validity

## Lessons for engineering architectural digital twins

The lessons below are drawn from a Cyclone DDS counterpart; whether they carry over to broker-based middleware such as Kafka or MQTT is untested.

-   **L1: Generate the physical stand-in; do not build it by hand.** Generating the counterpart from 𝒢 gave trace links by construction (§<a href="#sec:tracelinks" data-reference-type="ref" data-reference="sec:tracelinks">[sec:tracelinks]</a>) and made the shared assumptions enumerable (Table <a href="#tab:independence" data-reference-type="ref" data-reference="tab:independence">[tab:independence]</a>).

-   **L2: Share one trace schema across simulation and observation.** Calibration and fidelity code is written once for both sides, so simulator–counterpart differences cannot come from two parsers.

-   **L3: Classify agreement before counting it, and compare against closed-form references.** Without the independence table and the structural references, Study 2’s infrastructure results (*J* = 1.000 on 14/14) would read as strong fidelity evidence; with them, they read as consistency of shared construction (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>).

-   **L4: Calibrators must abstain and report unidentifiable parameters.** Staleness windows and periodic burstiness cannot be recovered from periodic traces (Table <a href="#tab:identifiability" data-reference-type="ref" data-reference="tab:identifiability">[tab:identifiability]</a>); reporting them as calibrated would hide uncertainty.

-   **L5: Consistency checks pay off only if they compare implementations.** The parity tests between the simulator, the in-memory and the graph-database derivations found a re-derivation that implemented one rule of seven and a Rule 1 double count, both now fixed (§<a href="#sec:consistency" data-reference-type="ref" data-reference="sec:consistency">[sec:consistency]</a>).

-   **L6: Match each service to the delivery stage that can afford it.** Measured costs span sub-second graph checks to machine-hours of counterpart sweeps (Table <a href="#tab:cost" data-reference-type="ref" data-reference="tab:cost">[tab:cost]</a>).

#### Where $\\Idyn$ adds information beyond closed-form references.

Because our evaluation showed that closed-form structural references (**R** and **R<sub>*i**n**f**r**a*</sub>**) match $\\Idyn$ on open-loop publisher and infrastructure crash-impact ranking (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>), it is important to state clearly which architectural questions require discrete-event queue-flow simulation rather than static plan arithmetic—and which of them this study actually demonstrated:

1.  *Steady-state latency under host contention:* **demonstrated.** Closed-form references cannot predict queueing latency; S2 lowered p50 latency error on 11 of 13 topologies (8 of 10 unsaturated) and met the 35% p95 tolerance on all 13, while still missing the 25% p50 tolerance on 4 of 13 (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>).

2.  *Network partition and recovery behaviour:* **partially demonstrated.** Across seven topologies and the independent pipeline, 10 s partitions revealed two time-dependent Cyclone DDS mechanisms (multi-second SPDP rediscovery lag and RTPS reliable writer-cache retransmission) invisible to static references; adding a scalar rediscovery delay improved overall error on 3 of 5 held-out topologies and cross-partition loss on 2 of 5, leaving joint SPDP and RTPS modelling as future work.

3.  *Reactive failure cascades:* **observed only as a single divergence.** Study 1’s `O-react` runs share the trigger function by construction and cannot count as independent evidence; on the independent non-stub pipeline, crashing `H_perception` exposed a real cascade gap where `planner` stalled in the application but not in $\\Idyn$ (*J* = 0.50).

4.  *Queue overflow and back-pressure saturation:* **not demonstrated.** All full-rate counterpart runs operated below emission saturation (median topic rate error 0.000), so queue-overflow dynamics were not empirically tested in this study.

## From digital shadow to live digital twin (R7)

The prototype reaches the batch-shadow level against its generated counterpart (Table <a href="#tab:maturity" data-reference-type="ref" data-reference="tab:maturity">[tab:maturity]</a>). Batch drift detection is implemented as ¬*C**o**n**s* (Eq. <a href="#eq:cons" data-reference-type="ref" data-reference="eq:cons">[eq:cons]</a>); while declared latency tolerances flag unperturbed single-host runs as drifted, noise-calibrated tolerances fitted from nominal baselines achieved 0/28 false positives and 24/24 true positives out of sample (§<a href="#sec:rq2" data-reference-type="ref" data-reference="sec:rq2">[sec:rq2]</a>). Three capabilities of a live twin of a deployed instance remain designed only: (1) *continuous ingestion* of OpenTelemetry-shaped telemetry tagged with project, platform and version; (2) *topology drift*, where observed (application, topic) relations that differ from $\\Gs$ produce a graph difference and an engineer-reviewed model-repair proposal, never an automatic rewrite; and (3) *engineer-in-the-loop actuation*, where accepted re-placements or configuration changes are applied only by engineers. Calibration (R5) and measured fidelity against known noise (R6) must come before live drift detection (R7), because drift is a fidelity breach on new data.

## Threats to validity

#### Construct validity.

$\\Iobs$ adopts $\\Idyn$’s delivery-loss definition rather than latency; stall-set Jaccard ignores partial loss; only $\\Idyn$ (not *I*<sup>\*</sup>, $\\Icomp$ or *I*<sub>*M*</sub>) was compared with the counterpart. The five topologies inspired by open-source systems use component and topic names from the projects’ documentation, but their rates, QoS, placement and brokers were chosen by us, and request–response interactions were mapped to topics; they are not extracted from the running systems. The ATM scenario is synthetic.

#### Internal validity.

Shared plan parameters, trigger functions and late-sample rules are bounded by Table <a href="#tab:independence" data-reference-type="ref" data-reference="tab:independence">[tab:independence]</a>. In particular, H2.1 and H2.1-rep are only *partially* independent: shared-construction service times and utilisation set 85–99% of nominal latency scale across the three tested topologies, while the near-zero service-time control (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>) quantifies the unmodelled Cyclone DDS + OS scheduling floor at 0.65–3.36 ms p50. Single-machine Python emulation adds scheduling noise, guarded by the capacity gate, CPU logging and WaitSet polling; large topologies reach single-machine discovery limits, and 1 Hz CPU logging in H2.1-rep showed Peak CPU p95 near 101–102% of one core on three open-source-inspired topologies even at 0.000 median rate error. Dedicated P-core pinning confirmed this is intra-container Python/DDS GIL load (persisting even at zero sleep work), while the pre-specified *n* = 10 unsaturated exclusion analysis confirmed that S2’s p50 gain persists without those three topologies (8/10 wins, HL  + 0.141, *p* = 0.00684; S0’s two p95 misses, however, occurred solely on saturated topologies). Study 2 was executed with protocol deviations (Table <a href="#tab:deviations" data-reference-type="ref" data-reference="tab:deviations">[tab:deviations]</a>), mitigated by qualifying its outcomes in Table <a href="#tab:study" data-reference-type="ref" data-reference="tab:study">[tab:study]</a> and faithfully replicating H2.1 under bit-exact S0/S2 code invariance (`0bbe06af` → `b8143b02`, Table S17). The Study 2 stall-rule change was informed by a Study 1 outcome (§<a href="#sec:protocol" data-reference-type="ref" data-reference="sec:protocol">[sec:protocol]</a>).

#### External validity.

All containers run on one machine over one Linux bridge: there is no propagation delay, no physical network interface and no cross-host clock behaviour, and faults are limited to process kills, pauses and `tc` ingress drops. In Studies 1–2, Python stubs stand in for application code, so latency fidelity is fidelity to the emulation’s own scheduling, not to a production network; our post-Study-2 evaluation against an independently written four-container Cyclone DDS pipeline (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>) demonstrates calibration and crash/partition testing on real CPU work and callbacks, but remains small and single-host. Brokers are emulated by relays in brokerless DDS, Kafka/MQTT/ROS 2 back-ends are not built, and Rule 7 is exercised only on `atm_two_tier` rather than across Studies 1–2. The decisive next step is a multi-host deployment and validation against a production-scale C++/ROS 2 or broker-based system under the same fault vocabulary.

#### Conclusion validity.

The scenarios are not a random sample from a defined population: eleven come from our generator’s domain templates and five were curated by us, so *p*-values describe these topologies only. With all 14 differences in one direction, the exact Wilcoxon test returns its smallest attainable value, so these *p*-values carry no information beyond the sign count; we therefore lead with sign counts and effect sizes. Study 1’s primary hypothesis could not separate the arms because, under open-loop behaviour, a publisher crash removes only its direct readers’ deliveries, which every arm and R compute from the shared plan; we read this as a design-validity lesson rather than as evidence about fidelity. Study 2 was designed with Study 1’s results known, reuses eight of its scenarios and was executed with protocol deviations (Table <a href="#tab:deviations" data-reference-type="ref" data-reference="tab:deviations">[tab:deviations]</a>); H2.1-rep restores all execution safeguards for the primary latency contrast on the same 13 full-rate topologies.
