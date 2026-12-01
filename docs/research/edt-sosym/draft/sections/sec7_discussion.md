# Discussion and Threats to Validity

## Lessons for engineering architectural digital twins

The lessons below are drawn from a Cyclone DDS counterpart; whether they carry over to broker-based middleware such as Kafka or MQTT is untested.

-   **L1: Generate the physical stand-in; do not build it by hand.** Generating the counterpart from 𝒢 gave trace links by construction (§<a href="#sec:tracelinks" data-reference-type="ref" data-reference="sec:tracelinks">[sec:tracelinks]</a>) and made the shared assumptions enumerable (Table <a href="#tab:independence" data-reference-type="ref" data-reference="tab:independence">[tab:independence]</a>).

-   **L2: Share one trace schema across simulation and observation.** Calibration and fidelity code is written once for both sides, so simulator–counterpart differences cannot come from two parsers.

-   **L3: Classify agreement before counting it, and compare against closed-form references.** Without the independence table and the structural references, Study 2’s infrastructure results (*J* = 1.000 on 14/14) would read as strong fidelity evidence; with them, they read as consistency of shared construction (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>).

-   **L4: Calibrators must abstain and report unidentifiable parameters.** Staleness windows and periodic burstiness cannot be recovered from periodic traces (Table <a href="#tab:identifiability" data-reference-type="ref" data-reference="tab:identifiability">[tab:identifiability]</a>); reporting them as calibrated would hide uncertainty.

-   **L5: Consistency checks pay off only if they compare implementations.** The parity tests between the simulator, the in-memory and the graph-database derivations found a re-derivation that implemented one rule of seven and a Rule 1 double count, both now fixed (§<a href="#sec:consistency" data-reference-type="ref" data-reference="sec:consistency">[sec:consistency]</a>).

-   **L6: Match each service to the delivery stage that can afford it.** Measured costs span sub-second graph checks to machine-hours of counterpart sweeps (Table <a href="#tab:cost" data-reference-type="ref" data-reference="tab:cost">[tab:cost]</a>).

## From digital shadow to live digital twin (R7)

The prototype reaches the batch-shadow level against its generated counterpart (Table <a href="#tab:maturity" data-reference-type="ref" data-reference="tab:maturity">[tab:maturity]</a>). Batch drift detection is implemented as ¬*C**o**n**s* (Eq. <a href="#eq:cons" data-reference-type="ref" data-reference="eq:cons">[eq:cons]</a>); while declared latency tolerances flag unperturbed single-host runs as drifted, noise-calibrated tolerances fitted from nominal baselines achieved 0/28 false positives and 24/24 true positives out of sample (§<a href="#sec:rq2" data-reference-type="ref" data-reference="sec:rq2">[sec:rq2]</a>). Three capabilities of a live twin of a deployed instance remain designed only: (1) *continuous ingestion* of OpenTelemetry-shaped telemetry tagged with project, platform and version; (2) *topology drift*, where observed (application, topic) relations that differ from $\\Gs$ produce a graph difference and an engineer-reviewed model-repair proposal, never an automatic rewrite; and (3) *engineer-in-the-loop actuation*, where accepted re-placements or configuration changes are applied only by engineers. Calibration (R5) and measured fidelity against known noise (R6) must come before live drift detection (R7), because drift is a fidelity breach on new data.

## Threats to validity

#### Construct validity.

$\\Iobs$ adopts $\\Idyn$’s delivery-loss definition rather than latency; stall-set Jaccard ignores partial loss; only $\\Idyn$ (not *I*<sup>\*</sup>, $\\Icomp$ or *I*<sub>*M*</sub>) was compared with the counterpart. The five topologies inspired by open-source systems use component and topic names from the projects’ documentation, but their rates, QoS, placement and brokers were chosen by us, and request–response interactions were mapped to topics; they are not extracted from the running systems. The ATM scenario is synthetic.

#### Internal validity.

Shared plan parameters, trigger functions and late-sample rules are bounded by Table <a href="#tab:independence" data-reference-type="ref" data-reference="tab:independence">[tab:independence]</a>. Single-machine Python emulation adds scheduling noise, guarded by the capacity gate, CPU logging and WaitSet polling; large topologies reach single-machine discovery limits, and 1 Hz CPU logging in H2.1-rep showed peak container CPU p95 near 101–102% of one core on three open-source-inspired topologies even at 0.000 median rate error. Study 2 was executed with protocol deviations (Table <a href="#tab:deviations" data-reference-type="ref" data-reference="tab:deviations">[tab:deviations]</a>), which we mitigate by qualifying its outcomes in Table <a href="#tab:study" data-reference-type="ref" data-reference="tab:study">[tab:study]</a> and faithfully replicating its primary independent latency hypothesis (H2.1-rep) with full blinding, seeded random run order, validity checks and archived traces. The Study 2 stall-rule change was informed by a Study 1 outcome (§<a href="#sec:protocol" data-reference-type="ref" data-reference="sec:protocol">[sec:protocol]</a>).

#### External validity.

All containers run on one machine over one Linux bridge: there is no propagation delay, no physical network interface and no cross-host clock behaviour, and faults are limited to process kills, pauses and `tc` ingress drops. In Studies 1–2, Python stubs stand in for application code, so latency fidelity is fidelity to the emulation’s own scheduling, not to a production network; our post-Study-2 evaluation against an independently written four-container Cyclone DDS pipeline (§<a href="#sec:rq3" data-reference-type="ref" data-reference="sec:rq3">[sec:rq3]</a>) demonstrates calibration and crash/partition testing on real CPU work and callbacks, but remains small and single-host. Brokers are emulated by relays in brokerless DDS, Kafka/MQTT/ROS 2 back-ends are not built, and Rule 7 is exercised only on `atm_two_tier` rather than across Studies 1–2. The decisive next step is a multi-host deployment and validation against a production-scale C++/ROS 2 or broker-based system under the same fault vocabulary.

#### Conclusion validity.

The scenarios are not a random sample from a defined population: eleven come from our generator’s domain templates and five were curated by us, so *p*-values describe these topologies only. With all 14 differences in one direction, the exact Wilcoxon test returns its smallest attainable value, so these *p*-values carry no information beyond the sign count; we therefore lead with sign counts and effect sizes. Study 1’s primary hypothesis could not separate the arms because, under open-loop behaviour, a publisher crash removes only its direct readers’ deliveries, which every arm and R compute from the shared plan; we read this as a design-validity lesson rather than as evidence about fidelity. Study 2 was designed with Study 1’s results known, reuses eight of its scenarios and was executed with protocol deviations (Table <a href="#tab:deviations" data-reference-type="ref" data-reference="tab:deviations">[tab:deviations]</a>); H2.1-rep restores all execution safeguards for the primary latency contrast on the same 13 full-rate topologies.
