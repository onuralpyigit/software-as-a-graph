## 7. Discussion and Threats to Validity

### 7.1 Lessons for engineering architectural digital twins

The lessons below are drawn from a Cyclone DDS counterpart; whether they carry over to broker-based middleware such as Kafka or MQTT is untested.

-   **L1: Generate the physical stand-in; do not build it by hand.** Generating the counterpart from $\mathcal{G}$ gave trace links by construction (§4.1) and made the shared assumptions enumerable (Table 6).

-   **L2: Share one trace schema across simulation and observation.** Calibration and fidelity code is written once for both sides, so simulator–counterpart differences cannot come from two parsers.

-   **L3: Classify agreement before counting it, and compare against closed-form references.** Without the independence table and the structural references, Study 2’s infrastructure results ($J = 1.000$ on 14/14) would read as strong fidelity evidence; with them, they read as consistency of shared construction (§6.3).

-   **L4: Calibrators must abstain and report unidentifiable parameters.** Staleness windows and periodic burstiness cannot be recovered from periodic traces (Table 5); reporting them as calibrated would hide uncertainty.

-   **L5: Consistency checks pay off only if they compare implementations.** The parity tests between the simulator, the in-memory and the graph-database derivations found a re-derivation that implemented one rule of seven and a Rule 1 double count, both now fixed (§6.1).

-   **L6: Match each service to the delivery stage that can afford it.** Measured costs span sub-second graph checks to machine-hours of counterpart sweeps (Table 10).

### 7.2 From digital shadow to live digital twin (R7)

The prototype reaches the batch-shadow level against its generated counterpart (Table 4). Batch drift detection is implemented as $\neg\mathrm{Cons}$ (Eq. 1) but, at the declared latency tolerances, flags unperturbed single-host runs as drifted (§6.2); a usable detector needs latency tolerances derived from the counterpart’s measured noise, which we have not yet evaluated on held-out data. Three capabilities of a live twin of a deployed instance remain designed only: (1) *continuous ingestion* of OpenTelemetry-shaped telemetry tagged with project, platform and version; (2) *topology drift*, where observed (application, topic) relations that differ from $G_{\mathrm{struct}}$ produce a graph difference and an engineer-reviewed model-repair proposal, never an automatic rewrite; and (3) *engineer-in-the-loop actuation*, where accepted re-placements or configuration changes are applied only by engineers. Calibration (R5) and measured fidelity against known noise (R6) must come before live drift detection (R7), because drift is a fidelity breach on new data.

### 7.3 Threats to validity

**Construct validity.** $I_{\mathrm{obs}}$ adopts $I_{\mathrm{dyn}}$’s delivery-loss definition rather than latency; stall-set Jaccard ignores partial loss; only $I_{\mathrm{dyn}}$ (not $I^*$, $I_{\mathrm{comp}}$ or $I_M$) was compared with the counterpart. The five topologies inspired by open-source systems use component and topic names from the projects’ documentation, but their rates, QoS, placement and brokers were chosen by us, and request–response interactions were mapped to topics; they are not extracted from the running systems. The ATM scenario is synthetic.

**Internal validity.** Shared plan parameters, trigger functions and late-sample rules are bounded by Table 6. Single-machine Python emulation adds scheduling noise, guarded by the capacity gate, CPU logging and WaitSet polling; large topologies reach single-machine discovery limits. The Study 2 stall-rule change was informed by a Study 1 outcome (§5.3).

**External validity.** All containers run on one machine over one Linux bridge: there is no propagation delay, no physical network interface and no cross-host clock behaviour, and faults are limited to process kills, pauses and `tc` ingress drops. Python stubs stand in for application code, so latency fidelity is fidelity to the emulation’s own scheduling, not to a production network. Brokers are emulated by relays in brokerless DDS, Kafka/MQTT/ROS 2 back-ends are not built, and Rule 7 is not exercised by any study scenario. The decisive next step is a multi-host deployment and validation against an independently written DDS or ROS 2 application under the same fault vocabulary.

**Conclusion validity.** The scenarios are not a random sample from a defined population: eleven come from our generator’s domain templates and five were curated by us, so $p$-values describe these topologies only. With all 14 differences in one direction, the exact Wilcoxon test returns its smallest attainable value, so these $p$-values carry no information beyond the sign count; we therefore lead with sign counts and effect sizes. Study 1’s primary hypothesis could not separate the arms because, under open-loop behaviour, a publisher crash removes only its direct readers’ deliveries, which every arm and R compute from the shared plan; we read this as a design-validity lesson rather than as evidence about fidelity. Study 2 was designed with Study 1’s results known and reuses eight of its scenarios.

---

← [sec6_evaluation](sec6_evaluation.md) | [Index](../draft.md) | [sec8_conclusion](sec8_conclusion.md) →
