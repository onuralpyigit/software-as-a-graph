## Discussion and Threats to Validity

### Lessons and scope of discrete-event simulation

Drawn from Cyclone DDS (transfer to Kafka/MQTT remains untested), three engineering lessons stand out: (1) *generate the counterpart and share one trace schema*, yielding trace links by construction (§4.1), enumerable shared assumptions (Table 4) and zero parser drift; (2) *bound independence, ablate bundled changes and check closed-form references*, preventing shared-construction consistency ($J = 1.000$) from masquerading as fidelity and separating broker-relay gains from host-CPU contention (Table 5); and (3) *abstain explicitly, validate strictly and tier cost*, surfacing unidentifiable parameters (§4.2), catching three silent defects (§6.1) and matching service cost to delivery stage (Table 7).

Because $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ match $I_{\mathrm{dyn}}$ on open-loop crash ranking (§6.3), discrete-event simulation earns its keep strictly on dynamic questions, across four evidence levels: (1) *steady-state latency across broker hops and CPU contention*—**mechanistically separated and demonstrated** (broker relays under sleep stubs; host-CPU pools under 1-core CPU-burning caps, with a SimPy vs. CFS residual at moderate load); (2) *network partitions*—**partially demonstrated** (exposing SPDP lag and RTPS retransmission); (3) *reactive cascades*—**confirmed on one small non-stub pipeline** (larger non-linear systems remain open); and (4) *queue overflow/back-pressure*—**not demonstrated** under nominal full-rate operation.

### From batch digital shadow to live digital twin

The prototype reaches a batch-shadow level against its generated counterpart (§3.2). Extending it into a live DTI of a deployed system requires three designed-only capabilities: continuous telemetry ingestion via standard OpenTelemetry collectors, topology-drift diffing proposing engineer-reviewed repairs rather than silent rewrites, and engineer-in-the-loop actuation. Calibration and baseline noise measurement must precede live drift detection, balancing false-positive suppression against regression sensitivity.

### Threats to validity

**Construct validity.** $I_{\mathrm{obs}}$ adopts $I_{\mathrm{dyn}}$'s delivery-loss definition; Jaccard ignores partial stalls; counterpart validation covers $I_{\mathrm{dyn}}$ only. The five OSS-inspired topologies use documented names with author-chosen rates, QoS and placement (not live extractions), and ATM is synthetic. Widening drift tolerances (57–105% p50) suppresses baseline FPs at the cost of reduced moderate-regression sensitivity.

**Internal validity.** Shared assumptions are bounded by Table 4. Steady-state latency is only partially independent because shared service times set 85–99% of nominal scale above the 0.65–3.36 ms DDS/OS floor; our ablation and CPU controls isolate broker relays from host-CPU contention and expose SimPy vs. CFS residuals. Intra-container GIL saturation on three topologies was verified via P-core pinning and the $n = 10$ unsaturated exclusion ($p = 0.0068$). Study 2's deviations (Table S12) are mitigated by qualifying unreplicated rows in Table 6 and faithfully replicating H2.1 and H2.3 under verified code invariance (Table S17).

**External validity.** Containers share one host and Linux bridge (no physical propagation delay or clock skew; faults limited to kills, pauses and `tc` drops). Studies 1–2 use Python stubs; the standalone DDS pipeline adds real IDL structs and SHA-256 CPU work but remains small ($n = 3$ linear hosts) and manually instrumented. Brokers are relay-emulated in brokerless DDS, Kafka/MQTT/ROS 2 back-ends are unbuilt, and Rule 7 is exercised only on `atm_two_tier`.

**Conclusion validity.** Topologies are generated or author-curated rather than randomly sampled, so $p$-values describe this corpus only; at $n/n$ wins we lead with sign counts and HL intervals. Scenario-level drift CIs ($n = 11$ unique topologies) remain appropriately wide ([0.0%, 28.5%] FP), and H2.1-rep/H2.3-rep restore all registered safeguards on both headline claims.
