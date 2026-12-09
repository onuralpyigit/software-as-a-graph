## Discussion and Threats to Validity

### Lessons and scope of discrete-event simulation

Drawn from our Cyclone DDS evaluation (transfer to Kafka or MQTT remains untested), three practical engineering lessons stand out:

1. **Generate the counterpart and share one trace schema.** Compiling containers from $\mathcal{G}$ gives trace links by construction (§4.1), makes shared assumptions enumerable (Table 5) and eliminates dual-parser drift.
2. **Bound independence, ablate bundled changes and check closed-form references.** Checking closed-form baselines stopped shared-construction consistency ($J = 1.000$) from masquerading as fidelity. Ablating simulator additions exposed the broker-relay confound (Table 7, Table S22) and clarified how QoS-weighted static tiers ($G_{\mathrm{an}}, I^*, I_{\mathrm{comp}}$) complement rate-aware dynamic tiers (Table S23).
3. **Abstain explicitly, subtract systematic bias and tier service cost.** Abstention prevents fabricated parameter fits, baseline-relative drift avoids 57–105% latency tolerance inflation (§6.2), automated checks caught three silent defects (§6.1), and tiering services aligns verification cost with delivery cadence (Table 10).

Because closed-form $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ match $I_{\mathrm{dyn}}$ on open-loop crash rankings (§6.3), discrete-event simulation earns its keep strictly on dynamic questions. Our evidence places four dynamic phenomena at distinct maturity levels:

- **Steady-state latency across broker hops and CPU contention (mechanistically separated):** Emulated broker relays drive sleep-stub gains. Under single-core CPU caps on both brokered and native brokerless DDS, host-CPU pools reduce error on contended topologies while exposing non-preemptive SimPy vs. preemptive Linux CFS residuals.
- **Network partitions (partially demonstrated):** Partition sweeps exposed SPDP rediscovery lag and RTPS reliable retransmission, showing both must be modelled jointly.
- **Reactive cascades (confirmed on two standalone Cyclone DDS apps):** Including a seven-container branching/fan-in mesh ($n = 6$, $\rho = 1.000$, $J = 1.000$), $I_{\mathrm{dyn}}$ predicted selective `all_of`/`any_of` stalls accurately.
- **Queue overflow and back-pressure (not demonstrated):** Neither occurred under nominal full-rate operation.

### From batch digital shadow to live digital twin

The built prototype reaches a batch-shadow level against its emulated counterpart (§3.2). Extending it into a live digital twin instance (DTI) of a deployed system requires three designed-only capabilities:

1. *Continuous telemetry ingestion* through standard OpenTelemetry collectors.
2. *Topology-drift diffing* that proposes engineer-reviewed model repairs rather than silent rewrites.
3. *Engineer-in-the-loop actuation* to keep deployment changes auditable.

Calibration and same-session baseline-relative referencing must precede live drift detection so genuine host-load shifts are separated from constant simulator bias.

### Threats to validity

**Construct validity.** Observed impact $I_{\mathrm{obs}}$ adopts $I_{\mathrm{dyn}}$'s delivery-loss definition, and Jaccard similarity ignores partial stalls. Trace-level fidelity covers $I_{\mathrm{dyn}}$ only, whereas $G_{\mathrm{an}}$, $I^*$ and $I_{\mathrm{comp}}$ are benchmarked on crash rankings (Table S23). The five OSS-inspired topologies borrow documented component names with author-chosen rates, QoS and placement rather than live extractions, and ATM is synthetic. Finally, raw noise-calibrated tolerances inflate p50 latency bounds to 57–105%; baseline-relative drift restores 25% tolerances but assumes nominal baselines reflect current host load (as shown by one cross-session false positive on saturated `autoware`).

**Internal validity.** Shared model–counterpart assumptions are bounded upfront in Table 5. Steady-state latency is only partially independent: shared service times determine 85–99% of nominal scale above the 0.65–3.36 ms DDS/OS floor. Our ablation and native brokerless control further confirm that M2S-emulated broker relays—not native DDS transport—drove H2.1-rep's sleep-stub gain. Explicit single-core CPU controls isolate host-CPU contention while exposing large residuals (up to 89%) caused by SimPy's non-preemptive scheduling versus Linux CFS. Intra-container GIL saturation on three topologies was checked via P-core pinning and the $n = 10$ unsaturated subset ($p = 0.0068$). Study 2's protocol deviations (Table S12) are mitigated by separating unreplicated rows in Table 9 and replicating H2.1 and H2.3 under verified code invariance (Table S17).

**External validity.** All containers share one host and one Linux bridge, omitting physical propagation delay and cross-host clock skew; fault injection is limited to kills, pauses and `tc` drops. Studies 1–2 execute Python timing stubs. Our two independently written Cyclone DDS apps (four-container linear and seven-container branching/fan-in mesh) use real IDL structs and SHA-256 CPU work with zero SaG imports, but remain author-written, single-host and manually instrumented. Brokers are relay-emulated over brokerless DDS, native Kafka/MQTT/ROS 2 back-ends are not yet built, and Rule 7 is exercised only on `atm_two_tier`.

**Conclusion validity.** Corpus topologies are generated or author-curated rather than randomly sampled, so $p$-values describe this corpus only. When $n/n$ topologies move in the same direction, we lead with sign counts and Hodges–Lehmann intervals rather than $p$-values. Scenario-level drift CIs ($n = 8$–$11$ unique topologies) remain appropriately wide, and H2.1-rep and H2.3-rep restore all registered safeguards on both headline claims.
