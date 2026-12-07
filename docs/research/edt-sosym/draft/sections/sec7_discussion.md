## Discussion and Threats to Validity

### Lessons and scope of queue-flow simulation

Drawn from Cyclone DDS (broker-based Kafka/MQTT transfer is untested):

- **L1–L2 (Generate the counterpart; share one trace schema):** Generating from $\mathcal{G}$ yields trace links by construction (§4.1) and enumerable shared assumptions (Table 5); one trace schema eliminates dual-parser drift.
- **L3 (Classify independence and compare against closed-form references):** Without Table 5 and $R_{\mathrm{infra}}$, Study 2's $J = 1.000$ would read as fidelity rather than shared-construction consistency (§6.3).
- **L4–L6 (Abstain on unidentifiable parameters; test across implementations; match cost to stage):** Abstention avoids hiding uncertainty (Table 4); cross-implementation parity tests caught two real derivation bugs (§6.1); cost spans milliseconds to hours (Table 8).

**Where $I_{\mathrm{dyn}}$ adds information beyond closed-form references.** Because **R** and **$R_{\mathrm{infra}}$** match $I_{\mathrm{dyn}}$ on open-loop crash-impact ranking (§6.3), discrete-event simulation adds value only on dynamic questions—with four distinct evidence levels in this study:

1. *Steady-state latency under host contention:* **demonstrated** (S2 improves p50 on 11/13 and 8/10 unsaturated topologies and meets 35% p95 on 13/13, while missing 25% p50 on 4/13).
2. *Network partition and recovery behaviour:* **partially demonstrated** (partitions across 7 topologies and the independent pipeline exposed SPDP rediscovery lag and RTPS reliable retransmission; a scalar lag improves 3/5 held-out topologies overall and 2/5 on cross-partition loss, leaving joint SPDP+RTPS modelling open).
3. *Reactive failure cascades:* **observed only as a single divergence** on the independent pipeline (`H_perception` crash stalled `planner` in the app but not in $I_{\mathrm{dyn}}$, $J = 0.50$; Study 1's `O-react` shares trigger code by construction).
4. *Queue overflow and back-pressure saturation:* **not demonstrated** (all full-rate runs operated below emission saturation at 0.000 median rate error).

### From digital shadow to live digital twin (R7)

The built prototype reaches a batch-shadow level against its generated counterpart (Table 3), with noise-calibrated batch drift achieving 0/28 FP and 24/24 TP out of sample (§6.2). Extending to a live twin of a deployed instance requires three designed-only capabilities: (1) *continuous telemetry ingestion*; (2) *topology-drift diffing* producing engineer-reviewed repair proposals rather than automatic rewrites; and (3) *engineer-in-the-loop actuation*. Calibration (R5) and measured baseline noise (R6) must precede live drift detection (R7).

### Threats to validity

**Construct validity.** $I_{\mathrm{obs}}$ adopts $I_{\mathrm{dyn}}$'s delivery-loss definition; stall-set Jaccard ignores partial loss; only $I_{\mathrm{dyn}}$ was compared with the counterpart. The five OSS-inspired topologies use documented names with author-chosen rates, QoS and placement (not live extractions), and ATM is synthetic.

**Internal validity.** Shared assumptions are bounded by Table 5. H2.1 and H2.1-rep are only *partially* independent: shared service times set 85–99% of nominal latency scale above the 0.65–3.36 ms DDS/OS floor (§6.3). On three OSS-inspired topologies, Peak CPU p95 reached 101–102% of one core; dedicated P-core pinning confirmed intra-container Python/DDS GIL load, while the pre-specified $n = 10$ exclusion confirmed S2's p50 gain persists without saturation (8/10, HL $+0.141$, $p = 0.00684$; S0's two p95 misses occurred only on saturated topologies). Study 2's execution deviations (Table 6) are mitigated by qualifying Table 7 and replicating H2.1 under bit-exact S0/S2 code invariance (`0bbe06af` $\to$ `b8143b02`, Table S17); Study 2's pre-freeze stall-rule adjustment is audited in §6.3.

**External validity.** All containers share one machine and Linux bridge (no physical propagation delay or cross-host clock skew; faults limited to kills, pauses and `tc` drops). Studies 1–2 use Python stubs; the independently authored four-container Cyclone DDS pipeline adds real CPU work and callbacks but remains small and single-host. Brokers are emulated as relays in brokerless DDS, Kafka/MQTT/ROS 2 back-ends are unbuilt, and Rule 7 is exercised only on `atm_two_tier`. Multi-host deployment and a production-scale C++/ROS 2 or brokered system remain the key next steps.

**Conclusion validity.** Topologies are generated or author-curated rather than randomly sampled, so $p$-values describe this corpus only; at $n/n$ wins, exact Wilcoxon returns its minimum attainable $p$, so we lead with sign counts and HL intervals. Study 2 was designed after Study 1, reuses eight topologies and ran with protocol deviations (Table 6); H2.1-rep restores full safeguards on the 13 full-rate topologies.
