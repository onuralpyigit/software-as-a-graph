## 7. Discussion and Threats to Validity

### 7.1 Lessons for engineering architectural digital twins

Although demonstrated on Cyclone DDS, the following six model-driven engineering lessons generalise broadly across publish–subscribe and distributed middleware twins (ROS 2, Kafka, MQTT, service meshes):
- **L1: Generate the physical stand-in; do not build it by hand.** Generating the counterpart from $\mathcal{G}$ preserves traceability (§4.1), co-evolution and the shared assumptions enumerated in Table 4.
- **L2: Share one trace schema across simulation and observation.** Writing S2M calibration and fidelity once for both sides eliminates dual-parser drift; it is cheapest to do early and most expensive to retrofit later.
- **L3: Fidelity evidence requires an independence analysis and a claim table.** Table 4 and Supplement Table S5 show that shared-plan agreement alone is not validation evidence; the strongest evidence comes from independent rows (stall sets, liveliness, partition rediscovery, latency).
- **L4: Calibrators must abstain and report unidentifiable parameters.** Table 3 separates realistic-scale evidence from unit round trips and avoids presenting unobservable staleness windows or periodic burstiness as calibrated.
- **L5: Make consistency debt visible.** One model instance is not enough: CI parity checks (§6.1) catch silent re-derivation bugs, while an explicit debt register records remaining divergences.
- **L6: Match each service to its rung on the cost ladder.** Using sub-second gates per commit, queue-flow screening, $\approx 48$–54 min/probe Docker `hybrid-verify` for milestone triage, and machine-hour counterpart sweeps for periodic validation (Table 6) keeps the twin viable in CI/CD.

### 7.2 From digital shadow to live digital twin (R7)

The twin reaches the batch-shadow level (Table 2), with batch parameter/behavioural drift detection (`detect_drift`, `diagnose_fault_residuals`) and incremental EMA re-calibration (`update_profile`) evaluated on perturbed Docker counterparts (§6). That evaluation showed delivery drift and latency drift must be thresholded independently, since a single machine can exhibit latency drift over 25% while delivery remains within 0.3% median error (0.3–2.9%). Three live-twin capabilities remain *designed* (stated in requirements voice): (1) *continuous ingestion* of OTel-shaped telemetry tagged with project, platform and version; (2) *topology drift*, where observed (application, topic) relationships differing from $G_{\mathrm{struct}}$ produce a graph diff and an engineer-reviewed *model-repair proposal* (never an automatic rewrite); and (3) *engineer-in-the-loop actuation*, where accepted re-placements or configuration changes are pushed only through engineers rather than autonomous production actuation. Building calibration (R5) and measured fidelity against known noise (R6) prior to live drift detection (R7) is forced: drift is a fidelity breach on new data.

### 7.3 Threats to validity

**Construct validity.** $I_{\mathrm{obs}}$ adopts $I_{\mathrm{dyn}}$'s delivery-loss definition rather than latency; stall-set Jaccard ignores partial loss; and only $I_{\mathrm{dyn}}$ (not $I^*$, $I_{\mathrm{comp}}$ or $I_M$) was compared against the counterpart.

**Internal validity.** Shared plan parameters, trigger functions and late-sample rules are bounded by Table 4. Single-machine Python emulation adds scheduling noise, guarded against by the capacity gate, CPU logging and WaitSet polling, though large topologies (e.g. `enterprise`) reach single-machine discovery limits (§5.3).

**External validity.** All counterparts use generated timing stubs over real Cyclone DDS rather than a physical production system. Broker semantics are relay-emulated, Kafka/MQTT/ROS 2 back-ends are not built, and real application business logic is not tested. This is a deliberate and explicitly bounded pre-deployment trade-off (§5.2); the key next external step is to validate against an independently written DDS or ROS 2 application under the same fault vocabulary.

**Conclusion validity.** In Study 1 ($n = 8$ after blinded Amendment 2), exact Wilcoxon floors kept H2 from clearing Holm ($p = 0.016 > 0.0125$) and allowed noisy `hub_and_spoke` ($C_s = 0.66$) to decide H1; moreover, O-open publisher crashes mainly exercised dependent rows of Table 4, explaining the tie with R. Study 2 ($n = 13$–$14$) addressed both limitations on independent rows, achieving confirmatory significance for latency (H2.1), infrastructure crashes and stall sets (H2.2a/b) and perturbed calibration (H2.3). Grey-failure omission error (H2.4) remained non-significant because 10 s $p = 0.5$ omissions on open-loop publishers produce small impact magnitudes where both S2 and the crash reference sit within 0.001–0.028.

---

← [§6 Evaluation](sec6_evaluation.md) | [Index](../draft.md) | [§8 Conclusion](sec8_conclusion.md) →
