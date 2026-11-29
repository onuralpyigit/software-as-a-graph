## 7. Discussion and Threats to Validity

### 7.1 Lessons for engineering architectural digital twins

Although demonstrated on Cyclone DDS, six model-driven engineering lessons generalise across publish–subscribe and distributed middleware twins (ROS 2, Kafka, MQTT, service meshes):
- **L1: Generate the physical stand-in; do not build it by hand.** Generating the counterpart from $\mathcal{G}$ ensures traceability (§4.1), co-evolution and enumerable shared assumptions for Table 4.
- **L2: Share one trace schema across simulation and observation.** Writing S2M calibration and fidelity once for both sides eliminates dual-parser drift; it is cheapest early and costliest to retrofit.
- **L3: Fidelity evidence requires an independence analysis and claim table.** Table 4 and Supplement Table S5 prevent mistaking shared-plan agreement for validation; informative evidence lies strictly in independent rows (stall sets, liveliness, partition rediscovery, latency).
- **L4: Calibrators must abstain and disclose unidentifiable parameters.** Table 3 keeps realistic-scale evidence separate from unit round trips and prevents presenting unobservable staleness windows or periodic burstiness as calibrated.
- **L5: Make consistency debt visible.** One model instance is not enough; CI parity checks (§6.1) catch silent re-derivation bugs while an explicit debt register documents unfixed divergences.
- **L6: Match each service to its rung on the cost ladder.** Sub-second gates per commit, queue-flow screening, $\approx$48–54 min/probe Docker `hybrid-verify` for milestone triage, and machine-hour counterpart sweeps for periodic twin validation (Table 6) keep the twin viable in CI/CD.

### 7.2 From digital shadow to live digital twin (R7)

The twin reaches the batch-shadow level (Table 2), with batch parameter/behavioural drift detection (`detect_drift`, `diagnose_fault_residuals`) and incremental EMA re-calibration (`update_profile`) evaluated on perturbed Docker counterparts (§6). That evaluation showed that delivery drift and latency drift must be thresholded separately because single-machine latency can exceed 25% even when delivery agrees within 0.3% median error (0.3–2.9%). Three live-twin capabilities remain *designed* (stated in requirements voice): (1) *continuous ingestion* of OTel-shaped telemetry tagged with project, platform and version; (2) *topology drift*, where observed (application, topic) relations differing from $G_{\mathrm{struct}}$ produce a graph diff and an engineer-reviewed *model-repair proposal*, never an automatic rewrite; and (3) *engineer-in-the-loop actuation*, pushing accepted re-placements or configuration changes only through engineers rather than autonomous production actuation. Building calibration (R5) and measured fidelity with known noise (R6) before live drift detection (R7) is forced: drift is a fidelity breach on new data.

### 7.3 Threats to validity

**Construct validity.** $I_{\mathrm{obs}}$ adopts $I_{\mathrm{dyn}}$'s delivery-loss definition rather than latency; stall-set Jaccard ignores partial loss; and only $I_{\mathrm{dyn}}$ (not $I^*$, $I_{\mathrm{comp}}$ or $I_M$) was compared against the counterpart.

**Internal validity.** Shared plan parameters, trigger functions and late-sample rules are bounded by Table 4. Single-machine Python emulation adds scheduling noise, guarded by the capacity gate, CPU logging and WaitSet polling, though large topologies like `enterprise` hit single-machine discovery limits (§5.3).

**External validity.** All counterparts use generated timing stubs over real Cyclone DDS rather than a physical production system; broker semantics are relay-emulated, Kafka/MQTT/ROS 2 back-ends are not built, and real application business logic is untested. While this is an intentional, explicitly bounded pre-deployment trade-off (§5.2), validating against an independently written DDS or ROS 2 application under the same fault vocabulary is the key next external step.

**Conclusion validity.** In Study 1 ($n = 8$ after blinded Amendment 2), exact Wilcoxon floors prevented H2 from clearing Holm ($p = 0.016 > 0.0125$) and allowed noisy `hub_and_spoke` ($C_s = 0.66$) to decide H1; moreover, O-open publisher crashes exercised mainly dependent rows of Table 4, explaining the tie with R. Study 2 ($n = 13$–$14$) addressed both limitations on independent rows, reaching confirmatory significance on latency (H2.1), infrastructure crashes and stall sets (H2.2a/b) and perturbed calibration (H2.3), while gray-failure omission error (H2.4) remained non-significant because 10 s $p = 0.5$ omissions on open-loop publishers produce small impact magnitudes where both S2 and the crash reference sit within 0.001–0.028.

---

← [§6 Evaluation](sec6_evaluation.md) | [Index](../draft.md) | [§8 Conclusion](sec8_conclusion.md) →
