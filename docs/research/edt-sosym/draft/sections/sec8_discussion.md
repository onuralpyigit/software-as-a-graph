## Discussion and Threats to Validity

### Implications for model-driven twin engineering

**Consistency is not fidelity.** Generators make it easy to derive a simulator and a running counterpart from one model. Their agreement then shows that the generators are consistent. It does not show that the simulator is faithful. A model-driven workflow should therefore record which counterpart mechanisms are independent of the model, which inherit its assumptions, and which are stubbed. This applies wherever both sides of a comparison come from one model.

**Simple baselines should be routine.** Three of our strongest-looking results became weaker when we looked for a simpler explanation. Crash rankings with $\rho > 0.9$ were matched by formulas over the deployment plan. An earlier latency gain came mostly from sleep times in our own emulated brokers (§6.3). Tail latency on DDS was predicted almost as well by service times alone. We found the last one only because we applied our own Step 3 to our best result. We recommend choosing baselines and margins before the experiments, which we did not do.

**What remains as fidelity evidence?** For this simulator and this testbed, limited evidence for median latency on DDS and for tail latency on MQTT. For median latency on DDS, simulation clearly beat its baseline, but the error exceeded our tolerance on half of the topologies. The method therefore accepts this agreement on the other four topologies only. For tail latency on MQTT, it accepts seven of eight topologies, but the result does not support our broker model. Both tests were post hoc. This is still a useful outcome, because it prevents a claim that a plain comparison would have supported. The counterpart also remains useful: it checks that declared policies are executed correctly, and it exposes mechanisms that the model lacks, such as reconnection lag, message replay and the split-brain of replicas.

### When is discrete-event simulation worth its cost?

- **Crashes:** the closed-form baselines suffice, at almost no cost. If components react to missing inputs, the declared trigger policies must be included.
- **Tail latency:** on DDS, calibrated service times alone give a similar estimate. On MQTT, simulation helps.
- **Median latency:** simulation helps, but its accuracy must be checked for each system.
- **Network partitions:** modelled only partly, because a single delay does not capture message replay.
- **Queue overflow and back-pressure:** not triggered in our runs, and therefore not validated.

The drift detector can be used as a monitor, but it is confirmed only within one session and for a global $1.50\times$ slowdown on this testbed.

### From prototype to deployed twin instance

Four artefacts are intended for reuse in a deployed digital twin instance: the metamodel, the trace format, the calibrator with its drift detector, and the assessment method. We have not tested this transfer. An instance would replace the stubs with instrumented production services. It would also need continuous telemetry, detection of topology changes, and actuation approved by an engineer, which we have only designed. The classification in Table 5 would then have to be repeated, because mechanisms that are stubbed today would become independent.

### Threats to validity

**Construct validity.** The classification in Table 5 is our own judgement, and other analysts might draw some boundaries differently. For crashes, “about as well” has no predefined margin. For latency, the verdict depends on the margin: the confidence interval for p95 on DDS ([$+0.017, +0.064$]) includes values above 0.05, and the one on MQTT ([$+0.019, +0.159$]) includes values below it. Another margin could have led to different verdicts. Observed impact $I_{\mathrm{obs}}$ uses the same definition of delivery loss as $I_{\mathrm{dyn}}$, and Jaccard similarity ignores partial stalls. We assess timing by p50 and p95 at fixed planned loads, not by jitter or under varying load. The five models inspired by open-source systems use documented component names, but we chose their rates, QoS and placement. The ATM model and the topologies generated for the confirmatory study are synthetic.

**Internal validity.** H2.3-rep and the confirmatory study have no independent timestamp from before execution (§6.2, Table S5c). Blinding and sealing protect the analysis but cannot replace such a timestamp. The first sweep of the confirmatory study was deleted, so our account of it rests on a local session log. The service-time baseline was defined after the confirmatory results were known, although its rule was fixed before it was computed. The rule and the result were committed together, so this order cannot be verified independently. For MQTT and the standalone applications, the rule was committed and pushed before the results. We offer possible reasons for the unconfirmed results in C-H1 and C-H2, but we have not established them. In C-H1, three topologies ran at a higher load than planned.

**External validity.** All Docker experiments ran on one Linux workstation over a local bridge. Physical network cards, propagation delay, switches and clock skew between hosts are therefore not covered. Injected faults were limited to kills, pauses and dropped packets. The three standalone applications are small, run on a single host, were instrumented by hand, and were written by us together with their models. Kafka, C++ and ROS 2 back-ends were not tested, and Rule 7 is exercised only on `atm_two_tier`.

**Conclusion validity.** The topologies were generated or selected by hand, not sampled at random, so $p$-values describe this corpus only. The 16 topologies of the confirmatory study come from 14 base models and are therefore not fully independent. Its blocks have only 8 to 12 topologies, and intervals are wide: zero false alarms in 12 runs is compatible with a true rate of up to 26.5%. An unconfirmed hypothesis in such a small sample is not proof that no effect exists.
