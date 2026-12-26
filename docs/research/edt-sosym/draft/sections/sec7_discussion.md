## Discussion and Threats to Validity

### Lessons from applying the method

**Classifying mechanisms first changed our conclusions.** Without the classification and the closed-form baselines, the crash rankings would have looked like strong evidence of fidelity ($\rho > 0.9$). Where we could compare them directly, closed-form baselines explained them about as well. Similarly, an ablation showed that most of an earlier latency improvement came from sleep times in our own emulated broker relays (§5.2). In both cases, agreement would have been over-interpreted if we had only compared traces.

What remains as fidelity evidence? The clearest evidence concerns tail latency: calibrated independent stations reproduced p95 latency within 35% on 7 of 8 DDS topologies (§6.3). This was a secondary result, and it did not extend to median latency (within 25% on 4 of 8).

**When is discrete-event simulation worth its cost?** For open-loop crashes it was not needed, because $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ predicted them about as well at almost no cost. The simulator can add value only for dynamic behaviour, where our evidence differs by phenomenon:

- **Reactive cascades:** matched in three single-host applications, but by shared construction, because the simulator and the applications follow the same declared trigger policies. A closed-form baseline with these policies did about as well.
- **Steady-state timing:** on single-core DDS hosts, calibrated independent stations tracked tail latency best among the arms we tested, but median latency remained inaccurate. The shared-CPU models increased error; we have not established why, and the result applies only to the models we tested. Broker calibration on Mosquitto is unconfirmed: it gave no reliable improvement under our workloads and model assumptions, which does not rule out other calibration approaches.
- **Network partitions:** only partly modelled, because a single delay does not capture reliable replay.
- **Queue overflow and back-pressure:** not triggered in our nominal full-rate runs, and therefore not validated.

**The drift detector is usable within limits.** Comparing new runs with earlier nominal runs removes the constant simulator offset. The confirmed result covers same-session comparisons and a global $1.50\times$ slowdown on this testbed. Its demonstrated benefit is narrower tolerance at the same observed recall, rather than improved recall. The result supports the use of the detector as a monitor and says nothing about the fidelity of the simulator.

**Static tiers serve a different purpose.** $G_{\mathrm{an}}$, $I^*$ and $I_{\mathrm{comp}}$ rank components by QoS-weighted criticality and support design-time review. They are not designed to predict message loss, for which the rate-based baselines are the better choice.

**Implications for model-driven twin engineering.** Consistency between artefacts derived from one model should not be treated as sufficient evidence of fidelity. A model-driven workflow should record which counterpart mechanisms are independent of the model, which inherit its assumptions, and which are stubbed. A generated counterpart remains useful for checking consistency and executing declared policies, even where it cannot validate the simulator. We applied the method only to publish–subscribe systems, but the question it asks arises wherever both sides of a comparison are generated from one model.

### From prototype to deployed twin instance

Four artefacts are intended for reuse in a deployed digital twin instance (DTI): the metamodel, the trace schema, the calibrator with its drift detector, and the assessment method. We have not tested this transfer. A DTI would replace the generated stubs with instrumented production services. It would also need three capabilities that we have only designed: continuous telemetry ingestion, detection of topology changes with model repairs reviewed by an engineer, and actuation approved by an engineer. Once real services run, the classification in Table 4 would have to be repeated, because mechanisms that are stubbed today would become independent.

### Threats to validity

**Construct validity.** Observed impact $I_{\mathrm{obs}}$ uses the same delivery-loss definition as $I_{\mathrm{dyn}}$, and Jaccard similarity ignores partial stalls. The classification in Table 4 is our own judgement; other analysts might draw some boundaries differently. Step 3 uses no predefined equivalence margin, so “about as well” is our judgement; future applications should set a margin in advance. Latency combines shared service times with independent scheduling and transport, so part of the latency agreement may also be due to shared construction. We assess timing using p50 and p95 at fixed planned loads, not by jitter or behaviour under varying load. The five models inspired by open-source systems use documented component names, but we chose their rates, QoS and placement. The ATM model and the eight topologies generated for Part V are synthetic.

**Internal validity.** H2.3-rep and Part V have no independent timestamp from before execution (§5.2, Table S5c). Blinding and sealing protect the analysis but cannot replace such a timestamp. Part V was also repeated in full after a first sweep with empty traces, and one validity rule was changed in between. The first sweep was deleted, so our account of it rests on a local session log. The causes of the two unconfirmed results in C-H1 and C-H2 remain open. The difference between existing and new models in C-H2 was noticed after the fact and remains unexplained. Generated mechanisms can also introduce dependencies that the model lacks, as the `healthcare` split-brain showed.

**External validity.** All Docker experiments ran on one Linux workstation over a local bridge. Physical network cards, propagation delay, switches and clock skew between hosts are therefore not covered. Injected faults were limited to kills, pauses and packet drops with `tc`. The three standalone applications are small, run on a single host, were instrumented by hand, and were written by us together with their models. Kafka, C++ and ROS 2 back-ends were not tested, and Rule 7 is exercised only on `atm_two_tier`.

**Conclusion validity.** The topologies were generated or selected by hand, not sampled at random, so $p$-values describe this corpus only. The confirmatory blocks have 8 to 12 topologies. Intervals are therefore wide: zero false alarms in 12 runs is compatible with a true rate of up to 26.5%. An unconfirmed hypothesis in such a small sample is not proof that no effect exists.
