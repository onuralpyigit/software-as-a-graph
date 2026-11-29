## Abstract

**Context.** Distributed publish–subscribe systems (DDS, ROS 2, Kafka) fail through non-local cascades, broker or host outages, and partitions that appear only in the assembled deployment. Architectural digital twins can answer pre-deployment what-if questions and check models against observed behaviour, yet they are still built ad hoc with rarely formalised transformations or measured fidelity.

**Objective.** We present a model-driven engineering method for architectural digital twins centred on one typed multi-view graph metamodel. One model instance generates every artefact: derived analysis views ($G_{\mathrm{an}}$), structural simulator inputs ($G_{\mathrm{struct}}$) for four failure simulators, and an executable Docker + Cyclone DDS counterpart. Calibration and fidelity comparison apply to the discrete-event queue-flow simulator ($I_{\mathrm{dyn}}$). The implemented system reaches a *batch digital shadow*, with all fidelity claims bounded to middleware, timing and transport behaviour under declared application behaviour.

**Method.** We contribute four modelling building blocks: (1) enforced structural/analysis view separation checked by 103 CI invariants; (2) an exogenous model-to-system (M2S) transformation generating a Docker + Cyclone DDS deployment with trace links and a unified fault vocabulary; (3) a system-to-model (S2M) calibrator over a shared OpenTelemetry-shaped trace schema with explicit identifiability limits; and (4) an independence-bounded validation method executed in two frozen pre-registered studies.

**Results.** Calibration on a 74-component ATM scenario recovers topic rates within 3%, service times within 1%, and observable trigger policies with 100% accuracy while disclosing unidentifiable parameters (staleness window; periodic burstiness). Under rate and service-time perturbations on three Docker counterparts, batch calibration cuts delivery error by 77–96% and latency error by 10–63% with monotonic EMA convergence. A partition test exposes a $\approx 6$ s Cyclone DDS peer-rediscovery delay absent from $I_{\mathrm{dyn}}$. In Study 1 ($n = 8$, 2,738 runs), open-loop publisher ranking is *inconclusive* (HL $+0.014$, CI $[-0.002, 0.094]$) because all arms and a closed-form reference saturate at the noise ceiling ($\rho \approx 0.92$ vs. $0.93$). In Study 2 ($n = 14$, including five real-world OSS topologies), targeting independent dimensions confirmatorily improves steady-state p50 latency ($n = 13$, $p = 0.00061$, median $0.376 \to 0.258$), reproduces broker/host crash rankings ($\rho = 0.979$) and stall sets ($J = 1.000$ on 14/14, Holm $p = 0.00049$), and validates perturbed S2M calibration (14/14 improved, Holm $p = 0.00049$), while gray-failure omission error is non-significant ($p = 0.542$).

**Conclusion.** Architectural digital twins can be engineered as auditable bidirectional transformations around one metamodel with fidelity treated as a measured, bounded property. Continuous ingestion, topology-drift repair and actuation remain designed for future live-twin operation.

**Keywords:** Digital twin engineering; Architectural models; Model-driven engineering; Multi-view modelling; Model transformations; Publish–subscribe middleware; DDS; Simulation fidelity; Calibration; Container-based testbed.

---

[Index](../draft.md) | [§1 Introduction](sec1_introduction.md) →
