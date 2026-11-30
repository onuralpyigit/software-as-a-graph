## Abstract

**Context.** Distributed publish–subscribe systems fail through cascades, broker or host outages and partitions that emerge only when deployed. Architectural digital twins can answer pre-deployment what-if questions and check models against observed behaviour, yet rarely offer formalised transformations or measured fidelity.

**Objective.** We present a model-driven method centred on one typed multi-view graph metamodel. One instance generates derived analysis views, structural inputs for four failure simulators, and a containerised Data Distribution Service (DDS) counterpart. Calibration and fidelity evaluation target the queue-flow simulator. The built system is a *batch digital shadow*, bounding claims to middleware, timing and transport behaviour under declared application behaviour.

**Method.** We contribute enforced view separation (103 automated invariants), an exogenous model-to-system transformation generating a Cyclone DDS deployment with trace links and unified faults, a system-to-model calibrator with identifiability limits, and independence-bounded validation across two pre-registered studies.

**Results.** Calibration recovers rates within 3%, service times within 1% and observable trigger policies at 100% accuracy, discloses unidentifiable parameters, and cuts perturbed delivery error by 77–96%. Partition testing reveals a 6 s peer-rediscovery delay absent from simulation. Study 1 ($n = 8$) saturates at the noise ceiling; Study 2 ($n = 14$) confirmatorily improves median latency ($p = 0.00061$), infrastructure crash rankings ($\rho = 0.979$), stall sets ($J = 1.000$) and perturbed calibration ($p = 0.00049$).

**Conclusion.** Architectural digital twins can be engineered as auditable bidirectional transformations with measured, bounded fidelity.

**Keywords:** Digital twin engineering; Architectural models; Model-driven engineering; Multi-view modelling; Model transformations; Publish–subscribe middleware; DDS; Simulation fidelity; Calibration; Container-based testbed.

---

[Index](../draft.md) | [§1 Introduction](sec1_introduction.md) →
