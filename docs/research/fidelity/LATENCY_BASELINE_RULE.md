# Latency Baselines for MQTT and for the Standalone Applications: Rule

**Written 2026-12-27 and committed before any of the results below were computed.** The results are added in a later commit.

This rule extends the service-time baseline of Table S31 (`reproduce/latency_baselines.py`). It is **post hoc**. We already know:

- all results of C-H2 (Table S28b), including that the simulator with planned broker times is within 35% (p95) on 7 of 8 topologies;
- the result of the baseline *without* a broker on MQTT (Table S31), which is not a fair test;
- the latency errors of the simulator on the three standalone applications (Tables S15, S25 and S27).

## 1. MQTT (the 32 runs of C-H2)

**Baseline.** Latency = broker service time + subscriber service time. The two are independent. There is no queueing, no transport and no simulated time. The p50 and p95 of a topic are quantiles over its subscribers, weighted equally.

- The broker of a topic is its first routing broker, as in the simulator. A topic without a route has no broker time.
- Broker times are exponential, as in the simulator.
- The planned mean broker time is the target utilisation divided by the message rate of the topics that the broker carries, as in the simulator. The deployment plan also counts topics for which a broker is only the standby, so its own values can be smaller (column "Plan Broker" in Table S28b).

Each baseline uses the same service times as the simulator version it is compared with:

| Baseline | Application times | Broker times | Simulator version |
|---|---|---|---|
| `broker_plan` | planned | planned | `S2` (planned broker times) |
| `broker_abstain` | fitted | planned | `S3_abstain` (abstaining calibration) |
| `broker_transit` | fitted | fitted (M/M/1) | `S3_transit` (transit calibration) |

**Decision.** The rule is the one used for DDS. The simulator *adds value* if the Hodges–Lehmann estimate of its advantage is above 0.05 and the one-sided exact Wilcoxon test gives p < 0.05. An advantage of at most 0.05 is *below the margin* and is not counted; this does not prove equivalence. Anything else is *inconclusive*. The p-values are not corrected for multiple tests.

- **`broker_plan` against `S2` for p95 decides** the open question in the paper: does the tail-latency agreement on 7 of 8 topologies count?
- The other five comparisons are reported next to it, whatever they show.
- If the simulator adds value, the agreement counts as limited, post hoc evidence, and only on the topologies within the tolerance (25% for p50, 35% for p95). Otherwise it is not counted.

## 2. Standalone applications

- **DDS pipeline and DDS mesh:** the service-time baseline with fitted application times, against the calibrated simulator.
- **MQTT building automation:** `broker_transit`, against transit calibration.
- **Traces.** The mesh and the MQTT application use their archived calibration run and three evaluation runs. The pipeline has no such traces any more, because its runs overwrote each other. We repeat its four fault-free runs with the original settings (`reproduce/independent_dds_latency_repeat.py`) and report the simulator errors of the repeat next to the original ones.

**No verdict.** One application gives one value per metric, so no test is possible. We report whether the advantage exceeds 0.05, but we do not count the result as fidelity evidence, whatever it shows.

---

## Added with the results (the rule above is unchanged)

Results: Table S31 of the [supplement](../edt-sosym/SUPPLEMENT.md) and `results/latency_baselines/results.json`. The column of Table S28b mentioned in Section 1 is called "Plan / Obs. Broker ms".
