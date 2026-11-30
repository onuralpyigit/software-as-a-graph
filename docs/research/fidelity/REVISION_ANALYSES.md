# Post-Hoc Revision Analyses (SoSyM revision, 2026-11-30)

**Status: post hoc and exploratory. Not part of the Study 1 or Study 2 pre-registration.** Produced by [`reproduce/edt_revision_analyses.py`](../../../reproduce/edt_revision_analyses.py) from saved study artefacts (no counterpart runs); raw output in `results/edt_revision/analyses.json`. Motivated by the review in [../edt-sosym/PEER_REVIEW.md](../edt-sosym/PEER_REVIEW.md) (M3, M4, M7).

Rule 1 parity (A4): `tests/test_simulation_dependency_derivation.py::test_derivation_matches_repository_edge_set` passes on `atm`, `microservices`, `hub_and_spoke`, `av` and `data/network/atm_two_tier_system.json` (arc for arc, weight for weight); the former in-memory double count is fixed.

## A1–A3. Post-Hoc Structural Reference for Infrastructure Crashes (`[PH]`)

R_infra is computed from the deployment plan alone: a crash stalls the publishing components it removes (a host's single-hosted residents; nothing for a broker) and loses their deliveries plus those of topics routed only by failed brokers, as a share of declared deliveries to surviving readers. **(a)** Study 1 observed counterpart (rep 0), both scorers vs. $I_{\mathrm{obs}}$; stall $J$ under the current stall rule on both sides, old (Study 1) rule in parentheses where it differs.

| Scenario | Targets | Brokers stalling none | $\rho$ S2 | $\rho$ R_infra | $J$ S2 | $J$ R_infra |
|---|---:|---:|---:|---:|---:|---:|
| `iot_smart_city` | 37 | 6/6 | 0.993 | 0.994 | 0.898 | 0.965 |
| `healthcare` | 12 | 3/3 | 0.972 | 0.993 | 0.905 (0.282) | 0.988 |
| `hub_and_spoke` | 15 | 2/2 | 0.904 | 0.921 | 0.933 | 1.000 |
| `microservices` | 22 | 6/6 | 0.995 | 0.997 | 0.955 | 1.000 |
| `telecom_ran` | 29 | 8/8 | 0.953 | 0.989 | 0.920 | 0.982 |
| `realtime_gaming` | 18 | 5/5 | 0.989 | 0.993 | 0.944 | 1.000 |
| `logistics_fleet` | 26 | 7/7 | 0.997 | 0.994 | 0.962 | 1.000 |
| `atm` | 13 | 5/5 | 0.978 | 0.901 | 1.000 | 1.000 |
| **Median** | | **42/42** | **0.984** | **0.993** | **0.939** | **1.000** |

**(b)** Study 2 simulated side only (no per-target observations were stored): agreement of S2 with R_infra, seed 42.

| Scenario | Targets | Brokers with empty S2 stall set | $\rho$(S2, R_infra) | $J$(S2, R_infra) |
|---|---:|---:|---:|---:|
| `atm` | 13 | 5/5 | 0.912 | 1.000 |
| `healthcare` | 12 | 3/3 | 0.972 | 0.917 |
| `hub_and_spoke` | 15 | 2/2 | 0.961 | 0.933 |
| `industrial_scada` | 30 | 4/4 | 0.994 | 0.967 |
| `iot_smart_city` | 37 | 6/6 | 0.995 | 0.897 |
| `logistics_fleet` | 26 | 7/7 | 0.997 | 0.962 |
| `microservices` | 22 | 6/6 | 0.994 | 0.955 |
| `realtime_gaming` | 18 | 5/5 | 0.992 | 0.944 |
| `realworld_autoware_ros2` | 9 | 3/3 | 0.996 | 0.978 |
| `realworld_cloud_microservices` | 9 | 4/4 | 0.881 | 1.000 |
| `realworld_edgex` | 9 | 3/3 | 0.996 | 1.000 |
| `realworld_homeassistant` | 9 | 3/3 | 0.979 | 1.000 |
| `realworld_trainticket` | 9 | 3/3 | 1.000 | 1.000 |
| `telecom_ran` | 29 | 8/8 | 0.948 | 0.924 |
| **Median** | | | **0.993** | **0.964** |

**(c)** Drift detection at the declared tolerances, split by metric family. Unperturbed pool: Study 1 fault-free baselines (5 per scenario) and the last nominal run of the drift evaluation; perturbed pool: the surviving perturbed evaluation runs of the drift evaluation and of Study 2. No thresholds were tuned.

| Conditions | Flag rate, unperturbed (FP) | Flag rate, perturbed (TP) |
|---|---:|---:|
| Any (as deployed) | 100% | 100% |
| Delivery family (topic rate, delivery rate, deadline misses) | 12% | 100% |
| Latency family (p50, p95) | 100% | 100% |
| Runs | 43 | 17 |

## A5. Study 2 Registered Plan vs. Execution

| Item | Registered | Executed |
|---|---|---|
| Counterpart runs | 300–360 | 853 (42 latency, 741 infrastructure, 28 calibration, 42 omission) |
| Machine time | 5–7 h | 17.95 h |
| Descriptive analyses | partition rediscovery lag; drift TP/FP on H2.3 runs; S0 p95 attainment | not executed (drift TP/FP computed post hoc, the drift table above) |
| Trace archiving | as Study 1 | not done; per-scenario medians only |
| Run order, validity checks, blinding | seeded random order; ≤ 2 reruns; no comparison before sweep end | fixed order; no validity checks; comparisons computed per scenario as it finished |

Full record: [../fidelity/RESULTS_V2.md §4](../fidelity/RESULTS_V2.md) and [../fidelity/REVISION_ANALYSES.md](../fidelity/REVISION_ANALYSES.md).
