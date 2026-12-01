# Faithful Replication Protocol: H2.1 Steady-State Latency Fidelity (S0 vs. S2)

**Status: FROZEN (2026-12-01)** — Committed to git prior to any Docker execution (`reproduce/h2_1_faithful_replication.py sweep`). No simulator–counterpart comparison may run until all 39 scheduled runs are finalized, validity-checked, archived, and sealed in `manifest.json`.

## 1. Purpose and Scope

Study 2 (`docs/research/fidelity/PREREGISTRATION_V2.md`, commit `0bbe06af`) reported favourable results for its primary independent hypothesis **H2.1** (steady-state p50 latency error reduction from S0 to S2 across $n = 13$ full-rate $\kappa = 1$ topologies), but its runner (`reproduce/fidelity_study_v2.py`) departed from the registered protocol in four ways: fixed scenario run order, no validity checks or reruns, unblinded per-scenario simulator comparisons during the sweep, and no per-run trace archiving.

This protocol specifies a **faithful, blinded re-execution of H2.1** (`H2.1-rep`, provenance tag `[S2-rep]`) that enforces every methodological safeguard of Study 1 (`docs/research/fidelity/PREREGISTRATION.md`, commit `9f84aad9`, §10 + Amendment 1):

1. **Register first:** This file and the exact execution/analysis script (`reproduce/h2_1_faithful_replication.py`) and its unit tests (`tests/test_h2_1_faithful_replication.py`) are frozen and committed to git *before* any Docker container starts. The runner refuses to execute if `**Status: FROZEN` is absent.
2. **Seeded random run order:** All $13 \times 3 = 39$ `(scenario, rep)` runs are globally shuffled into a single deterministic schedule before run 1 begins, interleaving scenarios across wall-clock time.
3. **Validity checks with reruns:** Every Docker run is checked under Study 1 §10 + Amendment 1 (`saag.testbed.study.run_validity` + `CpuSampler` container liveness for standby-only hosts, plus 1 Hz peak host CPU p95 logging), with up to 2 deterministic retries (`MAX_ATTEMPTS = 3`) on failure.
4. **Strict two-phase blinding:** Phase 1 (`sweep`) executes Docker runs, validity checks, and archiving only; it imports no simulator, fidelity-comparison, or statistical-test code and computes no accuracy metrics. Phase 2 (`analyze`) refuses to execute until `manifest.json` is sealed with all 39 scheduled jobs finalized.
5. **Full trace archiving:** Every valid run's raw `.jsonl` telemetry is gzip-compressed alongside `run.json`, per-container CPU p95 samples, SHA-256 digests, and an append-only attempt audit log (`attempts.jsonl`).

## 2. Population ($n = 13$)

The unit of analysis is the **scenario** ($n = 13$), matching the exact full-rate ($\kappa = 1$) latency population of Study 2:

| # | Scenario | Source family | $\kappa$ |
|---:|---|---|---:|
| 1 | `iot_smart_city` | Generated domain | 1.0 |
| 2 | `healthcare` | Generated domain | 1.0 |
| 3 | `hub_and_spoke` | Generated domain | 1.0 |
| 4 | `microservices` | Generated domain | 1.0 |
| 5 | `telecom_ran` | Generated domain | 1.0 |
| 6 | `realtime_gaming` | Generated domain | 1.0 |
| 7 | `logistics_fleet` | Generated domain | 1.0 |
| 8 | `atm` | Synthetic ATM | 1.0 |
| 9 | `industrial_scada` | Generated domain | 1.0 |
| 10 | `realworld_autoware_ros2` | Open-source-inspired | 1.0 |
| 11 | `realworld_edgex` | Open-source-inspired | 1.0 |
| 12 | `realworld_homeassistant` | Open-source-inspired | 1.0 |
| 13 | `realworld_trainticket` | Open-source-inspired | 1.0 |

`realworld_cloud_microservices` runs at $\kappa = 0.744 < 1$ and is excluded by the pre-registered $\kappa = 1$ latency rule.

## 3. Experimental Procedure (Phase 1: Blinded `sweep`)

- **Counterpart configuration:** Docker + Cyclone DDS (`saag-testbed:latest`), `open_loop = True`, `qos_semantics = "dds"`, fault-free runs (`faults = []`), `duration_s = 60.0`, `warmup_s = 5.0`.
- **Repetitions:** $R = 3$ per scenario $\Rightarrow$ **39 scheduled jobs**.
- **Global seeded random run order:** The 39 `(scenario, rep)` tuples (sorted canonically first) are shuffled once with `random.Random(H21_SEED)` where `H21_SEED = 20261201`. The resulting order is written to `results/h2_1_faithful_replication/manifest.json` before run 1 begins and preserved across resume calls.
- **Deterministic seeds:** For each `(scenario, rep, attempt)`:
  - `key_seed = study.run_seed(20261201, scenario, "fault_free", str(rep))`
  - `run_seed = study.run_seed(key_seed, str(attempt))`
- **Validity checks (§10 + Amendment 1):** Immediately after each Docker run finishes (with `study.CpuSampler()` polling `docker stats` throughout the run):
  1. `run.json` must exist and `returncode == 0`.
  2. Every non-standby host must produce a non-empty `<host>.jsonl` whose last timestamp is within `max(5.0, 0.1 * duration_s) = 6.0 s` of `duration_s`.
  3. Every standby-only host (identified via `study.standby_only_hosts(plan)`, e.g., `industrial_scada` `N4`) must pass Amendment 1 container liveness via `CpuSampler.last_seen()`.
  4. Median topic publication rate error across all publishing topics over `[5.0 s, 60.0 s]` must be $\le 10\%$ (`study.attainment(...)["median_rate_error"] <= 0.10`).
  - Peak per-container CPU p95 over `[5.0 s, 60.0 s]` is logged for every run.
- **Rerun and exclusion rule:** An invalid run is retried up to 2 times (`MAX_ATTEMPTS = 3`). Every attempt (pass or fail, with exact failure reason, seed, timestamp, and CPU p95) is appended to `attempts.jsonl`. If all 3 attempts fail, that repetition is marked `valid = false` and excluded; if a scenario has 0 valid repetitions, that scenario is excluded from the primary test and reported transparently.
- **Archiving & sealing:** Each valid run's telemetry (`*.jsonl`) is concatenated in sorted filename order into `results/h2_1_faithful_replication/traces/<scenario>_rep<r>_a<a>.jsonl.gz` (compatible with `study.load_archived`), with its SHA-256 digest, `start_unix`, `duration_s`, `cpu_p95`, and `attainment` stored in `manifest.json`. Only when all 39 jobs are finalized is `manifest.json` updated with `"status": "sealed"`.

## 4. Simulator Arms and Statistical Analysis (Phase 2: `analyze`)

Phase 2 refuses to run unless `manifest.json` has `"status": "sealed"` and all archived trace SHA-256 checksums verify.

- **Simulator arms (`saag.testbed.study.ARMS`):**
  - **S0:** Published `MessageFlowSimulator` (`{}`).
  - **S2:** Per-host processing stations + DDS QoS semantics + per-process RNG streams + replica awareness (`behavior_model="open_loop"`, `deployment_model="stations"`, `qos_semantics="dds"`, `rng_streams="per_process"`, `replica_aware=True`).
- **Simulator seeds:**
  - **Primary:** 5 simulator seeds `SIM_SEEDS = (42, 123, 456, 789, 2024)` (matching Study 1, eliminating single-seed simulator variance). For each valid observed repetition $r$ and arm $A \in \{\text{S0}, \text{S2}\}$, the per-repetition error is the median over the 5 simulated traces of `compare_steady_state(trim(sim, 5.0), trim(obs_r, 5.0))["metrics"]["latency_p50"]["median_rel_error"]`. The scenario-level error $\text{err}_{A,i}$ is the median across valid repetitions $r$ of scenario $i$.
  - **Descriptive sensitivity check:** Identical calculation using single seed `seed = 42` only (exact algorithmic parity with `fidelity_study_v2.py`), logged alongside the primary result.
- **Primary confirmatory test (H2.1-rep):**
  - Paired scenario differences: $d_i = \text{err}_{\text{S0},i} - \text{err}_{\text{S2},i}$ for $i = 1, \dots, n$ ($n \le 13$; positive values favour S2).
  - One-sided exact Wilcoxon signed-rank test ($H_1: \text{median}(d) > 0$, $\alpha = 0.05$).
  - Hodges–Lehmann (HL) shift estimate with exact distribution-free 95% confidence interval, rank-biserial correlation $r$, and sign count (wins where $d_i > 0$).
  - Equivalence check by two one-sided exact Wilcoxon tests (TOST) against $\delta = \pm 0.05$.
- **Fixed claim table (unchanged from Study 2 H2.1):**

| Outcome | Criterion | Licensed Claim |
|---|---|---|
| **Better** | One-sided exact Wilcoxon $p_{\text{sup}} < 0.05$ | Under faithfully randomized, validity-checked, blinded execution, modelling per-host processing stations (S2) reduces steady-state p50 latency error relative to S0 across these topologies (reported alongside 25% tolerance attainment). |
| **Equivalent** | $p_{\text{sup}} \ge 0.05$ and TOST $p_{\text{tost}} < 0.05$ ($\delta = 0.05$) | S0 and S2 are statistically equivalent on steady-state p50 latency error within $\pm 0.05$. |
| **Worse** | $p_{\text{sup}} \ge 0.05$, $p_{\text{tost}} \ge 0.05$, $\text{HL} < 0$, 95% CI upper bound $< 0$, and two-sided $p < 0.05$ | S2 degrades steady-state p50 latency accuracy relative to S0. |
| **Inconclusive** | Otherwise | Neither superiority nor equivalence is established on these topologies. |

## 5. Pre-Registered Descriptive Analyses

Computed in Phase 2 (`analyze`) from the same sealed archived traces:

1. **p50 tolerance attainment (25%):** Count and share of scenarios with $\text{err}_{\text{p50}} \le 0.25$ for S0 and S2.
2. **S0 vs. S2 p95 latency error and 35% tolerance attainment:** Per-scenario p95 relative error for both S0 and S2 and count/share within the declared 35% p95 tolerance (closing the remaining unexecuted descriptive analysis from Study 2).
3. **Single-seed (`seed=42`) sensitivity check:** Same H2.1 statistics under `seed=42` only.
4. **Operational & validity audit:** Total attempts, rerun count, exclusion count, failure reasons, per-scenario peak container CPU p95, and total sweep wall-clock time.
