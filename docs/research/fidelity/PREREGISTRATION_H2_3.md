# Faithful Replication Protocol: H2.3 Perturbed-Counterpart S2M Calibration (S2 vs. S3)

**Status: FROZEN (2026-12-08)** — Written prior to any Docker execution (`reproduce/h2_3_faithful_replication.py sweep`). No simulator–counterpart comparison or S2M calibration scoring may run until all 28 scheduled runs (14 topologies × 2 disjoint perturbed runs: `cal` and `eval`) are finalized, validity-checked, gzip-archived, and sealed in `manifest.json`.

## 1. Purpose and Scope

Study 2 (`docs/research/fidelity/PREREGISTRATION_V2.md`, commit `0bbe06af`) reported favourable parameter-recovery results for **H2.3** (S2M calibration cutting per-reader delivery error from S2 to S3 on perturbed counterparts across $n = 14$ topologies), but Study 2 ran in fixed order without validity checks/reruns, blinding, or trace archiving. This protocol specifies a **faithful, blinded re-execution of H2.3** (`H2.3-rep`, provenance tag `[S2-rep]`) enforcing all five safeguards of `PREREGISTRATION_H2_1.md`:

1. **Register first:** Runner refuses to execute unless this file carries `**Status: FROZEN`.
2. **Seeded random run order:** All $14 \times 2 = 28$ `(scenario, role)` jobs (`role` $\in \{\text{cal}, \text{eval}\}$) are globally shuffled with `H23_SEED = 20261208` before run 1 begins.
3. **Validity checks with reruns:** Every Docker run is checked under Study 1 §10 + Amendment 1 against the perturbed deployment plan (`returncode == 0`, host/container liveness, median rate attainment error $\le 10\%$ vs. the perturbed plan), with up to 2 deterministic retries (`MAX_ATTEMPTS = 3`).
4. **Strict two-phase blinding:** Phase 1 (`sweep`) executes Docker runs, validity checks, and gzip archiving only (zero top-level imports of simulators, calibrators, fidelity comparison, or statistical tests). Phase 2 (`analyze`) refuses to run unless `manifest.json` has `"status": "sealed"` and all 28 SHA-256 checksums verify.
5. **Full trace archiving:** Every valid run is gzip-archived with SHA-256 checksum, `start_unix`, `duration_s`, `cpu_p95`, and attempt audit log (`attempts.jsonl`).

## 2. Population ($n = 14$)

Exact 14 Study 2 topologies (13 full-rate $\kappa = 1$ plus `realworld_cloud_microservices` at $\kappa = 0.744$), perturbed deterministically by `reproduce._fidelity.perturb_plan` ($+50\%/-35\%$ topic rate shifts on 40% of topics + $2\times$ service time on the busiest host).

## 3. Experimental Procedure (Phase 1: Blinded `sweep`)

- **Counterpart configuration:** Docker + Cyclone DDS (`saag-testbed:latest`), `open_loop = True`, `qos_semantics = "dds"`, `duration_s = 60.0`, `warmup_s = 5.0`.
- **Jobs:** 2 disjoint runs per scenario (`cal` and `eval`) $\Rightarrow$ **28 scheduled jobs**, globally shuffled with `random.Random(20261208)`.

## 4. Statistical Analysis (Phase 2: `analyze`)

- For each scenario $i = 1, \dots, 14$: fit calibrated profile $\hat\theta_i$ strictly on the archived `cal` trace (`TelemetryCalibrator(warmup_s=0.0, infer_policies=False)` after trimming 5 s warm-up); evaluate uncalibrated `S2` and calibrated `S3` against the disjoint archived `eval` trace across 5 simulator seeds `SIM_SEEDS = (42, 123, 456, 789, 2024)` (with single-seed `seed=42` sensitivity logged alongside).
- **Primary confirmatory test (`H2.3-rep`):** Paired differences $d_i = \text{err}_{\text{S2},i} - \text{err}_{\text{S3},i}$ on median per-reader delivery relative error; two-sided (and one-sided) exact Wilcoxon signed-rank test, Hodges–Lehmann shift + 95% CI, rank-biserial $r$, and sign count (wins).
- **Descriptive secondary metrics:** Per-scenario p50 and p95 latency relative error (S2 vs. S3) and topic-rate relative error (S2 vs. S3) on the same disjoint `eval` traces.
- **Scope bound (Table 5):** Because H2.3 perturbs shared-construction rates and service times, `H2.3-rep` validates S2M as a parameter-recovery round trip through real Cyclone DDS middleware, not as independent fidelity evidence.
