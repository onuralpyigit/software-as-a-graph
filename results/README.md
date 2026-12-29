# Result files: which folder belongs to which study

This page covers the digital-twin (EDT-SoSyM) paper, [docs/research/edt-sosym/](../docs/research/edt-sosym/README.md). Its tables S1–S32 are in [SUPPLEMENT.md](../docs/research/edt-sosym/SUPPLEMENT.md). The other JSON files at the top level of this folder belong to other papers.

> **Two folders have similar names.**
> The **confirmatory** results reported in the paper (C-H1, C-H2, C-H3; 124 runs) are in `confirmatory_study_v1_20261214/`.
> The folder `confirmatory_study/` holds the later **exploratory** follow-up (Part VI; H1, H2, H3; 160 runs).
> Both use the same 16 topologies, but with different settings, so their numbers differ. The names are kept because the scripts, tests and protocol records refer to them.

## Blinded studies

| Folder | Study | Status in the paper | Tables |
|---|---|---|---|
| `confirmatory_study_v1_20261214/` | Part V: C-H1, C-H2, C-H3 (124 runs) | **Confirmatory** | Paper: Tables 7, 8 and Fig. 4. Supplement: S28 |
| `confirmatory_study/` | Part VI: H1, H2, H3 (160 runs), designed after Part V | Exploratory, descriptive only | Supplement: S5b, S29 |
| `h2_1_faithful_replication/` | Part III: H2.1-rep (39 runs) | Replication, later found to be confounded | Supplement: S16 |
| `h2_3_faithful_replication/` | Part IV: H2.3-rep (28 runs) | Replication, parameter recovery | Paper: Table 8. Supplement: S20 |

Each folder has `manifest.json` (sealed run list with checksums), `attempts.jsonl` (run log) and a result file (`summary.json` or `analysis.json`).

### Simulator arms in `confirmatory_study/summary.json`

| Arm | Service times | CPU model |
|---|---|---|
| `S1` | planned | independent stations |
| `S2_FIFO`, `S2_PS` | planned | shared pool: non-preemptive, processor sharing |
| `S3_S1` | fitted, elapsed time | independent stations |
| `S3_S2_FIFO`, `S3_S2_PS` | fitted, CPU time | shared pool: non-preemptive, processor sharing |

`h1a`–`h1d` are the primary tests (Holm-corrected). Everything under `ch1/secondary` is a secondary, uncorrected test.

## Exploratory and post-hoc analyses

| Folder | Content | Supplement tables |
|---|---|---|
| `calibration_drift_eval/` | Calibration under perturbed rates and service times | S8 |
| `partition_rediscovery/` | DDS network partitions | S13 |
| `drift_calibrated_eval/` | Drift detection with calibrated tolerances | S14 |
| `fidelity_controls_and_audits/` | Drift audit, code audit, CPU pinning, latency floor, slowdown sweep, relay ablation | S14, S16–S19, S21 |
| `sosym_r2_analyses/` | Latency-bias diagnosis, brokerless control, crash-ranking benchmark, nominal-relative drift | S22–S24 |
| `mqtt_backend_eval/` | Mosquitto latency, crashes and partitions | S26 |
| `independent_dds_eval/`, `independent_dds_mesh_eval/`, `independent_mqtt_iot_eval/` | Three standalone applications | S15, S25, S27 |
| `crash_baselines/` | Closed-form baselines for the Study 2, Mosquitto and standalone crashes | S11, S26, S30 |
| `latency_baselines/` | Service-time baselines for the latency results of C-H1 and C-H2 and of the standalone applications (paper: Table 9 and Fig. 4). Holds the per-topic inputs of the standalone comparison, including the repeated DDS pipeline runs | S31 |
| `edt_revision/` | Post-hoc baseline, stall-rule and drift analyses of Studies 1 and 2 | S11, S12 |
| `fidelity_study_v2/` | Study 2 summary (one row per topology; crash observations per target were not saved) | S10 |

## Not in this repository

Raw traces are too large for Git. The sealed traces of Parts III–VI (351 runs, 606 MiB) are archived on Zenodo at <https://doi.org/10.5281/zenodo.25668453>, and the Study 1 (Part I) traces (about 12 GB) are archived separately at <https://doi.org/10.5281/zenodo.25668455>. The full `hybrid_docker_atm/` report is also omitted from Git. Study 1 and Study 2 are documented in [RESULTS.md](../docs/research/fidelity/RESULTS.md) and [RESULTS_V2.md](../docs/research/fidelity/RESULTS_V2.md).
