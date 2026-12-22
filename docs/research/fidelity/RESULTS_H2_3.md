# Faithful Replication Results: H2.3 Perturbed-Counterpart S2M Calibration (`[S2-rep]`)

- **Protocol:** `docs/research/fidelity/PREREGISTRATION.md`, Part IV (the standalone file `PREREGISTRATION_H2_3.md` was later merged into it)
- **Audit:** 28/28 valid jobs, 0 reruns.
- **Primary (5-seed median, n=14):** wins = 14/14, median delivery error S2 = `0.0622` -> S3 = `0.0179`, HL = `+0.0775` (`[+0.0209, +0.1741]`), two-sided exact Wilcoxon $p = 0.00012207$.

| Scenario | $\kappa$ | Deliv Err S2 | Deliv Err S3 | S2 − S3 | p50 Err S2 → S3 | Max CPU p95 (%) |
|---|---:|---:|---:|---:|---|---:|
| `iot_smart_city` | 1.00 | 0.0727 | 0.0182 | +0.0545 | `0.3659 → 0.2654` | 10.1 |
| `healthcare` | 1.00 | 0.0377 | 0.0182 | +0.0196 | `0.3417 → 0.2759` | 7.8 |
| `hub_and_spoke` | 1.00 | 0.0517 | 0.0364 | +0.0154 | `0.4296 → 0.4804` | 25.8 |
| `microservices` | 1.00 | 0.0357 | 0.0179 | +0.0179 | `0.3282 → 0.2970` | 20.8 |
| `telecom_ran` | 1.00 | 0.1228 | 0.0179 | +0.1049 | `0.3123 → 0.3027` | 41.7 |
| `realtime_gaming` | 1.00 | 0.0386 | 0.0146 | +0.0240 | `0.3549 → 0.2178` | 37.5 |
| `logistics_fleet` | 1.00 | 0.0357 | 0.0179 | +0.0179 | `0.3437 → 0.2885` | 41.8 |
| `atm` | 1.00 | 0.0236 | 0.0007 | +0.0229 | `0.2857 → 0.2843` | 59.3 |
| `industrial_scada` | 1.00 | 0.0182 | 0.0179 | +0.0003 | `0.3529 → 0.2843` | 29.9 |
| `realworld_autoware_ros2` | 1.00 | 0.2388 | 0.0237 | +0.2150 | `0.6066 → 0.4420` | 101.3 |
| `realworld_edgex` | 1.00 | 0.0727 | 0.0226 | +0.0501 | `0.5255 → 0.3149` | 101.5 |
| `realworld_homeassistant` | 1.00 | 0.3077 | 0.0309 | +0.2768 | `0.7534 → 0.1500` | 102.2 |
| `realworld_trainticket` | 1.00 | 0.3360 | 0.0108 | +0.3253 | `0.5131 → 0.2587` | 46.4 |
| `realworld_cloud_microservices` | 0.74 | 0.3340 | 0.0037 | +0.3302 | `0.4965 → 0.2819` | 107.1 |
