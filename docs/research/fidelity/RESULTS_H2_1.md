# Faithful Replication Results: H2.1 Steady-State Latency (`[S2-rep]`)

- **Protocol:** `docs/research/fidelity/PREREGISTRATION.md`, Part III (freeze commit `b8143b02`, dirty=False; the standalone file `PREREGISTRATION_H2_1.md` was later merged into it)
- **Sweep window (UTC):** `2026-12-01T19:06:35.967878+00:00` → `2026-12-01T19:54:47.377832+00:00` (total run time: 2845.2 s)
- **Audit:** 39/39 valid jobs, 0 reruns (39 total Docker attempts), 0 excluded jobs.
- **Simulator seeds (primary):** `[42, 123, 456, 789, 2024]`

## Primary Outcome (`H2.1-rep`, 5-seed median)

- **Decision:** **Better**
- **Wins (S2 < S0):** 11/13
- **Median p50 relative error:** S0 = 0.3579 → S2 = 0.2265
- **Hodges–Lehmann shift (S0 − S2):** +0.1498 (95% CI [+0.0710, +0.2276])
- **Rank-biserial r:** +0.8901
- **Exact Wilcoxon:** one-sided $p_{\text{sup}} = 0.0012207$, TOST $p_{\text{tost}} = 0.993286$ ($\delta = 0.05$), two-sided $p = 0.00244141$
- **25% p50 tolerance attainment:** S0 = 0/13, S2 = 9/13

## Descriptive Analyses

- **p95 latency error (35% tolerance attainment):** S0 median = 0.2909 (11/13 within 35%), S2 median = 0.2410 (13/13 within 35%); S2 < S0 on 11/13.
- **Single-seed (`seed=42`) sensitivity:** Decision = **Better**, wins = 11/13, median S0 = 0.3710 → S2 = 0.2291, HL = +0.1563 [+0.0809, +0.2275], S2 within 25% = 9/13.

## Per-Scenario Results

| Scenario | Valid reps | Reruns | Med rate err | Peak CPU p95 (%) | S0 p50 | S2 p50 | S0 − S2 | S0 p95 | S2 p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iot_smart_city` | 3 | 0 | 0.0000 | 10.3 | 0.2745 | 0.2952 | -0.0208 | 0.1969 | 0.2434 |
| `healthcare` | 3 | 0 | 0.0000 | 7.3 | 0.3274 | 0.3972 | -0.0699 | 0.2573 | 0.2771 |
| `hub_and_spoke` | 3 | 0 | 0.0000 | 27.5 | 0.4003 | 0.3356 | +0.0646 | 0.3241 | 0.2958 |
| `microservices` | 3 | 0 | 0.0000 | 21.2 | 0.4802 | 0.2439 | +0.2363 | 0.2662 | 0.2329 |
| `telecom_ran` | 3 | 0 | 0.0000 | 45.6 | 0.4321 | 0.2139 | +0.2182 | 0.3190 | 0.2410 |
| `realtime_gaming` | 3 | 0 | 0.0000 | 36.7 | 0.3579 | 0.2081 | +0.1498 | 0.1979 | 0.1864 |
| `logistics_fleet` | 3 | 0 | 0.0000 | 45.5 | 0.4744 | 0.2625 | +0.2119 | 0.3096 | 0.2078 |
| `atm` | 3 | 0 | 0.0000 | 58.8 | 0.5776 | 0.2155 | +0.3621 | 0.3418 | 0.2459 |
| `industrial_scada` | 3 | 0 | 0.0000 | 34.4 | 0.3238 | 0.2300 | +0.0938 | 0.2843 | 0.2722 |
| `realworld_autoware_ros2` | 3 | 0 | 0.0000 | 101.1 | 0.2945 | 0.2265 | +0.0681 | 0.4372 | 0.1408 |
| `realworld_edgex` | 3 | 0 | 0.0000 | 101.5 | 0.5561 | 0.1947 | +0.3613 | 0.4788 | 0.1920 |
| `realworld_homeassistant` | 3 | 0 | 0.0000 | 102.3 | 0.3307 | 0.1376 | +0.1931 | 0.2909 | 0.2635 |
| `realworld_trainticket` | 3 | 0 | 0.0000 | 47.3 | 0.2986 | 0.1982 | +0.1004 | 0.2275 | 0.1737 |
