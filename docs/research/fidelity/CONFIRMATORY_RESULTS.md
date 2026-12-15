# Confirmatory Study Results (C-H1, C-H2, C-H3)

- **Protocol:** `docs/research/fidelity/PREREGISTRATION.md` (Part V, FROZEN 2026-12-14)
- **Sealed:** `2026-12-14T21:38:08.779743+00:00` | **Valid jobs:** 124/124

## C-H1: Brokerless Single-Core CPU-Capped DDS (S1 vs. S2)
- **C-H1a (p50):** 1/8 wins, med `0.3494 -> 0.6765`, HL `-0.2457` `[-0.5411, 0.0581]`, $p_{\mathrm{Holm}} = 0.980469$ (**mixed_or_not_confirmed**)
- **C-H1b (p95, two-sided):** 0/8 wins, med `0.2439 -> 0.861`, HL `-0.6496` `[-1.2222, -0.247]`, $p_{\mathrm{Holm}} = 0.015625$

## C-H2: Native Mosquitto MQTT 5.0 M/M/1 Transit Calibration
- Medians p50: `{'S0': 0.3559, 'S2': 0.351, 'S3_abstain': 0.3581, 'S3_transit': 0.3}` | p95: `{'S0': 0.2467, 'S2': 0.2779, 'S3_abstain': 0.2871, 'S3_transit': 0.3202}` | `S3_transit` delivery err: `0.0072`
- **C-H2a (S2 vs S3_trn p50):** 4/8, HL `0.044`, $p_{\mathrm{Holm}} = 0.921875$ (**not_confirmed**)
- **C-H2b (S3_abs vs S3_trn p50):** 4/8, HL `0.044`, $p_{\mathrm{Holm}} = 0.921875$ (**not_confirmed**)
- **C-H2c (S2 vs S3_trn p95):** 3/8, HL `-0.0114`, $p_{\mathrm{Holm}} = 1.0$ (**not_confirmed**)
- **C-H2d (S3_abs vs S3_trn p95):** 3/8, HL `-0.0008`, $p_{\mathrm{Holm}} = 1.0$ (**not_confirmed**)

## C-H3: Nominal-Relative Drift Detection (DDS + MQTT)
- **C-H3a (Same-session FP):** `0/12` (95% CI `[0.0, 0.2646]`), med p50 tol `0.25` vs. raw `0.5598` (**confirmed**)
- **C-H3b ($1.50\times$ latency recall):** `12/12` (95% CI `[0.7354, 1.0]`, $p_{\mathrm{binom}} = 0.000244$) vs. raw `12/12`, tol Wilcoxon $p = 0.000244$ (**confirmed**)
