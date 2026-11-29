## 6. Evaluation

We assess four research questions in the order of §1: **RQ1** (semantic consistency), **RQ2** (calibration and batch drift), **RQ3** (fidelity and divergences) and **RQ4** (service and counterpart cost). Every number carries a provenance tag: **`[P]`** (prototype, regenerable from committed artefacts), **`[S1]`** (Study 1, `9f84aad9`) or **`[S2]`** (Study 2, `0bbe06af`). Subjects are drawn from our byte-reproducible corpus (Yigit and Buzluca, 2026a): the 74-component `atm` scenario, a five-member ATM scale family (29–444 components), eleven generated domain scenarios, two pilots excluded from the study populations (`tiny_system`: 4 hosts, 12 apps, 2 brokers; and an integration-hub pilot) and five real-world OSS topologies (`autoware_ros2`, `edgex`, `homeassistant`, `trainticket`, `cloud_microservices`). Detailed breakdown tables, per-scenario matrices and CLI commands are archived in [SUPPLEMENT.md](../../SUPPLEMENT.md) (Tables S6–S10).

### 6.1 RQ1: Consistency across twin artefacts

Consistency is enforced mechanically in CI by **103 automated pytest invariants** `[P]`. They cover Rules 1–7 `depends_on` parity (15 checks), in-memory vs. graph-database repository parity (3), substrate-import isolation (1), oracle-role separation (8), byte-identical scenario regeneration (21), M2S/chaos/in-process parity (34) and `hybrid-verify` contracts (21; full breakdown in Supplement Table S6).

These invariants exposed a genuine bug: the original simulator re-derivation implemented only 1 of the 7 rules and silently set $I_M$ to zero for all scored components. The fix enforced full re-derivation and distinguished *not measured* from zero. One residual divergence remains visible as documented consistency debt: when a topic is reachable both directly and via a library, the in-memory repository double-counts its Rule 1 weight, whereas the graph-database repository and simulator do not (0 pairs on `atm`, 64 on `microservices` with $\Delta w \le 0.248$, 139 on `av` with $\Delta w \le 0.374$ `[P]`).

**Answer to RQ1.** Automated CI invariants enforce rule-by-rule semantic agreement across artefacts, surfaced a silent re-derivation bug, and keep residual edge-weight debt measured and visible.

### 6.2 RQ2: Calibration identifiability and perturbed-counterpart recovery

Table 3 (§4.2) shows that on ATM, calibration recovers topic rates to within 3%, application service means and CVs to within 1%, and observable trigger policies with 100% accuracy. Staleness windows and periodic burstiness remain non-identifiable, while broker service times, `k_of_n:K` and bursty MMPP workloads are recovered in unit round trips `[P]`. On the unperturbed Study 1 counterpart, H5 is undecidable because uncalibrated S2 already achieves 0.000 delivery error in 7/8 scenarios (0.018 in the eighth; HL 0.000, Holm n.s.) `[S1]`.

**Perturbed-counterpart calibration and drift (Docker) `[P]`.** We inject controlled shifts ($+50\%/-35\%$ on 40% of topic rates + $2\times$ service time on the busiest host; 40 s runs, 5 s warm-up, 3 repetitions, disjoint calibration trace; Supplement Table S8) across `tiny_system` (4 containers), `atm` (8 containers) and `realworld_autoware_ros2` (6 containers), yielding:
- *Batch calibration (S2 → S3):* cuts median delivery error by 77% on `tiny_system` ($0.277 \to 0.064$), 96% on `atm` ($0.053 \to 0.002$) and 87% on `autoware_ros2` ($0.284 \to 0.036$), and lowers p50/p95 latency error by 10–63% across all three topologies.
- *Incremental EMA (`update_profile`, $\alpha = 0.5$):* converges monotonically across three rolling windows on every topology (`tiny_system`: $0.161 \to 0.091 \to 0.087$; `atm`: $0.059 \to 0.040 \to 0.029$; `autoware_ros2`: $0.118 \to 0.062 \to 0.038$).
- *Drift and residual diagnostics:* `detect_drift` achieves 1.00 TP (shifted-topic recall 0.73–1.00), but also flags unperturbed baselines ($\text{FP} = 1.00$) despite 0.28% median baseline delivery error (0.28–2.86%). This happens because single-machine p50 latency exceeds 25% on $>20\%$ of topics, showing that delivery and latency drift require separate thresholds. Under a behavioural shift (*periodic* → *all-of*), `diagnose_fault_residuals` correctly infers *all-of* on `tiny_system` (`A11`) and `autoware_ros2` (`A10`), and *any-of* on `atm` (`A1`).

**Answer to RQ2.** Telemetry recovers rates, service times and observable trigger policies; under misspecification, Docker batch/EMA calibration cuts delivery error by 77–96% `[P]` and Study 2 confirmatorily validates improvement on all 14/14 topologies (H2.3: median $0.082 \to 0.018$, Holm $p = 0.00049$) `[S2]`, whereas unperturbed Study 1 H5 has zero baseline error to reduce `[S1]`. Staleness windows and periodic burstiness remain unidentifiable.

### 6.3 RQ3: Fidelity of the simulators to the counterpart

**Smoke test and a real middleware fidelity gap `[P]`.** On `tiny_system` in Docker (4 containers, 1 Hz; Supplement Table S7), fault-free, host-crash (`docker kill`) and broker-failover runs agree exactly on stalled readers ($J = 1.0$), exact DDS `liveliness_alive_count` across all 15 readers, and per-reader delivery within 5.9% (p95 latency error 11–18%, within 35% tolerance; p50 14% fault-free, 34–40% under faults). Next, a 10 s switch-crash partition on a two-host chain (with network gating and CPU-bound service matching 21.3 ms vs. 22.5 ms exponential median) halted deliveries within 0.2 s as simulated, but deliveries resumed **$\approx 6$ s after the partition healed** whereas $I_{\mathrm{dyn}}$ reconnects instantaneously: during partitions exceeding the 1 s lease, Cyclone DDS expires remote participants and must rediscover them. That is an independent-row result (Table 4), invisible to any self-consistent simulator.

**Pre-registered studies `[S1]` and `[S2]`.** In Study 1 `[S1]`, all 2,738 counterpart runs ($n = 8$, $\kappa = 1$) passed validity on the first attempt (0.000 pre-fault rate error; peak CPU p95 38–62%), simulator arms ran 10,950 times, and arm N passed ($\rho = 0.001$). In Study 2 `[S2]`, all 14 topologies completed cleanly ($\approx 18.0$ h, $\approx 853$ Docker runs). Table 5 summarises both studies (per-scenario matrices and Study 1 descriptive checks in Supplement Tables S9–S10).

**Table 5:** Pre-registered fidelity study results: Study 1 `[S1]` ($n = 8$, $\kappa = 1$, $\delta = 0.05$) and Study 2 `[S2]` ($n = 13$–$14$, independent rows). HL: Hodges–Lehmann median [95% CI]. Holm-corrected secondary tests are two-sided.

| Quantity | Statistic | Value | Decision |
|---|---|---|---|
| *Study 1 `[S1]` (commit `9f84aad9`, $n = 8$, O-open publishers)* | | | |
| H1: S2 vs. S0 (publishers) | HL [CI]; rank-biserial; $p_{\mathrm{sup}}$; $p_{\mathrm{TOST}}$ | $+0.014$ $[-0.002, 0.094]$; 0.56; 0.098; 0.098\* | **inconclusive** |
| H2–H5 (secondary, Holm) | H2 S0 vs. 0.70 ($p = 0.016$); H3 S2 vs. R ($0.84$); H4 S0 vs. R ($0.078$); H5 cal ($0.50$) | all arms & R at ceiling ($\rho \approx 0.91$–$0.93$ vs. $C_s = 0.93$) | all n.s. (Holm) |
| Instrument check (arm N) | median $\rho_s(\mathrm{N})$ | 0.001 | within $\pm 0.10$ |
| *Study 2 `[S2]` (commit `0bbe06af`, $n = 13$–$14$, independent rows)* | | | |
| H2.1: p50 latency S0 $-$ S2 | $n = 13$ ($\kappa = 1$); HL [CI]; 1-sided $p$ | $+0.135$ $[+0.071, +0.225]$; $p = 0.00061$ | **better** |
| H2.2a: Infra $\rho - 0.85$ | $n = 14$; median $\rho$ (range); Holm $p$ | $0.979$ ($0.916$–$1.000$); $p_{\mathrm{H}} = 0.00049$ | **significant** |
| H2.2b: Infra stall $J - 0.85$ | $n = 14$; median $J$; Holm $p$ | $1.000$ (all 14/14); $p_{\mathrm{H}} = 0.00049$ | **significant** |
| H2.3: Perturbed cal S2 $-$ S3 | $n = 14$; HL [CI]; Holm $p$ | $+0.096$ $[+0.034, +0.182]$; $p_{\mathrm{H}} = 0.00049$ | **significant** |
| H2.4: Omission vs. crash ref | $n = 14$; HL [CI]; raw $p$ | $+0.0003$ $[-0.0006, +0.0021]$; $p = 0.542$ | n.s. (Holm) |

*\*Both $p$-values equal 25/256; a tie-aware permutation test gives $p_{\mathrm{sup}} = 0.078$ (same decision).*

**Interpreting Study 1 and Study 2 together.** In Study 1, six scenarios differ by $|d_s| \le 0.02$; `logistics_fleet` favours S0 by 0.020, while noisy `hub_and_spoke` ($C_s = 0.66$) favours S2 by 0.177, leaving H1 **inconclusive**. All arms (S0–S3 and closed-form R) sit at the noise ceiling ($\rho \approx 0.91$–$0.93$ vs. $C_s = 0.93$): under O-open, a periodic publisher crash removes only direct-reader deliveries, which R computes directly from the shared plan (dependent rows of Table 4). H2 clears 0.70 in 7/8 scenarios, but one loss at $n = 8$ floors the two-sided $p$ at $0.016 > 0.0125$.

Study 2 confirmatorily validates the independent rows across 14 topologies, including five real-world OSS architectures: (1) host stations (S2) reduce steady-state p50 latency error from median 0.376 (S0) to 0.258 (11/13 wins; p95 $\le 0.30$ everywhere); (2) on broker and host crashes (247 targets), S2 ranks impact at median $\rho = 0.979$ (`autoware_ros2` $= 1.000$) and achieves exact stall sets ($J = 1.000$) on all 14/14 scenarios (after correcting Study 1's `healthcare` `A4` 59 s silence-window artefact on `main`, while Study 1's frozen 0.28 stands); (3) under parameter misspecification, S3 reduces delivery error on all 14/14 topologies (median $0.082 \to 0.018$, and $0.161$–$0.334 \to 0.003$–$0.047$ on the five OSS topologies); and (4) for top-3 publisher omissions ($p = 0.5$ over 10 s, H2.4), small impact magnitudes leave both S2 and the crash reference within 0.001–0.028 ($p = 0.542$). Study 1's descriptive DDS-status checks (40 faults: `liveliness_alive_count` and `offered_deadline_missed` $J = 0.98$; `requested_deadline_missed` 0.71; cache-replaced samples 0.50), sink controls ($I_{\mathrm{obs}} \in [0.002, 0.038]$) and O-react sensitivity ($\le 0.06$) are archived in Supplement §S5.

**Answer to RQ3.** The counterpart confirms smoke-test stall sets/liveliness and exposes a $\approx 6$ s DDS post-partition rediscovery gap `[P]`. Study 1 shows open-loop publisher ranking saturates at the noise ceiling alongside closed-form R `[S1]`. Study 2 confirmatorily demonstrates that increased model detail reduces steady-state p50 latency error (H2.1), reproduces infrastructure crash rankings and exact stall sets (H2.2a/b), and makes S2M calibration effective under misspecification (H2.3), while grey-failure omission error vs. a crash reference is n.s. (H2.4) `[S2]`. All counterpart evidence concerns $I_{\mathrm{dyn}}$ alone.

### 6.4 RQ4: Cost of the twin's services and counterpart

Table 6 shows a five-order-of-magnitude cost ladder fitting CI/CD stages: sub-second graph gates and graph simulators per commit; seconds-per-fault $I_{\mathrm{dyn}}$ for screening; shortlisted `hybrid-verify` in 54.2 s in-process (`tiny_system`) and **107.4 min measured** in Docker + DDS on `atm` ($\approx 48$–54 min/probe, a 4–6× speedup over exhaustive sweeps, achieving 1.000 baseline health agreement across all 66 entities, Spearman $\rho = 1.000$ across the 5 primary `crash` targets [top-$K$ Jaccard 1.0], and exact rank agreement across the 3 non-host `omission` targets [`i_flow` MAE 0.0008, $J = 1.0$; primary-only $\rho$ omitted at $n = 2$] while logging 5 unsupported host omissions in `caveats`); and exhaustive counterpart sweeps ($\approx 18.0$ h Study 2; $\approx 56$ h Study 1; 10,950 simulator runs took 69 min on 16 cores) for periodic twin validation.

**Table 6:** Cost ladder of twin services and counterpart: `[P]` except the last row `[S1]`/`[S2]`. Treat timings as orders of magnitude.

| Artefact | Workload | Cost |
|---|---|---|
| Change gate (analysis + checks) | ATM scale family, 29 / 74 / 148 / 296 / 444 components | 0.01–1.01 s |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152) | 0.06–0.45 s |
| Queue-flow simulator ($I_{\mathrm{dyn}}$) | per fault (`atm`/`av`); 5-seed whole corpus | 1.5–4.3 s (12.7 CPU-h) |
| Hybrid verification (in-process) | `tiny_system`: baseline + 17 Tier-1 × 2 seeds + 2 probes | 54.2 s |
| Hybrid verification (Docker + DDS) | `atm`: baseline + 39 Tier-1 × 3 seeds + 8 targets × 3 reps × 2 probes | 107.4 min ($\approx$48–54 min/probe) |
| Counterpart (Docker + DDS) | single run; Study 2 (14 scenarios, $\approx 853$ runs) `[S2]`; Study 1 (8 scenarios, 2,738 runs) `[S1]` | $\approx$71 s; $\approx$18.0 h; $\approx$56 h |

**Answer to RQ4.** Matching each service to its rung on the five-order-of-magnitude cost ladder makes continuous architectural verification practical without exhaustive container sweeps per change.

---

← [§5 Fidelity Assessment and Pre-Registered Studies](sec5_fidelity.md) | [Index](../draft.md) | [§7 Discussion and Threats to Validity](sec7_discussion.md) →
