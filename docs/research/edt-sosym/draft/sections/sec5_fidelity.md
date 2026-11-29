## 5. Fidelity Assessment and Pre-Registered Studies

Fidelity is among the least operationalised characteristics of digital twins (Jones et al., 2020; Lehner et al., 2025). We operationalise it across three comparison dimensions (§5.1), separate independent runtime evidence from shared construction (§5.2), and freeze our confirmatory analyses in two pre-registered studies (§5.3).

### 5.1 Fidelity dimensions and feedback diagnostics

Every fidelity report compares one simulated trace ($I_{\mathrm{dyn}}$) with one observed trace within the shared schema of §4.2, never gating builds (R6):
- **Steady state:** per-element errors against default tolerances (5% topic publication rate, 10% reader delivery rate, 25%/35% p50/p95 latency, 0.05 absolute deadline-miss share; Supplement Table S4).
- **Fault response:** observed impact $I_{\mathrm{obs}}(v)$ mirrors $I_{\mathrm{dyn}}$'s delivery-loss definition over surviving readers (matching engine $I_{\mathrm{dyn}}$ within 0.0002 on ATM), assessed via Spearman's $\rho$ and per-fault stall-set Jaccard $J$.
- **Middleware status:** compares entities with non-zero DDS counters (liveliness alive/not-alive, offered/requested deadline misses, lost/rejected/cache-replaced samples), excluding broker-relay endpoints.

A health evaluator compiles entity states into ISO/IEC 25019 quality-in-use indices (ISO/IEC, 2023), and two advisory diagnostics (`detect_drift`, `diagnose_fault_residuals`) feed breaches back to calibration (§6).

### 5.2 Independence analysis: what the counterpart can show

Because the counterpart is generated from the same model as the simulators, reporting shared-construction agreement as fidelity would be circular (Sargent, 2013). Table 4 classifies every counterpart element prior to comparison. It is scientifically defensible to compare against a generated counterpart prior to deployment for three reasons: (1) *pre-deployment necessity* ($\approx 3{,}600$ destructive runs across 14 topologies are infeasible in a live safety-critical system); (2) *genuine runtime independence* (real Cyclone DDS, real Linux kernel networking and OS scheduling rather than a second simulator); and (3) *empirical falsifiability*, demonstrated by the counterpart contradicting $I_{\mathrm{dyn}}$ on post-partition DDS rediscovery ($\approx 6$ s gap), baseline latency, the noise-ceiling tie in Study 1 and the non-significant H2.4 in Study 2. *The strongest conclusion we can draw is therefore limited to timing, middleware and transport fidelity on an emulated system under declared behaviour—never real production application logic.* Every `hybrid-verify` report emits machine-readable `caveats` flagging these boundaries.

**Table 4:** Independence analysis of the generated counterpart. Only agreement on the independent row counts as fidelity evidence.

| Counterpart part | Independent? | Consequence |
|---|---|---|
| DDS delivery, discovery and liveliness; OS scheduling; real elapsed time; container kills and network partitions | yes | what fidelity results can speak to |
| Topic rates, mean service times, queue bounds, failover rule, placement | no (same plan) | agreement is not evidence |
| Trigger policies (reactive behaviour) | no (shared function) | reactive simulator vs. reactive counterpart is circular |
| Late-sample handling | no (configured rule) | engine late-drop mode is never treated as truth |
| Application logic | no (stubs) | no result covers real application behaviour |

### 5.3 Two frozen pre-registered fidelity studies

To prevent post-hoc metric or scenario selection, we froze two protocols before running any simulator–counterpart comparisons (full exclusion, rerun, amendment rules and pre-registered claim tables in [SUPPLEMENT.md](../../SUPPLEMENT.md) Table S5). In both studies, the unit of analysis is the *scenario* (avoiding pseudo-replication across components or seeds), and every statistical decision maps via a pre-fixed claim table onto licensed versus disallowed conclusions.

**Study 1 (frozen 16 November 2026, commit `9f84aad9`; code tag `fidelity-study-arms-code`).** Twelve candidates (11 generated domains + ATM) ran through a fault-free capacity gate (rate error $\le 5\%$, CPU p95 $\le 80\%$, rate-scaling $\kappa \ge 0.2$ from pilot limit $B_h = 3{,}033$ msg/s). Nine passed at $\kappa = 1$ (`av`, `enterprise` and `financial_trading` excluded). Two blinded pre-comparison amendments judged standby-only hosts (`industrial_scada` `N4`) by container liveness and withdrew `industrial_scada` for compute cost, giving $n = 8$. Under confirmatory periodic open-loop behaviour (**O-open**; **O-react** descriptive only), seven arms are scored against $I_{\mathrm{obs}}$ (3 repetitions): **S0** (published engine), **S1** (S0 + DDS deadlines), **S2** (S1 + host stations, per-process RNG, replica awareness), **S3** (S2 calibrated from a disjoint run), **S4** (reactive S2), **R** (closed-form first-order rate $\times$ readership reference) and **N** (shuffled-label instrument check, must lie in $\pm 0.10$). Primary **H1** tests S2 vs. S0 on publishers (one-sided exact Wilcoxon, Wilcoxon, 1945, $\alpha = 0.05$, HL + 95% CI, TOST against $\delta = 0.05$ from the noise pilot), paired with leave-one-repetition-out noise ceilings $C_s$; Holm-corrected secondary tests cover **H2** ($\rho(\mathrm{S0}) > 0.70$), **H3** (S2 vs. R), **H4** (S0 vs. R) and **H5** (S2 vs. S3 delivery error).

**Study 2 (frozen 24 November 2026, commit `0bbe06af`; Study 1 left unmodified).** Because Study 1's O-open publisher contrast exercised mainly dependent rows of Table 4 and had limited Holm power at $n = 8$, Study 2 focuses directly on the independent rows across $n = 14$ topologies ($\approx 853$ Docker runs): the 8 Study 1 scenarios, restored `industrial_scada`, four full-rate real-world OSS topologies (`autoware_ros2`, `edgex`, `homeassistant`, `trainticket`, $\kappa = 1$) and `cloud_microservices` ($\kappa = 0.74$, excluded from latency per the $\kappa = 1$ rule). Primary **H2.1** tests steady-state p50 latency error S0 $-$ S2 ($n = 13$, one-sided exact Wilcoxon); Holm-corrected secondary tests assess **H2.2a/b** (broker/host crash $\rho > 0.85$ and stall-set $J > 0.85$, $n = 14$), **H2.3** (perturbed-counterpart calibration delivery error S2 $-$ S3, $n = 14$) and **H2.4** (grey-failure `omission` $p = 0.5$ error on top-3 publishers versus an unscaled crash reference, $n = 14$).

---

← [§4 Bidirectional Transformations](sec4_transformations.md) | [Index](../draft.md) | [§6 Evaluation](sec6_evaluation.md) →
