## Fidelity Assessment and Registered Studies

We operationalise fidelity across three comparison dimensions (§5.1), separate independent runtime evidence from shared construction (§5.2), and evaluate $I_{\mathrm{dyn}}$ across Study 1 (registered), Study 2 (registered but executed with protocol deviations) and a faithful blinded replication of Study 2's latency hypothesis (§5.3).

### Fidelity dimensions

Each advisory fidelity report (R6) compares one simulated trace ($I_{\mathrm{dyn}}$) with one observed trace in the shared schema (§4.2):

- **Steady state:** per-entity relative errors against declared tolerances (5% topic rate, 10% delivery rate, 25% p50 and 35% p95 latency, 0.05 absolute deadline-miss share; Online Resource 1, Table S4).
- **Fault response:** observed impact $I_{\mathrm{obs}}(v)$ applies $I_{\mathrm{dyn}}$'s delivery-loss definition to an observed trace (reproducing $I_{\mathrm{dyn}}$ within 0.0002 on simulated ATM traces). Rankings use Spearman's $\rho$ and stall sets use Jaccard $J$ (a component *stalls* if it published pre-fault and stays silent until run end).
- **Middleware status:** compares entities with non-zero DDS status counters (liveliness, deadlines, lost/rejected/replaced samples), excluding broker-relay endpoints.

### Independence analysis: what the counterpart can show

Because the counterpart is generated from $\mathcal{G}$, reporting agreement that holds by construction as fidelity would be circular [42]. Table 5 classifies each counterpart part before comparison; only the independent row can count as fidelity evidence, and every `hybrid-verify` report repeats this scope bound as a caveat.

**Partial independence of H2.1 and H2.1-rep.** Steady-state latency is only *partially* independent: topic rates, mean service times, queue bounds and target utilisation come from the shared plan (setting the baseline latency scale), whereas Cyclone DDS serialisation/delivery, Linux bridge networking, OS scheduling and real wall-clock contention are independent. Section 6.3 separates these two parts via a near-zero service-time control run.

**Table 5.** Independence analysis of the generated counterpart. Only agreement on the independent row counts as fidelity evidence; the last column maps each part to hypotheses

| Counterpart part | Independent? | Consequence | Hypotheses |
| --- | --- | --- | --- |
| DDS delivery, discovery and liveliness; OS scheduling; elapsed time; container kills and partitions | yes | what fidelity results can speak to | H2.1, H2.1-rep (partially); jitter in H2.3 |
| Topic rates, mean service times, queue bounds, failover rule, placement | no (same plan) | agreement is not evidence | H2.2a/b, H2.3, H1; baseline scale of H2.1/H2.1-rep |
| Trigger policies (reactive behaviour) | no (shared function) | reactive simulator vs. counterpart is circular | O-react |
| Late-sample handling | no (configured rule) | engine late-drop mode is never truth | – |
| Application logic | no (stubs) | no result covers real application logic | all |

### Registered fidelity studies and faithful H2.1 replication

Protocols were frozen as git commits in our public repository [15] (not an external registry) before running simulator comparisons; claim tables, amendments and arms are detailed in Online Resource 1 (§S4, Table S5). The unit of analysis is the *scenario*. Topic rates are scaled by $\kappa \le 1$ so the busiest host stays within the pilot limit $B_h = 3{,}033$ msg/s, and latency is compared only at $\kappa = 1$. Core simulator arms are **S0** (published $I_{\mathrm{dyn}}$), **S2** (S0 + DDS deadline semantics, per-host processing stations, per-process RNG streams, replica awareness) and **S3** (S2 calibrated from a disjoint run), alongside closed-form references **R** and **$R_{\mathrm{infra}}$**.

**Study 1 (registered study, commit `9f84aad9**, $n = 8$).` Eight scenarios passed the capacity gate at $\kappa = 1$ (one withdrawn by a blinded amendment for compute cost; Online Resource 1, §S4). Under open-loop behaviour, primary **H1** tested whether S2 ranks publisher-crash impact better than S0 (one-sided exact Wilcoxon signed-rank test [46], $\alpha = 0.05$, Hodges–Lehmann (HL) shift with 95% CI, TOST equivalence against $\delta = 0.05$), with Holm-corrected secondary tests H2–H5.

**Study 2 (registered study executed with protocol deviations, commit `0bbe06af**, $n = 14$).` Designed after Study 1's results were known, Study 2 reuses Study 1's eight scenarios, restores `industrial_scada`, and adds five hand-curated topologies inspired by open-source systems (one runs at $\kappa = 0.74$ and is excluded from latency). Primary **H2.1** tests whether S2 lowers steady-state p50 latency error vs. S0 ($n = 13$, one-sided exact Wilcoxon); Holm-corrected two-sided secondary tests cover infrastructure crash ranking and stall sets against 0.85 (**H2.2a/b**), perturbed calibration delivery error (**H2.3**) and top-3 publisher omission error vs. a crash reference (**H2.4**). Crucially, Study 2's runner departed from its frozen protocol in four ways (Table 6): fixed run order, no validity checks with reruns, unblinded per-scenario comparisons, and no per-run trace archiving (plus an outcome-informed pre-freeze stall-rule adjustment for slow publishers and three skipped descriptive analyses). We therefore qualify all positive Study 2 outcomes in Table 7 as *deviated execution*.

**Faithful H2.1 replication (**H2.1-rep**, commit `b8143b02`, $n = 13$).** Because H2.1 is Study 2's sole positive (partially) independent outcome, we re-executed it under full safeguards on a clean tree prior to any Docker run: all $13 \times 3 = 39$ $\kappa = 1$ fault-free runs were globally shuffled (`seed=20261201`), validity-checked under Study 1's §10 and Amendment 1 (host/container liveness, median rate error $\le 10\%$, up to two deterministic reruns), gzip-archived with SHA-256 digests, and strictly blinded across two decoupled CLI phases (`sweep` imports zero simulator/statistical modules; `analyze` refuses unsealed manifests). Primary analysis aggregates S0 and S2 over five simulator seeds (`42, 123, 456, 789, 2024`), logs `seed=42` sensitivity, and evaluates S0 vs. S2 p95 attainment (closing Study 2's final skipped descriptive analysis).

**Environment, CPU instrumentation and code invariance.** All Docker runs used one workstation—Intel Core i7-1370P (14 physical cores: 6 P-cores with SMT + 8 E-cores; 20 logical CPUs), 30 GiB RAM, Ubuntu Linux kernel `7.0.0-44-generic`, Docker `29.1.3`—with no container CPU pinning/caps (except the P-core control in §6.3) and sleep-based stubs (`service_work="sleep"`). *Peak CPU p95* polls `docker stats` at 1 Hz over $[5\,\text{s}, 60\,\text{s}]$ (100% = one logical core), computes the linear-interpolated 95th percentile per container, and takes the max across containers and repetitions. Study 1 used an 80% CPU limit only in its pilot ramp setting $B_h$, whereas §10 `run_validity` checked liveness and $\le 10\%$ rate error while logging CPU descriptively; Study 2 assigned $\kappa = 1$ to `autoware_ros2`, `edgex` and `homeassistant` analytically (1,700–2,369 msg/s $< B_h$), and H2.1-rep kept that exact population and §10 gate to avoid post-hoc filtering (§6.3 tests saturation via a pre-specified exclusion rule and P-core pinning). Finally, an automated diff and `git worktree` regression between `0bbe06af` and `b8143b02` confirms that only eight files under `saag/` changed—all docstrings or inert additive follow-ups—with zero bytes changed in core testbed files and bit-exact (0.000 ms difference) S0/S2 steady-state latency (Online Resource 1, Table S17).

**Table 6.** Study 2: registered plan vs. execution (deviated execution) and subsequent closures

| Item | Registered | Executed (Study 2) and subsequent closure |
| --- | --- | --- |
| Runs; machine time | 300–360 runs; 5–7 h | 853 runs (247 infra targets $\times$ 3); 17.95 h |
| Descriptive analyses | partition lag; H2.3 drift TP/FP; S0 p95 | skipped in Study 2; closed via calibrated drift (§6.2), 7-topology partitions and H2.1-rep p95 (§6.3) |
| Trace archiving | as in Study 1 | not done (medians only); SHA-256 gzip archives restored in H2.1-rep |
| Order, validity, blinding | seeded random; $\le 2$ reruns; blinded sweep | fixed order, no validity checks, unblinded per scenario; all restored in H2.1-rep (39/39 valid, 0 reruns) |
