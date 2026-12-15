## Fidelity Assessment and Empirical Design

We operationalise fidelity across three trace dimensions (§5.1), separate independent evidence from shared construction (§5.1), and evaluate $I_{\mathrm{dyn}}$ through a blinded, pre-registered cross-middleware confirmatory study complemented by partition sweeps, model-tier crash benchmarks and three independently written DDS and Mosquitto applications (§5.2).

### Fidelity dimensions and independence analysis

Each advisory fidelity report compares one simulated ($I_{\mathrm{dyn}}$) trace against one observed trace along three dimensions:

1. **Steady state:** Per-entity relative errors checked against the tolerance-based consistency relation in Eq. (4).
2. **Fault response:** Observed impact $I_{\mathrm{obs}}(v)$ applies Eq. (1) directly to counterpart traces (reproducing engine $I_{\mathrm{dyn}}$ within $2\times 10^{-4}$ on simulated traces). Impact rankings are compared via Spearman's $\rho$ (reported only for $n \ge 5$ targets), and stall sets via Jaccard similarity $J$. A publisher is marked stalled if it remains silent for $\max(1\,\text{s}, 3/\hat r, 1.5\cdot\text{max pre-fault gap})$ until run end.
3. **Middleware status:** Counts of entities reporting non-zero DDS liveliness, deadline or sample-loss events, excluding unmodelled relay processes.

Because the generated counterpart is compiled from $\mathcal{G}$, reporting agreement that holds by construction as “fidelity” would be circular [53]. Table 5 classifies each counterpart mechanism prior to any trace comparison. Only the independent row counts as fidelity evidence, and every `hybrid-verify` report logs this scope bound.

**Table 5.** Independence analysis of the emulated counterpart. Only the independent row counts as fidelity evidence

| Counterpart part | Independent? | Consequence | Evaluated by |
| --- | --- | --- | --- |
| DDS delivery, discovery and liveliness; native Mosquitto TCP forwarding, QoS 0/1 and reconnect; Linux bridge and CFS scheduling; elapsed time; kills and `tc` partitions | yes | what fidelity results can speak to | Confirmatory C-H1, C-H2, C-H3; native MQTT crashes; partitions; standalone apps |
| Topic rates, service times, legacy DDS broker relays, queue bounds, failover rule, placement | no (same plan) | not independent fidelity evidence | Crash consistency ($\mathbf{R}_{\mathrm{infra}}$); perturbation recovery round trip |
| Trigger policies and late-drop handling | no (shared config) | reactive stub agreement is circular | Non-stub apps in §6.3 |
| Application logic | no (stubs) | excludes real business logic | Non-stub apps in §6.3 |

### Empirical design and pre-registered confirmatory study

All study protocols are unified and frozen in `docs/research/fidelity/PREREGISTRATION.md` [15] prior to execution. The unit of analysis is the *scenario*. We evaluate nested simulator arms alongside closed-form structural references ($\mathbf{R}, \mathbf{R}_{\mathrm{infra}}$, Eq. (2)) and static/graph tiers ($G_{\mathrm{an}}, I^*, I_{\mathrm{comp}}$):

- **S0:** Published baseline $I_{\mathrm{dyn}}$ engine (no broker stations, no host-CPU pools).
- **S1:** S0 plus DDS deadline semantics, per-process RNG streams and replica awareness (independent per-app stations).
- **S2:** Full simulator adding broker stations and shared host-CPU pools (`PriorityResource`) on top of S1.
- **S3:** S2 (or S1, denoted S3$_{\mathrm{S1}}$) calibrated on a strictly disjoint counterpart trace; on native MQTT, S3$_{\mathrm{abstain}}$ abstains on black-box broker times whereas S3$_{\mathrm{transit}}$ applies M/M/1 inversion (Eq. (3)).

**Exploratory motivation from preliminary DDS studies.** Preliminary corpus sweeps over Cyclone DDS (Study 1, $n = 8$, 2,738 runs; Study 2 and its blinded replications H2.1-rep [$n = 13$, 39 runs] and H2.3-rep [$n = 14$, 28 runs]; full matrices and protocol audits archived in Online Resource 1, Tables S9–S24) established three baseline findings that shaped our final confirmatory design:

1. *Closed-form crash equivalence:* On open-loop infrastructure crashes, static rate-weighted $\mathbf{R}_{\mathrm{infra}}$ matched or exceeded $I_{\mathrm{dyn}}$ on ranking in 6/8 topologies ($\rho = 0.993$ vs. $0.984$) and stall sets in 8/8 ($J = 1.000$ vs. $0.939$), proving that open-loop crash agreement is shared-construction consistency rather than dynamic fidelity.
2. *Parameter recovery round trip:* Under $+50\%/-35\%$ rate shifts and $2\times$ service slowdowns, blinded calibration (H2.3-rep, 28/28 valid runs) reduced disjoint delivery error on 14 of 14 topologies ($6.2\% \to 1.8\%$, HL $+0.078$, $p = 0.00012$).
3. *The `BrokerRelay` sleep-stub confound:* Although blinded H2.1-rep reduced sleep-stub p50 error on 11 of 13 topologies ($35.8\% \to 22.6\%$, $p = 0.0012$), a five-arm ablation (Table S21) revealed that M2S-emulated DDS `BrokerRelay` stations sleeping for the shared plan's `service_mean_s` drove 97% of that gain ($p = 0.0017$), while host-CPU pools added zero sleep-stub benefit ($p = 0.63$).

**Final pre-registered cross-middleware confirmatory study (C-H1, C-H2, C-H3).** Eliminating synthetic `BrokerRelay` sleeps cleanly separates peer-to-peer brokerless DDS from native Mosquitto MQTT. We therefore froze a clean, blinded confirmatory protocol (`PREREGISTRATION.md`, Part V) across **16 unique topologies**—including **eight brand-new unseen generated topologies** (four brokerless DDS and four brokered MQTT stored separately in `data/scenarios_confirmatory/` to keep the v1 corpus manifest untouched) plus eight existing topologies run with fresh seeds—comprising **124 Docker runs** (Table 6).

**Table 6.** Pre-registered cross-middleware confirmatory study design (124 blinded Docker runs across 16 unique topologies; 35 s runs, 5 s warm-up, 5-seed simulator median, strictly disjoint calibration and evaluation)

| Study | Question | $n$ (runs) | Configuration & arms | Pre-registered test & decision rule |
| --- | --- | --- | --- | --- |
| **C-H1** | Brokerless 1-core CPU-capped host pools (DDS) | 8 (32) | Brokerless DDS, `service_work="cpu"`, Docker `cpus=1` asserted per host ($u \approx 0.75$); S1 vs. S2 (and calibrated S3$_{\mathrm{S1}}$ vs. S3$_{\mathrm{S2}}$); 1 cal + 3 eval | Exact Wilcoxon (Holm across C-H1a p50 one-sided, C-H1b p95 two-sided); C-H1a confirmed iff $p_{\mathrm{Holm}} < 0.05$, $\mathrm{HL} > 0$, $\ge 6/8$ wins |
| **C-H2** | Native Mosquitto M/M/1 transit calibration (MQTT) | 8 (32) | Native Mosquitto 2.0.21 (`–transport mqtt`), sleep stubs; S2 vs. S3$_{\mathrm{abstain}}$ vs. S3$_{\mathrm{transit}}$ (plus S0); 1 cal + 3 eval | 4-way Holm one-sided exact Wilcoxon (S3$_{\mathrm{transit}}$ vs. S2 & S3$_{\mathrm{abstain}}$ on p50/p95); confirmed iff $p_{\mathrm{Holm}} < 0.05$, $\mathrm{HL} > 0$, delivery err $\le 0.05$ |
| **C-H3** | Nominal-relative drift: same-session FP & $1.50\times$ recall | 12 (60) | 6 brokerless DDS + 6 native MQTT; same-session 3 nominal fit + 1 held-out nominal (FP) + 1 pure $1.50\times$ slowdown (TP) | C-H3a: FP $\le 1/12$ and med p50 tol $\le 0.30$; C-H3b: recall $\ge 10/12$ (binomial $p < 0.02$), $\ge$ raw recall, narrower p50 tol (Wilcoxon $p < 0.01$) |

**Execution safeguards and environment.** All 124 confirmatory runs executed under strict two-phase blinding: Phase 1 (`confirmatory_study.py sweep`) imports zero simulator, calibrator or statistical modules (verified by AST test), runs globally shuffled schedules (keeping each C-H3 topology's 5 runs contiguous in one session), enforces container liveness and $\le 10\%$ rate error, and seals gzip archives with SHA-256 checksums before Phase 2 (`analyze`) unlocks. All Docker experiments ran on one Linux workstation: Intel Core i7-1370P (14 physical cores, 20 logical CPUs), 30 GiB RAM, Ubuntu Linux kernel `7.0.0-44-generic`, Docker `29.1.3`, Cyclone DDS 11.0.1 and Eclipse Mosquitto 2.0.21 (`paho-mqtt` 2.1.0; official `eclipse-mosquitto:2.0` image for the standalone IoT mesh). *Peak CPU p95* polls `docker stats` at 1 Hz over $[5\,\text{s}, T]$ (100% = one logical core) and takes the max container 95th percentile.
