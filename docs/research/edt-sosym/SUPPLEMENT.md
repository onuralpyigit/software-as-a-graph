# Online Resource 1

**Article:** *Independence-Aware Fidelity Assessment of Digital Twin Prototypes: A Model-Driven Approach for Publish–Subscribe Systems*  
**Journal:** Software and Systems Modeling (Theme Section on Engineering of Digital Twins)  
**Authors:** Ibrahim Onuralp Yigit, Feza Buzluca  
**Corresponding author:** Ibrahim Onuralp Yigit, Department of Computer Engineering, Istanbul Technical University, 34469 Istanbul, Turkey (`yigiti@itu.edu.tr`)

This resource accompanies the 23-page manuscript ([manuscript.pdf](latex/manuscript.pdf)). It provides the metamodel, QoS and chaos mappings, trace-schema thresholds, pre-specified claim table, per-scenario matrices, post-hoc analyses, blinded replications (`H2.1-rep`, `H2.3-rep`), causal ablations, brokerless DDS and single-core CPU controls, nominal-relative drift analyses, native MQTT 5.0 / Eclipse Mosquitto M2S back-end evaluation, all three standalone applications, and the final 124-run cross-middleware confirmatory study (`C-H1`, `C-H2`, `C-H3`, Table S28) with its exploratory processor-sharing follow-up (Table S29), the closed-form baselines for the standalone crashes and for latency (Tables S30–S31), and measured costs (Table S32), together with exact reproduction commands.

### Reading Guide: Provenance Tags & Legacy Paths

- **Provenance tags** (used in table titles below to distinguish evidence sources):
  - `[P]` — Preliminary exploratory / smoke-test runs (Tables S7–S8).
  - `[S1]` — Study 1 (Part I, commit `9f84aad9`; Tables S9, S11).
  - `[S2]` — Study 2 (Part II, commit `0bbe06af`, superseded due to four protocol deviations; Tables S10, S12).
  - `[S2-rep]` — Blinded faithful replications of Study 2 hypotheses (`H2.1-rep`, Part III, Table S16; `H2.3-rep`, Part IV, Table S20).
  - `[PH]` — Post-hoc analyses computed from archived traces or models without new Docker runs (Tables S11, S22–S24, S30–S31).
  - `[F]` — Follow-up Docker evaluations and control experiments (Tables S13–S15, S18–S19, S21–S22, S24–S27, S29).
- **Two similarly named result folders:** `results/confirmatory_study_v1_20261214/` holds the confirmatory study reported in the paper (Part V, `C-H1`–`C-H3`, 124 runs). `results/confirmatory_study/` holds the exploratory follow-up (Part VI, `H1`–`H3`, 160 runs). The two use the same topologies but different settings, so their numbers differ. [results/README.md](../../../results/README.md) maps every folder to its tables.
- **Names used in the paper.** The paper uses descriptive names. This resource and the result files keep the original labels:

  | Name in the paper | Label here |
  |---|---|
  | Baseline engine | `S0` |
  | Independent stations | `S1` |
  | Shared CPU pool (on MQTT: planned broker times) | `S2` |
  | Calibrated independent stations / calibrated shared pool | `S3_S1` / `S3_S2` |
  | Abstaining calibration / transit calibration | `S3_abstain` / `S3_transit` |
  | Service-time baseline | `service_cal`, `service_plan` (Table S31) |
  | Confirmatory study / follow-up study | Part V / Part VI |

- **Legacy repository paths** (kept unchanged on disk for reproducibility):
  - `results/sosym_r2_analyses/` and `reproduce/sosym_r2_analyses.py` store the follow-up analyses in Tables S22–S24 (H2.1 regression diagnosis, static/graph-tier crash benchmark, nominal-relative drift, and brokerless DDS control).

---

## S1. Metamodel Abstract Syntax & Opt-in Simulator Arms (§3.1–§3.2)

### Table S1: Abstract Syntax of the Multi-View Architecture Metamodel ($\mathcal{G}$)

| Category | Element / Projection | Key Attributes and Semantics |
|---|---|---|
| **Vertices ($V$)** | `Application` | Trigger policy (periodic, any-of, all-of, `k_of_n:K`), service time, replicas |
| | `Library` | Shared software module transitively coupling applications via `uses` |
| | `Topic` | QoS contract: reliability, durability, history depth, deadline, priority, payload, rate |
| | `Broker` | Message relay routing topics; service time and active/standby failover role |
| | `Node` | Hosting compute node; CPU capacity, failure domain, resident components |
| | `NetworkDevice` | Switch or router on physical paths; separates host partitions when failed |
| **Structural ($E_s$)** | `publishes_to` | `App`/`Lib` $\to$ `Topic` (data emission) |
| | `subscribes_to` | `App`/`Lib` $\to$ `Topic` (data consumption) |
| | `routes` | `Broker` $\to$ `Topic` (brokered topic mediation) |
| | `runs_on` | `App`/`Broker` $\to$ `Node` (deployment placement; multi-edge denotes replicas) |
| | `connects_to` | `Node`/`NetDev` $\leftrightarrow$ `Node`/`NetDev` (symmetric link: bandwidth, latency) |
| | `uses` | `App`/`Lib` $\to$ `Lib` (code dependency chain) |
| **Analysis ($G_{\mathrm{an}}$)** | $\ell \in \{\text{app}, \text{infra}, \text{mw}, \text{system}\}$ | Derived `depends_on` edges (Rules 1–7; probabilistic union & worst-case lift) projected by layer |

### Topic Criticality Weight
The weight $w(t)$ of a topic (§3.1 of the paper) combines a QoS score $q$, a payload-size factor $\tilde{s}$ and a rate factor $\tilde{f}$:

$$w(t) = \mathrm{clamp}_{[0.01,\,1]}\left(\beta\, q(t) + \alpha\, \tilde{s}(t) + \psi\, \tilde{f}(t)\right), \qquad (\beta, \alpha, \psi) = (0.75, 0.15, 0.10)$$

- $\tilde{s} = \min(1, \log_2(1 + \text{bytes}) / 20)$, which reaches 1 at 1 MiB.
- $\tilde{f} = \min(1, \log_{10}(1 + \text{Hz}) / 3)$, which reaches 1 at about 1 kHz.

Publish, subscribe and route edges inherit $w(t)$. *Sensitivity:* across the 375 topics of the seven core domain topologies, moving $(\beta, \alpha, \psi)$ from QoS only $(1, 0, 0)$ to equal weights $(1/3, 1/3, 1/3)$ keeps the topic ranking at Spearman $\rho \in [0.85, 0.97]$. The weights affect only the analysis view and the graph simulators, not the fidelity assessment of $I_{\mathrm{dyn}}$.

### Opt-in Simulator Arms & Pre-Deployment Uncertainty Sweeps
Beyond the default queue-flow oracle ($I_{\mathrm{dyn}}$), the framework provides two opt-in runtime-realism arms and an uncertainty-quantification mode:
- **Queued physical links:** Per-hop serialisation queues derived from `capacity_mbps` and propagation latency over undirected `connects_to` edges.
- **DDS latency-SLA reactive degradation:** Refreshes input freshness only for deliveries meeting `deadline_ms`, allowing gray slowdowns and link congestion to propagate under non-dropping DDS semantics.
- **Pre-deployment uncertainty sweeps:** Samples uncertain runtime parameters via Latin Hypercube or scrambled Sobol designs, reporting upper-tail CVaR risk rankings alongside mean impact and attributing impact variance via Spearman $\rho$ (numeric) and $\eta^2$ (categorical).

---

## S2. Model-to-System Implementation Details (§4.1)

### Table S2: Mapping from Model-Level Topic QoS to Cyclone DDS Policies

| Model Attribute | Cyclone DDS Policy |
|---|---|
| `reliability` | `Reliable` (max. blocking 100 ms) / `BestEffort` |
| `durability` | `Volatile` / `TransientLocal` / `Transient` / `Persistent` |
| `history_depth` | `KeepLast`($d$), with $d = 100$ when absent |
| `deadline` | `Deadline`, only when declared |
| `transport_priority` | `TransportPriority` (low 0 … critical 3) |
| `payload_size` | Zero-filled payload of that size (opt-in via `--carry-payload`) |
| *(plan-wide)* | `Liveliness` `Automatic`, lease 1 s |

The mapping is kept as plain data separate from the Cyclone DDS binding so it is unit-tested without DDS installed.

### Table S3: Compilation of Unified `FaultSpec` Specifications into Counterpart Chaos Actions

Application-level faults reach a process inside a container via a control file polled by the host agent every 0.1 s.

| Fault (Target, Mode) | Counterpart Chaos Action |
|---|---|
| Host crash | `docker kill` of the host's container |
| Host transient crash | `docker kill`, later `docker start`; residents restart fresh, telemetry appended |
| Host freeze | `docker pause` / `docker unpause` |
| Host slowdown | Slowdown control file for every resident |
| Application or broker crash, transient crash, freeze, slowdown, omission, babbling | Control file read by the agent, reset when the fault ends |
| Link flap | Partition during each bad period (shared seeded Gilbert–Elliott schedule): blocked containers drop ingress unicast and multicast traffic from each other via `tc`, so DDS discovery and liveliness see the cut |
| Network-device crash (with network gating) | Partition of every host pair that `connects_to` no longer connects |
| Buffer leak, redelivery storm | Reported as **unsupported** in report `caveats`, never silently skipped |

### Harness Implementation Notes
- **WaitSet poller (avoiding GIL stalls):** Samples are taken by a poller thread blocked on a DDS WaitSet rather than middleware listener callbacks, because a Python listener executes on Cyclone DDS's receive thread while holding the reader's lock and waiting for the GIL, stalling reception under load.
- **Opt-in build options:**
  - *CPU-bound service (`--service-work cpu`):* Burns service time on CPU instead of sleeping, capping each container at its plan CPU count and refusing to run if total demand exceeds host cores.
  - *Payload carrying (`--carry-payload`):* Puts each topic's declared payload size on the wire ($\approx 12\text{ ns/byte}$ serialisation cost, $\approx 0.4\text{ ms}$ for 32 KiB).
- **Containers and images:** M2S builds separate DDS and MQTT Docker images and places all containers on one shared bridge. The deployment plan is written to `deployment.json`.
- **Native brokers:** The *i*-th modelled broker runs as one `mosquitto` daemon on port 1883 + *i*. Clients use `paho-mqtt` 2.1.0.
- **Timing stubs:** CPU-bound stubs burn their service time with SHA-256 hashing.
- **Network gating (`--network-gating`):** Removes cut links and crashed hosts/devices from `connects_to` using the exact same shared reachability module as the simulator, partitioning disconnected host pairs before traffic starts.

---

## S3. OpenTelemetry-Shaped Trace Schema & Calibrator Thresholds (§4.2)

### Eight JSONL Event Kinds
Every event carries a shared-clock timestamp (`time_unix_s`), event name, and OpenTelemetry messaging attributes (`service.name`, `messaging.destination.name`, `messaging.message.id`):
1. `publish` — topic emission.
2. `deliver` — sample processed within deadline, carrying end-to-end latency and service time.
3. `deadline_miss` — sample processed and dropped as late; carries its service time (preventing a 45% survivor bias observed on `atm` before deadline misses logged service times).
4. `drop` — queue overflow, dead-broker drop, or network-partition drop.
5. `forward` — broker relay forwarding a sample, carrying measured broker service time without double-counting application deliveries.
6. `state` — component lifecycle event (crash, recovery, freeze/thaw, overload, replica takeover).
7. `status` — periodic DDS status counts (agent-side deadline/cache counters only on Mosquitto).
8. `health` — component health-state transitions for the operational health summary (not read by calibration or fidelity comparison).

### Estimator Thresholds
- **Outage-robust topic rates:** Silence gaps exceeding $\max(5\text{ s}, 10 \cdot \text{median gap})$ are subtracted from active duration.
- **Service-time distributions:** Exponential when $\text{CV} \in [0.7, 1.3]$, lognormal otherwise; requires $\ge 5$ samples.
- **Workload burstiness (MMPP):** Requires $\ge 30$ active emissions; $\text{CV} < 0.25 \Rightarrow$ periodic; $\text{CV} > 1.15$ and Fano factor $> 1.5 \Rightarrow$ 1D two-means segmentation into burst/calm states estimating burst ratio, burst fraction, and mean burst duration; otherwise homogeneous Poisson.
- **Trigger policies:** Input freshness states require enough duration for $\ge 3$ expected emissions; partial-outage emission shares in $(0.2, 0.8)$ are matched against candidate $K \in \{2,\dots,N\}$ ramps and reported as `k_of_n:K` only when a unique $K$ fits within tolerance.

---

## S4. Fidelity Tolerances, Pre-Specified Claim Table and Study Arms (§4.2, §§5–6)

### Table S4: Default Steady-State Tolerances

| Metric | Default Tolerance | Error Type |
|---|---:|---|
| Topic publication rate | 5% | Relative error |
| Reader delivery rate | 10% | Relative error |
| Latency p50 / p95 | 25% / 35% | Relative error |
| Deadline-miss share | 0.05 | Absolute difference |

### Table S5: Pre-Specified Claim Table Governing Study 1 & Study 2 Outcomes

| Outcome | Licensed Claim | Disallowed Claim |
|---|---|---|
| Study 1 H1 inconclusive; H3 n.s. | On 8 emulated DDS systems under periodic open-loop behaviour, S2 and S0 are indistinguishable on publisher ranking and add no ranking value over closed-form R. | That S2 and S0 are equal; that added model detail is useless; that $I_{\mathrm{dyn}}$ is validated for production apps. |
| Study 2 H2.1 better | Modelling host stations (S2) significantly lowers steady-state p50 latency error on full-rate ($\kappa = 1$) emulated DDS topologies. | That simulated latencies match production C++ application logic. |
| Study 2 H2.2a/b significant | S2 reproduces broker and host crash rankings ($\rho > 0.85$) and stall sets ($J > 0.85$) across synthetic and OSS-inspired topologies. | That open-loop publisher ranking beats R (Study 1 stands unmodified). |
| Study 2 H2.3 significant | Under parameter misspecification, S2M calibration (S3) significantly cuts per-reader delivery error on emulated DDS systems. | That non-identifiable parameters (staleness window, periodic burstiness) are recovered. |
| Study 2 H2.4 n.s. | S2 does not significantly outperform an unscaled crash reference on 10 s $p = 0.5$ top-3 publisher omissions. | That gray-failure modelling is superior on all fault modes or that unsupported modes work. |

*Classification note.* The claim table above is reproduced as originally specified. Because the post-hoc structural reference in Table S11 closely tracks the H2.2 results from the deployment plan alone, the manuscript (§7.5) does not count H2.2 as fidelity evidence, and it treats H2.3 as a parameter-recovery round trip.

### Study Arms (Study 1 and Study 2)

| Arm | Configuration |
|---|---|
| S0 | Published $I_{\mathrm{dyn}}$ engine |
| S1 | S0 + DDS deadline semantics |
| S2 | S1 + per-host processing stations (CPU contention), per-process random streams, replica awareness |
| S3 | S2 calibrated from a disjoint counterpart run |
| S4 | S2 with reactive (trigger-policy) behaviour; Study 1 `O-react` only, descriptive |
| R | Closed-form reference: topic rate × readership of the failed publisher (Study 1) |
| N | Shuffled-label instrument check; its median $\rho$ must lie within $\pm 0.10$ (Study 1) |

*Arms in Parts V and VI.* The table above describes Studies 1 and 2. In Parts V and VI, S1 also has replica awareness and per-process random streams, so that S1 and S2 differ only in the stations and host-CPU pools. Part VI splits S2 into `S2_FIFO` (the non-preemptive pool of Part V) and `S2_PS` (exact processor sharing). Both use planned service times. `S3_S2_FIFO` and `S3_S2_PS` are the same pools with service times fitted from measured CPU time; `S3_S1` uses fitted elapsed time (Table S29).

Study 1 hypotheses: **H1** S2 vs. S0 on publisher ranking (primary; one-sided exact Wilcoxon, HL + 95% CI, TOST against $\delta = 0.05$); Holm-corrected secondary **H2** $\rho(\mathrm{S0}) > 0.70$, **H3** S2 vs. R, **H4** S0 vs. R, **H5** S2 vs. S3 delivery error. Noise ceilings $C_s$ are leave-one-repetition-out Spearman correlations of the observed impacts.

### Protocols & Amendments Summary
All study protocols are consolidated in one unified file: [../fidelity/PREREGISTRATION.md](../fidelity/PREREGISTRATION.md) — Part I (Study 1, commit `9f84aad9`, 16 Nov 2026; simulator freeze `d4d5ca05`), Part II (Study 2 — executed with protocol deviations, commit `0bbe06af`, 24 Nov 2026), Part III (faithful blinded `H2.1-rep`, clean local commit `b8143b02`, 1 Dec 2026), Part IV (faithful blinded `H2.3-rep`, protocol dated 8 Dec 2026; executed on dirty tree `dbfab5bb` and committed post-run in `555e10ee` on 9 Dec 2026), Part V (cross-middleware confirmatory study C-H1/C-H2/C-H3, pre-specified locally 14 Dec 2026, executed on dirty tree `b475250c`, sealed `2026-12-14T21:38:08Z`, committed with results in `f27323d7` on 15 Dec 2026), and Part VI (exploratory follow-up, clean local commit `d02f6400` 9 s before run, pushed post-run `2026-12-19T14:17:07Z`; reported descriptively). Full result reports: [../fidelity/RESULTS.md](../fidelity/RESULTS.md), [../fidelity/RESULTS_V2.md](../fidelity/RESULTS_V2.md), [../fidelity/RESULTS_H2_1.md](../fidelity/RESULTS_H2_1.md), [../fidelity/RESULTS_H2_3.md](../fidelity/RESULTS_H2_3.md), and [../fidelity/CONFIRMATORY_RESULTS.md](../fidelity/CONFIRMATORY_RESULTS.md).
- **Capacity gate:** Pilot ramps set $B_h = 3{,}033$ msg/s (CPU binding limit). Nine of 12 candidates passed at $\kappa = 1$ (excluded: `av` CPU gate 108%, `enterprise` peer discovery/rate gate, `financial_trading` $\kappa = 0.165 < 0.2$).
- **Amendment 1 (2026-11-21):** Standby-only hosts (`industrial_scada` `N4`) judged by `docker stats` container liveness instead of log recency (31/80 early attempts rejected under original check).
- **Amendment 2 (2026-11-22):** `industrial_scada` withdrawn before any simulator comparison to avoid a ~400-run re-run (~7–8 h), yielding $n = 8$ at $\kappa = 1$. Both amendments were committed before any simulator comparison.

### Table S5b: Complete Registry of Pre-Specified Studies, Hypotheses and Outcomes

One row per pre-specified hypothesis across all six pre-specified studies referenced in this manuscript—the five earlier/confirmatory studies (Parts I–V) plus the exploratory follow-up study (Part VI, reported descriptively; H2 grouped into four 4-way Holm families), including all inconclusive and negative outcomes; see Table 6 of the manuscript for the at-a-glance overview covering verification and exploratory evaluations as well.

| Study (Part) | Commit (freeze date) | $n$ (runs) | Hypothesis | Outcome (incl. inconclusive / negative) | Protocol deviations | Where used in paper |
|---|---|---|---|---|---|---|
| Study 1 (Part I) | `9f84aad9` (2026-11-16); sim `d4d5ca05` | 8 (2,738 obs; 10,950 sim) | **H1** *(primary)*: S2 vs. S0 publisher ranking | **Inconclusive** (6/8 wins, HL $+0.014$ $[-0.002, +0.094]$, one-sided $p_{\mathrm{sup}} = 0.098$, TOST $p = 0.098$) | Amendments 1–2 before sim comparison (`ede23272`, `777a716e`/`d324a21a`); `industrial_scada` withdrawn | §6.3 (Table 6); §7.5 Fig. 5 & Table S23 (archived traces); Tables S9, S11 |
| Study 1 (Part I) | `9f84aad9` | 8 (2,738 obs; 10,950 sim) | **H2** *(secondary)*: $\rho(\mathrm{S0}) > 0.70$ | **Not significant** (HL $+0.212$, raw $p = 0.016$, Holm n.s.) | Same as above | Table S9 |
| Study 1 (Part I) | `9f84aad9` | 8 (2,738 obs; 10,950 sim) | **H3** *(secondary)*: S2 vs. closed-form $\mathbf{R}$ | **Not significant** (med `0.916` vs. `0.931`, HL $+0.002$, raw $p = 0.84$) | Same as above | §7.5 (closed-form baselines); Table S9 |
| Study 1 (Part I) | `9f84aad9` | 8 (2,738 obs; 10,950 sim) | **H4** *(secondary)*: S0 vs. closed-form $\mathbf{R}$ | **Not significant** (HL $-0.014$, raw $p = 0.078$) | Same as above | Table S9 |
| Study 1 (Part I) | `9f84aad9` | 8 (2,738 obs; 10,950 sim) | **H5** *(secondary)*: S2 vs. S3 delivery error | **Not significant** (HL `0.000`, raw $p = 0.50$; floor effect) | Same as above | Table S9 |
| Study 2 (Part II) | `0bbe06af` (2026-11-24) | 13 latency / 14 total (853) | **H2.1** *(primary)*: S2 vs. S0 p50 latency | **Better** (11/13 wins, HL $+0.135$, $p = 0.00061$) — *superseded by H2.1-rep* | 4 deviations: fixed run order, omitted validity checks, unblinded per-scenario analysis, no trace archiving (Table S12); 853 vs. 300–360 planned runs | §6.3 (Table 6); §8.3 (internal validity); Tables S10, S12 |
| Study 2 (Part II) | `0bbe06af` | 14 (853) | **H2.2a** *(secondary)*: Infra $\rho > 0.85$ | **Significant** (med `0.979`, $p_{\mathrm{Holm}} = 0.00049$) — *not counted as fidelity evidence* | Same 4 deviations | §6.3, §7.5; Tables S10, S11b, S12 |
| Study 2 (Part II) | `0bbe06af` | 14 (853) | **H2.2b** *(secondary)*: Infra stall $J > 0.85$ | **Significant** (med `1.000`, $p_{\mathrm{Holm}} = 0.00049$) — *not counted as fidelity evidence* | Same 4 deviations | §6.3, §7.5; Tables S10, S11b, S12 |
| Study 2 (Part II) | `0bbe06af` | 14 (853) | **H2.3** *(secondary)*: Perturbed cal. S2 vs. S3 | **Significant** (14/14 wins, HL $+0.096$, $p_{\mathrm{Holm}} = 0.00049$) — *superseded by H2.3-rep* | Same 4 deviations | §6.3; Tables S10, S12 |
| Study 2 (Part II) | `0bbe06af` | 14 (853) | **H2.4** *(secondary)*: Omission vs. crash ref | **Not significant** (HL $+0.00034$, raw $p = 0.542$) | Same 4 deviations | Table S10 |
| H2.1-rep (Part III) | `b8143b02` (2026-12-01) | 13 (39/39 valid) | **H2.1-rep** *(primary)*: S2 vs. S0 p50 latency | **Better** (11/13 wins, med `0.358 → 0.226`, HL $+0.150$, one-sided $p = 0.0012$) — *later confounded by `BrokerRelay` sleeps (most of the gain, Table S21)* | None (shuffled, validity-checked, blinded, SHA-256 archived; 0 reruns) | §6.3 (Table 6, 5-arm ablation); Tables S16, S21, S22 |
| H2.3-rep (Part IV) | `dbfab5bb` (`dirty: True`); committed post-run in `555e10ee` (2026-12-09)\‡ | 14 (28/28 valid) | **H2.3-rep** *(primary)*: Perturbed cal. S2 vs. S3 delivery | **Significant** (14/14 wins, med `0.062 → 0.018`, HL $+0.078$, two-sided $p = 0.00012$) — *parameter recovery* | None in execution (shuffled, validity-checked, blinded, SHA-256 archived; 0 reruns); executed ~20.3 h before commit `555e10ee` (Table S5c) | §6.3 (Table 6); §7.3; Table 8; Table S20 |
| Confirmatory (Part V) | `b475250c` (`dirty: True`); committed post-run in `f27323d7` (2026-12-15)\* | 8 (32/32 valid) | **C-H1a** *(primary)*: DDS 1-core p50 (S1 vs. S2) | **Not confirmed** (1/8 wins, med `0.349 → 0.677`, HL $-0.246$ $[-0.541, +0.058]$, one-sided $p_{\mathrm{Holm}} = 0.980$) | Second complete sweep: a first 124-run sweep was discarded (empty trace archives) and one validity rule was changed before the repeat (Table S5c(f)). Reported sweep AST-blinded, shuffled, SHA-256 sealed; committed with results post-run, no independent pre-execution timestamp (Table S5c) | §6.2 Tables 6–7; §7.4 Fig. 4; Tables 8–9; Table S28a |
| Confirmatory (Part V) | `f27323d7` | 8 (32/32 valid) | **C-H1b** *(secondary; Holm-corrected with C-H1a)*: DDS 1-core p95 (S1 vs. S2) | **S2 degrades p95** (0/8 wins, med `0.244 → 0.861`, HL $-0.650$ $[-1.222, -0.247]$, two-sided $p_{\mathrm{Holm}} = 0.0156$) | None | §6.2 Tables 6–7; §7.4 Fig. 4; Tables 8–9; Table S28a |
| Confirmatory (Part V) | `f27323d7` | 8 (32/32 valid) | **C-H2a** *(primary)*: MQTT p50 (S3$_{\mathrm{transit}}$ vs. S2) | **Not confirmed** (4/8 wins; post-hoc 4/4 on existing models, confounded with origin; HL $+0.044$ $[-0.113, +0.203]$, one-sided $p_{\mathrm{Holm}} = 0.922$) | None | §6.2 Tables 6–7; §7.4; Table 8; Table S28b |
| Confirmatory (Part V) | `f27323d7` | 8 (32/32 valid) | **C-H2b** *(primary)*: MQTT p50 (S3$_{\mathrm{transit}}$ vs. S3$_{\mathrm{abstain}}$) | **Not confirmed** (4/8 wins; post-hoc 4/4 on existing models, confounded with origin; HL $+0.044$ $[-0.126, +0.177]$, one-sided $p_{\mathrm{Holm}} = 0.922$) | None | §6.2 Tables 6–7; §7.4; Table 8; Table S28b |
| Confirmatory (Part V) | `f27323d7` | 8 (32/32 valid) | **C-H2c** *(primary)*: MQTT p95 (S3$_{\mathrm{transit}}$ vs. S2) | **Not confirmed** (3/8 wins, HL $-0.011$ $[-0.095, +0.073]$, one-sided $p_{\mathrm{Holm}} = 1.000$) | None | §6.2 Tables 6–7; §7.4; Table 8; Table S28b |
| Confirmatory (Part V) | `f27323d7` | 8 (32/32 valid) | **C-H2d** *(primary)*: MQTT p95 (S3$_{\mathrm{transit}}$ vs. S3$_{\mathrm{abstain}}$) | **Not confirmed** (3/8 wins, HL $-0.001$ $[-0.098, +0.111]$, one-sided $p_{\mathrm{Holm}} = 1.000$) | None | §6.2 Tables 6–7; §7.4; Table 8; Table S28b |
| Confirmatory (Part V) | `f27323d7` | 12 (60/60 valid) | **C-H3a** *(primary)*: Drift same-session FP & tol floor | **Confirmed** (`0/12` FP, 95% CI `[0.0%, 26.5%]`; med p50 tol `25.0%` $\le$ `30%`) | None | §6.2 Tables 6–7; §7.3; Table 8; Table S28c |
| Confirmatory (Part V) | `f27323d7` | 12 (60/60 valid) | **C-H3b** *(primary)*: Drift $1.50\times$ latency recall | **Confirmed** (`12/12` recall, 95% CI `[73.5%, 100%]`, one-sided $p_{\mathrm{binom}} = 0.00024$; recall $\ge$ raw `12/12`; p50 tol `25.0%` vs. raw `56.0%`, one-sided Wilcoxon $p = 0.00024$) | Raw comparator computed with one simulator seed (`42`) instead of the 5-seed median specified in Part V, §2, item 6; repeated with 5 seeds in Part VI (`59.4%`, same conclusion) | §6.2 Tables 6–7; §7.3; Table 8; Table S28c |
| Follow-up (Part VI)† | `d02f6400` (frozen 2026-12-16; `dirty: False`) | 8 (32/32 valid) | **H1a** *(primary, descriptive)*: DDS 1-core p50 (`S1` vs. `S2_FIFO`) | **`S2_FIFO` degrades p50** (0/8 wins, med `0.251 → 0.778`, HL `−0.548` `[−0.795, −0.329]`, two-sided $p_{\mathrm{Holm}} = 0.0313$, raw `0.0078`) | None in execution (AST-blinded, SHA-256 sealed); designed after Part V and re-used its 16 topologies; pushed post-run; 3/8 existing H1 hosts at ~101% `peak_cpu_p95` | §6.3 (Table 6); Table S5c *(descriptive only)* |
| Follow-up (Part VI)† | `d02f6400` | 8 (32/32 valid) | **H1b** *(primary, descriptive)*: DDS 1-core p95 (`S1` vs. `S2_FIFO`) | **`S2_FIFO` degrades p95** (0/8 wins, med `0.264 → 0.726`, HL `−0.421` `[−1.116, −0.121]`, two-sided $p_{\mathrm{Holm}} = 0.0313$, raw `0.0078`) | Same as above | §6.3 (Table 6); Table S5c *(descriptive only)* |
| Follow-up (Part VI)† | `d02f6400` | 8 (32/32 valid) | **H1c** *(primary, descriptive)*: DDS 1-core p50 (`S2_PS < S2_FIFO`) | **Not confirmed** (4/8 wins, med `0.682` vs. `0.778`, HL `−0.006` `[−0.185, +0.178]`, one-sided $p_{\mathrm{Holm}} = 0.594$) | Same as above | §7.4 (C-H1); Tables S5c, S29 *(descriptive only)* |
| Follow-up (Part VI)† | `d02f6400` | 8 (32/32 valid) | **H1d** *(primary, descriptive)*: DDS 1-core p95 (`S2_PS < S2_FIFO`) | **Not confirmed** (5/8 wins, med `0.554` vs. `0.726`, HL `+0.176` `[−0.055, +0.572]`, one-sided $p_{\mathrm{Holm}} = 0.148$, raw `0.0742`) | Same as above | §7.4 (C-H1); Tables S5c, S29 *(descriptive only)* |
| Follow-up (Part VI)† | `d02f6400` | 8 (32/32 valid) | **H2-A `S3_transit`** *(4-way Holm family)*: MQTT nominal vs. `S2`/`S3_abstain` (p50/p95) | **Not confirmed** (0/4; p50 vs. `S2`: 4/8, HL `+0.077`, $p_{\mathrm{Holm}} = 0.625$; vs. `S3_abstain`: 4/8, HL `+0.066`, $p_{\mathrm{Holm}} = 0.691$; p95: 3/8 both, $p_{\mathrm{Holm}} = 1.000$; med delivery err `0.0103`) | Designed after Part V; re-used topologies; pushed post-run (Table S5c) | §7.4 (C-H2); Table S5c *(descriptive only)* |
| Follow-up (Part VI)† | `d02f6400` | 8 (32/32 valid) | **H2-A `S3_delay`** *(4-way Holm family)*: MQTT nominal vs. `S2`/`S3_abstain` (p50/p95) | **Not confirmed** (0/4; p50: 4/8 both, HL `+0.015`/`+0.006`, $p_{\mathrm{Holm}} = 1.000$; p95: 2/8 and 3/8, HL `−0.031`/`−0.033`, $p_{\mathrm{Holm}} = 1.000$; med delivery err `0.0103`) | Same as above | §7.4 (C-H2); Table S5c *(descriptive only)* |
| Follow-up (Part VI)† | `d02f6400` | 8 (32/32 valid) | **H2-B `S3_transit`** *(4-way Holm family)*: MQTT misspecified vs. `S2`/`S3_abstain` (p50/p95) | **Not confirmed** (0/4; p50 vs. `S2`/`S3_abstain`: 6/8 both, HL `+0.112`/`+0.077`, raw `0.039`, $p_{\mathrm{Holm}} = 0.156$; p95: 4/8 and 6/8, $p_{\mathrm{Holm}} = 0.320/0.313$; med delivery err `0.0103`) | Same as above | §7.4 (C-H2); Table S5c *(descriptive only)* |
| Follow-up (Part VI)† | `d02f6400` | 8 (32/32 valid) | **H2-B `S3_delay`** *(4-way Holm family)*: MQTT misspecified vs. `S2`/`S3_abstain` (p50/p95) | **Not confirmed** (0/4; p50: 6/8 and 4/8, HL `+0.051`/`+0.0004`, $p_{\mathrm{Holm}} = 0.625/1.000$; p95: 3/8 and 5/8, HL `−0.027`/`+0.004`, $p_{\mathrm{Holm}} = 1.000/0.961$; med delivery err `0.0103`) | Same as above | §7.4 (C-H2); Table S5c *(descriptive only)* |
| Follow-up (Part VI)† | `d02f6400` | 12 (96/96 valid) | **H3a** *(primary, descriptive)*: Drift same-session FP & tol floor | **Confirmed** (`0/12` scenario FP `[0.0%, 26.5%]`, `0/24` run FP `[0.0%, 14.3%]`; med p50 tol `25.0%` vs. 5-seed raw `59.4%`, one-sided Wilcoxon $p = 0.00024$) | Same as above | §7.3 (C-H3); Table S5c *(descriptive only)* |
| Follow-up (Part VI)† | `d02f6400` | 12 (96/96 valid) | **H3b** *(primary, descriptive)*: Drift multi-regime recall (`1.50×` global/host, `1.25×` global) | **Confirmed** (`12/12` recall `[73.5%, 100%]`, $p_{\mathrm{binom}} = 0.00024$ on all three regimes; raw `12/12`, `10/12`, `10/12`; one-sided McNemar $p = 1.00, 0.25, 0.25$) | Same as above | §7.3 (C-H3); Table S5c *(descriptive only)* |

*\*Part V (`PREREGISTRATION.md`, Part V) was pre-specified locally on 2026-12-14 before execution, ran on a dirty tree based on `b475250c`, sealed at `2026-12-14T21:38:08Z` under `results/confirmatory_study_v1_20261214/`, and was committed to the public repository together with its 124-run results in `f27323d7` (2026-12-15T03:34:27Z; pushed `03:34:32Z`). No independent pre-execution timestamp exists; see Table S5c(d) for the full `b475250c..f27323d7` diff. The reported sweep replaced a discarded first sweep, which applies to all Part V rows; see Table S5c(f).*

*‡H2.3-rep (Part IV, protocol dated 2026-12-08) likewise ran on a dirty tree based on `dbfab5bb` (`2026-12-08T21:53:09Z`–`22:28:01Z`, sealed `22:28:02Z`) and was committed post-run in `555e10ee` (`2026-12-09T18:53:36Z`, ~20.3 h later); see Table S5c(a,e).*

*†Part VI (`PREREGISTRATION.md`, Part VI) was committed locally on a clean tree (`d02f6400`, `dirty: False`, `2026-12-15T21:00:38Z`) 9 s before execution, sealed at `2026-12-15T23:03:46Z` under `results/confirmatory_study/`, and pushed post-run (`2026-12-19T14:17:07Z`). Because it was designed after Part V's results were known and re-used Part V's 16 topologies, it is reported only descriptively and excluded from primary confirmatory claims.*

### Table S5c: Protocol Provenance, Six-Study Execution Timeline & Unseen-Topology Provenance

All protocols in this study are consolidated in our public Git repository (**not an external registry such as OSF**). They differ in whether the commit preceded execution locally or followed execution post-run; **none carry a pre-run public GitHub push timestamp**. If an archival copy is later deposited on OSF or Zenodo, it must be labelled strictly as an archival snapshot of the cited Git commit and date below, never as a retroactive external pre-registration.

**(a) Protocol commit dates, run timestamps, and SHA-256 digests across all six studies (Parts I–VI):**

| Study (Part) | Execution Git (`dirty`) | Commit date (local / UTC) | GitHub push UTC | First run start (UTC) | Last run end (UTC) | Sealed / Analysed (UTC) | Runs | Digest (SHA-256) | Status in manuscript |
|---|---|---|---|---|---|---|---:|---|---|
| **Part I** (Study 1) | *(no per-run manifest)* | `9f84aad9`: 2026-11-16T06:26:13+03:00 (`03:26:13Z`); sim `d4d5ca05` (`03:33:34Z`); Amend. 1 `ede23272` (`2026-11-21T15:48:13Z`); Amend. 2 `777a716e`/`d324a21a` (`2026-11-22T11:01:48Z`/`11:25:41Z`) | not queried | `2026-11-17T20:01:47Z` *(session 1)* | `2026-11-22T11:21:11Z` *(session 11)* | `n/a` / `2026-11-22T12:36:46Z` *(`analysis.json` mtime)* | 2,738 obs / 10,950 sim | `30c05c35d95d29034778431fdade1f2b4e64c4eab1cb5ac62351096cee49590c` *(`analysis_summary.json`)* | Preliminary (§6.3, §7.5, Fig. 5, Tables S9/S23) |
| **Part II** (Study 2) | *(no per-run manifest)* | `0bbe06af`: 2026-11-24T21:04:12+03:00 (`18:04:12Z`) | not queried | `2026-11-24T20:34:12Z` *(earliest `run.json` mtime)* | `2026-11-25T12:01:29Z` *(latest `run.json` mtime)* | `n/a` / `2026-11-25T12:01:47Z` *(`analysis_v2.json` mtime)* | 853 | `4d35f4452d9c8b73f231dd6daeb530dd3f2d7aa8b507fe758c0ef50967962fa7` *(`summary.json`)* | Superseded; 4 deviations (§6.3, Tables S10, S12) |
| **Part III** (`H2.1-rep`) | `b8143b02` (`dirty: False`) | `b8143b02`: 2026-12-01T22:06:26+03:00 (`19:06:26Z`) | not queried | `2026-12-01T19:06:36Z` *(traffic `19:06:50Z`)* | `2026-12-01T19:54:46Z` *(last `.gz` `19:54:47.35Z`)* | `19:54:47Z` / `19:59:59Z` (2026-12-01) | 39/39 | `b33f59ce41fc4d1048fb9bf13c4b6dc9f9837b35e782858d32f85aa87457b49b` *(`manifest.json`)* | Replication + ablation (§6.3, Tables S16, S21) |
| **Part IV** (`H2.3-rep`) | Run on `dbfab5bb` (`dirty: True`); committed in `555e10ee` | `555e10ee`: 2026-12-09T21:53:36+03:00 (`18:53:36Z`) | not queried | `2026-12-08T21:53:09Z` *(traffic `21:53:19Z`)* | `2026-12-08T22:28:01Z` *(last `.gz` `22:28:02.00Z`)* | `22:28:02Z` / `22:34:19Z` (2026-12-08) | 28/28 | `d1716894085979d21e2cdd4135cdc6871386dcc8fd431b44a9a54b6185d4c0e8` *(`manifest.json`)* | Replication; ran **~20.3 h pre-commit** (§6.3, §7.3, Table S20) |
| **Part V** (`C-H1`–`C-H3`) | Run on `b475250c` (`dirty: True`); committed in `f27323d7` | `f27323d7`: 2026-12-15T06:34:27+03:00 (`03:34:27Z`) | `2026-12-15T03:34:32Z` | `2026-12-14T20:03:00Z` | `2026-12-14T21:38:08Z` *(`attempts.jsonl`)* | `21:38:08Z` / `21:40:35Z` (2026-12-14) | 124/124 | `1d3da0aecc362e3e4ba1713565631d6ad413144898a76413c540f93a03a9dde6` *(`manifest.json`)* | **Reported here** (§6.2, §§7.3–7.4, Tables 7–9); ran **~5.9 h pre-commit** (`results/confirmatory_study_v1_20261214/`) |
| *Part VI* (`H1`–`H3`, *exploratory follow-up*) | `d02f6400` (`dirty: False`) | `d02f6400`: 2026-12-16T00:00:38+03:00 (`2026-12-15T21:00:38Z`) | `2026-12-19T14:17:07Z` | `2026-12-15T21:00:55Z` | `2026-12-15T23:03:42Z` | `23:03:46Z` / `23:03:47Z` (2026-12-15) | 160/160 | `79eef2dfce29dae33122b4706ba6e4e31c990bf50f384d6f81afa2485c37acee` *(`manifest.json`)* | Archived separately (`results/confirmatory_study/`); reported descriptively (§6.3, Table 6, Table S5b) |

*Note on Part III & IV seal ordering and timestamp extraction:* In `H2.1-rep` (Part III) and `H2.3-rep` (Part IV), `attempts.jsonl` logs each attempt's start timestamp (`timestamp_utc`/`ts_utc`) and total wall time (`wall_s`, measured from attempt start including container startup and the 5 s start barrier), while `manifest.json` records `start_unix` (when container traffic begins, ~7–13 s after attempt start). True last-run completion (`attempt_start + wall_s`) was `19:54:46.19Z` for Part III (matching `attempts.jsonl` mtime `19:54:46.20Z`, followed by the final `.jsonl.gz` archive at `19:54:47.35Z` and `sealed_utc = 19:54:47.38Z`, +1.2 s post-run) and `22:28:01.21Z` for Part IV (matching `attempts.jsonl` mtime `22:28:01.21Z`, final `.jsonl.gz` at `22:28:02.00Z`, and `sealed_utc = 22:28:02.02Z`, +0.8 s post-run). Both manifests were therefore sealed strictly after their final run and trace archive completed. (An earlier draft of this table erroneously computed `start_unix + wall_s`, double-counting container startup time and shifting apparent end times to `19:54:59Z` and `22:28:08Z`.)

*Note on GitHub push timestamps:* Server-side push timestamps were queried directly from the GitHub Repository Activity API (`repos/onuralpyigit/software-as-a-graph/activity`, `refs/heads/main`) for `f27323d7` and `d02f6400` only; Parts I–IV were not queried and are listed as `not queried`. `H2.1-rep` (`b8143b02`) was committed locally on a clean tree 24 s before execution. `H2.3-rep` (`dbfab5bb`, `dirty: True`) and Part V (`b475250c`, `dirty: True`) were both executed and sealed on dirty working trees **prior** to their respective commits (`555e10ee` ~20.3 h later; `f27323d7` ~5.9 h later), so neither has an independent pre-execution timestamp. Part VI (`d02f6400`) was committed locally on a clean tree 9 s before execution (`2026-12-15T21:00:38Z`) and pushed to `origin/main` afterwards (`2026-12-19T14:17:07Z`), providing local commit-before-run provenance only.

**(b) Relevant `git log` excerpt (`git show --format="%h %aI %s" --no-patch`):**

```text
9f84aad9 2026-11-16T06:26:13+03:00 Re-measure fidelity pilot on the fixed testbed
0bbe06af 2026-11-24T21:04:12+03:00 Freeze Study 2 pre-registration protocol and runner (PREREGISTRATION_V2.md)
b8143b02 2026-12-01T22:06:26+03:00 chore(fidelity): freeze faithful H2.1 replication protocol and blinded runner
555e10ee 2026-12-09T21:53:36+03:00 feat: Implement H2.3 faithful replication runner with safeguards and analysis
f27323d7 2026-12-15T06:34:27+03:00 Refactor fidelity study paths and enhance tests
d02f6400 2026-12-16T00:00:38+03:00 feat(fidelity): freeze Part VI confirmatory study (H1-H3) with PS scheduling, S3_delay, and multi-regime drift
```

**(c) Unseen confirmatory topologies (`data/scenarios_confirmatory/MANIFEST.json`, generated `2026-12-14T18:10:35Z`):**

Generated deterministically outside the committed v1 corpus (`data/scenarios/MANIFEST.json`) via `reproduce/confirmatory_study.py generate` calling `GenerationService(seed, GraphConfig)` (`tools.generation`), with uniform topic-rate draws seeded at `seed + 555`, `deadline_ms >= 150.0`, broker stripping for DDS models (`brokers = 0`), and WF1–WF3 validation via `load_graph(..., validate=True)`. These eight topologies were generated for Part V and not used during framework development. They were first executed in the discarded Part V sweep (from `2026-12-14T18:11Z`; see (f)), which yielded no trace data, and then in the reported sweep (from `20:03Z`). They were committed in `f27323d7` (`2026-12-15T06:34:27+03:00`), ahead of `d02f6400` (so relative to Part VI, they had already been executed once in Part V).

| Topology | Middleware | Seed | Hosts / Brokers / Apps / Topics / Edges | File SHA-256 |
|---|---|---:|---|---|
| `conf_dds_robotics` | DDS (brokerless) | 9101 | 6 / 0 / 20 / 16 / 163 | `4c49efd3c0beb9888a8657ebaf2d4d3da740624eec8ed68ede7e56b0ec8c6aa1` |
| `conf_dds_avionics` | DDS (brokerless) | 9102 | 7 / 0 / 24 / 18 / 203 | `5346e32dd2dc30d9576a2e9c8b8984cdf4688a3c3dd4e805676c87f1f1566dde` |
| `conf_dds_telemetry` | DDS (brokerless) | 9103 | 6 / 0 / 26 / 20 / 193 | `dd0dc6a985a549eba69ce89fb154e6986c02243377f5ec60d99a4953dfa7ef2a` |
| `conf_dds_factory` | DDS (brokerless) | 9104 | 8 / 0 / 30 / 22 / 237 | `c3a9d60cfe35776324248ba17643fcc54a11137d0d13f96467c88e86f1492ddd` |
| `conf_mqtt_building` | MQTT (Mosquitto) | 9201 | 6 / 2 / 20 / 16 / 198 | `f5f38a3c8a8d94ab089a89888a59eb3c8c184505822ed1f7ba0dad6f4d0fa9a9` |
| `conf_mqtt_grid` | MQTT (Mosquitto) | 9202 | 7 / 3 / 26 / 20 / 231 | `eb68ae7970a8d5b29ae9240758cb4ba8b8908632cdfa48b9f3be63b0572d381c` |
| `conf_mqtt_warehouse` | MQTT (Mosquitto) | 9203 | 6 / 2 / 24 / 18 / 187 | `33c7024497420174ae72b51a2dec2859b73f1c4a06e565d08597cff4bfb202bf` |
| `conf_mqtt_clinic` | MQTT (Mosquitto) | 9204 | 8 / 3 / 32 / 22 / 261 | `8c6c8d98cb4d253aa3abb045797ccef26b173e6a05236340f87f2783d8194b3e` |

**(d) Scope of pre-specified Part V arms and expectations, and `b475250c..f27323d7` diff (46 files):** All Part V confirmatory comparisons reported in the manuscript—primary `C-H1a` (one-sided exact Wilcoxon expecting `S2 < S1` on p50; falsified at `1/8`, HL `-0.246`, $p_{\mathrm{Holm}} = 0.980$), `C-H1b` (two-sided p95; S2 degraded `0/8`, $p_{\mathrm{Holm}} = 0.0156$), secondary `S3_S1` vs. `S3_S2` (`PREREGISTRATION.md`, Part V, §3, C-H1 "Arms"), `C-H2a–d` (4-way Holm `S3_transit` vs. `S2`/`S3_abstain`), and `C-H3a/b`—were pre-specified in `PREREGISTRATION.md` Part V prior to analysis. Between the base commit `b475250c` and post-run commit `f27323d7` (46 files):
- **`saag/` library (1 file only):** `saag/testbed/study.py` (+14/−6 lines) extended `standby_only_hosts()` so unmodified native Mosquitto brokers (which emit no `saag.forward` records) use Amendment 1 container liveness. This change was made between the discarded and the reported sweep; see (f). **Zero changes** touched `saag/simulation/`, `saag/core/`, `saag/analysis/`, or `saag/validation/`.
- **New study artefacts:** `reproduce/confirmatory_study.py` (1,026 lines), `tests/test_confirmatory_study.py` (116 lines), and `data/scenarios_confirmatory/` (8 unseen generated models + `MANIFEST.json`).
- **Path-only protocol consolidation:** Added Part V to `docs/research/fidelity/PREREGISTRATION.md` (+100 lines), removed 3 superseded standalone protocol files (`PREREGISTRATION_V2.md`, `PREREGISTRATION_H2_1.md`, `PREREGISTRATION_H2_3.md`), and updated 1-line `PREREG_PATH`/`PREREG_V2` constants in `reproduce/fidelity_study_v2.py`, `reproduce/h2_1_faithful_replication.py`, `reproduce/h2_3_faithful_replication.py`, and `tests/test_h2_1_faithful_replication.py`.
- **Post-run documentation & outputs:** `docs/research/fidelity/CONFIRMATORY_RESULTS.md` and `docs/research/edt-sosym/*` (manuscript, PDF, Markdown mirror, figures, README, SUPPLEMENT).
- **Verification limit:** `dirty: True` reflects that the runner, `study.py` edit, unseen topologies, and Part V protocol were created locally and executed before commit `f27323d7`. Because Git does not snapshot uncommitted working-tree states, Git history alone cannot independently verify that zero edits occurred between sealing (`2026-12-14T21:38:08Z`) and commit `f27323d7` (`2026-12-15T03:34:27Z`).

**(e) `dbfab5bb..555e10ee` diff summary for H2.3-rep (Part IV, 40 files):** H2.3-rep executed and sealed (`2026-12-08T21:53:09Z`–`22:28:02Z`) ~20.3 h before `555e10ee` (`2026-12-09T18:53:36Z`). Relevant code/protocol changes between `dbfab5bb` and `555e10ee` comprised `docs/research/fidelity/PREREGISTRATION_H2_3.md`, `RESULTS_H2_3.md`, `reproduce/h2_3_faithful_replication.py`, `saag/core/graph_io.py` (WF1 validation), `saag/simulation/runtime/behavior.py` (`trigger_policy` fallback), and `saag/simulation/runtime/faults.py` (`brokers` deployment mode — distinct from H2.3-rep's `stations` runs), alongside unrelated ablation/drift scripts and manuscript edits. As with Part V, uncommitted tree contents at runtime cannot be independently reconstructed from Git history alone.

**(f) Discarded first sweep of Part V.** The reported Part V results come from the second complete sweep. All times are UTC on 2026-12-14.

| Time | Event |
|---|---|
| `18:07` | Part V protocol text written. |
| `18:11` | One C-H1 topology replaced before any run (`healthcare_brokerless` → `realworld_homeassistant_brokerless`), because unhosted libraries created an extra host without the one-core limit. No other protocol line differs from the version committed in `f27323d7`. |
| `18:11`–`18:12` | First launch stopped during run 1 by a programming error in the validity check. |
| `18:12`–`20:01` | First complete sweep: 124 jobs, sealed, 115 valid. All 9 invalid jobs belonged to `conf_mqtt_clinic` and failed all three attempts with "host stopped early: N6". |
| `20:01` | Analysis stopped with an error at its first comparison. A path error in the runner had written empty trace archives, so no latency value was available. |
| `20:02` | Path error fixed and a test for non-empty archives added. `standby_only_hosts()` changed: host `N6` carries only a native Mosquitto broker, which writes no trace records, and standby replicas, so it is now judged by container liveness. |
| `20:02` | Results of the first sweep deleted; second sweep launched. |
| `20:03`–`21:38` | Reported sweep: 124/124 valid, sealed `21:38:08`. |
| `21:40`–`21:44` | A return-type error in the analysis code (unpacking of the Wilcoxon result) fixed; analysis completed. |

*What was seen before the repeat:* only run metadata (validity reasons, publication-rate error and CPU use). No latency error, simulator comparison or hypothesis test was obtained. Hypotheses, arms, seeds and decision criteria were not changed between the two sweeps. *What was changed:* the validity rule was a post-freeze change. It affects only native-MQTT hosts and admitted the 9 `conf_mqtt_clinic` runs used in C-H2 and C-H3. *Limits:* the first sweep was deleted and cannot be archived. This account is reconstructed from the session log of the AI coding assistant that executed the commands, kept on the authors' workstation; it is not independent evidence.

---

## S5. Detailed Evaluation Tables (§7)

### Table S6: Executable Consistency Invariants (156 pytest Checks)

| Req. | Invariant | Checks |
|---|---|---:|
| R1/R2 | Metamodel well-formedness WF1 (complete vertex/edge typing), WF2 (identity), and WF3 (`uses` acyclicity, `trigger`/`trigger_policy` syntax, numeric bounds) enforced at import across all 25 committed scenario and network models (20,207 structural edges; the eight Part V topologies are checked in the last row, giving the 33 models of the paper) plus negative tests and `trigger_policy` regression (`tests/test_wf1_typing.py`) | 12 |
| R2 | Simulator re-derivation of `depends_on` from raw relations matches the repository arc for arc and weight for weight, rule by rule (Rules 1–7); ignores failed edges; a topic reachable directly and via a library is counted once (`tests/test_simulation_dependency_derivation.py`) | 15 |
| R2 | In-memory and graph-database repositories agree on derived edges, statistics schema, and Rule 1 multi-path unions, where double counting had shifted weights by up to $\Delta w = 0.374$ before the fix (`tests/test_repository_fidelity_parity.py`) | 6 |
| R3 | Feature/label leakage guards and non-substitution of simulation labels (`tests/test_no_simulation_leakage.py`) | 6 |
| R3 | Prediction modules and use cases never import simulation packages (`tests/test_predict_simulate_separation.py`) | 2 |
| R1 | Every committed scenario regenerates byte-identically from its configuration and matches manifest (`tests/test_scenario_corpus.py`) | 21 |
| R4 | M2S properties P1–P4: plan preservation, QoS mapping, compose file and chaos compilation (with network gating), in-process counterpart cascade and DDS-status parity against the simulator (`tests/test_testbed.py`; 1 optional host-DDS round-trip test skips when host `cyclonedds` is absent) | 34 |
| R4/R6 | Hybrid two-tiered verification contracts and operational health summary schema (`tests/test_hybrid_protocol.py` [12] + `tests/test_health_summary.py` [9]) | 21 |
| R5/R7 | Post-partition rediscovery lag model & S2M estimator abstention (`tests/test_partition_rediscovery.py` [3]) and noise-calibrated family-split drift detection (`tests/test_calibrated_drift.py` [1]) | 4 |
| R6 | Faithful blinded H2.1 replication safeguards: protocol freeze guard, AST top-level blinding check, seeded interleaving schedule, validity/rerun audit, and sealed-manifest analysis (`tests/test_h2_1_faithful_replication.py`) | 6 |
| R6/R7 | Fidelity-control and audit helpers: Clopper–Pearson exact CIs, pre-specified CPU-saturation exclusion decision rule, and dedicated P-core `cpuset` pinning (`tests/test_fidelity_controls_and_audits.py`) | 3 |
| R6/R7 | `deployment_model="brokers"` ablation parity, deduplicated scenario-level drift CIs, and `H2.3-rep` blinding/schedule guards (`tests/test_ablation_and_drift_stats.py`) | 4 |
| R7 | Baseline-relative (bias-corrected) drift tolerance calibration and moderate-slowdown detection (`tests/test_baseline_relative_drift.py`) | 3 |
| R4/R5 | Native MQTT 5.0 / Mosquitto M2S P1–P3 checks (plan preservation, `auto` transport selection, QoS mapping, deterministic caveats, compose & native-broker chaos caveats, wire envelope round-trip) and S2M black-box broker transit M/M/1 inversion vs. abstention (`tests/test_mqtt_testbed.py`) | 10 |
| R1/R6/R7 | Cross-middleware confirmatory study guards: protocol freeze & clean-tree checks, AST blinding and schedule/path isolation for both Part V (124 jobs, `confirmatory_study_part5.py`) and Part VI (160 jobs, `confirmatory_study.py`), unsealed manifest refusal, WF1–WF3 & true Docker `cpus: 1` assertions across all 8 unseen confirmatory topologies (`data/scenarios_confirmatory/`), processor-sharing/delay unit checks, and gzip archive round-trip (`tests/test_confirmatory_study.py`) | 9 |
| **Total** | | **156** |

### Table S7: Docker Smoke Test on `tiny_system` (Single Runs, `[P]`)

4 containers, 12 applications, 2 broker relays, 1 Hz. Errors are median relative errors between simulated and observed traces (delivery: per reader); $J$ is stall-set Jaccard.

| Run | Topic Rate | Delivery | Latency p50 / p95 | Stall-Set $J$ |
|---|---:|---:|---:|---:|
| Fault-free, 40 s | 0.000 | 0.000 | 0.14 / 0.11 | — |
| Host crash at 20 s (`docker kill`) | 0.000 | 0.059 | 0.40 / 0.14 | 1.0 |
| Broker crash at 20 s (failover) | 0.000 | 0.059 | 0.34 / 0.18 | 1.0 |

In the host-crash run with DDS semantics: `liveliness_alive_count` matched exactly across all 15 readers; `requested_deadline_missed` identified the same single reader (9 observed vs. 7 simulated); `offered_deadline_missed` matched the same 3 writers (~7% error); lost/rejected/not-alive counters were zero on both sides.

### Table S8: Perturbed-Counterpart Calibration (Docker + Cyclone DDS, `[P]`)

40 s runs, 5 s warm-up, 3 repetitions, $+50\% / -35\%$ rate shifts on 40% of topics + $2\times$ service time on busiest host (`results/calibration_drift_eval/results.json`).

| Scenario | Wall | Shifted-Topic Recall | Delivery Err (`S2 → S3`) | Latency p50 Err (`S2 → S3`) | Latency p95 Err (`S2 → S3`) | EMA Delivery (w1 → w2 → w3) |
|---|---:|---:|---:|---:|---:|---|
| `tiny_system` | 456 s | 1.00 | `0.277 → 0.064` (−77%) | `0.228 → 0.120` (−47%) | `0.408 → 0.160` (−61%) | `0.161 → 0.091 → 0.087` |
| `atm` | 517 s | 0.73 | `0.053 → 0.002` (−96%) | `0.392 → 0.305` (−22%) | `0.471 → 0.426` (−10%) | `0.059 → 0.040 → 0.029` |
| `realworld_autoware_ros2` | 488 s | 0.80 | `0.284 → 0.036` (−87%) | `0.524 → 0.392` (−25%) | `0.620 → 0.228` (−63%) | `0.118 → 0.062 → 0.038` |

### Table S9: Study 1 Per-Scenario Spearman $\rho$ (O-open Publishers, `[S1]`)

$C_s$ is the leave-one-repetition-out noise ceiling; $d_s = \rho(\mathrm{S2}) - \rho(\mathrm{S0})$.

| Scenario | Publishers | $C_s$ | S0 | S1 | S2 | S3 | R | $d_s$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `iot_smart_city` | 30 | 0.887 | 0.892 | 0.882 | 0.891 | 0.885 | 0.915 | −0.001 |
| `healthcare` | 30 | 0.984 | 0.952 | 0.977 | 0.969 | 0.972 | 0.974 | +0.017 |
| `hub_and_spoke` | 30 | 0.658 | 0.576 | 0.618 | 0.753 | 0.710 | 0.614 | +0.177 |
| `microservices` | 30 | 0.841 | 0.855 | 0.854 | 0.875 | 0.861 | 0.864 | +0.020 |
| `telecom_ran` | 30 | 0.931 | 0.868 | 0.903 | 0.886 | 0.879 | 0.903 | +0.018 |
| `realtime_gaming` | 30 | 0.951 | 0.964 | 0.972 | 0.976 | 0.960 | 0.966 | +0.012 |
| `logistics_fleet` | 30 | 0.926 | 0.962 | 0.962 | 0.942 | 0.937 | 0.947 | −0.020 |
| `atm` | 21 | 0.994 | 0.988 | 0.995 | 0.997 | 0.997 | 0.987 | +0.009 |
| **Median** | | **0.929** | **0.922** | **0.932** | **0.916** | **0.911** | **0.931** | **—** |

#### Study 1 Descriptive Analyses (`[S1]`, Archived from `RESULTS.md`)
- **Fault-free steady state (median over 8 scenarios, $\kappa = 1$):** Delivery error `0.001` (`S0`), `0.000` (`S1`–`S3`); p50 latency error `0.41` (`S0`) $\to$ `0.38` (`S1`) $\to$ `0.25` (`S2`) / `0.26` (`S3`); p95 latency error `0.31` (`S0`) $\to$ `0.23` (`S1`) / `0.24` (`S2`) / `0.23` (`S3`, within 35% tolerance for `S1`–`S3` in all 8 scenarios).
- **Broker and host crashes (`S2`, `S3`):** Median $\rho = 0.98$ (`0.90`–`0.997`); median stall-set Jaccard $J = 0.94$ (seven scenarios `0.90`–`1.00`; `healthcare` `0.28` caused by one hot-standby replica `A4` whose sub-1 Hz integer-second topic schedule produced a 2.0 s gap across prime second $t = 59$ s; the stall rule was changed before Study 2, and under the changed rule `healthcare` is `0.90` — Table S11 — while Study 1's frozen `0.28` stands). A closed-form structural reference matches these results (Table S11).
- **DDS status counters (`S2`, 40 sampled faults = 5 per scenario):** Entity-set median Jaccard for non-zero counters: `liveliness_alive_count` `0.98`, `offered_deadline_missed` `0.98`, `requested_deadline_missed` `0.71`, `cache_replaced_dropped_samples` `0.50`; `sample_lost`, `sample_rejected`, `requested_incompatible_qos`, and `liveliness_not_alive_count` are zero on both sides (`cache_samples_peak` was reported only by the simulator in Study 1).
- **Negative-control sinks:** Observed sink impact $I_{\mathrm{obs}} \in [0.002, 0.038]$ (at the level of the lowest-impact publishers).
- **Reactive condition `O-react` (descriptive only; $\rho$ vs. $I_{\mathrm{obs}}$, `S0 / S4`):** `iot_smart_city` `0.841 / 0.905`, `healthcare` `0.959 / 0.981`, `hub_and_spoke` `0.386 / 0.442`, `microservices` `0.911 / 0.876`, `telecom_ran` `0.909 / 0.902`, `realtime_gaming` `0.938 / 0.948`, `logistics_fleet` `0.964 / 0.949`, `atm` `0.990 / 0.999` (open-loop assumption cost $\le 0.06$ on `iot_smart_city` and `hub_and_spoke`; not evidence that reactive modelling is more accurate due to shared trigger-policy construction).

### Table S10: Study 2 Per-Scenario Results — Executed with Protocol Deviations ($n = 14$, `[S2]`, Commit `0bbe06af`, $\approx 853$ Runs, $\approx 18.0$ h)

Full protocol: [../fidelity/PREREGISTRATION.md](../fidelity/PREREGISTRATION.md) (Part II); full results: [../fidelity/RESULTS_V2.md](../fidelity/RESULTS_V2.md). Note: Study 2 ran in fixed order without validity reruns, blinding, or trace archiving (Table S12); see Table S16 for the faithful blinded replication of H2.1.

| Scenario | $\kappa$ | Infra Targets | p50 Err (`S0 → S2`) | p95 Err (`S2`) | Infra $\rho$ (`S2`) | Infra Stall $J$ | Perturbed Cal (`S2 → S3`) | Omission Err (`S2` vs. Crash) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `iot_smart_city` | 1.00 | 37 | `0.302 → 0.307` | 0.245 | 0.987 | 1.000 | `0.089 → 0.018` | `0.025 vs. 0.024` |
| `healthcare` | 1.00 | 12 | `0.351 → 0.354` | 0.226 | 0.979 | 1.000 | `0.053 → 0.018` | `0.026 vs. 0.028` |
| `hub_and_spoke` | 1.00 | 15 | `0.417 → 0.381` | 0.252 | 0.968 | 1.000 | `0.075 → 0.028` | `0.008 vs. 0.008` |
| `microservices` | 1.00 | 22 | `0.469 → 0.258` | 0.256 | 0.995 | 1.000 | `0.036 → 0.018` | `0.014 vs. 0.015` |
| `telecom_ran` | 1.00 | 29 | `0.435 → 0.205` | 0.236 | 0.952 | 1.000 | `0.114 → 0.018` | `0.012 vs. 0.012` |
| `realtime_gaming` | 1.00 | 18 | `0.358 → 0.214` | 0.215 | 0.995 | 1.000 | `0.036 → 0.009` | `0.006 vs. 0.006` |
| `logistics_fleet` | 1.00 | 26 | `0.468 → 0.270` | 0.256 | 0.998 | 1.000 | `0.036 → 0.017` | `0.010 vs. 0.009` |
| `atm` | 1.00 | 13 | `0.545 → 0.203` | 0.231 | 0.978 | 1.000 | `0.037 → 0.003` | `0.0005 vs. 0.020` |
| `industrial_scada` | 1.00 | 30 | `0.376 → 0.263` | 0.254 | 0.916 | 1.000 | `0.035 → 0.018` | `0.020 vs. 0.021` |
| `realworld_autoware_ros2` | 1.00 | 9 | `0.345 → 0.224` | 0.179 | 1.000 | 1.000 | `0.245 → 0.013` | `0.004 vs. 0.005` |
| `realworld_edgex` | 1.00 | 9 | `0.557 → 0.221` | 0.235 | 0.950 | 1.000 | `0.161 → 0.042` | `0.017 vs. 0.017` |
| `realworld_homeassistant` | 1.00 | 9 | `0.319 → 0.259` | 0.206 | 0.967 | 1.000 | `0.327 → 0.047` | `0.005 vs. 0.004` |
| `realworld_trainticket` | 1.00 | 9 | `0.325 → 0.212` | 0.299 | 0.992 | 1.000 | `0.334 → 0.004` | `0.003 vs. 0.0005` |
| `realworld_cloud_microservices`\* | 0.74 | 9 | *(excluded, $\kappa < 1$)* | *(0.159)* | 0.950 | 1.000 | `0.332 → 0.003` | `0.001 vs. 0.006` |
| **Median** | | **247 total** | **`0.376 → 0.258`** | **0.236** | **0.979** | **1.000** | **`0.082 → 0.018`** | **`0.009 vs. 0.011`** |

\* Excluded from H2.1 latency ($\kappa < 1$), included in H2.2–H2.4 ($n = 14$). The five `realworld_*` topologies are hand-curated models inspired by open-source systems (names from project documentation; rates, QoS, placement and brokers chosen by the authors; request–response interactions mapped to topics), not extractions from running systems. Study 2's infrastructure stall $J$ compares the simulated stall set with the union of observed stall sets over three repetitions.

### Table S11: Post-Hoc Structural Reference for Infrastructure Crashes (`[PH]`)

R_infra is computed from the deployment plan alone: a crash stalls the publishing components it removes (a host's single-hosted residents; nothing for a broker) and loses their deliveries plus those of topics routed only by failed brokers, as a share of declared deliveries to surviving readers. **(a)** Study 1 observed counterpart (rep 0), both scorers vs. $I_{\mathrm{obs}}$; stall $J$ under the current stall rule on both sides, old (Study 1) rule in parentheses where it differs.

| Scenario | Targets | Brokers stalling none | $\rho$ S2 | $\rho$ R_infra | $J$ S2 | $J$ R_infra |
|---|---:|---:|---:|---:|---:|---:|
| `iot_smart_city` | 37 | 6/6 | 0.993 | 0.994 | 0.898 | 0.965 |
| `healthcare` | 12 | 3/3 | 0.972 | 0.993 | 0.905 (0.282) | 0.988 |
| `hub_and_spoke` | 15 | 2/2 | 0.904 | 0.921 | 0.933 | 1.000 |
| `microservices` | 22 | 6/6 | 0.995 | 0.997 | 0.955 | 1.000 |
| `telecom_ran` | 29 | 8/8 | 0.953 | 0.989 | 0.920 | 0.982 |
| `realtime_gaming` | 18 | 5/5 | 0.989 | 0.993 | 0.944 | 1.000 |
| `logistics_fleet` | 26 | 7/7 | 0.997 | 0.994 | 0.962 | 1.000 |
| `atm` | 13 | 5/5 | 0.978 | 0.901 | 1.000 | 1.000 |
| **Median** | | **42/42** | **0.984** | **0.993** | **0.939** | **1.000** |

**(b)** Study 2 (`results/crash_baselines/results.json`, key `study2`). The observed impact of each target was not saved, so R_infra cannot be compared with the observations directly. The table gives the two correlations that are available: S2 with the observations ($a$, Table S10) and S2 with R_infra ($b$, seed 42). Together they imply that the correlation of R_infra with the observations is at least $ab - \sqrt{(1-a^2)(1-b^2)}$, because a correlation matrix cannot have negative eigenvalues. This assumes that both correlations refer to the same S2 results; the second was computed later with the same seed and settings. The bound is rounded down. It does not show whether R_infra is as accurate as S2.

| Scenario | Targets | Also in Study 1 | Brokers with empty S2 stall set | $\rho$(S2, observed) | $\rho$(S2, R_infra) | $\rho$(R_infra, observed), lower bound | $J$(S2, R_infra) |
|---|---:|---|---:|---:|---:|---:|---:|
| `atm` | 13 | yes | 5/5 | 0.978 | 0.912 | 0.806 | 1.000 |
| `healthcare` | 12 | yes | 3/3 | 0.979 | 0.972 | 0.903 | 0.917 |
| `hub_and_spoke` | 15 | yes | 2/2 | 0.968 | 0.961 | 0.860 | 0.933 |
| `industrial_scada` | 30 | no | 4/4 | 0.916 | 0.994 | 0.867 | 0.967 |
| `iot_smart_city` | 37 | yes | 6/6 | 0.987 | 0.995 | 0.966 | 0.897 |
| `logistics_fleet` | 26 | yes | 7/7 | 0.998 | 0.997 | 0.989 | 0.962 |
| `microservices` | 22 | yes | 6/6 | 0.995 | 0.994 | 0.979 | 0.955 |
| `realtime_gaming` | 18 | yes | 5/5 | 0.995 | 0.992 | 0.974 | 0.944 |
| `realworld_autoware_ros2` | 9 | no | 3/3 | 1.000 | 0.996 | 0.995 | 0.978 |
| `realworld_cloud_microservices` | 9 | no | 4/4 | 0.950 | 0.881 | 0.689 | 1.000 |
| `realworld_edgex` | 9 | no | 3/3 | 0.950 | 0.996 | 0.917 | 1.000 |
| `realworld_homeassistant` | 9 | no | 3/3 | 0.967 | 0.979 | 0.894 | 1.000 |
| `realworld_trainticket` | 9 | no | 3/3 | 0.992 | 1.000 | 0.991 | 1.000 |
| `telecom_ran` | 29 | yes | 8/8 | 0.952 | 0.948 | 0.804 | 0.924 |
| **Median** | **247 total** | **172 targets** | | **0.979** | **0.993** | **0.910** | **0.964** |

**(c)** Drift detection at the declared tolerances, split by metric family. Unperturbed pool: Study 1 fault-free baselines (5 per scenario) and the last nominal run of the drift evaluation; perturbed pool: the surviving perturbed evaluation runs of the drift evaluation and of Study 2. No thresholds were tuned.

| Conditions | Flag rate, unperturbed (FP) | Flag rate, perturbed (TP) |
|---|---:|---:|
| Any (as deployed) | 100% | 100% |
| Delivery family (topic rate, delivery rate, deadline misses) | 12% | 100% |
| Latency family (p50, p95) | 100% | 100% |
| Runs | 43 | 17 |

### Table S12: Study 2 Pre-Specified Plan vs. Deviated Execution & Closure Cross-Reference

Per-task executed run counts in Study 2 (`commit 0bbe06af`, 17.95 h total): **853 runs** = 42 fault-free latency + 741 infrastructure crashes (247 targets × 3 reps) + 28 perturbed calibration + 42 gray-failure omission runs.

| Item | Pre-Specified (`0bbe06af`) | Executed in Study 2 and Subsequent Closure |
|---|---|---|
| Runs; machine time | 300–360 runs; 5–7 h | 853 runs (247 infra targets × 3); 17.95 h |
| Descriptive analyses | Partition lag; H2.3 drift TP/FP; S0 p95 | Skipped in Study 2; closed via calibrated & baseline-relative drift + 6-topology dose-response (Tables S14, S19, S24), 7-topology partitions (Table S13), and H2.1-rep p95 (Table S16) |
| Trace archiving | As in Study 1 (gzip per run) | Not archived in Study 2 (medians only); SHA-256 gzip archives restored in `H2.1-rep` (39 runs, Table S16) and `H2.3-rep` (28 runs, Table S20) |
| Order, validity, blinding | Seeded random; $\le 2$ reruns; blinded sweep | Fixed order, no validity checks, unblinded per scenario; all safeguards restored in `H2.1-rep` (39/39 valid, 0 reruns) and `H2.3-rep` (28/28 valid, 0 reruns) |

Full record: [../fidelity/RESULTS_V2.md §4](../fidelity/RESULTS_V2.md), [../fidelity/REVISION_ANALYSES.md](../fidelity/REVISION_ANALYSES.md), [../fidelity/RESULTS_H2_1.md](../fidelity/RESULTS_H2_1.md), and [../fidelity/RESULTS_H2_3.md](../fidelity/RESULTS_H2_3.md).

### Table S13: Post-Study-2 Multi-Scenario Partition Rediscovery & Closed-Loop Update (`[F]`, `results/partition_rediscovery/results.json`)

10 s `tc` network partitions isolating the highest-traffic host (or 10 s `SW0` switch transient crash on `atm_two_tier`, exercising Rule 7 and `NetworkDevice` gating), 55 s runs, 5 s warm-up, 1 s liveliness lease, 2 repetitions each with archived traces. Closed-loop `I_dyn` uses $\hat\tau_{\mathrm{redisc}} = 0.592\text{ s}$ calibrated strictly on the 2 training topologies (`tiny_system`, `atm`) and evaluated out of sample on 5 held-out topologies.

| Scenario | Split | Target | Obs. Median Lag (s) | Obs. Eff. Outage (s) | Cross-Loss Err ($\tau=0 \to \hat\tau$) | Overall $I_{\mathrm{dyn}}$ Err ($\tau=0 \to \hat\tau$) |
|---|---|---|---:|---:|---:|---:|
| `tiny_system` | Train | `N1` | 0.977 | 5.74 | `0.094 → 0.083` | `0.062 → 0.043` |
| `atm` | Train | `N7` | 0.206 | 9.03 | `0.028 → 0.044` | `0.025 → 0.038` |
| `atm_two_tier` (Rule 7) | Held-out | `SW0` | 0.913 | 9.07 | `0.027 → 0.044` | `0.015 → 0.002` |
| `healthcare` | Held-out | `N7` | 4.389 | 1.00 | `0.189 → 0.207` | `0.061 → 0.073` |
| `realworld_autoware_ros2` | Held-out | `N0` | 2.926 | 12.73 | `0.076 → 0.060` | `0.019 → 0.011` |
| `realworld_edgex` | Held-out | `N0` | 2.736 | 11.78 | `0.051 → 0.034` | `0.062 → 0.054` |
| `realworld_homeassistant` | Held-out | `N0` | 0.517 | 8.90 | `0.032 → 0.049` | `0.007 → 0.017` |
| **Held-out Median ($n = 5$)** | | | **2.736** | **9.07** | **`0.051 → 0.049`** | **`0.019 → 0.017`** |

Lease check (3 s cut under 10 s liveliness lease, 2 reps): `tiny_system` median lag `0.603 s`, effective outage `-0.70 s` (zero net loss due to Cyclone DDS RTPS Reliable writer retransmission); `atm` median lag `0.210 s`, effective outage `2.55 s`.

### Table S14: Out-of-Sample Noise-Calibrated R7 Drift Detection (`[F]`, `results/fidelity_controls_and_audits/drift_audit.json` & `results/drift_calibrated_eval/results.json`)

Per-metric tolerances calibrated via `calibrate_tolerances` ($1.25 \times q_{0.85}$, floored at Table S4 defaults) from 3 nominal baseline runs and evaluated strictly on disjoint held-out runs. For `topic_rate`, `delivery_rate`, `latency_p50`, and `latency_p95`, $q_{0.85}$ is the linear-interpolated 85th percentile (at index $0.85(N - 1)$) over all per-entity relative errors **pooled across the 3 runs** ($N = 3 \times |E|$ entity-run observations: 60–237 for rates/latencies and 177–852 for per-reader delivery across Study 1's 8 topologies); only run-level scalar `deadline_miss_share` has $N = 3$ ($0.30\,s_{(1)} + 0.70\,s_{(2)}$). Because original Study 2 did not archive per-run traces (Table S12), the 8 perturbed Study-1-topology runs below were re-executed and gzip-archived in Docker under Study 2's exact H2.3 misspecification settings (`[F]`, SHA-256 checksums recorded in `drift_audit.json`). Exact two-sided 95% confidence intervals are Clopper–Pearson.

| Evaluation Pool | Runs | Default Tolerances (FP / TP) | Noise-Calibrated (FP / TP) | Clopper–Pearson 95% CI | Delivery-Family | Latency-Family |
|---|---:|---:|---:|---:|---:|---:|
| Study 1 CV — held-out unperturbed (8 scenarios, archived reps 3–4) | 16 | 100% (16/16) | **0% (0/16)** | `[0.0%, 20.6%]` | 0% | 0% |
| Study 1 CV — re-executed & archived H2.3 Docker runs `[F]` (8 scenarios) | 8 | 100% (8/8) | **100% (8/8)** | `[63.1%, 100.0%]` | 100% | 62.5% |
| Fresh Docker — held-out unperturbed (4 topologies $\times$ 3) | 12 | 100% (12/12) | **0% (0/12)** | `[0.0%, 26.5%]` | 0% | 0% |
| Fresh Docker — rate + $2\times$ service shift (4 topologies $\times$ 2) | 8 | 100% (8/8) | **100% (8/8)** | `[63.1%, 100.0%]` | 100% | 75% |
| Fresh Docker — latency-only $3\times$ slowdown, zero rate shift (4 $\times$ 2) | 8 | 100% (8/8) | **100% (8/8)** | `[63.1%, 100.0%]` | 100% | **100%** |
| **Combined Run-Level Totals (clustered reps)** | **28 nom. / 24 drift** | **100% FP / 100% TP** | **0/28 FP / 24/24 TP** | *(see Table S14b for scenario-level CIs)* | — | — |

#### Table S14b: Calibrated Tolerance Values & Scenario-Level Clopper–Pearson 95% CIs (`results/fidelity_controls_and_audits/drift_sensitivity_and_cis.json`)

Because repeated runs of the same scenario are correlated and `atm` appears in both pools, valid binomial CIs treat each **unique topology** as one trial ($n = 8$ Study 1 CV, $n = 4$ Fresh Docker, $n = 11$ deduplicated union). Across all 12 calibrations, `topic_rate` stays in `5.0%–6.7%`, `delivery_rate` at `10.0%`, and `deadline_miss_share` at `0.05`, whereas latency tolerances widen to `57.0%–104.8%` (median `71.9%`) for p50 and `44.8%–85.8%` (median `65.1%`) for p95:

| Pool | Scenario | $\hat\varepsilon_{\text{topic}}$ | $\hat\varepsilon_{\text{deliv}}$ | $\hat\varepsilon_{\text{p50}}$ | $\hat\varepsilon_{\text{p95}}$ | FP (any rep) | Rate+Svc TP | Latency-Family TP |
|---|---|---:|---:|---:|---:|:---:|:---:|:---:|
| Study 1 CV | `iot_smart_city` | 0.0670 | 0.1000 | 0.8185 | 0.6210 | no | yes | no |
| Study 1 CV | `healthcare` | 0.0500 | 0.1000 | 0.9939 | 0.6664 | no | yes | no |
| Study 1 CV | `hub_and_spoke` | 0.0500 | 0.1000 | 0.8225 | 0.6624 | no | yes | yes |
| Study 1 CV | `microservices` | 0.0500 | 0.1000 | 1.0482 | 0.6656 | no | yes | no |
| Study 1 CV | `telecom_ran` | 0.0647 | 0.1000 | 0.6872 | 0.8329 | no | yes | yes |
| Study 1 CV | `realtime_gaming` | 0.0500 | 0.1000 | 0.6916 | 0.6421 | no | yes | yes |
| Study 1 CV | `logistics_fleet` | 0.0500 | 0.1000 | 0.6215 | 0.6386 | no | yes | yes |
| Study 1 CV | `atm` | 0.0500 | 0.1000 | 0.5956 | 0.6465 | no | yes | yes |
| Fresh Docker | `tiny_system` | 0.0500 | 0.1000 | 0.6123 | 0.4480 | no | yes | no |
| Fresh Docker | `atm` | 0.0500 | 0.1000 | 0.7581 | 0.5706 | no | yes | yes |
| Fresh Docker | `realworld_autoware_ros2` | 0.0500 | 0.1000 | 0.7456 | 0.8577 | no | yes | yes |
| Fresh Docker | `realworld_edgex` | 0.0595 | 0.1000 | 0.5700 | 0.6559 | no | yes | yes |
| **Scenario-Level Summary** | **Deduplicated $n = 11$** | **med 0.050** | **0.100** | **med 0.719** | **med 0.651** | **0/11 `[0.0%, 28.5%]`** | **11/11 `[71.5%, 100.0%]`** | **5/8 `[24.5%, 91.5%]`; 3/4 `[19.4%, 99.4%]`** |

### Table S15: Standalone Non-Stub Cyclone DDS Pipeline Sanity Check (`[F]`, `results/independent_dds_eval/results.json`)

Standalone 4-container Cyclone DDS robotics pipeline (`examples/independent_dds_pipeline/`: `sensor`, `perception`, `planner`, `monitor`; real IDL structs, SHA-256 CPU work, 20 ms WaitSet polling loop, zero `saag` imports, manually instrumented with SaG's JSONL trace schema; 523.2 s wall time; re-run after fixing the `trigger_policy` schema-key defect in `policy_for`).

| Evaluation Dimension | Metric | Result |
|---|---|---|
| Steady state (3 disjoint 35 s runs) | Topic rate / delivery error (`S2 → S3`) | `0.005 → 0.0033` / `0.0017 → 0.0000` |
| Steady state (3 disjoint 35 s runs) | Latency p50 / p95 error (`S2 → S3`) | `20.26 → 0.368` (−98.2%) / `28.86 → 0.096` (−99.7%, within 35% tol.) |
| Host crashes (`docker kill`, 2 reps each, $n = 3$) | `H_sensor` / `H_perception` / `H_planner` ($I_{\mathrm{obs}}$ vs. $I_{\mathrm{dyn}}$) | `0.993 vs. 0.997` ($J=1.0$) / `0.498 vs. 0.498` ($J=1.0$) / `0.200 vs. 0.200` ($J=1.0$) |
| S2M policy inference (`infer_policies=True`) | Inferred from `H_perception` crash trace | `planner → all_of`, `sensor → periodic`; no result for `perception` (declared `all_of`), whose own host crashed in this trace |
| 10 s `tc` partition isolating `H_perception` (2 reps) | Obs. rediscovery lag / eff. outage | `2.257 s` / `11.68 s` |
| Partition closed-loop (out-of-sample $\hat\tau = 0.592\text{ s}$ from Table S13) | Cross-loss err / outage err ($\tau=0 \to \hat\tau$) | `0.0567 → 0.0367` / `1.70 s → 1.10 s` |

### Table S16: Faithful Blinded Replication of H2.1 (`[S2-rep]`, Commit `b8143b02`, 39/39 Valid Archived Runs, 47.4 min)

Protocol: [../fidelity/PREREGISTRATION.md](../fidelity/PREREGISTRATION.md) (Part III, frozen and committed on a clean tree prior to Docker execution). All $13 \times 3 = 39$ full-rate ($\kappa = 1$) runs executed in globally shuffled seeded order (`seed=20261201`), validity-checked under Study 1 §10 + Amendment 1 (`0` reruns, `0` exclusions, `0.0000` median rate error on all 13 scenarios), gzip-archived with SHA-256 checksums, and analysed only after sealing `manifest.json`. Primary simulator aggregation uses the 5-seed median (`SIM_SEEDS = (42, 123, 456, 789, 2024)`); single-seed `seed=42` sensitivity yields the identical decision (`Better`, 11/13 wins, median `0.371 → 0.229`, HL `+0.156` [`+0.081`, `+0.227`], 9/13 within 25%).

| Scenario | Valid Reps (Reruns) | Med Rate Err | Peak CPU p95 (%) | S0 p50 Err | S2 p50 Err | S0 − S2 (p50) | S0 p95 Err | S2 p95 Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `iot_smart_city` | 3 (0) | 0.0000 | 10.3 | 0.2745 | 0.2952 | -0.0208 | 0.1969 | 0.2434 |
| `healthcare` | 3 (0) | 0.0000 | 7.3 | 0.3274 | 0.3972 | -0.0699 | 0.2573 | 0.2771 |
| `hub_and_spoke` | 3 (0) | 0.0000 | 27.5 | 0.4003 | 0.3356 | +0.0646 | 0.3241 | 0.2958 |
| `microservices` | 3 (0) | 0.0000 | 21.2 | 0.4802 | 0.2439 | +0.2363 | 0.2662 | 0.2329 |
| `telecom_ran` | 3 (0) | 0.0000 | 45.6 | 0.4321 | 0.2139 | +0.2182 | 0.3190 | 0.2410 |
| `realtime_gaming` | 3 (0) | 0.0000 | 36.7 | 0.3579 | 0.2081 | +0.1498 | 0.1979 | 0.1864 |
| `logistics_fleet` | 3 (0) | 0.0000 | 45.5 | 0.4744 | 0.2625 | +0.2119 | 0.3096 | 0.2078 |
| `atm` | 3 (0) | 0.0000 | 58.8 | 0.5776 | 0.2155 | +0.3621 | 0.3418 | 0.2459 |
| `industrial_scada` | 3 (0) | 0.0000 | 34.4 | 0.3238 | 0.2300 | +0.0938 | 0.2843 | 0.2722 |
| `realworld_autoware_ros2` | 3 (0) | 0.0000 | 101.1 | 0.2945 | 0.2265 | +0.0681 | 0.4372 | 0.1408 |
| `realworld_edgex` | 3 (0) | 0.0000 | 101.5 | 0.5561 | 0.1947 | +0.3613 | 0.4788 | 0.1920 |
| `realworld_homeassistant` | 3 (0) | 0.0000 | 102.3 | 0.3307 | 0.1376 | +0.1931 | 0.2909 | 0.2635 |
| `realworld_trainticket` | 3 (0) | 0.0000 | 47.3 | 0.2986 | 0.1982 | +0.1004 | 0.2275 | 0.1737 |
| **Summary (all $n = 13$)** | **39/39 (0)** | **0.0000** | **med 36.7** | **med 0.3579 (0/13 ≤ 25%)** | **med 0.2265 (9/13 ≤ 25%)** | **HL +0.150 [+0.071, +0.228], 11/13 wins, $p=0.00122$ (`Better`)** | **med 0.2909 (11/13 ≤ 35%)** | **med 0.2410 (13/13 ≤ 35%)** |
| **Unsaturated subset ($n = 10$, Peak CPU p95 ≤ 80%)** | **30/30 (0)** | **0.0000** | **max 58.8** | **med 0.3791 (0/10 ≤ 25%)** | **med 0.2369 (6/10 ≤ 25%)** | **HL +0.141 [+0.040, +0.227], 8/10 wins, $p=0.00684$ (Retain)** | **med 0.2753 (10/10 ≤ 35%)** | **med 0.2422 (10/10 ≤ 35%)** |

*Hardware & Peak CPU p95 definition:* 13th Gen Intel Core i7-1370P (14 physical cores: 6 P-cores with SMT + 8 E-cores; 20 logical CPUs), 30 GiB RAM, Ubuntu Linux kernel `7.0.0-44-generic` (`x86_64`), Docker `29.1.3`, no container CPU pinning or CPU caps, `service_work="sleep"`. Peak CPU p95 polls `docker stats --no-stream` at 1 Hz over `[5 s, 60 s]` (`100%` = 1 logical core), computes linear-interpolated 95th percentile per container, and takes the max across containers and across the 3 valid repetitions. Pre-specified exclusion narrowing rule (`results/fidelity_controls_and_audits/h21_exclusion.json`): narrow to CPU-saturated emulation if $p_{\mathrm{sup}} \ge 0.05$, wins $< 8/10$, or $\text{HL} < 0.05$ on $n = 10$ (verdict: **retain**; `seed=42` sensitivity on $n=10$: 8/10 wins, HL `+0.149` `[+0.061, +0.222]`, $p = 0.00488$). Full results: [../fidelity/RESULTS_H2_1.md](../fidelity/RESULTS_H2_1.md).

### Table S17: Code Diff & Numerical Invariance Audit Between Study 2 (`0bbe06af`) and `H2.1-rep` (`b8143b02`)

Programmatic audit via `python3 reproduce/fidelity_controls_and_audits.py code-diff-audit` (`results/fidelity_controls_and_audits/code_diff_audit.json`). Core testbed execution files (`agent.py`, `runtime.py`, `deployment.py`, `compose.py`, `orchestrate.py`, `collect.py`, `study.py`, `dds.py`) had **0 bytes changed**.

| File (`saag/`) | Diff (`+ / −`) | Category | Impact on S0 / S2 Steady-State Latency |
|---|---:|---|---|
| `saag/adapters/realworld_adapter.py` | `+15 / −10` | Documentation | None (docstrings/comments only) |
| `saag/core/graph_io.py` | `+45 / −2` | Follow-up (WF1) | None (import-time typing check; graph attributes unchanged) |
| `saag/simulation/calibration.py` | `+78 / −1` | Partition follow-up (Table S13) | None (`estimate_rediscovery_lag` unused by S0/S2) |
| `saag/simulation/message_flow_simulator.py` | `+7 / −0` | Partition follow-up (inert, Table S13) | None (optional `rediscovery_delay_s` defaults to `0.0`) |
| `saag/simulation/models.py` | `+3 / −0` | Partition follow-up (Table S13) | None (optional `RuntimeTelemetryProfile.rediscovery_delay_s = None`) |
| `saag/simulation/runtime/faults.py` | `+66 / −9` | Partition follow-up (inert, Table S13) | None (`deterministic` `LINK_FLAP` & `_rediscover_until` inert when `faults=[]`, `fabric=None`, `rediscovery_delay_s=0.0`) |
| `saag/testbed/chaos.py` | `+3 / −0` | Partition follow-up (Table S13) | None (deterministic flap helper unused in fault-free runs) |
| `saag/validation/fidelity.py` | `+48 / −0` | Calibrated-drift follow-up (Table S14) | None (`calibrate_tolerances` & family flags; `compare_steady_state` untouched) |

*Bit-exact `git worktree` numerical regression (`0bbe06af` vs. `b8143b02`, `seed=42`, `60 s`, `warmup=5 s`):* `atm` S0 (161,972 events) & S2 (202,609 events) and `microservices` S0 (78,436 events) & S2 (92,968 events) all produced **`0.000000 ms` maximum absolute p50/p95 latency difference** (`bit_exact = true`).

### Table S18: CPU-Pinned P-Core Control & Middleware-Only Near-Zero Service-Time Control (`[F]`, `results/fidelity_controls_and_audits/`)

**(a) Dedicated Physical P-Core Pinning (`pinned_cores.json`, 3 reps $\times$ 60 s = 9 Docker runs; 6 containers pinned 1:1 to P-cores `0, 2, 4, 6, 8, 10`, zero SMT sharing):**

| Topology | Valid Reps | Peak CPU p95 (%) | Unpinned `H2.1-rep` p50 (`S0 → S2`) | Pinned P-Core p50 (`S0 → S2`) | Pinned Diff (`S0 − S2`) | Pinned p95 (`S0 → S2`) |
|---|---:|---:|---:|---:|---:|---:|
| `realworld_autoware_ros2` | 3/3 | 101.2 (`saag-N5`) | `0.295 → 0.227` (`+0.068`) | `0.351 → 0.256` | `+0.095` | `0.429 → 0.197` |
| `realworld_edgex` | 3/3 | 101.2 (`saag-N5`) | `0.556 → 0.195` (`+0.361`) | `0.540 → 0.199` | `+0.341` | `0.463 → 0.130` |
| `realworld_homeassistant` | 3/3 | 101.1 (`saag-N1,N2,N4`) | `0.331 → 0.138` (`+0.193`) | `0.358 → 0.279` | `+0.079` | `0.247 → 0.237` |

**(b) Middleware-Only Near-Zero Service-Time Control (`middleware_only.json`, `target_utilization = 10^{-6}`, 3 reps $\times$ 35 s = 9 Docker runs):**

| Topology | Obs. MW-Only p50 (ms) | Obs. MW-Only p95 (ms) | Sim Zero S0 / S2 p50 (ms) | Nominal S2 p50 (ms) | MW Floor Share of Nominal (%) | Peak CPU p95 (%) |
|---|---:|---:|---:|---:|---:|---:|
| `tiny_system` | 3.36 | 34.11 | `< 0.001` / `< 0.001` | 484.92 | 0.69% | 4.5 |
| `atm` | 1.43 | 2.64 | `< 0.001` / `< 0.001` | 9.39 | 15.22% | 62.1 |
| `realworld_autoware_ros2` | 0.65 | 1.11 | `< 0.001` / `< 0.001` | 19.63 | 3.30% | 101.3 |

### Table S19: Docker Service-Slowdown Drift Dose-Response Sweep (`[F]`, `results/fidelity_controls_and_audits/drift_sensitivity_and_cis.json`)

Zero rate shift; service times on subscribing apps of the two busiest hosts multiplied by $m \in \{1.25, 1.50, 1.75, 2.00, 3.00\}$ (implied station utilisation $u = 0.65\,m$), evaluated against tolerances calibrated on 3 disjoint nominal baselines (0/4 held-out nominal FP; 35 s runs, 5 s warm-up, 1,634 s wall time).

| Multiplier ($u$) | `tiny_system` | `atm` | `realworld_autoware_ros2` | `realworld_edgex` | Any / Deliv / Lat / Pure-Lat |
|---|---|---|---|---|---|
| $1.25\times$ ($0.81$) | none | `p95` | `p95` | none | 2/4 / 0/4 / 2/4 / **2/4** |
| $1.50\times$ ($0.98$) | `deliv, p95` | `p95` | `deliv, p50, p95` | `rate, deliv, p50, p95` | 4/4 / 3/4 / 4/4 / **1/4** |
| $1.75\times$ ($1.14$) | `deliv, p95` | `p95` | `deliv, p50, p95` | `deliv, p50, p95` | 4/4 / 3/4 / 4/4 / **1/4** |
| $2.00\times$ ($1.30$) | `deliv, p50, p95` | `p95` | `deliv, p50, p95` | `deliv, p50, p95` | 4/4 / 3/4 / 4/4 / **1/4** |
| $3.00\times$ ($1.95$) | `rate, deliv, p50, p95` | `deliv, p50, p95` | `deliv, p50, p95` | `rate, deliv, p50, p95` | 4/4 / 4/4 / 4/4 / **0/4** |

### Table S20: Faithful Blinded Replication of H2.3 Perturbed Calibration (`[S2-rep]`, 28/28 Valid Archived Runs, 0 Reruns, 34.9 min)

Protocol: [../fidelity/PREREGISTRATION.md](../fidelity/PREREGISTRATION.md) (Part IV). All $14 \times 2 = 28$ perturbed runs (`cal` and disjoint `eval`) executed in globally shuffled order (`seed=20261208`), validity-checked under Study 1 §10 + Amendment 1 against the perturbed plan, gzip-archived with SHA-256 checksums, and analysed only after sealing `manifest.json` (`SIM_SEEDS = (42, 123, 456, 789, 2024)`). Full results: [../fidelity/RESULTS_H2_3.md](../fidelity/RESULTS_H2_3.md).

| Scenario | $\kappa$ | Deliv Err (`S2 → S3`) | S2 − S3 | p50 Err (`S2 → S3`) | Max CPU p95 (%) |
|---|---:|---|---:|---|---:|
| `iot_smart_city` | 1.00 | `0.0727 → 0.0182` | +0.0545 | `0.3659 → 0.2654` | 10.1 |
| `healthcare` | 1.00 | `0.0377 → 0.0182` | +0.0196 | `0.3417 → 0.2759` | 7.8 |
| `hub_and_spoke` | 1.00 | `0.0517 → 0.0364` | +0.0154 | `0.4296 → 0.4804` | 25.8 |
| `microservices` | 1.00 | `0.0357 → 0.0179` | +0.0179 | `0.3282 → 0.2970` | 20.8 |
| `telecom_ran` | 1.00 | `0.1228 → 0.0179` | +0.1049 | `0.3123 → 0.3027` | 41.7 |
| `realtime_gaming` | 1.00 | `0.0386 → 0.0146` | +0.0240 | `0.3549 → 0.2178` | 37.5 |
| `logistics_fleet` | 1.00 | `0.0357 → 0.0179` | +0.0179 | `0.3437 → 0.2885` | 41.8 |
| `atm` | 1.00 | `0.0236 → 0.0007` | +0.0229 | `0.2857 → 0.2843` | 59.3 |
| `industrial_scada` | 1.00 | `0.0182 → 0.0179` | +0.0003 | `0.3529 → 0.2843` | 29.9 |
| `realworld_autoware_ros2` | 1.00 | `0.2388 → 0.0237` | +0.2150 | `0.6066 → 0.4420` | 101.3 |
| `realworld_edgex` | 1.00 | `0.0727 → 0.0226` | +0.0501 | `0.5255 → 0.3149` | 101.5 |
| `realworld_homeassistant` | 1.00 | `0.3077 → 0.0309` | +0.2768 | `0.7534 → 0.1500` | 102.2 |
| `realworld_trainticket` | 1.00 | `0.3360 → 0.0108` | +0.3253 | `0.5131 → 0.2587` | 46.4 |
| `realworld_cloud_microservices` | 0.74 | `0.3340 → 0.0037` | +0.3302 | `0.4965 → 0.2819` | 107.1 |
| **Summary ($n = 14$)** | | **med `0.0622 → 0.0179`** | **14/14 wins, HL +0.0775 `[+0.0209, +0.1741]`, $p = 0.000122$** | **med `0.3604 → 0.2843`** | |

### Table S21: Five-Arm `H2.1-rep` Causal Ablation & Docker CPU-Bound Contention Control (`[F]`, `results/fidelity_controls_and_audits/h21_ablation_and_cpu.json`)

**(a) Zero-Docker 5-arm ablation over the exact 39 archived sleep-stub `H2.1-rep` traces (5-seed median p50 error):**

| Scenario | S0 | S1 | S1_rng | S2_brokers | S2_full |
|---|---:|---:|---:|---:|---:|
| `iot_smart_city` | 0.2745 | 0.2701 | 0.2931 | 0.3268 | 0.2952 |
| `healthcare` | 0.3274 | 0.3274 | 0.3662 | 0.4151 | 0.3972 |
| `hub_and_spoke` | 0.4003 | 0.3502 | 0.3304 | 0.3853 | 0.3356 |
| `microservices` | 0.4802 | 0.4678 | 0.4764 | 0.2848 | 0.2439 |
| `telecom_ran` | 0.4321 | 0.4059 | 0.4059 | 0.2009 | 0.2139 |
| `realtime_gaming` | 0.3579 | 0.3347 | 0.3609 | 0.1953 | 0.2081 |
| `logistics_fleet` | 0.4744 | 0.4460 | 0.4397 | 0.2630 | 0.2625 |
| `atm` | 0.5776 | 0.5755 | 0.5752 | 0.1892 | 0.2155 |
| `industrial_scada` | 0.3238 | 0.3179 | 0.3074 | 0.2085 | 0.2300 |
| `realworld_autoware_ros2` | 0.2945 | 0.2449 | 0.2815 | 0.1959 | 0.2265 |
| `realworld_edgex` | 0.5561 | 0.4841 | 0.4255 | 0.1945 | 0.1947 |
| `realworld_homeassistant` | 0.3307 | 0.2726 | 0.3132 | 0.1306 | 0.1376 |
| `realworld_trainticket` | 0.2986 | 0.2986 | 0.3060 | 0.1122 | 0.1982 |
| **Median ($n = 13$ / $n = 10$ unsat.)** | **0.3579 / 0.3791** | **0.3347 / 0.3425** | **0.3609 / 0.3636** | **0.2009 / 0.2358** | **0.2265 / 0.2369** |

Contrasts ($n = 13$, one-sided exact Wilcoxon): the full `S0 → S2_full` gain is HL `+0.150` (`35.8% → 22.6%` median p50 error, $p = 0.0012$). Adding the emulated broker relays alone (`S1_rng → S2_brokers`) gives HL `+0.145` ($p = 0.0017$), so most of the gain comes from the relays. Adding host-CPU pools on top (`S2_brokers → S2_full`) gives no further gain (HL `-0.004`, $p = 0.63$).

**(b) Docker CPU-bound contention control (`service_work="cpu"`, `cpu_cores=1` per host, 4 topologies × 3 reps = 12 runs, 40 s, 5 s warm-up, 0.000 median rate error):**

| Topology | Max Stations/Core | Target $u$/Station | Max CPU p95 (%) | p50 (`S0 / S2_brk / S2_full`) | p95 (`S0 / S2_brk / S2_full`) |
|---|---:|---:|---:|---|---|
| `tiny_system` | 5 | 0.150 | 82.1 | `0.6413 / 0.2919 / 0.4406` | `0.4316 / 0.3080 / 0.1184` |
| `atm` | 6 | 0.125 | 91.4 | `0.7133 / 0.3951 / 0.4505` | `0.4700 / 0.3022 / 0.3708` |
| `realworld_trainticket` | 5 | 0.150 | 104.7 | `0.9382 / 0.8808 / 0.7577` | `0.9720 / 0.9724 / 0.8888` |
| `realworld_edgex` | 8 | 0.094 | 101.0 | `0.7412 / 0.5156 / 0.2267` | `0.8141 / 0.8013 / 0.6609` |

### Table S22: H2.1-rep Regression Diagnosis & Native Brokerless Cyclone DDS Control (`[PH]` / `[F]`, `results/sosym_r2_analyses/`)

**(a) Signed per-topic latency bias on archived H2.1-rep traces (`h21_regression_diagnosis.json`, 5-seed median vs. 3 archived reps):** On `healthcare` and `iot_smart_city` (longest broker service times: 59.1 ms and 38.8 ms vs. 2.7–3.1 ms on `edgex`/`atm`), adding broker-relay stations (`S2_brokers`) flips signed bias on routed topics from negative to positive, overshooting observed latency.

| Scenario | Routed Topics | Med Broker Svc (ms) | S0 Signed Bias | S2$_{\text{brokers}}$ Signed Bias | S2$_{\text{full}}$ Signed Bias | S0 → S2$_{\text{full}}$ Med Abs Err |
|---|---:|---:|---:|---:|---:|---|
| `healthcare` | 25/25 | 59.1 | −0.284 | +0.216 | +0.105 | `0.315 → 0.365` (worsened) |
| `iot_smart_city` | 80/80 | 38.8 | −0.225 | +0.133 | −0.056 | `0.269 → 0.311` (worsened) |
| `atm` | 27/27 | 3.1 | −0.569 | −0.008 | −0.126 | `0.569 → 0.210` (improved) |
| `realworld_edgex` | 22/24 | 2.7 | −0.566 | +0.023 | −0.111 | `0.556 → 0.121` (improved) |

**(b) Native brokerless Cyclone DDS control (`brokerless_dds_control.json`, all `Broker` vertices and `ROUTES` edges removed, 35 s runs, 3 reps × 2 modes = 24 Docker runs):**

| Scenario | Mode (`cpu_cores`) | Peak CPU p95 (%) | p50 Err (`S0 / S1 / S2_full`) | p95 Err (`S0 / S1 / S2_full`) |
|---|---|---:|---|---|
| `atm` | `sleep` (uncapped) | 58.1 | `0.232 / 0.219 / 0.262` | `0.200 / 0.210 / 0.257` |
| `healthcare` | `sleep` (uncapped) | 5.0 | `0.298 / 0.298 / 0.255` | `0.228 / 0.237 / 0.227` |
| `iot_smart_city` | `sleep` (uncapped) | 7.2 | `0.246 / 0.248 / 0.264` | `0.253 / 0.247 / 0.285` |
| `realworld_edgex` | `sleep` (uncapped) | 102.4 | `0.290 / 0.164 / 0.286` | `0.357 / 0.238 / 0.282` |
| `atm` | `cpu` (`1 core`, $u=0.083$) | 93.1 | `0.689 / 0.689 / 0.540` | `0.512 / 0.512 / 0.328` |
| `healthcare` | `cpu` (`1 core`, $u=0.058$) | 76.6 | `0.326 / 0.326 / 0.697` | `0.283 / 0.283 / 0.585` |
| `iot_smart_city` | `cpu` (`1 core`, $u=0.042$) | 54.9 | `0.716 / 0.716 / 0.342` | `0.648 / 0.648 / 0.268` |
| `realworld_edgex` | `cpu` (`1 core`, $u=0.063$) | 102.4 | `0.337 / 0.337 / 0.185` | `0.201 / 0.148 / 1.914` |

### Table S23: C1 Static/Graph Tiers vs. Study 1 Observed Crashes (`[PH]`, `results/sosym_r2_analyses/c1_vs_observed.json`)

Spearman $\rho$ against Study 1 observed counterpart crash impacts (`O-open`, $n = 8$ scenarios). Static/graph tiers ($G_{\mathrm{an}}$, $I^*$, $I_{\mathrm{comp}}$) weight by QoS criticality $w(t)$, whereas unweighted rate-aware tiers ($\mathbf{R}$, $\mathbf{R}_{\mathrm{infra}}$, $I_{\mathrm{dyn}}$) weight by publication rate $r_t$ matching $I_{\mathrm{obs}}$.

| Scenario | Pub: $G_{\mathrm{an}}$ InDeg / PR | Pub: $I^*$ | Pub: $I_{\mathrm{comp}}$ Tput | Pub: $I_{\mathrm{dyn}}$ (S2) / $\mathbf{R}$ | Infra: $G_{\mathrm{an}}$ InDeg / PR | Infra: $I_{\mathrm{comp}}$ Tput | Infra: $I_{\mathrm{dyn}}$ (S2) / $\mathbf{R}_{\mathrm{infra}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `iot_smart_city` | `0.619 / 0.768` | 0.884 | 0.653 | `0.891 / 0.915` | `0.783 / 0.814` | 0.561 | `0.993 / 0.994` |
| `healthcare` | `0.630 / 0.654` | 0.748 | 0.795 | `0.969 / 0.974` | `0.764 / 0.773` | 0.082 | `0.972 / 0.993` |
| `hub_and_spoke` | `0.392 / 0.412` | 0.190 | 0.266 | `0.753 / 0.614` | `0.648 / 0.648` | 0.792 | `0.904 / 0.921` |
| `microservices` | `0.320 / 0.366` | 0.202 | 0.308 | `0.875 / 0.864` | `0.188 / 0.220` | 0.694 | `0.995 / 0.997` |
| `telecom_ran` | `0.519 / 0.533` | 0.503 | 0.475 | `0.886 / 0.903` | `0.455 / 0.424` | 0.424 | `0.953 / 0.989` |
| `realtime_gaming` | `0.406 / 0.470` | 0.468 | 0.458 | `0.976 / 0.966` | `0.726 / 0.726` | 0.765 | `0.989 / 0.993` |
| `logistics_fleet` | `0.113 / 0.251` | 0.142 | 0.590 | `0.942 / 0.947` | `0.649 / 0.634` | 0.278 | `0.997 / 0.994` |
| `atm` | `0.127 / 0.248` | 0.530 | 0.390 | `0.997 / 0.987` | `0.385 / 0.335` | 0.315 | `0.978 / 0.901` |
| **Median ($n = 8$)** | **`0.399 / 0.441`** | **0.485** | **0.467** | **`0.916 / 0.931`** | **`0.649 / 0.641`** | **0.493** | **`0.984 / 0.993`** |

### Table S24: Nominal-Relative vs. Raw Drift Detection (`[PH]` / `[F]`, `results/sosym_r2_analyses/`)

**(a) Study 1 CV ($n = 8$, `baseline_relative_drift_study1.json`):** Comparing new observations directly against per-entity medians of three nominal observed baselines via the nominal-relative drift detector (implemented as `detect_baseline_relative_drift`, bypassing the simulator prediction $s_k$) keeps tolerances at the declared floors (`25.0%` p50, `35.0%` p95 on 8/8), maintains **0/8 FP** (`[0.0%, 36.9%]`), and raises H2.3 latency-family recall from **5/8 (62.5%) to 8/8 (100.0%, `[63.1%, 100.0%]`)**.

**(b) Extended 6-topology pure service-slowdown dose-response (`drift_dose_6topos.json`, adding high-tolerance `microservices` 103.4% & `healthcare` 102.6% raw p50 tolerances; zero rate shift):** Same-session nominal FP is **0/11** (0/8 Study 1 CV + 0/3 fresh `microservices`, `healthcare`, `tiny_system`); 1 cross-session FP occurred on saturated 101%-CPU `realworld_autoware_ros2` evaluated against week-old 60 s baselines.

| Slowdown Multiplier ($u$) | Raw `calibrate_tolerances` (Any / Lat / Pure-Lat) | Nominal-Relative (Any / Lat / Pure-Lat) | High-Tol Topologies Caught (Raw → Nom-Rel) |
|---|---|---|---|
| $1.25\times$ ($0.81$, unsaturated) | `2/6` / `2/6` / `2/6` | **`4/6` / `4/6` / `4/6`** | `0/2 → 1/2` (`microservices` caught) |
| $1.50\times$ ($0.98$) | `4/6` / `4/6` / `1/6` | **`6/6` / `6/6` / `4/6`** | `0/2 → 2/2` (`microservices`, `healthcare` caught) |
| $1.75\times$ ($1.14$) / $2.00\times$ ($1.30$) | `6/6` / `6/6` / `3/6` | **`6/6` / `6/6` / `3/6`** | `2/2 → 2/2` |
| $3.00\times$ ($1.95$, overload) | `6/6` / `6/6` / `0/6` | **`6/6` / `6/6` / `1/6`** | `2/2 → 2/2` |

### Table S25: Standalone 7-Container Non-Linear Branching / Fan-In Cyclone DDS Mesh (`[F]`, `results/independent_dds_mesh_eval/results.json`)

Author-written standalone 7-container Cyclone DDS robotics mesh (`examples/independent_dds_mesh/`: `lidar_node`, `radar_node` $\to$ parallel `vision_node` (`all_of`) & `tracker_node` (`any_of`) $\to$ `planner_node` (`all_of` fan-in) & `safety_node` (`any_of` fan-in) $\to$ `actuator_node`; real IDL `MeshFrame` structs, GIL-releasing SHA-256 CPU work, zero `saag` imports, manually instrumented JSONL; 788.9 s wall time).

| Evaluation Dimension | Target / Metric | Observed vs. Simulated / Result |
|---|---|---|
| Steady state (3 disjoint 35 s runs) | Rate / delivery error (`S2 → S3`) | `0.0066 → 0.0000` / `0.0017 → 0.0000` |
| Steady state (3 disjoint 35 s runs) | Latency p50 / p95 error (`S2 → S3`) | `8.35 → 0.468` (−94.4%) / `33.04 → 0.389` (−98.8%) |
| Host crash ($n = 6$, 2 reps each) | `H_tracker` (dual cascade) | `0.579 vs. 0.592`, stalls `{tracker, planner, safety}`, $J = 1.00$ |
| Host crash | `H_lidar` (branch cascade) | `0.244 vs. 0.247`, stalls `{lidar, vision, planner}` (`tracker` survives), $J = 1.00$ |
| Host crash | `H_planner` (surviving safety) | `0.222 vs. 0.222`, stalls `{planner}` (`safety` survives), $J = 1.00$ |
| Host crash | `H_radar` (surviving tracker) | `0.183 vs. 0.181`, stalls `{radar}` (`tracker` survives), $J = 1.00$ |
| Host crash | `H_vision` (conjunctive stall) | `0.125 vs. 0.124`, stalls `{vision, planner}`, $J = 1.00$ |
| Host crash | `H_safety` (leaf) | `0.112 vs. 0.111`, stalls `{safety}`, $J = 1.00$ |
| **Crash summary ($n = 6$)** | **Spearman $\rho$ / mean & median $J$** | **$\rho = 1.0000$, $J = 1.0000$ (6/6 exact; max $|\Delta I| = 0.012$)** |
| S2M policy inference (`infer_policies=True`) | Recovered from crash traces | `planner_node → all_of`, `safety_node → any_of`, `lidar/radar → periodic`; `vision_node` (declared `all_of`) inferred as `any_of`, which is equivalent because it has one input; no result for `tracker_node` (declared `any_of`) |
| 10 s `tc` partition on `H_tracker` (2 reps) | Obs. lag / eff. outage; $\tau=0 \to \hat\tau=0.592\text{ s}$ | `2.46 s` lag / `11.30 s` outage; outage err `1.37 → 0.77 s`, cross-loss err `0.046 → 0.026` |

### Table S26: Native MQTT 5.0 / Eclipse Mosquitto M2S Back-End Evaluation (`[F]`, `results/mqtt_backend_eval/results.json`)

Three naturally brokered corpus topologies compiled via `--transport mqtt` onto unmodified native `mosquitto` 2.0.21 C daemons (`paho-mqtt` 2.1.0, `saag-testbed-mqtt:latest`, 35 s runs, 5 s warm-up, 3 steady-state reps, 2 fault/partition reps; 2,183.5 s total wall time).

**(a) Steady-state latency & M/M/1-inverted black-box broker transit calibration (5-seed median relative error):**

| Topology (Hosts / Brokers / CPU p95 / Caveats) | Plan Broker Svc (ms) | Obs. Mosquitto $W$ → M/M/1 $S$ (ms) | p50 (`S0 / S2 / S3_abs / S3_trn`) | p95 (`S0 / S2 / S3_abs / S3_trn`) |
|---|---|---|---:|---:|
| `realworld_homeassistant` (6 / 3 / 40.9% / 5) | `B0: 2.06, B1: 4.15, B2: 6.08` | `B0: 8.33→2.29, B1: 1.87→1.45` (`B2` abstained) | `0.382 / 0.353 / 0.370 / 0.317` | `0.408 / 0.314 / 0.258 / 0.222` |
| `realworld_edgex` (6 / 3 / 58.4% / 6; `T19,T20` unrouted) | `B0: 1.88, B1: 2.74, B2: 7.65` | `B0: 24.82→2.26, B1: 35.94→3.45, B2: 1.21→1.16` | `0.772 / 0.705 / 0.672 / 0.420` | `0.746 / 0.618 / 0.584 / 0.391` |
| `healthcare` (9 / 3 / 6.8% / 5) | `B0: 59.09, B1: 59.09, B2: 50.00` | `B0: 11.61→10.26, B1: 11.01→9.88, B2: 5.51→5.38` | `0.290 / 0.470 / 0.511 / 0.309` | `0.259 / 0.295 / 0.306 / 0.196` |

**(b) Native Mosquitto broker `SIGKILL` & broker-host `docker kill` crashes (2 reps each) and 10 s `tc` broker-host partitions (2 reps):**

| Topology | Target (Kind) | $I_{\mathrm{obs}}$ / $I_{\mathrm{sim}}$ / $\mathbf{R}_{\mathrm{infra}}$ | Stall $J$ | 10 s `tc` Partition (Host / Lag / Eff. Outage / Resumed) |
|---|---|---|---:|---|
| `realworld_homeassistant` | `B0` (broker) | `0.179 / 0.899 / 0.180` (standby `B2` sim failover overload) | `1.00` | `N0` / `0.681 s` / `9.171 s` (sim $\tau=0$: `9.799 s`) / `9/9` |
| `realworld_homeassistant` | `B1`, `B2`, `N0` | `0.037/0.032/0.028`; `0.013/0.002/0.000`; `0.997/1.000/1.000` | `1.00` (15/15 on `N0`) | *(see above)* |
| `realworld_edgex` | `B0`, `B1`, `B2`, `N0` | `0.706/0.703/0.694`; `0.210/0.200/0.196`; `0.026/0.010/0.009`; `0.998/1.001/1.000` | `1.00` (9/9 on `N0`) | `N0` / `0.885 s` / `10.142 s` (sim $\tau=0$: `9.978 s`) / `11/11` |
| `healthcare` | `B0`, `N7` | `-0.142/0.235/0.161`; `0.353/0.552/0.570` (20-replica split-brain on `B0` death) | `1.00` (`A32` on `N7`) | `N7` / `2.142 s` / `6.200 s` (QoS-1 replay; sim $\tau=0$: `7.500 s`) / `18/18` |
| `healthcare` | `B1`, `B2`, `N3` | `0.333/0.353/0.301`; `0.114/0.132/0.086`; `0.376/0.386/0.335` | `1.00` (`A48` on `N3`) | *(see above)* |

*Closed-form baseline (post hoc, `results/crash_baselines/results.json`).* Over the 13 crashes, the median absolute impact error is 0.0109 for the simulator and 0.0138 for R_infra (largest: 0.720 and 0.303). Both match all 13 observed stall sets; in 9 of the 13 crashes, no application stalled. The agreement is therefore classified as shared construction.

*Why the simulator was wrong on two crashes.* On `realworld_homeassistant`, killing the active broker `B0` moved traffic to the standby `B2`, which had carried none before. S2M had therefore abstained on its service time, and the planned value saturated the simulated queue. On `healthcare`, replica heartbeats travel through the data broker. When `B0` failed, all 20 standby replicas became active at once and duplicated deliveries. This dependency comes from the generator, not from MQTT, and neither the architecture model nor $I_{\mathrm{dyn}}$ represents it.

### Table S27: Standalone 7-Container Native `eclipse-mosquitto:2.0` MQTT IoT Mesh (`[F]`, `results/independent_mqtt_iot_eval/results.json`)

Author-written standalone 7-container smart-building IoT mesh (`examples/independent_mqtt_iot/`: two official `eclipse-mosquitto:2.0` broker containers `H_broker_ingest` [`B_ingest`] & `H_broker_control` [`B_control`] + five `paho-mqtt` 2.1.0 Python apps `temp_sensor` [QoS 0], `motion_sensor` [QoS 1], `env_aggregator` [`any_of`], `hvac_controller` [`all_of`], `building_actuator` [sink]; GIL-releasing SHA-256 CPU work, zero `saag` imports, manually instrumented JSONL; 774.5 s wall time).

| Evaluation Dimension | Target / Metric | Observed vs. Simulated / Result |
|---|---|---|
| Steady state (3 disjoint 35 s runs) | Rate / delivery error (`S2 → S3_abstain → S3_transit`) | `0.0019 → 0.0008 → 0.0008` / `0.0000` |
| Steady state (3 disjoint 35 s runs) | Latency p50 (`S2 → S3_abstain → S3_transit`) | `7.808 → 3.443 → 0.214` (within 25% tolerance) |
| Steady state (3 disjoint 35 s runs) | Latency p95 (`S2 → S3_abstain → S3_transit`) | `3.888 → 1.738 → 0.238` (within 35% tolerance) |
| Broker crash ($n = 6$, 2 reps each) | `H_broker_ingest` (official `eclipse-mosquitto:2.0`) | `0.988 vs. 0.995`, stalls `{env_aggregator, hvac_controller}`, $J = 1.00$ |
| Broker crash | `H_broker_control` (official `eclipse-mosquitto:2.0`) | `0.164 vs. 0.165`, stalls `{}`, $J = 1.00$ |
| App host crash | `H_temp` (`any_of` survives, `all_of` stalls) | `0.261 vs. 0.262`, stalls `{hvac_controller, temp_sensor}`, $J = 1.00$ |
| App host crash | `H_motion` (`any_of` survives) | `0.439 vs. 0.439`, stalls `{motion_sensor}`, $J = 1.00$ |
| App host crash | `H_aggregator` (`all_of` stalls) | `0.344 vs. 0.347`, stalls `{env_aggregator, hvac_controller}`, $J = 1.00$ |
| App host crash | `H_controller` (leaf) | `0.206 vs. 0.206`, stalls `{hvac_controller}`, $J = 1.00$ |
| **Crash summary ($n = 6$)** | **Spearman $\rho$ / mean & median $J$** | **$\rho = 1.0000$, $J = 1.0000$ (6/6 exact; max $|\Delta I| = 0.008$)** |
| S2M policy inference (`infer_policies=True`) | Recovered per single crash trace | `hvac_controller → all_of`, `temp_sensor`/`motion_sensor → periodic`; `env_aggregator` abstained per single trace |
| 10 s `tc` broker partition (`H_broker_ingest`, 2 reps) | Obs. reconnect lag / eff. outage ($\tau=0 \to$ OOS $\hat\tau_{\mathrm{mqtt}}=0.885\text{ s}$; in-sample $1.175\text{ s}$) | `1.175 s` lag / `10.888 s` outage; OOS outage err `0.862 → 0.033 s` (rel-loss err `0.029 → 0.001`); in-sample `0.323 s` |

### Table S28: Pre-Specified Cross-Middleware Confirmatory Study (`results/confirmatory_study_v1_20261214/summary.json`, 124/124 Valid Blinded Runs, 95.3 min)

Protocol: [../fidelity/PREREGISTRATION.md](../fidelity/PREREGISTRATION.md) (Part V, pre-specified locally 14 Dec 2026; committed post-run in `f27323d7`, Table S5c). Full report: [../fidelity/CONFIRMATORY_RESULTS.md](../fidelity/CONFIRMATORY_RESULTS.md). Eight brand-new unseen confirmatory topologies live in `data/scenarios_confirmatory/` (strictly separate from the frozen v1 corpus manifest). Sealed `2026-12-14T21:38:08Z`, 124/124 valid, 0 exclusions, 5-seed simulator medians (`SIM_SEEDS = (42, 123, 456, 789, 2024)`) for C-H1 and C-H2 (single `seed=42` for C-H3's raw comparator; verified against a 5-seed raw comparator in Part VI, Table S5b), 35 s duration, 5 s warm-up.

#### Table S28a: C-H1 — Brokerless Single-Core CPU-Capped Cyclone DDS ($n = 8$, 32 Runs, Docker `cpus: 1`, `service_work="cpu"`)

| Topology | Peak CPU p95 | S1 p50 | S2 p50 | S3$_{\mathrm{S1}}$ p50 | S3$_{\mathrm{S2}}$ p50 | S1 p95 | S2 p95 | S3$_{\mathrm{S1}}$ p95 | S3$_{\mathrm{S2}}$ p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `conf_dds_robotics` (unseen) | 65.1% | 0.4281 | **0.1072** | 0.3263 | 0.3196 | 0.2278 | 0.3903 | **0.0989** | 0.9187 |
| `conf_dds_avionics` (unseen) | 83.7% | 0.3712 | 0.4488 | **0.2466** | 1.0122 | 0.2280 | 0.7256 | **0.0768** | 1.6019 |
| `conf_dds_telemetry` (unseen) | 84.9% | 0.3104 | 0.6726 | **0.1965** | 1.3745 | 0.2208 | 1.0254 | **0.1019** | 1.8512 |
| `conf_dds_factory` (unseen) | 67.9% | 0.2037 | 0.7141 | **0.1277** | 0.8931 | 0.1276 | 0.9626 | **0.0638** | 0.9691 |
| `atm_brokerless` | 88.1% | 0.4757 | 0.6805 | 0.5059 | 0.4350 | 0.2598 | 0.5981 | **0.1746** | 0.9354 |
| `realworld_autoware_ros2_brokerless` | 101.2% | 0.3506 | 1.0946 | 0.3572 | 2.8618 | 0.3770 | 2.0167 | **0.1359** | 2.6058 |
| `realworld_edgex_brokerless` | 101.6% | 0.3423 | 0.3827 | 0.5527 | 2.9188 | 0.5174 | 1.6509 | **0.3785** | 2.4144 |
| `realworld_homeassistant_brokerless` | 101.4% | 0.3481 | 0.6863 | **0.2441** | 3.1669 | 0.6037 | 0.7595 | **0.2872** | 2.2490 |
| **Median ($n = 8$)** | — | **0.3494** | **0.6765** | **0.2865** | **1.1934** | **0.2439** | **0.8610** | **0.1189** | **1.7266** |

Calibrated independent stations brought p95 error inside 35% on 7 of 8 topologies (range `0.064`–`0.379`), but p50 error inside 25% on only 4 of 8 (up to `0.553`, on EdgeX).

*Host load.* The busiest container of Autoware, EdgeX and Home Assistant saturated its single core (about 101%), although the planned load of the busiest host was about 75%. On the five other topologies, S2 also had a larger p95 error than S1 every time. Uncalibrated S1 was within 35% on exactly these five.

*Topologies.* The 16 topologies of C-H1 and C-H2 come from 14 base models, because EdgeX and Home Assistant appear in both blocks. The four existing models in C-H1 had their brokers removed.

Confirmatory tests: **C-H1a (p50, S1 vs. S2):** 1/8 wins, HL `-0.2457` `[-0.5411, +0.0581]`, $p_{\mathrm{Holm}} = 0.9805$ (not confirmed). **C-H1b (p95, two-sided S1 vs. S2):** 0/8 wins, HL `-0.6496` `[-1.2222, -0.2470]`, $p_{\mathrm{Holm}} = 0.0156$ (statistically significant degradation). Calibrated secondary (`S3_S1` vs. `S3_S2`): p50 2/8 wins, HL `-1.2329` `[-2.5046, -0.3473]`; p95 0/8 wins, HL `-1.4978` `[-2.1096, -0.8331]`, $p = 0.0078$.

#### Table S28b: C-H2 — Native Eclipse Mosquitto 2.0.21 MQTT 5.0 M/M/1 Transit Calibration ($n = 8$, 32 Runs)

| Topology | Peak CPU p95 | Plan / Obs. Broker ms | S0 p50 | S2 p50 | S3$_{\mathrm{abs}}$ p50 | S3$_{\mathrm{trn}}$ p50 | S0 p95 | S2 p95 | S3$_{\mathrm{abs}}$ p95 | S3$_{\mathrm{trn}}$ p95 | S3$_{\mathrm{trn}}$ Deliv. |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `conf_mqtt_building` (unseen) | 18.0% | 5.0–9.3 / 15.2–16.2 | 0.5243 | 0.3211 | **0.3104** | 0.3851 | 0.2834 | **0.2872** | 0.3067 | 0.3733 | 0.0022 |
| `conf_mqtt_grid` (unseen) | 13.7% | 9.3–9.8 / 6.6–12.9 | 0.3342 | 0.2542 | **0.2454** | 0.2884 | 0.1638 | 0.2176 | **0.1983** | 0.3274 | 0.0054 |
| `conf_mqtt_warehouse` (unseen) | 17.3% | 6.1–10.9 / 8.8–15.5 | 0.3727 | **0.1615** | 0.1827 | 0.2496 | 0.1997 | 0.2017 | **0.1982** | 0.2513 | 0.0075 |
| `conf_mqtt_clinic` (unseen) | 14.0% | 9.5–11.3 / 6.8–12.5 | 0.2470 | 0.1197 | **0.1027** | 0.3117 | 0.1885 | 0.2185 | **0.1961** | 0.3130 | 0.0056 |
| `realworld_homeassistant` | 37.0% | 2.1–6.1 / 3.0–10.1 | 0.3391 | 0.4491 | 0.4161 | **0.3143** | 0.4153 | 0.3431 | **0.3059** | 0.3525 | 0.0070 |
| `realworld_edgex` | 47.1% | 1.9–7.7 / 1.4–29.3 | 0.7693 | 0.6944 | 0.6800 | **0.4276** | 0.7437 | 0.5228 | 0.5994 | **0.4356** | 0.0096 |
| `healthcare` | 7.1% | 50.0–59.1 / 8.6–14.6 | 0.2410 | 0.4665 | 0.4059 | **0.2472** | 0.2101 | 0.2685 | 0.2682 | **0.2100** | 0.0323 |
| `integration_hub_migration` | 14.3% | 5.8–11.6 / 2.7–14.7 | 0.3865 | 0.3810 | 0.4148 | **0.2416** | 0.2839 | 0.3256 | 0.3775 | **0.2389** | 0.0323 |
| **Median ($n = 8$)** | — | — | **0.3559** | **0.3510** | **0.3581** | **0.3000** | **0.2467** | **0.2779** | **0.2871** | **0.3202** | **0.0072** |

Confirmatory 4-way Holm tests: C-H2a (`S2` vs. `S3_trn` p50) 4/8, HL `+0.0440` `[-0.1131, +0.2031]`, $p_{\mathrm{Holm}} = 0.9219$; C-H2b (`S3_abs` vs. `S3_trn` p50) 4/8, HL `+0.0440` `[-0.1260, +0.1771]`, $p_{\mathrm{Holm}} = 0.9219$; C-H2c (`S2` vs. `S3_trn` p95) 3/8, HL `-0.0114`, $p_{\mathrm{Holm}} = 1.000$; C-H2d (`S3_abs` vs. `S3_trn` p95) 3/8, HL `-0.0008`, $p_{\mathrm{Holm}} = 1.000$. The utilisation cap in the inversion matters in practice: using the observed transit time directly as the service time made the simulated queue unstable on `realworld_homeassistant` broker `B0` (315 Hz).

#### Table S28c: C-H3 — Cross-Middleware Nominal-Relative Drift Detection ($n = 12$: 6 Brokerless DDS + 6 Native MQTT, 60 Runs; Raw Comparator Uses `S2` `seed=42`)

The nominal-relative detector compares counterpart runs with counterpart runs. C-H3 therefore evaluates the drift monitor (C2) and is not evidence of simulator fidelity. The single-seed raw comparator departs from the 5-seed rule in the protocol (Part V, §2, item 6; see Table S5b).

| Topology | Transport | Raw p50 / p95 Tol. | Nom.-Rel. p50 / p95 Tol. | Same-Sess. FP (Raw / Rel.) | $1.50\times$ Lat. TP (Raw / Rel.) | Rel. Lat.-Only |
|---|---|---|---|---|---|---|
| `conf_dds_robotics` (unseen) | DDS | 47.6% / 50.2% | **25.0% / 35.0%** | 0 / 0 | 1 / 1 | yes |
| `conf_dds_avionics` (unseen) | DDS | 54.6% / 52.5% | **25.0% / 35.0%** | 0 / 0 | 1 / 1 | yes |
| `conf_dds_telemetry` (unseen) | DDS | 60.7% / 58.2% | **25.0% / 35.0%** | 0 / 0 | 1 / 1 | yes |
| `conf_dds_factory` (unseen) | DDS | 50.8% / 51.7% | **25.0% / 35.0%** | 0 / 0 | 1 / 1 | yes |
| `atm_brokerless` | DDS | 58.3% / 79.1% | **25.0% / 35.0%** | 0 / 0 | 1 / 1 | yes |
| `realworld_autoware_ros2_brokerless` | DDS | 69.8% / 69.7% | **25.0% / 35.0%** | 0 / 0 | 1 / 1 | no (+deliv.) |
| `conf_mqtt_building` (unseen) | MQTT | 53.5% / 64.5% | **25.0% / 35.0%** | 0 / 0 | 1 / 1 | yes |
| `conf_mqtt_grid` (unseen) | MQTT | 56.6% / 64.2% | **25.0% / 35.0%** | 0 / 0 | 1 / 1 | yes |
| `conf_mqtt_warehouse` (unseen) | MQTT | 46.5% / 46.2% | **25.0% / 35.0%** | 0 / 0 | 1 / 1 | yes |
| `conf_mqtt_clinic` (unseen) | MQTT | 55.4% / 62.1% | **25.0% / 35.0%** | 0 / 0 | 1 / 1 | yes |
| `realworld_homeassistant` | MQTT | 73.1% / 77.4% | **25.0% / 35.0%** | 0 / 0 | 1 / 1 | yes |
| `healthcare` | MQTT | 184.9% / 75.1% | **25.0% / 35.0%** | 0 / 0 | 1 / 1 | yes |
| **Total / Median ($n = 12$)** | 6 DDS + 6 MQTT | **56.0%** / **63.2%** | **25.0%** / **35.0%** | **0/12** (95% CI [0.0%, 26.5%]) | **12/12** ($p = 0.000244$) | **11/12** |

### Table S29: Processor-Sharing Follow-Up to C-H1 (Part VI, Exploratory; `results/confirmatory_study/summary.json`, keys `ch1` and `ch1/secondary`)

These are Part VI results (32 brokerless DDS runs on the 8 topologies of C-H1). They must not be compared number by number with Part V (Table S28a), because Part VI used a lower planned load and longer service times (`PREREGISTRATION.md`, Part VI, §1). Processor sharing was tested twice: once with planned service times (`S2_*` arms) and once with service times fitted on a separate calibration run (`S3_*` arms). Only the first test belongs to the four primary Part VI tests corrected with Holm's method (Table S5b). The tests with fitted times are secondary and uncorrected.

#### Medians over the 8 topologies

| Arm | CPU model | Service times | p50 error | p95 error |
|---|---|---|---:|---:|
| `S1` | Independent stations | planned | 0.2506 | 0.2636 |
| `S2_FIFO` | Shared pool, non-preemptive (S2 of Part V) | planned | 0.7775 | 0.7261 |
| `S2_PS` | Shared pool, exact processor sharing | planned | 0.6816 | 0.5540 |
| `S3_S1` | Independent stations | fitted, elapsed time (`service_ms`) | 0.1688 | 0.1691 |
| `S3_S2_FIFO` | Shared pool, non-preemptive | fitted, CPU time (`service_cpu_ms`) | 0.7127 | 0.8374 |
| `S3_S2_PS` | Shared pool, exact processor sharing | fitted, CPU time (`service_cpu_ms`) | 0.6780 | 0.7426 |

#### Comparisons

Wins and positive HL values favour the first-named arm.

| Comparison | Service times | Role in protocol | Metric | Wins | HL and 95% CI | Exact Wilcoxon |
|---|---|---|---|---:|---|---|
| `S2_PS` vs. `S2_FIFO` | planned | H1c / H1d | p50 | 4/8 | −0.006 `[−0.185, +0.178]` | $p_{\mathrm{Holm}} = 0.594$, one-sided |
| `S2_PS` vs. `S2_FIFO` | planned | H1c / H1d | p95 | 5/8 | +0.176 `[−0.055, +0.572]` | $p_{\mathrm{Holm}} = 0.148$, one-sided |
| `S3_S2_PS` vs. `S3_S2_FIFO` | fitted, CPU time | secondary | p50 | 4/8 | +0.025 `[−0.059, +0.107]` | $p = 0.156$ (uncorrected), one-sided |
| `S3_S2_PS` vs. `S3_S2_FIFO` | fitted, CPU time | secondary | p95 | 7/8 | +0.197 `[+0.009, +0.445]` | $p = 0.012$ (uncorrected), one-sided |
| `S3_S2_PS` vs. `S3_S1` | fitted, CPU vs. elapsed time | secondary | p50 | 0/8 | −0.463 `[−0.640, −0.241]` | $p = 0.008$ (uncorrected), two-sided |
| `S3_S2_PS` vs. `S3_S1` | fitted, CPU vs. elapsed time | secondary | p95 | 0/8 | −0.486 `[−0.843, −0.098]` | $p = 0.008$ (uncorrected), two-sided |
| `S2_PS` vs. `S1` | planned | secondary | p50 | 0/8 | −0.541 `[−0.821, −0.300]` | $p = 0.008$ (uncorrected), two-sided |
| `S2_PS` vs. `S1` | planned | secondary | p95 | 2/8 | −0.344 `[−0.688, +0.077]` | $p = 0.109$ (uncorrected), two-sided |

With fitted CPU times, processor sharing had a lower p95 error than the non-preemptive pool on 7 of 8 topologies, with no clear difference for p50. It had larger errors than calibrated independent stations (`S3_S1`) on all 8 topologies for both metrics.

### Table S30: Closed-Form Baselines for the Standalone Crashes (`[PH]`, `results/crash_baselines/results.json`)

The 15 host crashes of Tables S15, S25 and S27, compared with two baselines computed from the deployment plan. Cells show impact, with the Jaccard similarity to the observed stall set in parentheses.

- **R_infra** is Eq. (3) of the paper. It ignores trigger policies, so it misses every cascade.
- **R_infra + policies** also applies the declared trigger policies. A reactive component falls silent if any (`all_of`) or all (`any_of`) of its input topics are dead; this is repeated until nothing changes. Topics silenced only by such a cascade have no expected deliveries, as in Eq. (1), which keeps demand only for failed publishers.

The second baseline was defined after the results were known.

| Application | Crashed host | Observed impact | Simulator | R_infra | R_infra + policies |
|---|---|---:|---:|---:|---:|
| `independent_dds_pipeline` | `H_sensor` | 0.993 | 0.997 (1.00) | 0.625 (0.33) | 1.000 (1.00) |
| `independent_dds_pipeline` | `H_perception` | 0.498 | 0.498 (1.00) | 0.400 (0.50) | 0.500 (1.00) |
| `independent_dds_pipeline` | `H_planner` | 0.200 | 0.201 (1.00) | 0.200 (1.00) | 0.200 (1.00) |
| `independent_dds_mesh` | `H_lidar` | 0.244 | 0.247 (1.00) | 0.182 (0.33) | 0.250 (1.00) |
| `independent_dds_mesh` | `H_radar` | 0.183 | 0.181 (1.00) | 0.182 (1.00) | 0.182 (1.00) |
| `independent_dds_mesh` | `H_vision` | 0.125 | 0.124 (1.00) | 0.100 (0.50) | 0.125 (1.00) |
| `independent_dds_mesh` | `H_tracker` | 0.580 | 0.592 (1.00) | 0.375 (0.33) | 0.600 (1.00) |
| `independent_dds_mesh` | `H_planner` | 0.222 | 0.222 (1.00) | 0.222 (1.00) | 0.222 (1.00) |
| `independent_dds_mesh` | `H_safety` | 0.112 | 0.111 (1.00) | 0.111 (1.00) | 0.111 (1.00) |
| `independent_mqtt_iot` | `H_broker_ingest` | 0.988 | 0.995 (1.00) | 0.835 (0.00) | 1.000 (1.00) |
| `independent_mqtt_iot` | `H_broker_control` | 0.164 | 0.165 (1.00) | 0.165 (1.00) | 0.165 (1.00) |
| `independent_mqtt_iot` | `H_temp` | 0.261 | 0.262 (1.00) | 0.220 (0.50) | 0.263 (1.00) |
| `independent_mqtt_iot` | `H_motion` | 0.439 | 0.439 (1.00) | 0.440 (1.00) | 0.440 (1.00) |
| `independent_mqtt_iot` | `H_aggregator` | 0.344 | 0.346 (1.00) | 0.262 (0.50) | 0.348 (1.00) |
| `independent_mqtt_iot` | `H_controller` | 0.206 | 0.206 (1.00) | 0.205 (1.00) | 0.205 (1.00) |
| **Median absolute error** | | | **0.0012** | **0.0253** | **0.0012** |
| **Largest absolute error** | | | 0.0124 | 0.3682 | 0.0205 |
| **Exact stall sets** | | | **15/15** | **7/15** | **15/15** |

With the declared policies, the closed-form baseline is about as accurate as the simulator (same median error, slightly larger maximum). Because the policies are shared in the model (Step 1) and the plan-only baseline confirms that no simulation is needed (Step 3), the crash agreement of the standalone applications is shared construction, not fidelity evidence.

*Coverage.* Crash agreement is now compared with a closed-form baseline for Study 1 (Tables S11a, S23), Mosquitto (Table S26b) and the standalone applications (this table). For Study 2, the observed impact of each target was not saved, so the correlation of the baseline with the observations can only be bounded (Table S11b). Of its 247 targets, 172 are on the eight topologies of Study 1; the other 75, on six topologies, have no direct comparison. The single smoke-test runs in Table S7 are not used as evidence.

### Table S31: Service-Time Baseline for Latency (`[PH]`, `results/latency_baselines/results.json`)

This table applies Step 3 of the method to latency: first for C-H1 (DDS), then for C-H2 (MQTT, Table S31b) and the standalone applications (Table S31c). The baseline predicts the p50 and p95 latency of a topic as quantiles of its subscribers' service-time distributions, mixed with equal weights. It has no queueing, no transport and no simulated time. It was defined after the Part V results were known. The baseline, the margin (0.05) and the decision rule were fixed before it was computed. For C-H1, the rule and the result were committed together (`ec1a0d03`), so this order cannot be verified independently.

- **`service_cal`** uses the same fitted service times as `S3_S1`, from the same calibration run.
- **`service_plan`** uses the planned service times, as `S1` does.
- **`cal_run`** uses the latencies observed in the calibration run itself. It shows run-to-run variation and is not a baseline.

Errors follow Part V: the median relative error over topics, then the median over the three evaluation runs. Simulator errors are those of Table S28a.

| Topology | Metric | `S3_S1` | `service_cal` | `S1` | `service_plan` | `cal_run` |
|---|---|---:|---:|---:|---:|---:|
| `conf_dds_robotics` | p50 | 0.326 | 0.355 | 0.428 | 0.475 | 0.017 |
| `conf_dds_avionics` | p50 | 0.247 | 0.317 | 0.371 | 0.435 | 0.015 |
| `conf_dds_telemetry` | p50 | 0.197 | 0.246 | 0.310 | 0.356 | 0.021 |
| `conf_dds_factory` | p50 | 0.128 | 0.201 | 0.204 | 0.283 | 0.013 |
| `atm_brokerless` | p50 | 0.506 | 0.576 | 0.476 | 0.670 | 0.117 |
| `realworld_autoware_ros2_brokerless` | p50 | 0.357 | 0.472 | 0.351 | 0.565 | 0.051 |
| `realworld_edgex_brokerless` | p50 | 0.553 | 0.644 | 0.342 | 0.566 | 0.045 |
| `realworld_homeassistant_brokerless` | p50 | 0.244 | 0.446 | 0.348 | 0.486 | 0.053 |
| `conf_dds_robotics` | p95 | 0.099 | 0.131 | 0.228 | 0.292 | 0.018 |
| `conf_dds_avionics` | p95 | 0.077 | 0.161 | 0.228 | 0.281 | 0.018 |
| `conf_dds_telemetry` | p95 | 0.102 | 0.119 | 0.221 | 0.274 | 0.037 |
| `conf_dds_factory` | p95 | 0.064 | 0.109 | 0.128 | 0.151 | 0.015 |
| `atm_brokerless` | p95 | 0.175 | 0.239 | 0.260 | 0.431 | 0.057 |
| `realworld_autoware_ros2_brokerless` | p95 | 0.136 | 0.171 | 0.377 | 0.519 | 0.053 |
| `realworld_edgex_brokerless` | p95 | 0.379 | 0.421 | 0.517 | 0.428 | 0.140 |
| `realworld_homeassistant_brokerless` | p95 | 0.287 | 0.285 | 0.604 | 0.614 | 0.085 |
| **Median** | p50 | 0.286 | 0.401 | 0.349 | 0.481 | 0.033 |
| **Median** | p95 | 0.119 | 0.166 | 0.244 | 0.360 | 0.045 |
| **Within tolerance** | p50 ≤ 25% | 4/8 | 2/8 | 1/8 | 0/8 | 8/8 |
| **Within tolerance** | p95 ≤ 35% | 7/8 | 7/8 | 5/8 | 4/8 | 8/8 |

Positive HL values favour the simulator. The simulator *adds value* if HL > 0.05 and $p < 0.05$. An advantage of at most 0.05 is *below the margin* and is not counted as added value; it does not prove equivalence. Anything else is *inconclusive*. The $p$-values are one-sided exact Wilcoxon tests without correction for multiple tests.

| Comparison | Metric | Simulator wins | HL and 95% CI | $p$ | Verdict |
|---|---|---:|---|---:|---|
| `S3_S1` vs. `service_cal` | p50 | 8/8 | +0.077 `[+0.049, +0.138]` | 0.0039 | simulator adds value |
| `S3_S1` vs. `service_cal` | p95 | 7/8 | +0.040 `[+0.017, +0.064]` | 0.0078 | advantage below margin; not counted |
| `S1` vs. `service_plan` | p50 | 8/8 | +0.130 `[+0.055, +0.209]` | 0.0039 | simulator adds value |
| `S1` vs. `service_plan` | p95 | 7/8 | +0.053 `[−0.018, +0.118]` | 0.0547 | inconclusive |

#### Table S31b: MQTT, with the broker's service time (C-H2)

The baseline above has no broker, so it is not a fair test on MQTT. (For the record, it was within tolerance on 0/8 topologies for p50 and 1/8 for p95 with fitted service times.) The baselines below add the service time of the broker, without queueing. Each uses the same application and broker times as the simulator version next to it. The rule was committed and pushed (`df9d44d5`) before the results (`5444b1ee`); see [LATENCY_BASELINE_RULE.md](../fidelity/LATENCY_BASELINE_RULE.md). It is still post hoc, because the results of C-H2 were known. Simulator errors are those of Table S28b.

| Topology | Metric | `S2` | `broker_plan` | `S3_abstain` | `broker_abstain` | `S3_transit` | `broker_transit` |
|---|---|---:|---:|---:|---:|---:|---:|
| `conf_mqtt_building` | p50 | 0.321 | 0.514 | 0.310 | 0.510 | 0.385 | 0.553 |
| `conf_mqtt_grid` | p50 | 0.254 | 0.266 | 0.245 | 0.260 | 0.288 | 0.429 |
| `conf_mqtt_warehouse` | p50 | 0.162 | 0.468 | 0.183 | 0.465 | 0.250 | 0.471 |
| `conf_mqtt_clinic` | p50 | 0.120 | 0.356 | 0.103 | 0.337 | 0.312 | 0.454 |
| `realworld_homeassistant` | p50 | 0.449 | 0.502 | 0.416 | 0.492 | 0.314 | 0.485 |
| `realworld_edgex` | p50 | 0.694 | 0.820 | 0.680 | 0.819 | 0.428 | 0.423 |
| `healthcare` | p50 | 0.467 | 0.507 | 0.406 | 0.524 | 0.247 | 0.686 |
| `integration_hub_migration` | p50 | 0.381 | 0.192 | 0.415 | 0.215 | 0.242 | 0.395 |
| `conf_mqtt_building` | p95 | 0.287 | 0.443 | 0.307 | 0.445 | 0.373 | 0.474 |
| `conf_mqtt_grid` | p95 | 0.218 | 0.333 | 0.198 | 0.324 | 0.327 | 0.376 |
| `conf_mqtt_warehouse` | p95 | 0.202 | 0.360 | 0.198 | 0.362 | 0.251 | 0.392 |
| `conf_mqtt_clinic` | p95 | 0.219 | 0.365 | 0.196 | 0.342 | 0.313 | 0.426 |
| `realworld_homeassistant` | p95 | 0.343 | 0.511 | 0.306 | 0.506 | 0.353 | 0.501 |
| `realworld_edgex` | p95 | 0.523 | 0.627 | 0.599 | 0.625 | 0.436 | 0.260 |
| `healthcare` | p95 | 0.269 | 0.323 | 0.268 | 0.316 | 0.210 | 0.393 |
| `integration_hub_migration` | p95 | 0.326 | 0.248 | 0.378 | 0.200 | 0.239 | 0.295 |
| **Median** | p50 | 0.351 | 0.485 | 0.358 | 0.479 | 0.300 | 0.462 |
| **Median** | p95 | 0.278 | 0.363 | 0.287 | 0.352 | 0.320 | 0.393 |
| **Within tolerance** | p50 ≤ 25% | 2/8 | 1/8 | 3/8 | 1/8 | 3/8 | 0/8 |
| **Within tolerance** | p95 ≤ 35% | 7/8 | 3/8 | 6/8 | 4/8 | 5/8 | 2/8 |

| Comparison | Metric | Simulator wins | HL and 95% CI | $p$ | Verdict |
|---|---|---:|---|---:|---|
| `S2` vs. `broker_plan` | p50 | 7/8 | +0.109 `[−0.068, +0.236]` | 0.0391 | simulator adds value |
| **`S2` vs. `broker_plan`** | p95 | 7/8 | +0.121 `[+0.019, +0.159]` | 0.0117 | simulator adds value |
| `S3_abstain` vs. `broker_abstain` | p50 | 7/8 | +0.126 `[−0.041, +0.234]` | 0.0547 | inconclusive |
| `S3_abstain` vs. `broker_abstain` | p95 | 7/8 | +0.102 `[−0.026, +0.169]` | 0.0742 | inconclusive |
| `S3_transit` vs. `broker_transit` | p50 | 7/8 | +0.161 `[+0.074, +0.303]` | 0.0078 | simulator adds value |
| `S3_transit` vs. `broker_transit` | p95 | 7/8 | +0.100 `[−0.038, +0.148]` | 0.0742 | inconclusive |

The comparison in bold was named in advance as the deciding one. By the rule, the p95 agreement of `S2` counts as limited, post hoc evidence of fidelity with added value on the seven topologies within the tolerance (all except `realworld_edgex`). Two findings weaken it. The p95 comparison is inconclusive for both calibrated versions. The baseline engine `S0`, which has no broker stations, has a lower median p95 error than `S2` (0.247 against 0.278; Table S28b), so the result does not support the broker model.

#### Table S31c: Standalone applications (descriptive)

One application gives one value per metric, so no statistical test of added value is possible, and these results are reported descriptively rather than counted under Step 3. The DDS applications use the service-time baseline with fitted times, and the MQTT application uses `broker_transit`. A positive advantage favours the simulator.

| Application | Metric | Simulator error | Baseline error | Advantage | Simulator within tolerance | Margin (0.05) |
|---|---|---:|---:|---:|---|---|
| DDS pipeline (repeat) | p50 | 0.403 | 0.647 | +0.243 | no | above |
| DDS pipeline (repeat) | p95 | 0.153 | 0.197 | +0.045 | yes | below |
| DDS mesh | p50 | 0.468 | 0.643 | +0.175 | no | above |
| DDS mesh | p95 | 0.390 | 0.678 | +0.289 | no | above |
| MQTT building automation | p50 | 0.214 | 0.128 | −0.086 | yes | below |
| MQTT building automation | p95 | 0.238 | 0.417 | +0.179 | yes | above |

The runs of the DDS pipeline had overwritten each other, so its four fault-free runs were repeated on 27 December 2026 with the original settings. The simulator errors of the repeat (p50 0.403, p95 0.153) are somewhat higher than the original ones (0.368 and 0.096; Table S15), which the paper reports in Table 10. The mesh and the MQTT application use their archived runs, and the stored simulator errors were reproduced from them to within 0.001.

### Table S32: Measured Single-Machine Cost of Twin Services and Counterpart Sweeps

| Artefact | Workload | Cost |
|---|---|---|
| Change gate (analysis + checks) | ATM scale family, 29–444 components | 0.01–1.01 s |
| Graph simulators ($I^*$, $I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152) | 0.06–0.45 s |
| Queue-flow simulator ($I_{\mathrm{dyn}}$) | per fault (`atm` / `av`) | 1.5–4.3 s |
| Hybrid verification (in-process / Docker) | `tiny_system` (17); `atm` (39 screened, 8 probed × 3) | 54.2 s; 107.4 min |
| Confirmatory study (DDS + Mosquitto) | C-H1 (32) + C-H2 (32) + C-H3 (60) = 124 runs | 95.3 min (≈ 46 s/run) |
| Fault, standalone and preliminary sweeps | MQTT faults (44); IoT mesh (18); H2.3-rep (28); Study 1 (2,738 observed runs) | 36.4 min; 12.9 min; 34.9 min; ≈ 56 h |

---

## S6. Exact CLI Reproduction Commands

When installed via `pip install -e .`, `saag-simulate` is the console alias for `python3 cli/simulate_graph.py`.

```bash
# Step-by-step counterpart generation, execution, calibration, fidelity & health
S="python3 cli/simulate_graph.py"; OUT=output/testbed/tiny
$S testbed build --input data/scenarios/tiny_system.json --output $OUT --duration 50 --qos-semantics dds
$S testbed run --output $OUT --duration 50 --faults faults.json --mode docker
$S testbed calibrate --output $OUT
$S testbed fidelity --output $OUT --calibrated
$S testbed health --output $OUT --only-unhealthy

# Single-command hybrid two-tiered verification (local smoke run)
$S hybrid-verify --input data/scenarios/tiny_system.json --output output/hybrid/tiny \
    --mode local --duration 20 --warmup 2 --seeds 42,123 --repetitions 1 \
    --top-k 2 --controls 1 --fault-probe crash \
    --fault-probe omission:duration=5,p=0.5 --show-health

# Measured Docker hybrid-verify benchmark on atm (107.4 min for 2 probes)
$S hybrid-verify --input data/scenarios/atm_system.json --output results/hybrid_docker_atm \
    --mode docker --duration 60 --warmup 5 --top-k 5 --disagreements 3 --controls 3 \
    --repetitions 3 --open-loop --qos-semantics dds \
    --fault-probe crash --fault-probe omission:duration=10,p=0.5 --show-health

# Perturbed-counterpart calibration & R7 batch drift evaluation (Docker)
python3 reproduce/calibration_drift_eval.py --mode docker \
    --scenarios tiny_system,atm,realworld_autoware_ros2 --duration 40 --warmup 5 --reps 3

# Study 2 across 14 scenarios — executed with protocol deviations (~18.0 h, commit 0bbe06af)
python3 reproduce/fidelity_study_v2.py --mode docker --duration 60 --warmup 5 --reps 3

# Faithful blinded replication of H2.1 across 13 full-rate scenarios (47.4 min, commit b8143b02, Table S16)
python3 reproduce/h2_1_faithful_replication.py sweep --mode docker
python3 reproduce/h2_1_faithful_replication.py analyze

# Post-hoc revision analyses (Tables S11-S12; no Docker; reads saved study artefacts)
python3 reproduce/edt_revision_analyses.py

# Closed-form baselines for the Study 2, Mosquitto and standalone crashes (Tables S11b, S26b, S30; no Docker)
python3 reproduce/crash_baselines.py

# Repeat the fault-free runs of the standalone DDS pipeline (Table S31c; Docker, about 3 min)
python3 reproduce/independent_dds_latency_repeat.py

# Service-time baselines for latency (Tables S31, S31b, S31c; no Docker; needs the sealed Part V traces from Zenodo
# and the traces of the standalone applications, which their evaluation scripts write to results/)
python3 reproduce/latency_baselines.py --study-dir results/confirmatory_study_v1_20261214

# Post-Study-2 follow-up Docker evaluations (Tables S13-S15)
python3 reproduce/partition_rediscovery_eval.py --mode docker
python3 reproduce/drift_calibrated_eval.py --mode docker
python3 reproduce/independent_dds_eval.py

# Fidelity control experiments & protocol-invariance audits (Tables S14, S16-S21)
python3 reproduce/fidelity_controls_and_audits.py code-diff-audit
python3 reproduce/fidelity_controls_and_audits.py h21-exclusion
python3 reproduce/fidelity_controls_and_audits.py drift-audit --mode docker
python3 reproduce/fidelity_controls_and_audits.py pinned-cores --mode docker
python3 reproduce/fidelity_controls_and_audits.py middleware-only --mode docker

# Five-arm H2.1-rep causal ablation & Docker CPU-bound contention control (Table S21)
python3 reproduce/h2_1_ablation_and_cpu_control.py all --mode docker

# Calibrated tolerance disclosure, scenario-level CIs & drift sensitivity curve (Tables S14b, S19)
python3 reproduce/drift_sensitivity_and_cis.py all --mode docker

# Faithful blinded replication of H2.3 across 14 topologies (34.9 min, Table S20)
python3 reproduce/h2_3_faithful_replication.py sweep --mode docker
python3 reproduce/h2_3_faithful_replication.py analyze

# Follow-up analyses: H2.1 regression diagnosis, C1-vs-observed, baseline-relative drift, brokerless DDS & 6-topo drift (Tables S22-S24)
python3 reproduce/sosym_r2_analyses.py zero-docker
python3 reproduce/sosym_r2_analyses.py brokerless-dds-control --mode docker
python3 reproduce/sosym_r2_analyses.py drift-dose-high-tol --mode docker

# Standalone 7-container non-linear branching/fan-in Cyclone DDS mesh (Table S25)
python3 reproduce/independent_dds_mesh_eval.py

# Native MQTT 5.0 / Eclipse Mosquitto M2S back-end evaluation (Table S26)
python3 reproduce/mqtt_backend_eval.py --duration 35 --warmup 5 --ss-reps 3 --fault-reps 2

# Standalone 7-container native eclipse-mosquitto:2.0 IoT mesh (Table S27)
python3 reproduce/independent_mqtt_iot_eval.py --duration 35 --warmup 5

# Final 124-run cross-middleware confirmatory study Part V: C-H1, C-H2, C-H3 (95.3 min, Table S28)
python3 reproduce/confirmatory_study_part5.py sweep --mode docker
python3 reproduce/confirmatory_study_part5.py analyze

# Exploratory 160-run Part VI follow-up study: PS CPU, MQTT Strata A/B, multi-regime drift (Table S5b)
python3 reproduce/confirmatory_study.py sweep --mode docker
python3 reproduce/confirmatory_study.py analyze
```
