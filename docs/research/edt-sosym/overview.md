# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems

> **Revision status (2026-11-30).** The manuscript was revised in response to [PEER_REVIEW.md](PEER_REVIEW.md); see [RESPONSE_TO_REVIEWERS.md](RESPONSE_TO_REVIEWERS.md). It is now framed as a pre-deployment *digital twin prototype*. The five `realworld_*` topologies are described as hand-curated, OSS-inspired models. A post-hoc structural reference matches the infrastructure-crash results, so Study 2's H2.2 is reported as consistency of shared construction and H2.3 as a parameter-recovery round trip, not as fidelity evidence. Study 2's protocol deviations (no blinding or validity checks in the runner, budget overrun, unexecuted descriptive analyses) are disclosed. Latency error stays above the 25% p50 tolerance on 7 of 13 topologies. Where text below conflicts with this, the revised [manuscript](latex/manuscript.pdf) (23 pages, 5 figures, 8 tables, 46 references, Online Resource 1 Tables S1–S12) governs.

**Working Title:** *Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Container Counterpart*  
**Authors:** Ibrahim Onuralp Yigit, Feza Buzluca  
**Target Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins* (EDTConf journal-first track; Theme Section Paper)  
**Manuscript & Artefacts:** 20 pages (11pt Times New Roman, 1.5 spacing, PDF 1.5; 8 sections, 2 figures, 6 core tables, 42 references) — [manuscript.pdf](latex/manuscript.pdf) | [SUPPLEMENT.md](SUPPLEMENT.md) (Tables S1–S10) | [Study 1 Results](../fidelity/RESULTS.md) | [Study 2 Results](../fidelity/RESULTS_V2.md)

---

## 1. Abstract

**Context.** Distributed publish–subscribe systems (DDS, ROS 2, Kafka) fail via cascades, broker or host outages and partitions that only show up in the full deployment. Architectural digital twins can answer 'what-if' questions before deployment and validate models against observed behaviour. Yet they are still built ad hoc, with very little formalised transformation or measured fidelity.

**Objective.** We present a model-driven engineering approach to architectural digital twins based on a single typed multi-view graph metamodel. One model instance produces all the artefacts: derived analysis views ($G_{\mathrm{an}}$), structural simulator inputs ($G_{\mathrm{struct}}$) for four failure simulators, and the executable Docker + Cyclone DDS counterpart. Calibration and fidelity comparison apply to the discrete-event queue-flow simulator ($I_{\mathrm{dyn}}$). The implemented system achieves a *batch digital shadow*, with fidelity claims confined to middleware, timing and transport behaviour under declared application behaviour.

**Method.** We contribute four modelling building blocks: (1) enforced separation of structural and analysis views, verified by 103 CI invariants; (2) an exogenous model-to-system (M2S) transformation that produces a Docker + Cyclone DDS deployment with trace links and a common fault vocabulary; (3) a system-to-model (S2M) calibrator over a shared OpenTelemetry-shaped trace schema with explicit identifiability constraints; and (4) an independence-bounded validation method run in two frozen pre-registered studies.

**Results.** Calibration on the 74-component ATM scenario recovers topic rates to within 3%, service times to within 1% and observable trigger policies to 100% accuracy, while disclosing the unidentifiable parameters (staleness window; periodic burstiness). Under rate and service-time perturbations on three Docker counterparts, batch calibration reduces delivery error by 77–96% and latency error by 10–63% with monotonic EMA convergence. A partition test exposes a $\approx 6$ s Cyclone DDS peer-rediscovery delay absent from $I_{\mathrm{dyn}}$. In Study 1 ($n = 8$, 2,738 runs), open-loop publisher ranking is *inconclusive* (HL $+0.014$, CI $[-0.002, 0.094]$) because all arms and a closed-form reference saturate at the noise ceiling ($\rho \approx 0.92$ vs. $0.93$). In Study 2 ($n = 14$, including five hand-curated OSS-inspired topologies), targeting independent dimensions confirmatorily improves steady-state p50 latency ($n = 13$, $p = 0.00061$, median $0.376 \to 0.258$), reproduces broker/host crash rankings ($\rho = 0.979$) and stall sets ($J = 1.000$ on 14/14, Holm $p = 0.00049$), and validates perturbed S2M calibration (14/14 improved, Holm $p = 0.00049$). At the same time, grey-failure omission error is non-significant ($p = 0.542$).

**Conclusion.** Architectural digital twins can be constructed as auditable bidirectional transformations around one metamodel with fidelity treated as a measured and bounded property. Continuous ingestion, topology-drift repair and actuation are designed for future live-twin operation.

---

## 2. Research Highlights

- **One graph metamodel drives all twin artefacts:** A single typed graph generates separated structural ($G_{\mathrm{struct}}$) and derived analysis ($G_{\mathrm{an}}$) views, four failure simulators, and a runnable Docker + Cyclone DDS counterpart, guarded by 103 automated CI invariants.
- **Honest maturity & claim boundaries:** Positioned transparently on Kritzinger et al.'s ladder as a *digital model*, *generated counterpart*, and *batch digital shadow*, with an explicit independence analysis separating genuine middleware/timing evidence from agreement guaranteed by construction.
- **Identifiable S2M calibration & evaluated batch drift:** Recovers rates ($\le 3\%$), service times ($\le 1\%$, eliminating a 45% survivor bias), and observable trigger policies (100%), while cutting perturbed Docker delivery error by **77–96%** with monotonic 3-window EMA convergence—and explicitly disclosing unidentifiable parameters.
- **Real middleware gap exposed:** A 10 s switch-crash partition reveals a **$\approx 6$ s Cyclone DDS post-partition peer-rediscovery delay** absent from the simulator, demonstrating why an executable middleware counterpart is essential.
- **Two complementary frozen pre-registered studies:** Study 1 ($n = 8$, 2,738 runs) honestly shows open-loop publisher ranking saturates at the noise ceiling alongside a closed-form reference; Study 2 ($n = 14$, including 5 OSS-inspired architectures) confirmatorily establishes significant wins on steady-state p50 latency ($p = 0.00061$), broker/host crash rankings ($\rho = 0.979$), exact stall sets ($J = 1.000$ on 14/14), and perturbed calibration (14/14 improved, Holm $p = 0.00049$).
- **CI/CD-ready five-order-of-magnitude cost ladder:** Ranges from sub-second graph gating (`0.01–1.01 s`, per commit) and queue-flow screening (`1.5–4.3 s/fault`) to measured Docker `hybrid-verify` (`107.4 min` for two probes on 8-container `atm`, $\rho = 1.000$ on primary `crash` targets) and periodic full-corpus sweeps (`18.0–56 h`).

### Why an Emulated Middleware Counterpart (Not a Physical Production System—and Not Just Simulation)?
A natural reviewer question is why the twin is validated against a generated container testbed rather than a physical production system. Our defense rests on three pillars (§1, §4.1, §5.2):
1. **Real-middleware emulation $\neq$ discrete-event simulation:** The counterpart is *not* a second simulator. It runs real OMG Cyclone DDS (11.0.1) processes inside Docker containers over real Linux kernel networking (`tc` packet drops), real OS scheduling, real elapsed time, and real `docker kill`/`pause` actions—only the application business logic is stubbed.
2. **Pre-deployment & destructive-testing necessity:** In safety-critical publish–subscribe domains (ATM, autonomous vehicles), the physical system either does not exist yet during architectural design or cannot safely endure ~3,600 controlled destructive crash and partition runs across 14 topologies.
3. **Non-circularity & empirical falsifiability:** Table 4 explicitly separates independent runtime evidence from shared-plan construction (paired with the Pre-Registered Claim Table S5), bounding every claim strictly to *middleware, timing, and transport behaviour under declared application behaviour*. Moreover, the counterpart actively *falsified* the simulator—exposing the $\approx 6$ s DDS post-partition rediscovery delay, baseline latency drift, Study 1's noise-ceiling tie with closed-form $R$, and Study 2's non-significant H2.4—which a circular reference could never do.

---

## 3. Core Contributions, Requirements & Maturity Positioning

- **C1 — Single Metamodel with Enforced View Separation (§3):** One typed graph yields a structural view ($G_{\mathrm{struct}}$, consumed by simulators $I^*, I_{\mathrm{comp}}, I_{\mathrm{dyn}}, I_M$) and a derived dependency view ($G_{\mathrm{an}}$, 7 rules, consumed by analysis), kept consistent by 103 CI invariants.
- **C2 — Model-to-System (M2S) Transformation & Unified Fault Vocabulary (§4.1):** Compiles the model once into `deployment.json` and a pinned Docker + Cyclone DDS (11.0.1) deployment (emulating brokers via ingress/egress relays and replicas via 1 s lease failover), driven by one `FaultSpec` list that explicitly reports unsupported faults.
- **C3 — System-to-Model (S2M) Calibration & Identifiability Analysis (§4.2):** Maps a shared OpenTelemetry-shaped JSONL trace schema into calibrated $I_{\mathrm{dyn}}$ profiles (including rolling EMA updates) while separating recoverable parameters from non-identifiable ones.
- **C4 — Bounded, Pre-Registered Fidelity Assessment (§5):** Evaluates steady state, fault response, and DDS status for $I_{\mathrm{dyn}}$ backed by an independence analysis, machine-readable report caveats, and two frozen pre-registered studies (`9f84aad9` and `0bbe06af`).

### Requirements Condensed from a 112-Requirement Industrial ATM Baseline (§3.1)

| ID | Requirement | Where | Status |
|---|---|---|---|
| **R1** | **Single source of truth.** Every twin artefact (analysis view, simulator input, counterpart) derives from one model instance via defined transformations. | §3.2, §4.1 | built |
| **R2** | **Semantic consistency.** All consumers of dependency semantics apply identical rules, verified mechanically. | §6.1 | built |
| **R3** | **Substrate separation.** Simulators read structural relations only, never derived analysis edges, avoiding tautological scoring. | §3.2 | built |
| **R4** | **Executable counterpart.** When the real system is unavailable, the model compiles into a runnable middleware deployment under the same faults. | §4.1 | built |
| **R5** | **Calibration from telemetry.** Pre-deployment parameter guesses are re-estimated from traces, explicitly reporting non-identifiable parameters. | §4.2 | built (batch) |
| **R6** | **Measured fidelity.** Twin-to-counterpart agreement is measured against declared tolerances and reported without gating builds. | §5 | built; studies run |
| **R7** | **Drift detection.** Model–system divergence triggers re-calibration or engineer-reviewed model repair. | §7.2 | partly built\* |

*\*Batch parameter/behavioural drift detection, EMA re-calibration, and residual feedback are evaluated on perturbed Docker counterparts (§6.2); topology drift is designed.*

### Table 2: Maturity of the Architectural Twin on Kritzinger et al.'s Ladder (§3.3)

| Level | Model $\to$ Counterpart | Counterpart $\to$ Model | Status |
|---|---|---|---|
| **Digital model** | Model authored/extracted; analysis and simulation run on it. | None. | built |
| **Generated counterpart** | Model compiled automatically into Docker + DDS deployment and chaos plan (§4.1). | None. | built |
| **Digital shadow (batch)** | As above. | Automated trace calibration and fidelity reports (§§4.2–5) via standalone or `hybrid-verify` runs; batch drift detection, EMA re-calibration and residual feedback evaluated on perturbed Docker counterparts (§6.2). Invoked per run by an engineer. | built |
| **Digital twin** | Engineer-approved decisions pushed to deployed system. | Continuous ingestion; topology-drift graph diffing and repair proposals (§7.2). | designed |

---

## 4. Architecture & Pipeline Figures

![Figure 1: Artefacts and transformations of the architectural digital twin](figures/fig1_architecture.png)

**Figure 1 (§3):** *Artefacts and transformations of the architectural digital twin. Blue: single model instance. Orange: executable counterpart playing the physical role. Green: engineering services, including closed-batch hybrid verification. Calibration and fidelity comparison apply to $I_{\mathrm{dyn}}$; one fault vocabulary drives both simulation and the counterpart.*

![Figure 2: The model-to-system transformation pipeline](figures/fig3_m2s.png)

**Figure 2 (§4.1):** *The model-to-system transformation. All runtime semantics are resolved once into `deployment.json`; the chaos plan compiles from the same fault specifications consumed by the simulators.*

---

## 5. Core Methodological & Evaluation Tables

### Table 3: Calibration Parameter Recovery & Identifiability (`[P]`, §4.2)

| Parameter | Recovered? | Evidence |
|---|---|---|
| *(a) ATM scenario (74 components)* | | |
| Topic rates | Yes | Median relative error 3% (outage-robust on fault traces) |
| App service mean & CV | Yes | Median relative error 1%; all 30 apps within $\le 3.6$ SE |
| Trigger policy | Yes, if observable | 16–17 of 17 apps with inputs/outputs answered, 100% correct across true staleness windows of 2, 3 or 6 periods |
| Staleness window | **No** | No estimator; not determined by trace |
| Workload burstiness | **No, if periodic** | Periodic declared workload leaves burst ratio unobservable |
| *(b) Unit round trips (2–5 apps, 1 seed)* | | |
| Broker service mean & CV | Yes | From `forward` events of simulator and testbed relays |
| `k_of_n:K` trigger policy | Yes | $K = 2$ identified on 3-input app from partial-outage ramp |
| Workload burstiness (MMPP) | Yes, if bursty | Burst ratio 4.0 recovered in 1.5–6.0; burst fraction 0.1 in 0.02–0.35; zero false positives on periodic/Poisson traces |

### Table 4: Independence Analysis of the Generated Counterpart (§5.2)

| Counterpart Part | Independent? | Consequence |
|---|---|---|
| DDS delivery, discovery & liveliness; OS scheduling; real elapsed time; container kills & network partitions | **Yes** | What fidelity results can speak to |
| Topic rates, mean service times, queue bounds, failover rule, placement | No (same plan) | Agreement is not evidence |
| Trigger policies (reactive behaviour) | No (shared function) | Reactive simulator vs. reactive counterpart is circular |
| Late-sample handling | No (configured rule) | Engine late-drop mode is never treated as truth |
| Application logic | No (stubs) | No result covers real application behaviour |

### Table 5: Pre-Registered Fidelity Study Results — Study 1 (`[S1]`) & Study 2 (`[S2]`) (§6.3)

| Quantity | Statistic | Value | Decision |
|---|---|---|---|
| *Study 1 `[S1]` (commit `9f84aad9`, $n = 8$, O-open publishers)* | | | |
| **H1:** S2 vs. S0 (publishers) | HL [95% CI]; rank-biserial; $p_{\mathrm{sup}}$; $p_{\mathrm{TOST}}$ | $+0.014$ $[-0.002, 0.094]$; 0.56; 0.098; 0.098\* | **inconclusive** |
| **H2–H5** (secondary, Holm) | H2 S0 vs. 0.70 ($0.016$); H3 S2 vs. R ($0.84$); H4 S0 vs. R ($0.078$); H5 cal ($0.50$) | All arms & R at ceiling ($\rho \approx 0.91\text{--}0.93$ vs. $C_s = 0.93$) | all n.s. (Holm) |
| Instrument check (arm N) | Median $\rho_s(\mathrm{N})$ | 0.001 | within $\pm 0.10$ |
| *Study 2 `[S2]` (commit `0bbe06af`, $n = 13\text{--}14$, independent rows)* | | | |
| **H2.1:** p50 latency S0 $-$ S2 | $n = 13$ ($\kappa = 1$); HL [CI]; 1-sided $p$ | $+0.135$ $[+0.071, +0.225]$; $p = 0.00061$ | **better** |
| **H2.2a:** Infra $\rho - 0.85$ | $n = 14$; median $\rho$ (range); Holm $p$ | $0.979$ ($0.916\text{--}1.000$); $p_{\mathrm{H}} = 0.00049$ | **significant** |
| **H2.2b:** Infra stall $J - 0.85$ | $n = 14$; median $J$; Holm $p$ | $1.000$ (all 14/14); $p_{\mathrm{H}} = 0.00049$ | **significant** |
| **H2.3:** Perturbed cal S2 $-$ S3 | $n = 14$; HL [CI]; Holm $p$ | $+0.096$ $[+0.034, +0.182]$; $p_{\mathrm{H}} = 0.00049$ | **significant** |
| **H2.4:** Omission vs. crash ref | $n = 14$; HL [CI]; raw $p$ | $+0.0003$ $[-0.0006, +0.0021]$; $p = 0.542$ | n.s. (Holm) |

*\*Both $p$-values equal 25/256; a tie-aware permutation test gives $p_{\mathrm{sup}} = 0.078$ (same decision).*

### Table 6: Five-Order-of-Magnitude Cost Ladder (`[P]` / `[S1]` / `[S2]`, §6.4)

| Artefact | Workload | Cost |
|---|---|---|
| Change gate (analysis + checks) | ATM scale family, 29 / 74 / 148 / 296 / 444 components | 0.01–1.01 s |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152) | 0.06–0.45 s |
| Queue-flow simulator ($I_{\mathrm{dyn}}$) | Per fault (`atm`/`av`); 5-seed whole corpus | 1.5–4.3 s (12.7 CPU-h) |
| Hybrid verification (in-process) | `tiny_system`: baseline + 17 Tier-1 $\times$ 2 seeds + 2 probes | 54.2 s |
| Hybrid verification (Docker + DDS) | `atm`: baseline + 39 Tier-1 $\times$ 3 seeds + 8 targets $\times$ 3 reps $\times$ 2 probes | 107.4 min ($\approx 48\text{--}54$ min/probe) |
| Counterpart (Docker + DDS) | Single run; Study 2 (14 scenarios, $\approx 853$ runs) `[S2]`; Study 1 (8 scenarios, 2,738 runs) `[S1]` | $\approx 71$ s; $\approx 18.0$ h; $\approx 56$ h |

---

*Detailed metamodel abstract syntax (Table S1), M2S QoS/chaos mappings (Tables S2–S3), steady-state tolerances & pre-registered claim table (Tables S4–S5), 103 CI invariants (Table S6), `tiny_system` smoke test (Table S7), perturbed-counterpart EMA drift table (Table S8), full per-scenario matrices for Study 1 and Study 2 (Tables S9–S10), and exact CLI commands are hosted in [SUPPLEMENT.md](SUPPLEMENT.md).*
