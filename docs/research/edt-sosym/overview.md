# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems

**Working Title:** *Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Container Counterpart*  
**Authors:** Ibrahim Onuralp Yigit, Feza Buzluca  
**Target Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins* (EDTConf journal-first track; Theme Section Paper)  
**Manuscript & Artefacts:** 28 pages (11pt Times New Roman, 1.5 spacing, PDF 1.5; 8 sections, 5 vector figures, 8 tables, 46 numbered references) — [manuscript.pdf](latex/manuscript.pdf) | [SUPPLEMENT.md](SUPPLEMENT.md) (Online Resource 1, Tables S1–S18) | [Study 1 Results](../fidelity/RESULTS.md) | [Study 2 Results](../fidelity/RESULTS_V2.md) | [Faithful H2.1 Results](../fidelity/RESULTS_H2_1.md) | [Post-Hoc Analyses](../fidelity/REVISION_ANALYSES.md)

---

## 1. Abstract

Distributed publish–subscribe systems, such as those built on the Data Distribution Service (DDS), fail through cascades and outages visible only in deployment. We present a model-driven method for a pre-deployment architectural digital twin prototype built around one typed graph metamodel with enforced structural typing. One model yields a structural view for four failure simulators, a dependency view derived by seven formalised rules, and, via a model-to-system generator, an executable Docker and Cyclone DDS counterpart. A system-to-model calibrator maps a shared trace schema back to a discrete-event queue-flow simulator and abstains on unidentifiable parameters. Because the counterpart shares the model, we classify each behaviour as independent or shared and count only independent agreement as fidelity evidence. On 14 single-machine topologies, a faithful blinded, randomised, validity-checked replication across the 13 full-rate topologies confirmed that host-contention modelling lowered median-latency error on 11 of 13 (0.36 to 0.23; 4 stayed above the 25% tolerance), whereas Study 2's broader suite ran with protocol deviations. Across seven topologies, 10-second partitions exposed two unmodelled Cyclone DDS mechanisms—rediscovery lag (0.21–4.39 s) and reliable writer retransmission—only partially closed by a scalar delay. Infrastructure crash agreement matches a closed-form reference, showing consistency rather than fidelity. Calibration cut delivery error under shifts on all 14 topologies, and noise-calibrated tolerances reduced held-out drift false positives to 0% (0/28) at 100% recall (24/24). Against an independent four-container DDS pipeline, calibration cut p95 latency error to 0.19 and ranked crashes accurately while exposing a reactive-cascade gap and a 2.9 s lag.

---

## 2. Three Separated Classes of Empirical Evidence

A central methodological contribution of this paper is separating empirical results into three distinct classes rather than pooling them as "fidelity":

1. **Independent / partially independent middleware & runtime evidence (`[S2]`, `[S2-rep]`, `[F]`):**
   - *Steady-state p50 latency (`[S2]` H2.1, `[S2-rep]` H2.1-rep, `[F]` controls, Fig. 4 — partially independent):* Study 2's deviated execution lowered p50 latency error on 11/13 full-rate topologies (`0.376 → 0.258`, HL `+0.135`, 7/13 > 25%). A **faithful blinded, randomised, validity-checked, trace-archived replication (`H2.1-rep`, commit `b8143b02`, bit-exact S0/S2 code invariance vs. `0bbe06af` in Table S17, 39/39 valid runs, 0 reruns)** confirmed the outcome (**Decision: Better**, **11/13** wins, 5-seed median `0.358 → 0.226`, HL `+0.150` `[+0.071, +0.228]`, $p = 0.00122$), yet **4 of 13 stay above the declared 25% p50 tolerance**; excluding the 3 topologies with Peak CPU p95 $> 80\%$ yields **8/10** wins (`0.379 → 0.237`, HL `+0.141`, $p = 0.00684$); dedicated P-core pinning confirms intra-container GIL load and 3/3 S2 wins, and a near-zero service-time control isolates the unmodelled DDS/OS latency floor at `0.65–3.36 ms` (Table S18). On p95 latency, S0 attained 35% on 11/13 (10/10 unsaturated) and S2 on **13/13** (`0.291 → 0.241`).
   - *Multi-scenario partition rediscovery & closed-loop update (`[F]` Table S13):* Across 7 Docker topologies (including `atm_two_tier` switch `SW0` exercising Rule 7 and `NetworkDevice` gating), 10 s partitions exposed **two** competing Cyclone DDS mechanisms omitted by $I_{\mathrm{dyn}}$: multi-second peer rediscovery lag (`0.21–4.39 s` median, pushing effective outage to `11.78–12.73 s` on `edgex`/`autoware_ros2`) and RTPS reliable writer-cache retransmission on heal (shortening effective outage below 10 s on `atm`, `atm_two_tier`, `homeassistant`, `tiny_system`, and `healthcare`). A calibrated scalar $\hat\tau = 0.59\text{ s}$ (fitted strictly on `tiny_system` + `atm`) improves overall $I_{\mathrm{dyn}}$ error on 3/5 held-out topologies and cross-loss error on 2/5, confirming both mechanisms must be modelled jointly.
   - *Independent non-stub Cyclone DDS pipeline (`[F]` Table S15):* On a standalone 4-container robotics pipeline with real IDL structs, SHA-256 CPU work, event-driven callbacks, and zero `saag` imports, S2M calibration recovered all 4 topic rates exactly, cut p50 error `15.30 → 0.50` and p95 error `26.82 → 0.186` (within 35% tolerance), and ranked host crashes identically ($\rho = 1.000$, median stall $J = 1.000$) while exposing a reactive-cascade gap on `H_perception` ($J = 0.50$) and a `2.91 s` partition lag (`2.72 s → 2.12 s` outage error with E1's out-of-sample $\hat\tau$).
   - *Grey failure (`[S2]` H2.4):* Probabilistic omission ($p = 0.5$) was not distinguishable from an unscaled crash reference (HL `+0.0003`, n.s.).
2. **Consistency of shared construction (`[P]`, `[S1]`, `[S2]`, `[PH]`):**
   - 125 CI checks (Table S6) enforce import-time WF1 edge typing and WF2 identity across 49 committed scenario/network JSON files (40,164 structural edges), 7-rule derivation parity, substrate separation, M2S P1–P4, `hybrid-verify`, rediscovery lag, calibrated drift, H2.1 replication blinding/freeze/validity contracts, and fidelity-control statistical/pinning guards.
   - Study 1 H1 was inconclusive (arms and closed-form reference R at the noise ceiling ~0.92 vs. 0.93).
   - Study 2 H2.2a/b infrastructure crashes ($\rho = 0.979$, $J = 1.000$ on 14/14) are matched by a closed-form structural reference $R_{\mathrm{infra}}$ on Study 1 ($\rho$ `0.993 vs. 0.984`, $J$ `1.000 vs. 0.939`, 42/42 brokers stalling none; Fig. 5, Table S11) and on Study 2's simulated side, showing shared-construction consistency rather than independent fidelity.
3. **Parameter recovery & held-out drift detection (`[P]`, `[S2]`, `[PH]`, `[F]`):**
   - Under $+50\% / -35\%$ rate shifts and $2\times$ busiest-host service times, calibration (`S2 → S3`) reduces delivery error on **14/14** Study 2 topologies (deviated execution, median `0.082 → 0.018`, HL `+0.096`) and 77%–96% on 3 Docker counterparts with monotonic 3-window EMA convergence.
   - Drift detection fails at the declared latency tolerances (FP = 100%). Noise-calibrated tolerances (`calibrate_tolerances`, $1.25 \times q_{0.85}$ over pooled per-entity baseline errors across 3 runs) reduce held-out FP to **0% (0/28; Clopper–Pearson 95% CI `[0.0%, 12.3%]`)**—0/16 on held-out Study 1 baselines and 0/12 on fresh Docker baselines—at **100% recall (24/24; 95% CI `[85.8%, 100.0%]`)** across 8 re-executed & archived H2.3 Docker runs `[F]` (8/8), fresh Docker rate+service shifts (8/8), and latency-only $3\times$ slowdowns with zero rate shift (8/8; Table S14).

---

## 3. Architecture, Figures & Core Tables

![Figure 1: Artefacts and transformations of the architectural digital twin prototype](figures/fig1_architecture.png)

**Figure 1 (§3):** *Artefacts and transformations of the architectural digital twin prototype, separating the generated counterpart lane from the virtual side.*

![Figure 2: Abstract syntax of the architecture metamodel](figures/fig2_metamodel.png)

**Figure 2 (§3.2):** *Abstract syntax class diagram of the typed graph metamodel (WF1 and WF2 enforced at import).*

![Figure 3: The model-to-system transformation pipeline](figures/fig3_m2s.png)

**Figure 3 (§4.1):** *Three-stage M2S transformation and correctness properties P1–P4.*

![Figure 4: Per-topology p50 latency error S0 vs S2](figures/fig4_latency.png)

**Figure 4 (§6.3):** *Per-topology steady-state p50 latency error (S0 to S2) against the 25% tolerance.*

![Figure 5: Infrastructure crash comparison against closed-form reference](figures/fig5_infra.png)

**Figure 5 (§6.3):** *S2 vs. closed-form structural reference $R_{\mathrm{infra}}$ on Study 1's eight scenarios.*

### Maturity Ladder (Table 3, §3.3)

| Level | Model $\to$ Counterpart | Counterpart $\to$ Model | Status |
|---|---|---|---|
| **Digital model** | Model authored/generated; analysis and simulation run on it | None | built |
| **Generated counterpart (DTP)** | Model compiled automatically into Docker + DDS deployment and chaos plan (§4.1) | None | built |
| **Digital shadow (batch, emulated counterpart)** | As above | Automated trace calibration, fidelity reports, and noise-calibrated batch drift detection evaluated on held-out runs (§§4.2–6.2); declared latency tolerances fail without baseline noise calibration | built |
| **Digital twin (deployed instance)** | Engineer-approved decisions pushed to deployed system | Continuous ingestion; topology-drift diffing and repair proposals (§7.2) | designed |

### Registered Hypotheses & Outcomes (Table 7, §6.3)

| Hypothesis | Wins | Effect: HL [95% CI] | Decision | Evidence Type |
|---|---:|---|---|---|
| H1: S2 vs. S0, publisher ranking `[S1]` | 6/8 | $+0.014$ $[-0.002, +0.094]$ | inconclusive | shared construction |
| H2.1: p50 latency error S0 $-$ S2 `[S2]` | 11/13 | $+0.135$ $[+0.071, +0.225]$ | favourable (deviated execution)\* | partially independent |
| **H2.1-rep**: p50 latency error S0 $-$ S2 `[S2-rep]` | 11/13 | $+0.150$ $[+0.071, +0.228]$ | **better** | partially independent |
| H2.2a: infrastructure $\rho - 0.85$ `[S2]` | 14/14 | $+0.124$ $[+0.108, +0.139]$ | favourable (deviated execution)\* | consistency |
| H2.2b: infrastructure $J - 0.85$ `[S2]` | 14/14 | $+0.150$ $[+0.150, +0.150]$ | favourable (deviated execution)\* | consistency |
| H2.3: delivery error S2 $-$ S3, perturbed `[S2]` | 14/14 | $+0.096$ $[+0.034, +0.182]$ | favourable (deviated execution)\* | parameter recovery |
| H2.4: omission error vs. crash ref `[S2]` | – | $+0.0003$ $[-0.0006, +0.0021]$ | not significant | independent |

*\*Study 2 was executed with protocol deviations (Table 6); H2.1-rep re-executes H2.1 under all registered safeguards (commit `b8143b02`, 39/39 valid archived runs, 0 reruns).*

### Cost Ladder (Table 8, §6.4)

| Artefact | Workload | Cost |
|---|---|---|
| Change gate (analysis + checks) | ATM scale family, 29–444 components | 0.01–1.01 s |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` / `av` | 0.06–0.45 s |
| Queue-flow simulator ($I_{\mathrm{dyn}}$) | Per fault (`atm`/`av`); 5-seed whole corpus | 1.5–4.3 s (12.7 CPU-h) |
| Hybrid verification (in process) | `tiny_system`: baseline + 17 screened $\times$ 2 seeds + 2 probes | 54.2 s |
| Hybrid verification (Docker + DDS) | `atm`: baseline + 39 screened $\times$ 3 seeds + 8 targets $\times$ 3 reps $\times$ 2 probes | 107.4 min |
| Counterpart (Docker + DDS) | Single run; H2.1-rep (39 runs) `[S2-rep]`; Study 2 (853 runs) `[S2]`; Study 1 (2,738 runs) `[S1]` | $\approx 71$ s; 47.4 min; 17.95 h; $\approx 56$ h |

---

*Full metamodel syntax, QoS/chaos mappings, claim table, 125 CI checks, Study 1–2 matrices, post-hoc analyses, E1–E3 follow-ups, faithful H2.1 replication, code-invariance audit, and CPU/middleware controls (Tables S1–S18) with reproduction commands are in [SUPPLEMENT.md](SUPPLEMENT.md).*
