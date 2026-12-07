# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems

**Full Title:** *Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Container Counterpart*

- **Authors:** Ibrahim Onuralp Yigit, Feza Buzluca
- **Target Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins* (EDTConf journal-first track)
- **Framework:** [Software-as-a-Graph (SaG)](../../../README.md): Study 1 protocol freeze commit `9f84aad9` (tag `fidelity-study-arms-code`); Study 2 protocol freeze commit `0bbe06af` (executed with protocol deviations); faithful H2.1 replication freeze commit `b8143b02`; post-Study-2 follow-ups E1–E3 on `main`.
- **Status:** Revised & tightened SoSyM manuscript ([latex/manuscript.pdf](latex/manuscript.pdf), 21 pages, 11pt Times New Roman, 1.5 line spacing, PDF 1.5; 8 sections, 5 vector figures, 8 tables, 46 numbered references + Online Resource 1 [SUPPLEMENT.md](SUPPLEMENT.md) Tables S1–S18). All companion docs (`README.md`, `overview.md`, `outline.md`, `presentation.md`, `cover_letter.md`) are synchronized with the revised manuscript.

---

## Executive Summary

Distributed systems built on publish–subscribe middleware (such as OMG DDS, ROS 2, Kafka, and MQTT) decouple producers from consumers in space, time, and synchronisation. Because full staging environments cannot be held for every software change, engineering teams need an executable digital twin *prototype* (DTP) of the *architecture* before deployment.

This paper presents a **model-driven round-trip engineering method** around **one typed graph metamodel** with enforced import-time well-formedness (WF1 edge typing and WF2 identity). From a single model instance, the method generates:
1. a **derived dependency view** ($G_{\mathrm{an}}$, 7 formalised rules) for static analysis and change gating;
2. a **structural view** ($G_{\mathrm{struct}}$) feeding four failure simulators; and
3. via a model-to-system (M2S) generator, an **executable container-based counterpart** (Docker + Cyclone DDS 11.0.1) that plays the physical role before deployment.

A system-to-model (S2M) calibrator maps a shared **OpenTelemetry-shaped trace schema** back to the parameters of the discrete-event queue-flow simulator ($I_{\mathrm{dyn}}$), abstaining on unidentifiable parameters. On Kritzinger et al.’s ladder, the built prototype reaches a **batch digital-shadow level** against its generated counterpart (and is additionally validated on one independently written four-container Cyclone DDS pipeline); a live digital twin of a deployed instance (continuous ingestion, topology-drift repair, and actuation) is designed only.

---

## Key Contributions

1. **One Metamodel, Two Enforced Views (C1):** Enforces WF1 edge typing and WF2 identity at import across all 49 committed scenario/network JSON files (40,164 structural edges), separates raw structural relations ($G_{\mathrm{struct}}$) from derived `depends_on` edges ($G_{\mathrm{an}}$, 7 formalised graph-pattern rules), and checks parity via 125 CI tests.
2. **Model-to-System Generator & Unified Fault Vocabulary (C2):** Compiles the model once into `deployment.json` and a pinned Docker + Cyclone DDS 11.0.1 deployment with stated correctness properties (P1–P4), trace links by construction, and machine-readable caveats for unsupported faults.
3. **System-to-Model Calibration, Identifiability & Noise-Calibrated Drift (C3):** Maps OpenTelemetry-shaped traces to simulator parameters under an explicit tolerance-based consistency relation $\mathrm{Cons}(\theta, \tau)$, abstaining on unidentifiable parameters (staleness windows, periodic burstiness, and rediscovery lag without partition traces), with noise-calibrated tolerances for batch drift detection.
4. **Independence-Bounded Validation (C4):** Classifies each counterpart behaviour as independent of or shared with the model, checks study outcomes against closed-form structural references, and separates independent evidence, consistency of shared construction, and parameter recovery.

---

## Headline Results

- **Model Consistency (RQ1, `[P]`):** 125 automated pytest checks (Table S6) enforce WF1/WF2 import typing (9 tests across 49 files / 40,164 edges), rule-by-rule parity across repositories/simulators/testbed, substrate separation, M2S P1–P4, `hybrid-verify`, rediscovery lag, calibrated drift, faithful H2.1 replication blinding/freeze/validity contracts, and fidelity-control statistical/pinning guards. Two historical defects (missing rules in $I_M$ re-derivation; Rule 1 double-counting up to $\Delta w = 0.374$) were caught, fixed, and pinned.
- **Calibration Identifiability, Parameter Recovery & Held-Out Drift (RQ2, `[P]` / `[S2]` / `[PH]` / `[F]`):**
  - *Identifiability:* Recovers topic rates within 3%, service-time means/CVs within 1%, and observable trigger policies at 100%; abstains on staleness windows, periodic burstiness, and rediscovery lag on fault-free traces.
  - *Parameter recovery (round trip, not fidelity):* Under $+50\% / -35\%$ rate shifts and $2\times$ busiest-host service times, calibration (`S2 → S3`) cuts delivery error on 14/14 Study 2 topologies (deviated execution, median `0.082 → 0.018`, HL `+0.096`) and 77%–96% on 3 Docker counterparts with monotonic 3-window EMA convergence.
  - *Drift detection:* Fails at declared latency tolerances (FP = 100%). Noise-calibrated tolerances (`calibrate_tolerances`, $1.25 \times q_{0.85}$ over pooled per-entity errors across 3 nominal runs) drop held-out FP to **0% (0/28; Clopper–Pearson 95% CI `[0.0%, 12.3%]`)**—0/16 on held-out Study 1 baselines and 0/12 on fresh Docker baselines—while preserving **100% recall (24/24; 95% CI `[85.8%, 100.0%]`)** across 8 re-executed & archived H2.3 Docker runs `[F]` (8/8), fresh Docker rate+service shifts (8/8), and latency-only $3\times$ slowdowns with zero rate shift (8/8; Table S14).
- **Independent Fidelity, Shared-Construction Consistency & External Pipeline (RQ3, `[P]` / `[S1]` / `[S2]` / `[S2-rep]` / `[PH]` / `[F]`):**
  - *Steady-state latency (`[S2]`, `[S2-rep]`, `[F]`, partially independent):* Study 2's deviated execution lowered p50 latency error on 11/13 full-rate topologies (`0.376 → 0.258`, HL `+0.135`, 7/13 > 25%). A **faithful blinded, randomised, validity-checked, trace-archived replication (`H2.1-rep`, `[S2-rep]`, commit `b8143b02`, bit-exact S0/S2 code invariance vs. `0bbe06af` in Table S17, 39/39 valid runs, 0 reruns, Table S16)** confirmed the outcome (**Decision: Better**, exact same **11/13** topologies improved, 5-seed median `0.358 → 0.226`, HL `+0.150` `[+0.071, +0.228]`, $p = 0.00122$), yet **4 of 13 still remain above the 25% p50 tolerance**; excluding the 3 topologies with Peak CPU p95 $> 80\%$ yields **8/10** wins (`0.379 → 0.237`, HL `+0.141`, $p = 0.00684$; dedicated P-core pinning and near-zero service-time controls in Table S18); on p95 latency, S0 attained the 35% tolerance on 11/13 (10/10 unsaturated) and S2 on **13/13** (Fig. 4).
  - *Multi-scenario partition rediscovery & closed-loop update (`[F]`, independent):* Across 7 Docker topologies (including `atm_two_tier` switch `SW0` exercising Rule 7; Table S13), 10 s partitions exposed **two** omitted Cyclone DDS mechanisms: multi-second peer rediscovery lag (`0.21–4.39 s` median, pushing effective outage to `11.78–12.73 s` on `edgex`/`autoware_ros2`) and RTPS reliable writer-cache retransmission on heal (shortening effective outage below 10 s on `atm`/`atm_two_tier`/`homeassistant`/`healthcare`). Adding a calibrated scalar $\hat\tau = 0.59\text{ s}$ improves overall $I_{\mathrm{dyn}}$ error on 3/5 held-out topologies and cross-loss error on 2/5, confirming both mechanisms must be modelled jointly.
  - *Independent non-stub Cyclone DDS pipeline (`[F]`, external validity):* On a standalone 4-container robotics pipeline with real IDL structs, SHA-256 CPU work, and zero `saag` imports (Table S15), S2M calibration recovered all 4 topic rates exactly, cut p50 error `15.30 → 0.50` and p95 error `26.82 → 0.186` (within 35% tolerance), ranked host crashes exactly ($\rho = 1.000$, median stall $J = 1.000$), and exposed a reactive-cascade gap on `H_perception` ($J = 0.50$) and a `2.91 s` partition lag (reduced outage error `2.72 s → 2.12 s` using E1’s out-of-sample $\hat\tau$).
  - *Shared-construction consistency (`[S1]`, `[S2]`, `[PH]`):* Study 1 H1 was inconclusive (arms and closed-form R at the noise ceiling ~0.92 vs. 0.93). Study 2 H2.2a/b infrastructure crashes ($\rho = 0.979$, $J = 1.000$ on 14/14) are matched by a closed-form structural reference $R_{\mathrm{infra}}$ on Study 1 ($\rho$ `0.993 vs. 0.984`, $J$ `1.000 vs. 0.939`, 42/42 brokers stalling none; Fig. 5, Table S11) and on Study 2’s simulated side, so H2.2 demonstrates **consistency of shared construction**, not fidelity. Study 2 H2.4 omission vs. crash reference was not significant. Study 2’s protocol deviations (fixed order, no validity checks/blinding, 853 runs / 17.95 h overrun, no trace archiving) are fully disclosed (Table 6).
- **Pipeline Cost Ladder (RQ4, `[P]` / `[S1]` / `[S2]`):** Sub-second change gating (`0.01–1.01 s`, 29–444 components), seconds-per-fault $I_{\mathrm{dyn}}$ screening (`1.5–4.3 s`), shortlisted Docker `hybrid-verify` (`107.4 min` on `atm`, $\rho = 1.000$ on 5 primary crash targets), and periodic counterpart sweeps (`17.95 h` Study 2, `≈56 h` Study 1).

---

## Files in This Directory

| File | Description |
|---|---|
| [draft.md](draft.md) | Assembled single-file Markdown mirror of the revised SoSyM manuscript (regenerated from `latex/sections/` + `draft/references.md`) |
| [draft/draft.md](draft/draft.md) | Modular Markdown index linking 1:1 to [draft/sections/](draft/sections/) and [draft/references.md](draft/references.md) |
| [draft/sections/](draft/sections/) | Individual Markdown section files (`abstract.md`, `sec1_introduction.md`–`sec8_conclusion.md`, `declarations.md`) mirroring `latex/sections/` 1:1 |
| [draft/references.md](draft/references.md) | Markdown bibliography (46 entries, mirroring `latex/refs.bib`) |
| [overview.md](overview.md) / [overview.pdf](overview.pdf) | Standalone executive research overview synchronized with the revised manuscript |
| [figures/](figures/) | Exported high-resolution PNG renders of Figures 1–5 (`fig1_architecture.png`, `fig2_metamodel.png`, `fig3_m2s.png`, `fig4_latency.png`, `fig5_infra.png`) |
| [outline.md](outline.md) | Advisor-ready paper overview synchronized with the revised manuscript |
| [presentation.md](presentation.md) | Concise advisor briefing synchronized with the revised manuscript |
| [latex/manuscript.pdf](latex/manuscript.pdf) | Compiled 21-page SoSyM review PDF (11pt Times New Roman, 1.5 spacing, PDF 1.5; 8 sections, 5 vector figures, 8 tables, 46 numbered references) |
| [SUPPLEMENT.md](SUPPLEMENT.md) | Online Resource 1: metamodel/QoS/chaos mappings, trace schema, claim table, per-scenario matrices, post-hoc analyses, E1–E3 follow-ups, faithful H2.1 replication, code-invariance audit & controls (Tables S1–S18) |
| [latex/manuscript.tex](latex/manuscript.tex) | Main LaTeX source (`article` class, 11pt, 1.5 spacing, `newtxtext`/`newtxmath`, PDF 1.5; notes for `sn-jnl`) |
| [latex/sections/](latex/sections/) | Individual LaTeX source files for the abstract, §§1–8, and declarations |
| [latex/refs.bib](latex/refs.bib) | Bibliography (46 published entries, numbered square-bracket citations) |
| [cover_letter.md](cover_letter.md) | Submission cover letter for the SoSyM EDTConf Theme Section |
| [../fidelity/PREREGISTRATION.md](../fidelity/PREREGISTRATION.md) | Frozen Study 1 protocol (`9f84aad9`; arms/analysis on tag `fidelity-study-arms-code`) |
| [../fidelity/RESULTS.md](../fidelity/RESULTS.md) | Study 1 results (2,738 counterpart runs, 10,950 simulator runs across 8 scenarios) |
| [../fidelity/PREREGISTRATION_V2.md](../fidelity/PREREGISTRATION_V2.md) | Frozen Study 2 protocol (`0bbe06af`, $n = 14$ scenarios; executed with protocol deviations) |
| [../fidelity/RESULTS_V2.md](../fidelity/RESULTS_V2.md) | Study 2 results and full deviation disclosure |
| [../fidelity/PREREGISTRATION_H2_1.md](../fidelity/PREREGISTRATION_H2_1.md) | Frozen faithful H2.1 replication protocol (`b8143b02`, $n = 13$ full-rate scenarios) |
| [../fidelity/RESULTS_H2_1.md](../fidelity/RESULTS_H2_1.md) | Faithful H2.1 replication results (39/39 valid archived runs, 0 reruns, S0 vs. S2 p50 & p95) |

---

## Building the Manuscript & Reproducing the Counterpart

### Build the PDF
```bash
make -C docs/research/edt-sosym/latex
```

### Generate, Run, Calibrate, and Assess a Counterpart
From the repository root, a single scenario can be compiled into a Docker + Cyclone DDS counterpart, executed under faults, calibrated, and evaluated for fidelity—step by step or in one closed-batch hybrid verification command:
```bash
S="python cli/simulate_graph.py"; OUT=output/testbed/tiny
$S testbed build --input data/scenarios/tiny_system.json \
    --output $OUT --duration 50 --qos-semantics dds
$S testbed run --output $OUT --duration 50 \
    --faults faults.json --mode docker
$S testbed calibrate --output $OUT
$S testbed fidelity --output $OUT --calibrated
$S testbed health --output $OUT --only-unhealthy

# Single-command hybrid two-tiered verification (Step 0 -> Step 3)
$S hybrid-verify --input data/scenarios/tiny_system.json \
    --output output/hybrid/tiny --mode local --duration 20 \
    --warmup 2 --seeds 42,123 --repetitions 1 --top-k 2 \
    --controls 1 --fault-probe crash \
    --fault-probe omission:duration=5,p=0.5 --show-health
```

---

## Relation to Companion Works

- **IEEE RASSE 2025 (published):** Introduced a reduced version of the graph-based dependency derivation; cited and extended in §3.2 (0.00% verbatim 8-gram overlap).
- **Journal of Systems and Software (under review):** Develops the failure simulators as ranking oracles for learned criticality prediction; cited as the twin's behavioural models with no results reproduced (0.00% overlap).
- **SoSyM Tool Paper (in preparation):** Covers the framework's modeling language, quality diagnosis, and refactoring; shares the metamodel description but none of the twin engineering method, testbed, calibration, or fidelity evaluation reported here (0.09% overlap).
