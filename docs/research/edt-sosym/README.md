# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems

**Full Title:** *Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Container Counterpart*

- **Authors:** Ibrahim Onuralp Yigit, Feza Buzluca
- **Target Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins* (EDTConf journal-first track)
- **Framework:** [Software-as-a-Graph (SaG)](../../../README.md): Study 1 protocol freeze commit `9f84aad9` (tag `fidelity-study-arms-code`); Study 2 protocol freeze commit `0bbe06af` (executed with protocol deviations); faithful H2.1 replication freeze commit `b8143b02`; post-Study-2 follow-ups E1–E3 on `main`.
- **Status:** Shortened & advisor-ready SoSyM manuscript ([latex/manuscript.pdf](latex/manuscript.pdf), 19 pages, 11pt Times New Roman, 1.5 line spacing, PDF 1.5; 8 sections, 4 vector figures, 7 tables, 54 numbered references + Online Resource 1 [SUPPLEMENT.md](SUPPLEMENT.md) Tables S1–S21). The Markdown mirror ([draft.md](draft.md), [draft/sections/](draft/sections/), [draft/references.md](draft/references.md)) is synchronized with the LaTeX source.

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

1. **One Metamodel, Two Enforced Views (C1):** Enforces WF1 edge typing, WF2 identity, and WF3 static semantic invariants at import across all 49 committed scenario/network JSON files (40,164 structural edges), separates raw structural relations ($G_{\mathrm{struct}}$) from derived `depends_on` edges ($G_{\mathrm{an}}$, 7 formalised graph-pattern rules), and checks parity via 132 CI tests.
2. **Model-to-System Generator & Unified Fault Vocabulary (C2):** Compiles the model once into `deployment.json` and a pinned Docker + Cyclone DDS 11.0.1 deployment with stated correctness properties (P1–P4), trace links by construction, and machine-readable caveats for unsupported faults.
3. **System-to-Model Calibration, Identifiability & Noise-Calibrated Drift (C3):** Maps OpenTelemetry-shaped traces to simulator parameters under an explicit tolerance-based consistency relation $\mathrm{Cons}(\theta, \tau)$, abstaining on unidentifiable parameters (staleness windows, periodic burstiness, and rediscovery lag without partition traces), with noise-calibrated tolerances for batch drift detection.
4. **Independence-Bounded Validation (C4):** Classifies each counterpart behaviour as independent of or shared with the model, checks study outcomes against closed-form structural references, and separates independent evidence, consistency of shared construction, and parameter recovery.

---

## Headline Results

- **Model Consistency (RQ1, `[P]`):** 132 automated pytest checks (Table S6) enforce WF1–WF3 import validation (across 49 files / 40,164 edges), rule-by-rule parity across repositories/simulators/testbed, substrate separation, M2S P1–P4, `hybrid-verify`, replication blinding guards, and statistical controls. Three silent defects (missing rules in $I_M$ re-derivation, Rule 1 double-counting up to $\Delta w = 0.374$, and a `trigger_policy` schema fallback on the standalone DDS pipeline) were caught, fixed, and pinned.
- **Calibration Identifiability, Blinded Parameter Recovery & Drift Sensitivity (RQ2, `[P]` / `[S2]` / `[S2-rep]` / `[PH]` / `[F]`):**
  - *Identifiability:* Recovers topic rates within 3%, service-time means/CVs within 1%, and observable trigger policies at 100%; abstains on staleness windows, periodic burstiness, and fault-free rediscovery lag.
  - *Blinded parameter recovery (`H2.3-rep`, `[S2-rep]`):* Under $+50\% / -35\%$ rate shifts and $2\times$ busiest-host service times, blinded calibration (`S2 → S3`, 28/28 valid archived runs, Table S20) cuts delivery error on **14/14 topologies** (5-seed median `6.2% → 1.8%`, HL `+0.078`, $p = 0.00012$), superseding Study 2's deviated H2.3 (`8.2% → 1.8%`).
  - *Noise-calibrated drift & dose-response:* At declared defaults, baseline FP is 100%. `calibrate_tolerances` widens `latency_p50` to **57–105%** (median 72%) and `latency_p95` to **45–86%** (median 65%), achieving **0/11 unique-topology FP** (Clopper–Pearson 95% CI `[0.0%, 28.5%]`) and **11/11 rate+service TP** (`[71.5%, 100%]`) out of sample (Table S14). A pure service-slowdown sweep (zero rate shift, 4 topologies, Table S19) triggers **2/4 pure latency-only** at $1.25\times$ ($u=0.81$), **4/4 latency** from $1.50\times$ onward, and **4/4 both families** at $3.00\times$.
- **Independent Fidelity, Ablation, Controls & External Pipeline (RQ3, `[P]` / `[S1]` / `[S2]` / `[S2-rep]` / `[PH]` / `[F]`):**
  - *Steady-state latency, five-arm ablation & CPU contention (`[S2-rep]`, `[F]`):* Faithful blinded replication **`H2.1-rep`** (39/39 valid archived runs, Table S16) confirmed p50 error reduction on **11/13** full-rate topologies (median `35.8% → 22.6%`, HL `+0.150`, $p = 0.0012$; 4/13 above 25%; $n=10$ unsaturated: 8/10, $p=0.0068$) and **13/13** within 35% p95 (Fig. 3). A five-arm ablation (Table 5a, Table S21) showed **broker-relay stations alone drive 97% of the sleep-stub p50 gain** (`20.1%`, $p = 0.0017$), whereas explicit 1-core CPU-burning controls (`service_work="cpu"`, `cpu_cores=1`, Table 5b) isolated host-CPU contention, cutting p95 error on **3/4 topologies** and p50 error on the **2 most contended** (`realworld_edgex`, `realworld_trainticket`).
  - *Multi-scenario partition rediscovery (`[F]`):* Across 7 Docker topologies (including `atm_two_tier` switch `SW0` exercising Rule 7; Table S13), 10 s partitions exposed SPDP peer rediscovery lag (`0.21–4.39 s`) and RTPS reliable writer-cache retransmission; scalar $\hat\tau_{\mathrm{redisc}} = 0.59\text{ s}$ improved held-out impact error on 3/5 topologies and cross-loss on 2/5.
  - *Independent non-stub Cyclone DDS pipeline (`[F]`):* On a standalone 4-container robotics pipeline with real IDL structs, SHA-256 CPU work, and zero `saag` imports (Table S15), S2M calibration cut disjoint p95 error `28.9 → 0.096` (9.6%, within 35%), reactive $\Idyn$ matched all three host-crash impacts within 0.004 and stall sets exactly ($J = 1.0$), S2M recovered `planner → all_of` from the crash trace, and transferring $\hat\tau_{\mathrm{redisc}} = 0.59\text{ s}$ cut 10 s partition outage error `1.70 → 1.10 s`.
  - *Shared-construction consistency (`[S1]`, `[S2]`, `[PH]`):* Study 1 H1 was inconclusive ($\rho \approx 0.92$ vs. $0.93$). Study 2 H2.2a/b infrastructure crashes ($\rho = 0.979$, $J = 1.000$) are matched by closed-form $R_{\mathrm{infra}}$ on Study 1 (Fig. 4, $\rho$ `0.993 vs. 0.984`, $J$ `1.000 vs. 0.939`, Table S11), confirming shared-construction consistency rather than fidelity. Study 2's protocol deviations are disclosed in §5.2 and Table S12.
- **Pipeline Cost Ladder (RQ4, `[P]` / `[S1]` / `[S2]`):** Sub-second change gating (`0.01–1.01 s`, 29–444 components), seconds-per-fault $I_{\mathrm{dyn}}$ screening (`1.5–4.3 s`), shortlisted Docker `hybrid-verify` (`107.4 min` on `atm`, $\rho = 1.000$ on 5 primary crash targets), and periodic counterpart sweeps (`17.95 h` Study 2, `≈56 h` Study 1).

---

## Files in This Directory

| File | Description |
|---|---|
| [draft.md](draft.md) | Complete KaTeX-safe single-file Markdown mirror of the revised SoSyM manuscript (generated from `latex/sections/` + `draft/references.md`) |
| [draft/sections/](draft/sections/) | Individual Markdown section files (`abstract.md`, `sec1_introduction.md`–`sec8_conclusion.md`, `declarations.md`) mirroring `latex/sections/` 1:1 |
| [draft/references.md](draft/references.md) | Markdown bibliography (54 entries, generated directly from `latex/manuscript.bbl`) |
| [overview.md](overview.md) / [overview.pdf](overview.pdf) | Standalone executive research overview |
| [figures/](figures/) | Exported high-resolution PNG renders of manuscript figures (`fig1_architecture.png`, `fig2_metamodel.png`, `fig4_latency.png`, `fig5_infra.png`) |
| [outline.md](outline.md) | Advisor-ready paper overview |
| [presentation.md](presentation.md) | Concise advisor briefing |
| [latex/manuscript.pdf](latex/manuscript.pdf) | Compiled 19-page SoSyM review PDF (11pt Times New Roman, 1.5 spacing, PDF 1.5; 8 sections, 4 vector figures, 7 tables, 54 numbered references) |
| [SUPPLEMENT.md](SUPPLEMENT.md) | Online Resource 1: metamodel/QoS/chaos mappings, trace schema, claim table, per-scenario matrices, post-hoc analyses, E1–E3 follow-ups, faithful H2.1/H2.3 replications, five-arm ablation, CPU control & audits (Tables S1–S21) |
| [latex/manuscript.tex](latex/manuscript.tex) | Main LaTeX source (`article` class, 11pt, 1.5 spacing, `newtxtext`/`newtxmath`, PDF 1.5; notes for `sn-jnl`) |
| [latex/sections/](latex/sections/) | Individual LaTeX source files for the abstract, §§1–8, and declarations |
| [latex/refs.bib](latex/refs.bib) | Bibliography (54 published entries, numbered square-bracket citations) |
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
