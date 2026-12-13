# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems

**Full Title:** *Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Containerised Counterpart*

- **Authors:** Ibrahim Onuralp Yigit, Feza Buzluca
- **Target Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins* (EDTConf journal-first track)
- **Framework:** [Software-as-a-Graph (SaG)](../../../README.md) — Study 1 protocol freeze `9f84aad9` (tag `fidelity-study-arms-code`); Study 2 protocol freeze `0bbe06af` (executed with disclosed deviations); blinded `H2.1-rep` freeze `b8143b02`; follow-ups E1–E3 and native MQTT evaluation on `main`.
- **Status:** Revised SoSyM review manuscript ([latex/manuscript.pdf](latex/manuscript.pdf): **23 pages**, 11pt Times, 1.5 line spacing, PDF 1.5; 227-word abstract, 8 sections, 4 vector figures, 11 tables, 57 numbered references, plus Online Resource 1 [SUPPLEMENT.md](SUPPLEMENT.md) Tables S1–S27). The Markdown mirror ([draft.md](draft.md), [draft/sections/](draft/sections/), [draft/references.md](draft/references.md)) is generated directly from the LaTeX source.

---

## Overview

Distributed publish–subscribe deployments (OMG DDS, ROS 2, Kafka, MQTT) decouple producers from consumers in space, time and synchronisation, concealing non-local failure cascades that surface only at runtime. Because continuous delivery rarely holds a full staging environment per change, engineering teams benefit from an executable pre-deployment digital twin prototype (DTP) of the system architecture.

This paper develops a model-driven round-trip method centred on **one typed graph metamodel** with enforced import-time well-formedness (WF1 typing, WF2 identity, WF3 static semantics). A single model instance produces:
1. a **derived dependency view** ($G_{\mathrm{an}}$, 7 formalised rules) for static analysis and advisory CI change gating;
2. a **raw structural view** ($G_{\mathrm{struct}}$) feeding four failure and change simulators ($I^*, I_{\mathrm{comp}}, I_M, I_{\mathrm{dyn}}$), paired with closed-form structural references ($\mathbf{R}, \mathbf{R}_{\mathrm{infra}}$); and
3. via a deterministic model-to-system (M2S) compiler, a **containerised emulated counterpart** running on **Docker + Cyclone DDS 11.0.1** (peer-to-peer or relay-emulated) or **native Eclipse Mosquitto 2.0.21 (MQTT 5.0)** for brokered topologies.

In the reverse direction, a system-to-model (S2M) calibrator maps an OpenTelemetry-shaped JSONL trace schema back to discrete-event simulator parameters ($I_{\mathrm{dyn}}$), abstaining on unidentifiable parameters (with opt-in M/M/1-inverted transit calibration for black-box MQTT brokers). On Kritzinger et al.'s integration ladder, the built system reaches a **batch digital-shadow** level against its emulated counterpart—complemented by three independently authored DDS and MQTT applications—while live actuation on a deployed production instance remains designed only.

---

## Contributions

1. **Formalised Multi-View Graph Metamodel (C1):** Enforces WF1–WF3 at import across all 25 committed scenario/network JSON files (20,207 structural edges), separates raw structural relations ($G_{\mathrm{struct}}$) from derived `depends_on` edges ($G_{\mathrm{an}}$, 7 formalised rules), and verifies parity through 145 automated tests.
2. **Model-to-System Generator and Unified Fault Vocabulary (C2):** Compiles the model once into `deployment.json` and a pinned Docker bundle on Cyclone DDS 11.0.1 or native Mosquitto 2.0.21 with trace links by construction, four tested correctness properties (P1–P4), and machine-readable caveats for unsupported faults.
3. **System-to-Model Calibration, Identifiability and Nominal-Relative Drift (C3):** Maps shared traces to simulator parameters under a tolerance-based consistency relation $\mathrm{Cons}(\theta, \tau; \varepsilon)$, abstains when identifying signal is absent, and monitors runtime regressions against nominal observed baselines so constant simulator bias does not inflate drift tolerances.
4. **Independence-Bounded Validation (C4):** Classifies each counterpart mechanism as independent of or shared with the model before trace comparison, benchmarks crash rankings against closed-form structural references, and separates independent fidelity, shared-construction consistency and parameter recovery.

---

## Summary of Results

- **Consistency (RQ1, `[P]`):** 145 automated pytest checks (Table S6) verify WF1–WF3 across 25 committed models (20,207 edges), rule-by-rule parity across simulator and repositories, substrate separation, M2S P1–P4 across DDS and MQTT (44 tests), `hybrid-verify` contracts, blinding guards and nominal-relative drift. Three silent defects—incomplete $I_M$ re-derivation, Rule 1 double-counting ($\Delta w = 0.374$), and a `trigger_policy` schema fallback on the linear standalone DDS pipeline—were caught and permanently pinned.
- **Calibration and Drift Sensitivity (RQ2, `[P]` / `[S2]` / `[S2-rep]` / `[PH]` / `[F]`):**
  - *Identifiability and blinded recovery (`H2.3-rep`):* S2M recovers synthetic ATM topic rates within 3%, service means/CVs within 1%, and observable trigger policies at 100%, abstaining on unidentifiable parameters. Under $+50\%/-35\%$ rate shifts and $2\times$ service slowdowns, blinded `H2.3-rep` (28/28 valid runs, Table S20) reduces disjoint delivery error on all 14 topologies (`6.2% -> 1.8%`, HL `+0.078`, $p = 0.00012$).
  - *Raw vs. nominal-relative drift (Tables S14, S19, S24):* Raw noise-calibrated tolerances hold nominal false positives to `0/11` only by widening p50 tolerances to `57–105%`, limiting Study 1 H2.3 latency recall to `5/8` and missing high-tolerance topologies at `1.25x` (`2/6`) and `1.50x` (`4/6`). Nominal-relative drift preserves the exact `25%`/`35%` floors, holds `0/11` same-session false positives (one cross-session false positive on saturated `autoware`), raises H2.3 latency recall to `8/8 (100%)`, doubles `1.25x` pure slowdown recall (`2/6 -> 4/6`), and reaches `6/6` by `1.50x`.
- **Independent Fidelity, Controls, Cross-Middleware & Standalone Apps (RQ3, `[S1]` / `[S2]` / `[S2-rep]` / `[PH]` / `[F]`):**
  - *Steady-state latency, ablation and brokerless/CPU controls:* Blinded `H2.1-rep` (39/39 valid runs, Table S16) reduces p50 error on 11/13 topologies (`35.8% -> 22.6%`, HL `+0.150`, $p = 0.0012$; 4/13 above 25%; 13/13 within 35% p95). A five-arm ablation (Table 7a) showed emulated `BrokerRelay` sleep times produced 97% of that sleep-stub gain via shared-plan service times; stripping brokers on four topologies (24 runs, Table S22b) confirmed no S2 sleep-stub gain, while single-core CPU caps showed S2 partially captures contention on 3/4 brokerless topologies yet overshoots others due to non-preemptive SimPy versus preemptive Linux CFS scheduling.
  - *Partitions and crash baselines:* Across 7 Docker topologies (including `atm_two_tier` switch `SW0`, Rule 7; Table S13), 10 s partitions exposed SPDP rediscovery lag (`0.21–4.39 s`) alongside RTPS reliable replay ($\hat\tau_{\mathrm{redisc}} = 0.59\text{ s}$). Against Study 1 observed crashes ($n = 8$, Table S23), QoS-weighted static/graph tiers ($\rho = 0.40$–$0.65$) prioritise criticality rather than raw traffic volume, while rate-aware $\mathbf{R}/\mathbf{R}_{\mathrm{infra}}$ ($\rho = 0.931/0.993$) match or beat $I_{\mathrm{dyn}}$, classifying H2.2 as shared-construction consistency.
  - *Native Mosquitto MQTT 5.0 back-end (Table S26):* Compiling three brokered corpus topologies onto native `mosquitto` 2.0.21 daemons eliminated relay sleeps, cut peak CPU (`102.3% -> 40.9%` on `homeassistant`, `101.5% -> 58.4%` on `edgex`), showed M/M/1-inverted transit calibration (`S3_transit`) beats `S2` and `S3_abstain` on all three topologies for p50 and p95, matched 13/13 crash stall sets ($J = 1.000$), exposed standby-broker calibration blindness (`homeassistant` `B2`) and 20-replica split-brain (`healthcare` `B0`/`N7`), and recovered 100% of streams under 10 s `tc` cuts (`0.68–2.14 s` reconnect lag).
  - *Three standalone non-stub applications (Tables S15, S25, S27):* (1) 4-container linear DDS pipeline: calibrated p95 `9.6%`, 3/3 exact stalls ($J = 1.000$), `planner -> all_of` recovery, `2.26 s` partition lag. (2) 7-container branching/fan-in DDS mesh: $\rho = 1.000$, 6/6 exact selective stalls ($J = 1.000$, max residual $\le 0.013$), recovery of both `planner_node -> all_of` and `safety_node -> any_of`, `2.46 s` lag. (3) 7-container native `eclipse-mosquitto:2.0` MQTT IoT mesh: M/M/1-inverted `S3_transit` brings both p50 (`21.4%`) and p95 (`23.8%`) within declared 25%/35% tolerances (`0.000` delivery error); 6/6 crashes achieve $\rho = 1.000$, $J = 1.000$, max residual $\le 0.007$; `hvac_controller -> all_of` recovery; and out-of-sample corpus lag transfer ($\hat\tau_{\mathrm{mqtt}} = 0.89\text{ s}$) cuts 10 s outage error `0.86 -> 0.03 s`.
- **Cost Ladder (RQ4):** Sub-second commit gating (`0.01–1.01 s`, 29–444 components), seconds-per-fault $I_{\mathrm{dyn}}$ screening (`1.5–4.3 s`), shortlisted Docker `hybrid-verify` (`107.4 min` on `atm`, $\rho = 1.000$ on 5 primary crash targets), and periodic counterpart sweeps (`36.4 min` MQTT back-end, `18.0 h` Study 2, `≈56 h` Study 1).

---

## Files in This Directory

| File | Description |
|---|---|
| [latex/manuscript.pdf](latex/manuscript.pdf) | Compiled 23-page SoSyM review PDF (11pt Times, 1.5 line spacing, PDF 1.5; 227-word abstract, 8 sections, 4 vector figures, 11 tables, 57 numbered references) |
| [latex/manuscript.tex](latex/manuscript.tex) | Main LaTeX source (`article` class, 11pt, 1.5 spacing, `newtxtext`/`newtxmath`, PDF 1.5; production notes for `sn-jnl`) |
| [latex/sections/](latex/sections/) | Modular LaTeX source files for the abstract, §§1–8 and declarations |
| [latex/refs.bib](latex/refs.bib) | Bibliography (57 published entries, numbered square-bracket citations) |
| [latex/export_markdown.py](latex/export_markdown.py) | LaTeX-to-Markdown exporter generating synchronized KaTeX-safe mirrors from `manuscript.aux`, `manuscript.bbl` and `latex/sections/*.tex` |
| [draft.md](draft.md) | Single-file KaTeX-safe Markdown mirror synchronized with the 23-page LaTeX manuscript |
| [draft/sections/](draft/sections/) | Per-section Markdown mirrors (`abstract.md`, `sec1_introduction.md`–`sec8_conclusion.md`, `declarations.md`) |
| [draft/references.md](draft/references.md) | Numbered Markdown bibliography (57 entries generated from `latex/manuscript.bbl`) |
| [figures/](figures/) | High-resolution PNG renders of manuscript figures used by the Markdown mirror |
| [SUPPLEMENT.md](SUPPLEMENT.md) | Online Resource 1: metamodel, QoS and chaos mappings, trace schema, claim table, per-scenario results, ablations, controls, nominal-relative drift, native MQTT evaluation and standalone apps (Tables S1–S27) |
| [cover_letter.md](cover_letter.md) | Submission cover letter for the SoSyM EDTConf Theme Section |
| [PEER_REVIEW.md](PEER_REVIEW.md) | Historical internal mock referee report (2026-11-30) |
| [../fidelity/PREREGISTRATION.md](../fidelity/PREREGISTRATION.md) | Frozen Study 1 protocol (`9f84aad9`; arms/analysis on tag `fidelity-study-arms-code`) |
| [../fidelity/RESULTS.md](../fidelity/RESULTS.md) | Study 1 results (2,738 counterpart runs, 10,950 simulator runs across 8 scenarios) |
| [../fidelity/PREREGISTRATION_V2.md](../fidelity/PREREGISTRATION_V2.md) | Frozen Study 2 protocol (`0bbe06af`, $n = 14$; executed with protocol deviations) |
| [../fidelity/RESULTS_V2.md](../fidelity/RESULTS_V2.md) | Study 2 results and full deviation disclosure |
| [../fidelity/PREREGISTRATION_H2_1.md](../fidelity/PREREGISTRATION_H2_1.md) | Frozen blinded `H2.1-rep` protocol (`b8143b02`, $n = 13$ full-rate scenarios) |
| [../fidelity/RESULTS_H2_1.md](../fidelity/RESULTS_H2_1.md) | Blinded `H2.1-rep` results (39/39 valid archived runs, 0 reruns, S0 vs. S2 p50 and p95) |

---

## Building the Manuscript & Reproducing the Counterpart

### Build the PDF and Markdown Mirror
```bash
make -C docs/research/edt-sosym/latex
python3 docs/research/edt-sosym/latex/export_markdown.py
```

### Generate, Run, Calibrate and Assess a Counterpart
From the repository root, a single scenario compiles into a containerised emulation (Docker + Cyclone DDS or Mosquitto MQTT), executes under faults, calibrates and reports fidelity—step by step or through one hybrid verification command:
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

- **IEEE RASSE 2025 (published):** Introduced a smaller subset of the graph-based dependency derivation, cited and extended in §3.1 (0.00% verbatim 8-gram overlap).
- **Journal of Systems and Software (under review):** Uses the failure simulators as ranking oracles for learned criticality prediction without sharing results (0.00% overlap).
- **SoSyM Tool Paper (in preparation):** Covers modelling, quality diagnosis and refactoring without sharing the twin method, testbed, calibration or fidelity evaluation reported here (0.09% overlap).
