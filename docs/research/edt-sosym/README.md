# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems

**Full Title:** *Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Containerised Counterpart*

- **Authors:** Ibrahim Onuralp Yigit, Feza Buzluca
- **Target Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins* (EDTConf journal-first track)
- **Framework:** [Software-as-a-Graph (SaG)](../../../README.md) — Unified study protocols in [PREREGISTRATION.md](../fidelity/PREREGISTRATION.md) (Parts I–VI; commit-vs.-run timeline in [SUPPLEMENT.md](SUPPLEMENT.md) Table S5c); sealed 124-run cross-middleware confirmatory study (`C-H1`, `C-H2`, `C-H3`) plus native Mosquitto MQTT 5.0 back-end and three standalone applications.
- **Status:** Revised SoSyM review manuscript ([latex/manuscript.pdf](latex/manuscript.pdf): **28 pages**, 11pt Times, 1.5 line spacing, PDF 1.5; 244-word abstract, 8 sections, 4 vector figures, 10 tables, 62 numbered references, plus Online Resource 1 [SUPPLEMENT.md](SUPPLEMENT.md) Tables S1–S28). The Markdown mirror ([draft.md](draft.md), [draft/sections/](draft/sections/), [draft/references.md](draft/references.md)) is generated directly from the LaTeX source.

---

## Overview

Distributed publish–subscribe deployments (OMG DDS, ROS 2, Kafka, MQTT) decouple producers from consumers in space, time and synchronisation, concealing non-local failure cascades that surface only at runtime. Because continuous delivery rarely holds a full staging environment per change, engineering teams benefit from an executable pre-deployment digital twin prototype (DTP) of the system architecture.

This paper develops a model-driven round-trip method centred on **one typed graph metamodel** with enforced import-time well-formedness (WF1 typing, WF2 identity, WF3 static semantics). A single model instance produces:
1. a **derived dependency view** ($G_{\mathrm{an}}$, 7 formalised rules) for static analysis and advisory CI change gating;
2. a **raw structural view** ($G_{\mathrm{struct}}$) feeding four failure and change simulators ($I^*, I_{\mathrm{comp}}, I_M, I_{\mathrm{dyn}}$), paired with closed-form structural references ($\mathbf{R}, \mathbf{R}_{\mathrm{infra}}$); and
3. via a deterministic model-to-system (M2S) compiler, a **containerised emulated counterpart** running on **Docker + Cyclone DDS 11.0.1** (peer-to-peer brokerless or legacy relay-emulated) or **native Eclipse Mosquitto 2.0.21 (MQTT 5.0)** for brokered topologies.

In the reverse direction, a system-to-model (S2M) calibrator maps an OpenTelemetry-shaped JSONL trace schema back to discrete-event simulator parameters ($I_{\mathrm{dyn}}$), abstaining on unidentifiable parameters (with opt-in M/M/1-inverted transit calibration for black-box MQTT brokers) and monitoring regressions via nominal-relative drift detection. Following Grieves & Vickers and ISO 23247-1, the built prototype operates at a **batch digital-shadow** level against its emulated counterpart—complemented by three independently authored DDS and Mosquitto applications—while four core artefacts (metamodel, shared OTel trace schema, S2M calibrator/drift monitor, and independence-aware fidelity assessment protocol) are designed to carry over to a deployed digital twin instance (DTI) without architectural redesign.

---

## Contributions

This paper makes three contributions, culminating in an independence-aware method for judging how far agreement between a pre-deployment DTP and its generated counterpart qualifies as fidelity evidence:

1. **Unified Model-Based Engineering of Architectural DTPs (C1):** One typed graph metamodel with import-time well-formedness rules (WF1–WF3) across all 33 unique JSON models (25 unique committed models across 49 JSON files with 20,207 unique structural edges plus 8 unseen confirmatory topologies in `data/scenarios_confirmatory/`) provides both the raw structural view ($G_{\mathrm{struct}}$) for four failure and change simulators and the derived dependency view ($G_{\mathrm{an}}$, 7 formalised rules) for static analysis, verified through 156 automated tests.
2. **Model-to-System Generation and System-to-Model Calibration (C2):** The same model compiles deterministically into executable Cyclone DDS 11.0.1 or native Eclipse Mosquitto 2.0.21 (MQTT 5.0) counterparts driven by one fault vocabulary with trace links by construction, four tested correctness properties (P1–P4) and explicit caveats; in the reverse direction, an abstaining statistical calibrator fits discrete-event parameters from shared OpenTelemetry-shaped traces under a tolerance-based consistency relation $\mathrm{Cons}(\theta, \tau; \varepsilon)$ and monitors regressions via nominal-relative drift detection.
3. **Independence-Aware Fidelity Assessment (C3 — Central Methodological Contribution):** Makes shared-construction circularity explicit by classifying counterpart mechanisms upfront as *independent*, *shared* or *stubbed*, counting only agreement on independent mechanisms as fidelity evidence, and testing crash-related agreement against closed-form structural baselines ($\mathbf{R}, \mathbf{R}_{\mathrm{infra}}$). Evaluated across a blinded, SHA-256-sealed 124-run cross-middleware confirmatory study alongside earlier sweeps, partition tests and three standalone applications.

---

## Summary of Results

- **Consistency (RQ1):** 156 automated pytest checks (Table S6) verify WF1–WF3 across all 33 unique models, rule-by-rule parity across simulator and repositories, substrate separation, M2S P1–P4 across DDS and MQTT (44 tests), `hybrid-verify` contracts, nominal-relative drift, and two-phase AST blinding, schedule/path isolation and single-core `cpus: 1` assertions across both confirmatory runners (9 tests). Three silent defects—incomplete $I_M$ re-derivation, Rule 1 double-counting ($\Delta w = 0.374$), and a `trigger_policy` schema fallback on the linear standalone DDS pipeline—were caught and pinned.
- **Calibration and Drift Accuracy (RQ2):**
  - *Identifiability and blinded recovery:* S2M recovers synthetic ATM topic rates within 3%, service means/CVs within 1%, and observable trigger policies at 100%, abstaining on unidentifiable parameters. Under $+50\%/-35\%$ rate shifts and $2\times$ service slowdowns, blinded `H2.3-rep` (28/28 valid runs, Table S20) reduces disjoint delivery error on 14/14 topologies (`6.2% -> 1.8%`, HL `+0.078`, $p = 0.00012$).
  - *Confirmatory C-H3 (Nominal-relative drift across 6 DDS + 6 MQTT topologies, 60/60 valid runs; Table S28c):* Confirmed both pre-specified criteria—**0/12** same-session false positives (95% CI `[0.0%, 26.5%]`: 0/6 DDS, 0/6 MQTT) while holding exact declared **25.0% / 35.0%** tolerance floors versus raw noise-calibrated median **56.0%** (`46.5–184.9%`, single-seed S2 `seed=42`, Wilcoxon $p = 0.000244$; verified against a 5-seed raw comparator in Part VI: `25.0%` vs. `59.4%`), and **12/12 (100%)** latency recall at pure global $1.50\times$ slowdowns (95% CI `[73.5%, 100%]`, binomial $p = 0.000244$; 11/12 latency-only; raw tolerances also reached 12/12). Exploratory/descriptive sweeps at milder shifts caught `4/6` vs. `2/6` at $1.25\times$ on DDS (Table S24) and `12/12` vs. `10/12` at $1.25\times$ and localized $1.50\times$ in Part VI (McNemar $p = 0.25$).
- **Independent Fidelity and Divergences (RQ3):**
  - *Confirmatory C-H1 (Brokerless single-core CPU-capped DDS, $n = 8$, 32/32 valid runs; Table S28a):* Under verified Docker `cpus: 1` and GIL-releasing CPU work, non-preemptive SimPy host-CPU pools (`S2`) did not improve p50 over independent stations (`S1`) (`1/8` wins, med `0.349 -> 0.677`, $p_{\mathrm{Holm}} = 0.980$) and **statistically significantly degraded p95** (`0/8` wins, med `0.244 -> 0.861`, HL `-0.650`, $p_{\mathrm{Holm}} = 0.0156$) relative to single-core Linux CFS containers. Calibrated independent stations (`S3_S1`) kept `7/8` tails inside 35% (med p95 `0.119`, while med p50 remained `0.286`), whereas calibrated host pools (`S3_S2`) amplified the divergence (`1.193` p50 / `1.727` p95); in the descriptive Part VI follow-up (Table S5b), exact preemptive processor sharing (`S2_PS`) also did not close the gap against independent stations.
  - *Confirmatory C-H2 (Native Mosquitto MQTT 5.0 M/M/1 transit calibration, $n = 8$, 32/32 valid runs; Table S28b):* Preserved $\rho < 1$ queue stability across all 8 topologies (median delivery error `0.007 <= 0.05`) and achieved the lowest overall median p50 (`0.300` vs. `S2 0.351`, `S3_abstain 0.358`), while 4-way Holm tests were **not confirmed** (`4/8` p50 wins, $p_{\mathrm{Holm}} = 0.922$; `3/8` p95 wins, $p_{\mathrm{Holm}} = 1.000$). In a post-hoc inspection not in the protocol, `S3_transit` lowered p50 only on the four existing models (`homeassistant`, `edgex`, `healthcare`, `integration_hub`) and not on the four unseen generated models, which cannot separate plan misspecification from model origin. Native Mosquitto crash probes (44 runs, Table S26) matched `13/13` stall sets ($J = 1.000$) while exposing standby-broker calibration blindness (`homeassistant` `B2`) and generator-induced 20-replica split-brain (`healthcare` `B0`/`N7`).
  - *Partitions & model-tier crash benchmarks:* 10 s `tc` cuts exposed parallel discovery/buffering trade-offs on DDS (SPDP `0.21–4.39 s` + RTPS replay) and Mosquitto (TCP reconnect `0.68–2.14 s` + QoS 1 replay). Against observed crashes ($n = 8$, Table S23), static/graph tiers ($\rho = 0.40$–$0.65$) rank QoS criticality while closed-form $\mathbf{R}_{\mathrm{infra}}$ matches or beats `S2` (6/8 rankings, 8/8 stalls).
  - *Three standalone non-stub applications (Tables S15, S25, S27):* 4-container DDS pipeline (p95 `9.6%`, `3/3` stalls, `planner -> all_of`), 7-container DDS mesh ($\rho = 1.000$, `6/6` stalls, both `all_of` & `any_of` recovered), and 7-container native `eclipse-mosquitto:2.0` IoT mesh (`S3_transit` p50 `21.4%` / p95 `23.8%` inside 25%/35%, $\rho = 1.000$, `6/6` stalls $\le 0.007$, OOS $\hat\tau_{\mathrm{mqtt}} = 0.89\text{ s}$ cuts partition outage error `0.86 -> 0.03 s`).
- **Cost Ladder (RQ4):** Sub-second commit gating (`0.01–1.01 s`, 29–444 components), seconds-per-fault $I_{\mathrm{dyn}}$ screening (`1.5–4.3 s`), shortlisted Docker `hybrid-verify` (`107.4 min` on `atm`), and periodic counterpart sweeps (`95.3 min` 124-run confirmatory suite, `36.4 min` MQTT fault sweep, `12.9 min` standalone IoT mesh).

---

## Files in This Directory

| File | Description |
|---|---|
| [latex/manuscript.pdf](latex/manuscript.pdf) | Compiled 28-page SoSyM review PDF (11pt Times, 1.5 line spacing, PDF 1.5; 244-word abstract, 8 sections, 4 vector figures, 10 tables, 62 numbered references) |
| [latex/manuscript.tex](latex/manuscript.tex) | Main LaTeX source (`article` class, 11pt, 1.5 spacing, `newtxtext`/`newtxmath`, PDF 1.5; production notes for `sn-jnl`) |
| [latex/sections/](latex/sections/) | Modular LaTeX source files for the abstract, §§1–8 and declarations |
| [latex/refs.bib](latex/refs.bib) | Bibliography (62 cited published entries, numbered square-bracket citations) |
| [latex/export_markdown.py](latex/export_markdown.py) | LaTeX-to-Markdown exporter generating synchronized KaTeX-safe mirrors from `manuscript.aux`, `manuscript.bbl` and `latex/sections/*.tex` |
| [draft.md](draft.md) | Single-file KaTeX-safe Markdown mirror synchronized with the 28-page LaTeX manuscript |
| [draft/sections/](draft/sections/) | Per-section Markdown mirrors (`abstract.md`, `sec1_introduction.md`–`sec8_conclusion.md`, `declarations.md`) |
| [draft/references.md](draft/references.md) | Numbered Markdown bibliography (62 entries generated from `latex/manuscript.bbl`) |
| [figures/](figures/) | High-resolution PNG renders of manuscript figures used by the Markdown mirror |
| [SUPPLEMENT.md](SUPPLEMENT.md) | Online Resource 1: metamodel, QoS and chaos mappings, trace schema, claim table, per-scenario results, ablations, controls, nominal-relative drift, native MQTT evaluation, standalone apps, and final 124-run confirmatory matrices (Tables S1–S28) |
| [cover_letter.md](cover_letter.md) | Submission cover letter for the SoSyM EDTConf Theme Section |
| [PEER_REVIEW.md](PEER_REVIEW.md) | Historical internal mock referee report (2026-11-30) |
| [../fidelity/PREREGISTRATION.md](../fidelity/PREREGISTRATION.md) | Unified study protocols (Parts I–VI: Study 1, Study 2, H2.1-rep, H2.3-rep, Confirmatory C-H1/C-H2/C-H3, and exploratory follow-up Part VI; timeline in Table S5c) |
| [../fidelity/CONFIRMATORY_RESULTS.md](../fidelity/CONFIRMATORY_RESULTS.md) | Final 124-run blinded cross-middleware confirmatory study summary (`C-H1`, `C-H2`, `C-H3`) |
| [../fidelity/RESULTS.md](../fidelity/RESULTS.md) | Preliminary Study 1 results (2,738 counterpart runs, 10,950 simulator runs across 8 scenarios) |
| [../fidelity/RESULTS_V2.md](../fidelity/RESULTS_V2.md) | Preliminary Study 2 results and deviation audit |
| [../fidelity/RESULTS_H2_1.md](../fidelity/RESULTS_H2_1.md) | Blinded `H2.1-rep` results (39/39 valid archived runs) |
| [../fidelity/RESULTS_H2_3.md](../fidelity/RESULTS_H2_3.md) | Blinded `H2.3-rep` results (28/28 valid archived runs) |

---

## Building the Manuscript & Reproducing the Counterpart

### Build the PDF and Markdown Mirror
```bash
make -C docs/research/edt-sosym/latex
python3 docs/research/edt-sosym/latex/export_markdown.py
```

### Run the Blinded Cross-Middleware Confirmatory Study (Part V: C-H1, C-H2, C-H3; 124 runs)
```bash
python3 reproduce/confirmatory_study_part5.py sweep --mode docker
python3 reproduce/confirmatory_study_part5.py analyze

# Exploratory Part VI follow-up (160 runs; writes CONFIRMATORY_RESULTS_PART6.md)
python3 reproduce/confirmatory_study.py sweep --mode docker
python3 reproduce/confirmatory_study.py analyze
# Package SHA-256-verified Zenodo trace archive (Parts III-VI, 351 traces, 606 MiB; add --include-study1 for Study 1)
python3 reproduce/package_zenodo_archive.py
```

### Generate, Run, Calibrate and Assess a Single Counterpart
From the repository root, a single scenario compiles into a containerised emulation (Docker + Cyclone DDS or native Mosquitto MQTT), executes under faults, calibrates and reports fidelity—step by step or through one hybrid verification command:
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
