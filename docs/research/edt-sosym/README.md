# Independence-Aware Fidelity Assessment of Digital Twin Prototypes

**Full Title:** *Independence-Aware Fidelity Assessment of Digital Twin Prototypes: A Model-Driven Approach for Publish–Subscribe Systems*

- **Authors:** Ibrahim Onuralp Yigit, Feza Buzluca
- **Target Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins* (EDTConf journal-first track)
- **Framework:** [Software-as-a-Graph (SaG)](../../../README.md) — Unified study protocols in [PREREGISTRATION.md](../fidelity/PREREGISTRATION.md) (Parts I–VI; commit-vs.-run timeline in [SUPPLEMENT.md](SUPPLEMENT.md) Table S5c); sealed 124-run cross-middleware confirmatory study (`C-H1`, `C-H2`, `C-H3`) plus native Mosquitto MQTT 5.0 back-end and three standalone applications.
- **Status:** Revised SoSyM review manuscript ([latex/manuscript.pdf](latex/manuscript.pdf): **28 pages**, 11pt Times, 1.5 line spacing, PDF 1.4; 250-word abstract, 9 sections, 5 vector figures, 10 tables, 63 numbered references, plus Online Resource 1 [SUPPLEMENT.md](SUPPLEMENT.md) Tables S1–S32). The Markdown mirror ([draft.md](draft.md), [draft/sections/](draft/sections/), [draft/references.md](draft/references.md)) is generated directly from the LaTeX source.

---

## Overview

Distributed publish–subscribe deployments (OMG DDS, ROS 2, Kafka, MQTT) decouple producers from consumers in space, time and synchronisation, concealing non-local failure cascades that surface only at runtime. Because continuous delivery rarely holds a full staging environment per change, engineering teams benefit from an executable pre-deployment digital twin prototype (DTP) of the system architecture.

This paper develops a model-driven round-trip method centred on **one typed graph metamodel** with enforced import-time well-formedness (WF1 typing, WF2 identity, WF3 static semantics). A single model instance produces:
1. a **derived dependency view** ($G_{\mathrm{an}}$, 7 formalised rules) for static analysis and advisory CI change gating;
2. a **raw structural view** ($G_{\mathrm{struct}}$) feeding four failure and change simulators ($I^*, I_{\mathrm{comp}}, I_M, I_{\mathrm{dyn}}$), paired with closed-form structural references ($\mathbf{R}, \mathbf{R}_{\mathrm{infra}}$); and
3. via a deterministic model-to-system (M2S) compiler, a **containerised emulated counterpart** running on **Docker + Cyclone DDS 11.0.1** (peer-to-peer brokerless or legacy relay-emulated) or **native Eclipse Mosquitto 2.0.21 (MQTT 5.0)** for brokered topologies.

In the reverse direction, a system-to-model (S2M) calibrator maps an OpenTelemetry-shaped JSONL trace schema back to discrete-event simulator parameters ($I_{\mathrm{dyn}}$), abstaining on unidentifiable parameters (with opt-in M/M/1-inverted transit calibration for black-box MQTT brokers) and monitoring regressions via nominal-relative drift detection. Following Grieves & Vickers and ISO 23247-1, the built prototype operates at a **batch digital-shadow** level against its emulated counterpart—complemented by three standalone DDS and Mosquitto applications written by the authors. Four artefacts (metamodel, trace schema, calibrator with drift detector, and assessment method) are intended for reuse in a deployed digital twin instance (DTI); this transfer has not been tested.

---

## Contributions

The paper makes three contributions, culminating in a method for judging how far agreement between a pre-deployment DTP and its generated counterpart can be trusted as evidence of fidelity:

1. **C1: Unified model-based engineering of architectural DTPs.** One typed graph metamodel with well-formedness rules (WF1–WF3) provides the structural view for simulation and the derived dependency view for analysis.
2. **C2: Model-to-System generation and System-to-Model calibration.** The model is compiled into DDS or MQTT counterparts. Simulator parameters are estimated from their traces, with abstention when they are not identifiable, and a nominal-relative drift detector monitors changes.
3. **C3: Independence-aware fidelity assessment (main contribution).** Mechanisms are classified as independent, shared or stubbed. Only agreement on independent mechanisms counts as fidelity evidence, and simulator results are tested against closed-form baselines ($\mathbf{R}, \mathbf{R}_{\mathrm{infra}}$ for crashes, a service-time baseline for latency).

---

## Summary of Results

Full numbers are in Section 7 of the paper and in [SUPPLEMENT.md](SUPPLEMENT.md) (Tables S5b, S28 and S31).

| RQ | Result | What it shows |
|---|---|---|
| RQ1 | 156 automated tests pass on 33 models; three silent defects found and fixed | Consistency of the artefacts |
| RQ2 | H2.3-rep: calibration reduced delivery error on 14/14 topologies (`6.2% → 1.8%`) | Parameter recovery, not fidelity |
| RQ2 | C-H3 (confirmed): 0/12 false alarms; 12/12 global `1.50×` slowdowns; p50 tolerance `25.0%` vs. raw `56.0%` | Performance of the drift monitor (C2), not fidelity |
| RQ3 | C-H1 (not confirmed): shared host-CPU pools improved p50 on 1/8 topologies and worsened p95 on 8/8 | Simulator fidelity limit on single-core DDS |
| RQ3 | C-H2 (not confirmed): transit calibration improved p50 on 4/8 and p95 on 3/8 topologies | Simulator fidelity limit on Mosquitto |
| RQ3 | Post hoc: the calibrated simulator reproduced p95 latency within 35% on 7/8 DDS topologies, and so did a service-time baseline (HL `+0.040`, below the margin of 0.05) | Advantage below the margin; not counted as fidelity evidence |
| RQ3 | Post hoc: for p50 latency, the simulator beat this baseline on 8/8 DDS topologies (HL `+0.077`), but was within 25% on only 4/8 | Limited fidelity evidence, for those four topologies only |
| RQ3 | Post hoc: for p95 latency on MQTT, the simulator beat a baseline with broker times (7/8 wins, HL `+0.121`) and was within 35% on 7/8 topologies; inconclusive for the calibrated versions | Limited fidelity evidence, for those seven topologies only |
| RQ3 | Closed-form baselines predicted crashes about as well as the simulator (Study 1, Mosquitto). For Study 2, only a bound can be computed | Agreement by shared construction; Study 2 is not counted as fidelity evidence |
| RQ3 | Three standalone applications written by the authors: 15/15 stall sets matched, also by a closed-form baseline with the declared trigger policies | Correct execution of declared policies; agreement by shared construction |
| RQ4 | Under 1.01 s for change gating; 107.4 min for hybrid verification on `atm`; 95.3 min for the 124-run study | Cost |

---

## Files in This Directory

| File | Description |
|---|---|
| [latex/manuscript.pdf](latex/manuscript.pdf) | Compiled 28-page SoSyM review PDF (11pt Times, 1.5 line spacing, PDF 1.4; 250-word abstract, 9 sections, 5 vector figures, 10 tables, 63 numbered references) |
| [latex/manuscript.tex](latex/manuscript.tex) | Main LaTeX source (`article` class, 11pt, 1.5 spacing, `newtxtext`/`newtxmath`, PDF 1.4; production notes for `sn-jnl`) |
| [latex/sections/](latex/sections/) | Modular LaTeX source files for the abstract, §§1–9 and declarations |
| [latex/refs.bib](latex/refs.bib) | Bibliography (63 cited entries, numbered square-bracket citations) |
| [latex/export_markdown.py](latex/export_markdown.py) | LaTeX-to-Markdown exporter generating synchronized KaTeX-safe mirrors from `manuscript.aux`, `manuscript.bbl` and `latex/sections/*.tex` |
| [draft.md](draft.md) | Single-file KaTeX-safe Markdown mirror synchronized with the 28-page LaTeX manuscript |
| [draft/sections/](draft/sections/) | Per-section Markdown mirrors (`abstract.md`, `sec1_introduction.md`–`sec9_conclusion.md`, `declarations.md`) |
| [draft/references.md](draft/references.md) | Numbered Markdown bibliography (63 entries generated from `latex/manuscript.bbl`) |
| [figures/](figures/) | High-resolution PNG renders of manuscript figures used by the Markdown mirror |
| [SUPPLEMENT.md](SUPPLEMENT.md) | Online Resource 1: metamodel, QoS and chaos mappings, trace schema, claim table, per-scenario results, ablations, controls, nominal-relative drift, native MQTT evaluation, standalone apps, final 124-run confirmatory matrices, and closed-form baselines (Tables S1–S32) |
| [cover_letter.md](cover_letter.md) | Submission cover letter for the SoSyM EDTConf Theme Section |
| [PEER_REVIEW.md](PEER_REVIEW.md) | Historical internal mock referee report (2026-11-30) |
| [../fidelity/PREREGISTRATION.md](../fidelity/PREREGISTRATION.md) | Unified study protocols (Parts I–VI: Study 1, Study 2, H2.1-rep, H2.3-rep, Confirmatory C-H1/C-H2/C-H3, and exploratory follow-up Part VI; timeline in Table S5c) |
| [../fidelity/CONFIRMATORY_RESULTS.md](../fidelity/CONFIRMATORY_RESULTS.md) | Final 124-run blinded cross-middleware confirmatory study summary (`C-H1`, `C-H2`, `C-H3`) |
| [../../../results/README.md](../../../results/README.md) | Map from result folders to studies and tables. Part V (confirmatory, reported in the paper) is in `results/confirmatory_study_v1_20261214/`; `results/confirmatory_study/` holds the exploratory Part VI |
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

# Exploratory Part VI follow-up (160 runs; writes CONFIRMATORY_RESULTS_PART6.md, which is not committed: see Tables S5b and S29)
python3 reproduce/confirmatory_study.py sweep --mode docker
python3 reproduce/confirmatory_study.py analyze
# Service-time baselines for latency (Table S31; no Docker; needs the sealed Part V traces and the standalone traces)
python3 reproduce/latency_baselines.py --study-dir results/confirmatory_study_v1_20261214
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

- **IEEE RASSE 2025 (published):** introduced the basic graph model and the application-level form of Rule 1.
- **Journal of Systems and Software (under review):** asks when graph learning ranks critical components better than simple formulas, using the simulators as given labels. Shared background: the graph model and its two views, Rules 1–6, topic weights, basic versions of $I^*$, $I_{\mathrm{comp}}$ and $I_{\mathrm{dyn}}$, the baseline $\mathbf{R}$ (JSS rate-weighted reference), and models from the same corpus. Only here: Rule 7, counterpart generation, calibration, drift detection, the fidelity assessment method and all container experiments. The comparison table is in [cover_letter.md](cover_letter.md).
- **SoSyM Tool Paper (in preparation):** covers modelling, quality diagnosis and refactoring, without the twin method, testbed, calibration or fidelity evaluation.
