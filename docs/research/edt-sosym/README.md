# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems

**Full Title:** *Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems: One Graph Model for Analysis, Simulation and a Generated Containerised Counterpart*

- **Authors:** Ibrahim Onuralp Yigit, Feza Buzluca
- **Target Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins* (EDTConf journal-first track)
- **Framework:** [Software-as-a-Graph (SaG)](../../../README.md): Study 1 protocol freeze commit `9f84aad9` (tag `fidelity-study-arms-code`); Study 2 protocol freeze commit `0bbe06af` (executed with protocol deviations); faithful H2.1 replication freeze commit `b8143b02`; post-Study-2 follow-ups E1–E3 on `main`.
- **Status:** Peer-review & cross-middleware revised SoSyM manuscript ([latex/manuscript.pdf](latex/manuscript.pdf), 28 pages, 11pt Times New Roman, 1.5 line spacing, PDF 1.5; 8 sections, 4 vector figures, 11 tables, 57 numbered references + Online Resource 1 [SUPPLEMENT.md](SUPPLEMENT.md) Tables S1–S27). The Markdown mirror ([draft.md](draft.md), [draft/sections/](draft/sections/), [draft/references.md](draft/references.md)) is synchronized with the LaTeX source.

---

## Executive Summary

Distributed systems built on publish–subscribe middleware (such as OMG DDS, ROS 2, Kafka, and MQTT) decouple producers from consumers in space, time, and synchronisation. Because full staging environments cannot be held for every software change, engineering teams need an executable digital twin *prototype* (DTP) of the *architecture* before deployment.

This paper presents a **model-driven round-trip engineering method** around **one typed graph metamodel** with enforced import-time well-formedness (WF1 edge typing and WF2 identity). From a single model instance, the method generates:
1. a **derived dependency view** ($G_{\mathrm{an}}$, 7 formalised rules) for static analysis and change gating;
2. a **structural view** ($G_{\mathrm{struct}}$) feeding four failure simulators; and
3. via a model-to-system (M2S) generator, a **containerised emulated counterpart** compiled onto either **Docker + Cyclone DDS 11.0.1** (brokerless peer-to-peer or relay-emulated) or **native Eclipse Mosquitto 2.0.21 MQTT 5.0** (for brokered topologies) that plays the physical role before deployment.

A system-to-model (S2M) calibrator maps a shared **OpenTelemetry-shaped trace schema** back to the parameters of the discrete-event queue-flow simulator ($I_{\mathrm{dyn}}$), abstaining on unidentifiable parameters (with opt-in M/M/1-inverted black-box broker transit calibration). On Kritzinger et al.’s ladder, the built prototype reaches a **batch digital-shadow level** against its emulated counterpart (and is additionally validated on three independently written applications: two brokerless Cyclone DDS robotics deployments and one 7-container native Mosquitto IoT mesh); a live digital twin of a deployed instance (continuous ingestion, topology-drift repair, and actuation) is designed only.

---

## Key Contributions

1. **One Metamodel, Two Enforced Views (C1):** Enforces formalised WF1 edge typing, WF2 identity, and WF3 static semantic invariants at import across all 25 committed scenario/network JSON files (20,207 structural edges), separates raw structural relations ($G_{\mathrm{struct}}$) from derived `depends_on` edges ($G_{\mathrm{an}}$, 7 formalised graph-pattern rules), and checks parity via 145 automated tests.
2. **Model-to-System Generator & Unified Fault Vocabulary (C2):** Compiles the model once into `deployment.json` and a pinned Docker + Cyclone DDS 11.0.1 deployment with stated correctness properties (P1–P4), trace links by construction, and machine-readable caveats for unsupported faults.
3. **System-to-Model Calibration, Identifiability & Nominal-Relative Drift (C3):** Maps OpenTelemetry-shaped traces to simulator parameters under an explicit tolerance-based consistency relation $\mathrm{Cons}(\theta, \tau; \varepsilon)$, abstaining on unidentifiable parameters (staleness windows, periodic burstiness, and rediscovery lag without partition traces), and uses a nominal-relative drift detector (comparing new observations directly against nominal observed baselines) to bypass constant simulator bias in batch drift detection.
4. **Independence-Bounded Validation (C4):** Classifies each counterpart behaviour as independent of or shared with the model, checks study outcomes against closed-form structural references, and separates independent evidence, consistency of shared construction, and parameter recovery.

---

## Headline Results

- **Model Consistency (RQ1, `[P]`):** 145 automated pytest checks (Table S6) enforce formalised WF1–WF3 import validation (across 25 committed files / 20,207 structural edges), rule-by-rule parity across repositories/simulators/testbed, substrate separation, M2S P1–P4 across DDS and MQTT (44 tests), `hybrid-verify`, replication blinding guards, and nominal-relative drift checks. Three silent defects (missing rules in $I_M$ re-derivation, Rule 1 double-counting up to $\Delta w = 0.374$, and a `trigger_policy` schema fallback on the linear standalone DDS pipeline) were caught, fixed, and pinned.
- **Calibration Identifiability, Blinded Recovery & Nominal-Relative Drift (RQ2, `[P]` / `[S2]` / `[S2-rep]` / `[PH]` / `[F]`):**
  - *Identifiability & blinded recovery (`H2.3-rep`, `[S2-rep]`):* Recovers topic rates within 3%, service means/CVs within 1%, and observable trigger policies at 100%, abstaining on unidentifiable parameters. Under $+50\% / -35\%$ rate shifts and $2\times$ service times, blinded calibration (`S2 → S3`, 28/28 valid archived runs, Table S20) cuts delivery error on **14/14 topologies** (`6.2% → 1.8%`, HL `+0.078`, $p = 0.00012$).
  - *Raw vs. nominal-relative drift (Tables S14, S19, S24):* Raw `calibrate_tolerances` achieves **0/11 FP** only by widening p50 tolerances to **57–105%**, missing high-tolerance `microservices` (103%) and `healthcare` (103%) at $1.25\times$ (**2/6**) and $1.50\times$ (**4/6**), and yielding 5/8 H2.3 latency-family recall. Comparing new observations directly against nominal observed baselines via the nominal-relative drift detector (`detect_baseline_relative_drift`, bypassing the simulator prediction $s_k$) keeps tolerances at the **exact declared floors (25% p50, 35% p95)** across all topologies, preserves **0/8 Study 1 CV FP** and **0/11 same-session FP** (1 cross-session FP on saturated `autoware`), lifts Study 1 H2.3 latency recall from **5/8 → 8/8 (100%)**, doubles $1.25\times$ pure latency-only recall (**2/6 → 4/6**), and reaches **6/6 (100%)** latency recall by **$1.50\times$**.
- **Independent Fidelity, Brokerless DDS Control, Model Tiers & Two Standalone DDS Apps (RQ3, `[P]` / `[S1]` / `[S2]` / `[S2-rep]` / `[PH]` / `[F]`):**
  - *Steady-state latency, broker-relay confound & native brokerless control (`[S2-rep]`, `[PH]`, `[F]`):* Blinded **`H2.1-rep`** (39/39 valid runs, Table S16) confirmed p50 error reduction on **11/13** topologies (`35.8% → 22.6%`, HL `+0.150`, $p = 0.0012$; 4/13 above 25%; 13/13 within 35% p95; Fig. 3). Our five-arm ablation (Table 7a) showed **M2S-emulated `BrokerRelay` stations drove 97% of the sleep-stub gain via shared-plan broker sleep times** (and signed diagnosis in Table S22a explained the `healthcare`/`iot_smart_city` regressions via 59.1/38.8 ms plan broker service overshoots). A **native brokerless Cyclone DDS control** (24 runs, Table S22b) confirmed that without brokers, `S0`/`S1` already hit 16–30% p50 under `sleep` (no `S2` gain), whereas under 1-core `cpu` caps `S2` partially captures contention on **3/4 native brokerless topologies** (`iot_smart_city` `0.716 → 0.342`, `atm` `0.689 → 0.540`, `edgex` `0.337 → 0.185`) while overshooting on others (`healthcare` p50 `0.326 → 0.697`, `edgex` p95 `0.148 → 1.914`) due to SimPy non-preemptive vs. Linux CFS scheduling.
  - *Multi-scenario partitions (`[F]`):* Across 7 Docker topologies (including `atm_two_tier` switch `SW0` exercising Rule 7; Table S13), 10 s partitions exposed SPDP peer rediscovery lag (`0.21–4.39 s`) and RTPS reliable retransmission; scalar $\hat\tau_{\mathrm{redisc}} = 0.59\text{ s}$ improved held-out impact error on 3/5 topologies and cross-loss on 2/5.
  - *Static/graph model tiers vs. closed-form references (`[S1]`, `[S2]`, `[PH]`):* Against Study 1 observed crashes ($n=8$, Table S23), QoS-weighted static/graph tiers ($G_{\mathrm{an}}$ in-degree/PageRank $\rho = 0.40$–$0.44$ pub / $0.64$–$0.65$ infra; $I^*$ $\rho = 0.485$ pub; $I_{\mathrm{comp}}$ throughput $\rho = 0.467$ pub / $0.493$ infra) are designed for change-impact and criticality prioritisation rather than message-volume delivery loss, whereas rate-aware $\mathbf{R}/\mathbf{R}_{\mathrm{infra}}$ ($\rho = 0.931$ / $0.993$) match or beat $I_{\mathrm{dyn}}$ (`S2` $0.916$ / $0.984$, Fig. 4), confirming Study 2 H2.2 is shared-construction consistency.
  - *Native MQTT 5.0 / Eclipse Mosquitto M2S back-end (`[F]`, Table S26):* Compiling 3 naturally brokered topologies (`realworld_homeassistant`, `realworld_edgex`, `healthcare`) via `--transport mqtt` onto native `mosquitto` 2.0.21 daemons eliminated `BrokerRelay` sleeps, cut peak CPU (`102.3% → 40.9%` on `homeassistant`, `101.5% → 58.4%` on `edgex`), and showed M/M/1-inverted black-box transit calibration (`S3_transit`) beats `S2`/`S3_abstain` on 3/3 topologies for both p50 and p95 (e.g., `healthcare` p50 `0.511 → 0.309`, p95 `0.306 → 0.196`). Native Mosquitto broker/host crashes matched stalls exactly ($J = 1.000$ on 13/13) while exposing standby-broker calibration blindness (`homeassistant` `B0` failover) and broker-mediated replica split-brain (`healthcare` `B0`/`N7`); 10 s `tc` partitions recovered 100% of streams with 0.68–2.14 s reconnect lag.
  - *Three standalone non-stub applications (`[F]`):* (1) **4-container linear DDS pipeline** (Table S15): calibrated p95 `9.6%`, 3/3 exact stalls ($J=1.0$), `planner → all_of` recovery, 2.26 s partition lag. (2) **7-container non-linear branching/fan-in DDS mesh** (`examples/independent_dds_mesh/`, Table S25): 6 crashable hosts achieved **Spearman $\rho = 1.000$**, **6/6 exact selective `all_of`/`any_of` reactive stall sets ($J = 1.000$)**, max residual $\le 0.013$, independent S2M recovery of **both** `planner_node → all_of` and `safety_node → any_of`, and 2.46 s partition lag transfer (`1.37 → 0.77 s` outage error). (3) **7-container native `eclipse-mosquitto:2.0` MQTT IoT mesh** (`examples/independent_mqtt_iot/`, Table S27): M/M/1-inverted `S3_transit` brought **both p50 (21.4%) and p95 (23.8%) within declared 25%/35% tolerances** (`0.000` delivery error); 6 crashes (2 official Mosquitto brokers + 4 app hosts) achieved **Spearman $\rho = 1.000$**, **6/6 exact stall sets ($J = 1.000$)**, max residual $\le 0.007$, `hvac_controller → all_of` recovery, and 1.18 s TCP/MQTT broker-partition lag (OOS corpus $\hat\tau_{\mathrm{mqtt}} = 0.89$ s transfer cuts outage error `0.86 → 0.03 s`; in-sample `0.32 s`).
- **Pipeline Cost Ladder (RQ4, `[P]` / `[S1]` / `[S2]`):** Sub-second change gating (`0.01–1.01 s`, 29–444 components), seconds-per-fault $I_{\mathrm{dyn}}$ screening (`1.5–4.3 s`), shortlisted Docker `hybrid-verify` (`107.4 min` on `atm`, $\rho = 1.000$ on 5 primary crash targets), and periodic counterpart sweeps (`17.95 h` Study 2, `≈56 h` Study 1).

---

## Files in This Directory

| File | Description |
|---|---|
| [draft.md](draft.md) | Complete KaTeX-safe single-file Markdown mirror of the revised SoSyM manuscript (generated from `latex/sections/` + `draft/references.md`) |
| [draft/sections/](draft/sections/) | Individual Markdown section files (`abstract.md`, `sec1_introduction.md`–`sec8_conclusion.md`, `declarations.md`) mirroring `latex/sections/` 1:1 |
| [draft/references.md](draft/references.md) | Markdown bibliography (57 entries, generated directly from `latex/manuscript.bbl`) |
| [figures/](figures/) | Exported high-resolution PNG renders of manuscript figures (`fig1_architecture.png`, `fig2_metamodel.png`, `fig4_latency.png`, `fig5_infra.png`) |
| [presentation.md](presentation.md) | Concise advisor briefing synchronized with the 25-page manuscript |
| [latex/manuscript.pdf](latex/manuscript.pdf) | Compiled 25-page SoSyM review PDF (11pt Times New Roman, 1.5 spacing, PDF 1.5; 8 sections, 4 vector figures, 10 tables, 57 numbered references) |
| [SUPPLEMENT.md](SUPPLEMENT.md) | Online Resource 1: metamodel/QoS/chaos mappings, trace schema, claim table, per-scenario matrices, post-hoc analyses, E1–E3 follow-ups, faithful H2.1/H2.3 replications, five-arm ablation, brokerless DDS & CPU controls, model tiers, nominal-relative drift & 7-container DDS mesh (Tables S1–S25) |
| [latex/manuscript.tex](latex/manuscript.tex) | Main LaTeX source (`article` class, 11pt, 1.5 spacing, `newtxtext`/`newtxmath`, PDF 1.5; notes for `sn-jnl`) |
| [latex/sections/](latex/sections/) | Individual LaTeX source files for the abstract, §§1–8, and declarations |
| [latex/refs.bib](latex/refs.bib) | Bibliography (57 published entries, numbered square-bracket citations) |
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
From the repository root, a single scenario can be compiled into a containerised emulation (Docker + Cyclone DDS), executed under faults, calibrated, and evaluated for fidelity—step by step or in one closed-batch hybrid verification command:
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
