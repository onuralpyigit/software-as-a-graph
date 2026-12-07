# Engineering an Architectural Digital Twin Prototype for Distributed Publish–Subscribe Systems

**Advisor Briefing — Revised SoSyM Theme Section Paper**

- **Authors:** Ibrahim Onuralp Yigit, Feza Buzluca
- **Target Venue:** *Software and Systems Modeling (SoSyM)* — Theme Section on *Engineering of Digital Twins* (EDTConf journal-first track)
- **Status:** Revised & tightened **21-page** SoSyM review PDF ([manuscript.pdf](latex/manuscript.pdf): 11pt Times New Roman, 1.5 spacing, PDF 1.5; 8 sections, 5 vector figures, 8 tables, 46 numbered references) + Online Resource 1 ([SUPPLEMENT.md](SUPPLEMENT.md), Tables S1–S18). All peer-review concerns in [PEER_REVIEW.md](PEER_REVIEW.md) and both rounds of advisor feedback (Study 2 framing, Table 7 qualifiers, faithful blinded H2.1 replication `b8143b02`, drift H2.3 re-execution + Clopper–Pearson CIs, $n=10$ CPU exclusion & P-core pinning, middleware-only control, `0bbe06af..b8143b02` code-invariance audit, and $I_{\mathrm{dyn}}$ scope beyond closed-form references) have been addressed.

---

## 1. Core Positioning & Contributions

Framed honestly as a **pre-deployment architectural digital twin prototype (DTP)** (Grieves & Vickers) reaching a **batch digital-shadow** level on Kritzinger et al.'s ladder against its generated Docker + Cyclone DDS counterpart (plus validation on one independently authored non-stub Cyclone DDS pipeline); a live digital twin of a deployed instance is designed only.

| # | Contribution | Key Evidence |
|---|---|---|
| **C1** | **Multi-view metamodel + 7 formalised rules** | Fig. 2 class diagram; WF1 edge typing & WF2 identity enforced at import across 49 JSON files (40,164 structural edges); 122 CI checks; 2 historical derivation bugs caught & fixed. |
| **C2** | **Model-to-System (M2S) generator** | Fig. 3 compiles $\mathcal{G}$ to `deployment.json` + Docker/Cyclone DDS 11.0.1 with stated properties P1–P4 (34 tests), trace links, and unsupported-fault caveats. |
| **C3** | **System-to-Model (S2M) calibration & drift** | Shared OTel-shaped schema, explicit consistency relation $\mathrm{Cons}(\theta, \tau)$, abstention on unidentifiable parameters, and noise-calibrated drift tolerances. |
| **C4** | **Independence-bounded validation** | Separates independent evidence, consistency of shared construction (via closed-form references), and parameter recovery across Study 1, Study 2 (deviated execution), faithful H2.1 replication (`H2.1-rep`), and follow-ups E1–E3. |

---

## 2. Separated Empirical Findings

### A. Independent Middleware & Runtime Evidence (`[S2]`, `[S2-rep]`, `[F]`)
- **Steady-state p50 latency (`[S2]` H2.1, `[S2-rep]` H2.1-rep, Fig. 4):** Study 2's deviated execution lowered p50 error on 11/13 full-rate topologies (`0.376 → 0.258`, HL `+0.135`, 7/13 > 25%). A **faithful blinded, randomised, validity-checked, trace-archived replication (`H2.1-rep`, commit `b8143b02`, 39/39 valid runs, 0 reruns, Table S16)** confirmed the outcome (**Decision: Better**, exact same **11/13** wins, 5-seed median `0.358 → 0.226`, HL `+0.150` `[+0.071, +0.228]`, $p = 0.00122$), yet **4 of 13 stay above the 25% p50 tolerance**; on p95 latency, S0 attained the 35% tolerance on 11/13 and S2 on **13/13** (`0.291 → 0.241`).
- **Multi-scenario partition rediscovery & closed-loop update (`[F]` E1, Table S13):** Across 7 Docker topologies (including `atm_two_tier` switch `SW0` exercising Rule 7), 10 s partitions exposed **two** omitted Cyclone DDS mechanisms:
  1. Multi-second peer rediscovery lag (`0.21–4.39 s` median; pushing effective outage to `12.73 s` on `autoware_ros2` and `11.78 s` on `edgex`); and
  2. RTPS reliable writer-cache retransmission on heal (shortening effective outage below 10 s on `atm`, `atm_two_tier`, `homeassistant`, `tiny_system`, and `healthcare`).
  Adding a calibrated scalar $\hat\tau = 0.59\text{ s}$ (fitted on `tiny_system` + `atm`) improves overall $I_{\mathrm{dyn}}$ error on 3/5 held-out topologies and cross-loss error on 2/5, proving both mechanisms must be modelled jointly.
- **Independent non-stub Cyclone DDS pipeline (`[F]` E3, Table S15):** On a standalone 4-container robotics pipeline with real IDL structs, SHA-256 CPU work, and zero `saag` imports:
  - Calibration (`S2 → S3`) recovered all 4 rates exactly, cut p50 error `15.30 → 0.50` and p95 error `26.82 → 0.186` (within 35% tolerance).
  - Host crashes achieved $\rho = 1.000$ and median stall $J = 1.000$, while exposing a reactive-cascade discrepancy on `H_perception` ($J = 0.50$).
  - A 10 s `tc` partition showed a `2.91 s` rediscovery lag; E1's out-of-sample $\hat\tau$ cut outage error `2.72 s → 2.12 s`.
- **Grey failure (`[S2]` H2.4):** Omission ($p = 0.5$) vs. crash reference was non-significant (HL `+0.0003`, impacts too small to discriminate).

### B. Consistency of Shared Construction (`[S1]`, `[S2]`, `[PH]`)
- **Study 1 H1:** Inconclusive (`HL +0.014`, $p = 0.098$); arms and closed-form reference R sit at the noise ceiling (~0.92 vs. 0.93).
- **Study 2 H2.2a/b (Fig. 5, Table S11):** Infrastructure crash ranking ($\rho = 0.979$) and stall sets ($J = 1.000$ on 14/14) are matched by a closed-form structural reference $R_{\mathrm{infra}}$ on Study 1 ($\rho$ `0.993 vs. 0.984`, $J$ `1.000 vs. 0.939`, 42/42 brokers stalling none) and Study 2's simulated side—reported transparently as shared-construction consistency, not fidelity.
- **Study 2 protocol deviations (Table 6):** Fixed run order, no runner validity checks or blinding, 853 runs / 17.95 h overrun, and no per-run trace archiving are disclosed in full.

### C. Parameter Recovery & Held-Out Drift Detection (`[P]`, `[S2]`, `[PH]`, `[F]`)
- **Perturbed calibration (`[S2]` H2.3):** Reduced delivery error on **14/14** topologies (median `0.082 → 0.018`, HL `+0.096`), framed as a parameter-recovery round trip.
- **Out-of-sample drift detection (`[F]` E2, Table S14):** Declared latency tolerances fail (FP = 100%). Noise-calibrated tolerances (`calibrate_tolerances`, $1.25 \times$ 85th percentile of nominal error) achieve **0% held-out FP (0/28)**—0/16 on held-out Study 1 baselines and 0/12 on fresh Docker baselines—at **100% TP (24/24)** across rate+service shifts (16/16) and latency-only $3\times$ slowdowns with zero rate shift (8/8).

---

## 3. Cost Ladder (RQ4) & Remaining Pre-Submission Items

- **Cost ladder (Table 8):** Change gate `0.01–1.01 s` → graph simulators `0.06–0.45 s` → $I_{\mathrm{dyn}}$ `1.5–4.3 s/fault` → Docker `hybrid-verify` `107.4 min` (`atm`) → exhaustive sweeps `17.95–56 h`.
- **Remaining author-only `[TBD]` metadata before submission:** Affiliation, e-mail, ORCIDs, release tag, Zenodo DOI, CRediT author contributions, and Springer generative-AI disclosure in `manuscript.tex` and `declarations.tex`.
