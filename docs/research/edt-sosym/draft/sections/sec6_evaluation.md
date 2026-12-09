## Evaluation

We evaluate RQ1–RQ4 with provenance tags: **[P]** (prototype tests/runs), **[S1]** (registered Study 1), **[S2]** (Study 2, deviated; §5.2), **[S2-rep]** (blinded replications H2.1-rep, H2.3-rep; Tables S16, S20), **[PH]** (post-hoc analyses; Table S11) and **[F]** (Docker follow-ups, ablations and controls; Tables S13–S15, S17–S19, S21). Our byte-reproducible corpus [15] spans a synthetic 74-component ATM model, a two-tier switch variant (`atm_two_tier`), a 5-member ATM scale family (29–444 components), eleven generated domain topologies, two excluded pilots (`tiny_system`, integration hub), five hand-curated OSS-inspired topologies (Autoware, EdgeX, Home Assistant, Train-Ticket, cloud microservices; §7.3) and one standalone four-container Cyclone DDS robotics pipeline (§6.3).

### RQ1: Consistency across twin artefacts

Consistency is *tested*, not formally proved: **132 CI tests** [P] (Table S6) check WF1–WF3 enforcement across all 49 committed JSON files (40,164 structural edges), malformed-graph/cyclic-`uses` rejection, rule-by-rule `depends_on` parity across simulator and repositories, substrate separation, byte-identical scenario regeneration, M2S P1–P4 (34 tests), `hybrid-verify` contracts and blinding guards. These checks caught and pin **three silent defects**: (1) a simulator re-derivation covering only one of seven rules (zeroing $I_M$); (2) an in-memory Rule 1 double count on topics reachable directly and via a library ($\Delta w = 0.374$ on `av`); and (3) a `trigger_policy` schema mismatch on the standalone DDS pipeline that silently defaulted `all_of` to `any_of`, causing a spurious $J = 0.50$ stall mismatch (§6.3).

### RQ2: Calibration identifiability, recovery and drift sensitivity

**Identifiability and blinded recovery [P, S1, S2, S2-rep].** On synthetic ATM, S2M recovers topic rates within 3%, service means/CVs within 1% and observable trigger policies at 100%, abstaining on staleness windows and periodic burstiness [P]; Study 1's unperturbed runs already had zero delivery error on 7/8 scenarios (H5 n.s.) [S1]. Under misspecification ($+50\%/-35\%$ on 40% of topic rates, $2\times$ busiest-host service time), calibration on three Docker counterparts cut delivery error by 77–96% with monotonic three-window EMA convergence (Table S8) [P]. Superseding Study 2's deviated H2.3 ($8.2\% \to 1.8\%$ [S2]), blinded **H2.3-rep** [S2-rep] (28/28 valid runs; Table S20) confirms S3 lowers disjoint delivery error on **14/14 topologies** (5-seed median $6.2\% \to 1.8\%$; HL $+0.078$ [$+0.021$, $+0.174$], $p = 0.00012$) while cutting p50 latency error $0.36 \to 0.28$. Because shifts act on shared-construction parameters (Table 4), H2.3-rep validates S2M as a parameter-recovery round trip through real Cyclone DDS rather than independent fidelity.

**Noise-calibrated drift and dose-response sensitivity [PH, F].** At declared defaults (Table S4), `detect_drift` flagged 100% of nominal baselines (Table S11c [PH]) because baseline p50 errors routinely exceed 25%. Fitting `calibrate_tolerances` on three nominal runs keeps rate tolerances near defaults (5–7%, 10%) while widening `latency_p50` to **57–105%** (median 72%) and `latency_p95` to **45–86%** (median 65%; Table S14b). Out of sample at the **scenario level** (no run-level pseudoreplication; Table S14) [F], calibrated tolerances achieve **0/11 unique-topology FP** (exact Clopper–Pearson 95% CI [0.0%, 28.5%]; 0/8 Study 1 CV, 0/4 fresh Docker) and **11/11 rate+service TP** ([71.5%, 100%]), though widened bounds reduce *latency-family* recall on H2.3's $2\times$ shift to 5/8 and 3/4. Sweeping pure service slowdowns ($1.25\times$–$3.00\times$ on subscribing apps of the two busiest hosts, zero rate shift, 4 Docker topologies, 0/4 nominal FP; Table S19) [F] shows: **2/4 pure latency-only** triggers at **1.25$\times$** (unsaturated $u = 0.81$, 0/4 delivery); **4/4 latency** at **1.50$\times$–2.00$\times$** (1/4 pure latency-only); and **4/4 both families** at **3.00$\times$** ($u = 1.95$, overload). Under a *periodic* $\to$ *all-of* shift, the residual diagnostic inferred *all-of* on 2/3 topologies and *any-of* on `atm` [P].

### RQ3: Agreement and divergence on independent behaviour

**Steady-state latency and controls [S1, S2, S2-rep, F].** Superseding Study 2's deviated run ($37.6\% \to 25.8\%$ [S2]), blinded **H2.1-rep** [S2-rep] (39/39 valid runs; Table S16) confirms S2 lowers p50 error on **11/13** full-rate topologies (median $35.8\% \to 22.6\%$; HL $+0.150$ [$+0.071$, $+0.228$], $p = 0.0012$), yet **4/13** remain above 25% and two worsen slightly (Figure 3). On p95 latency, S0 met 35% on 11/13 (29.1%) and S2 on **13/13** (24.1%). Excluding three topologies with Peak CPU p95 $> 80\%$ retains the gain on $n = 10$ unsaturated topologies (8/10 wins, HL $+0.141$, $p = 0.0068$). Dedicated P-core pinning kept Peak CPU at 101% (confirming intra-container GIL load, S2 winning 3/3), while a near-zero service-time control measured an unmodelled 0.65–3.36 ms DDS/OS transport floor (Table S18) [F].

![Figure 3](../../figures/fig4_latency.png)

**Figure 3.** Steady-state p50 latency error per topology in blinded H2.1-rep [S2-rep] (39/39 valid runs, 5-seed median), S0 (open) to S2 (filled); dashed line: 25% tolerance (4/13 above). †OSS-inspired; `cloud_microservices` ($\kappa = 0.74$) excluded

**Causal ablation and CPU-bound contention control [F].** Because S0 $\to$ S2 bundles four changes and default sleep stubs incur no inter-app CPU contention, Table 5 separates mechanisms (Table S21). On the 39 archived sleep-stub traces (Table 5a), S1 already meets 35% p95 on 13/13, RNG adds nothing, and **broker-relay stations alone (S2$_{\mathrm{brokers}}$) drive 97% of the p50 gain** ($p = 0.0017$), whereas host-CPU pools (S2$_{\mathrm{full}}$) add zero further sleep-stub benefit ($p = 0.632$). Under genuine 1-core CPU-burning caps (`service_work="cpu"`, `cpu_cores=1`; Table 5b), adding host-CPU stations cuts **p95 error on 3/4 topologies** and **p50 on the two most contended** (`realworld_edgex`, `realworld_trainticket`); at moderate load (`tiny_system`, `atm`), S2$_{\mathrm{brokers}}$ beats S2$_{\mathrm{full}}$ on p50 because Linux CFS time-shares preemptively whereas SimPy's `PriorityResource` serialises full service times.

**Table 5.** Causal decomposition of latency fidelity [F]: (a) five-arm ablation on archived sleep-stub H2.1-rep traces ($n = 13$, 5-seed median); (b) Docker `service_work="cpu"` contention control with `cpu_cores=1` caps (4 topologies $\times$ 3 reps; Table S21)

| Arm (cumulative additions) | Med p50 err | $\le 25\%$ | Med p95 err | $\le 35\%$ | Step p50 HL ($p$) |
| --- | --- | --- | --- | --- | --- |
| S0 (published $I_{\mathrm{dyn}}$) | 0.358 | 0/13 | 0.291 | 11/13 | — |
| S1 (+ DDS deadline semantics) | 0.335 | 1/13 | 0.220 | 13/13 | $+0.026$ ($0.0005$) |
| S1$_{\mathrm{rng}}$ (+ per-process RNG, replicas) | 0.361 | 0/13 | 0.226 | 13/13 | $-0.008$ ($0.849$) |
| **S2$_{\mathrm{brokers}}$ (+ broker-relay stations)** | **0.201** | 8/13 | **0.205** | 13/13 | **$+0.145$ ($0.0017$)** |
| S2$_{\mathrm{full}}$ (+ shared host-CPU pool) | 0.226 | 9/13 | 0.241 | 13/13 | $-0.004$ ($0.632$) |
| Topology (max stations/core; peak CPU) | S0 p50 | S2$_{\mathrm{brokers}}$ p50 | S2$_{\mathrm{full}}$ p50 | S2$_{\mathrm{brokers}}$ p95 | S2$_{\mathrm{full}}$ p95 |
| `tiny_system` (5/core; 82.1%) | 0.641 | **0.292** | 0.441 | 0.308 | **0.118** |
| `atm` (6/core; 91.4%) | 0.713 | **0.395** | 0.451 | **0.302** | 0.371 |
| `realworld_trainticket` (5/core; 104.7%) | 0.938 | 0.881 | **0.758** | 0.972 | **0.889** |
| `realworld_edgex` (8/core; 101.0%) | 0.741 | 0.516 | **0.227** | 0.801 | **0.661** |

*\**(a) Five-arm ablation on archived sleep-stub H2.1-rep traces ($n = 13$ full-rate topologies)***

*\**(b) Docker CPU-bound contention control (`service_work="cpu"`, `cpu_cores=1` per host, 3 reps)***

**Partitions, crashes vs. closed-form references and standalone DDS pipeline [S1, S2, PH, F].** Across seven Docker topologies (10 s `tc` host cuts plus a 10 s `SW0` switch crash on `atm_two_tier` exercising Rule 7; Table S13) [F], partitions exposed *two* competing unmodelled Cyclone DDS mechanisms: *SPDP peer rediscovery lag* (medians 0.21–4.39 s, extending `BEST_EFFORT` outages to 11.8–12.7 s) and *RTPS reliable retransmission on heal* (shortening `RELIABLE` outages below 10 s, down to zero loss on a 3 s cut). Adding calibrated scalar $\hat\tau_{\mathrm{redisc}} = 0.59$ s improved held-out impact error on 3/5 topologies and cross-loss on 2/5, showing both mechanisms must be modelled jointly.

On crashes, Study 1's publisher contrast (H1) was inconclusive (HL $+0.014$; all arms and $\mathbf{R}$ at the $\rho \approx 0.92$–$0.93$ ceiling) [S1]. In Study 2 [S2], S2 ranked infrastructure crashes at $\rho = 0.979$ and $J = 1.000$ (H2.2a/b), yet closed-form $\mathbf{R}_{\mathrm{infra}}$ matches or exceeds S2 on Study 1's archived observations (Figure 4: median $\rho$ 0.993 vs. 0.984 in 6/8; $J$ 1.000 vs. 0.939 in 8/8; 42/42 brokers stalling none) and on Study 2's simulated side ($\rho = 0.993, J = 0.964$; Table S11) [PH]—proving H2.2 is shared-construction consistency, not fidelity. Re-scoring Study 1 under Study 2's stall rule lifts `healthcare` $J$ from 0.28 to 0.90, and publisher omissions (H2.4) were not significant [S2].

![Figure 4](../../figures/fig5_infra.png)

**Figure 4.** Infrastructure crashes on Study 1 [S1, PH]: S2 (circle) vs. closed-form $\mathbf{R}_{\mathrm{infra}}$ (diamond) against observed counterpart; $\mathbf{R}_{\mathrm{infra}}$ matches or beats S2 on stalls in 8/8 and ranking in 6/8

To probe beyond timing stubs, we tested an independently authored four-container Cyclone DDS robotics pipeline (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`; real IDL structs, SHA-256 CPU work, zero SaG imports, manually instrumented; Table S15) [F]. Calibrating from one 35 s trace cut disjoint delivery error to 0.000, p50 error $20.3 \to 0.37$ (still $> 25\%$ because the DDS/OS floor dominates sub-2 ms CPU work) and p95 error $28.9 \to 0.096$ (9.6%, within 35%). After fixing the `trigger_policy` defect (§6.1), reactive $I_{\mathrm{dyn}}$ matched all three host-crash impacts within 0.004 and stall sets exactly ($J = 1.0$, capturing the downstream `planner` stall), while S2M recovered `planner` $\to$ `all_of` and `sensor` $\to$ `periodic` directly from the crash trace. A 10 s `tc` partition showed 2.26 s rediscovery lag; transferring $\hat\tau_{\mathrm{redisc}} = 0.59$ s cut outage error $1.70 \to 1.10$ s. Table 6 summarises all registered hypotheses and replications.

**Table 6.** Registered hypotheses, faithful replications and evidence classes [S1, S2, S2-rep]. With $n/n$ wins, exact Wilcoxon returns its minimum attainable $p$, adding no information beyond the sign count

| Hypothesis | Wins | Effect: HL [95% CI] | Decision | Evidence type |
| --- | --- | --- | --- | --- |
| H1: S2 vs. S0, publisher ranking [S1] | 6/8 | $+0.014$ [$-0.002$, $+0.094$] | inconclusive | shared construction |
| **H2.1-rep**: p50 error S0 $-$ S2 [S2-rep]<sup>a</sup> | **11/13** | **$+0.150$ [$+0.071$, $+0.228$]** | **better** | partially independent<sup>b</sup> |
| H2.2a: infrastructure $\rho - 0.85$ [S2]* | 14/14 | $+0.124$ [$+0.108$, $+0.139$] | favourable* | consistency |
| H2.2b: infrastructure $J - 0.85$ [S2]* | 14/14 | $+0.150$ [$+0.150$, $+0.150$] | favourable* | consistency |
| **H2.3-rep**: delivery S2 $-$ S3 [S2-rep]<sup>a</sup> | **14/14** | **$+0.078$ [$+0.021$, $+0.174$]** | **confirmed** | parameter recovery |
| H2.4: omission vs. crash ref [S2]* | – | $+0.0003$ [$-0.0006$, $+0.0021$] | not significant | independent |

*\*Study 2 ran with protocol deviations (Table S12); unreplicated rows remain qualified. <sup>a</sup>Supersedes Study 2's deviated runs (H2.1: 11/13, HL $+0.135$; H2.3: 14/14, HL $+0.096$) with full blinding, validity checks and archived traces (39/39 and 28/28 valid; $n=10$ unsaturated H2.1-rep: 8/10, HL $+0.141$, $p=0.0068$). <sup>b</sup>Broker relays drive 97% of sleep-stub gain; CPU-capped controls isolate host-CPU contention (Table 5).*

### RQ4: Cost of the twin's services and counterpart

Table 7 spans sub-second commit checks to multi-hour sweeps. On `atm`, `hybrid-verify` probed 8 of 39 screened targets in 107.4 min ($\approx 5\times$ cheaper than exhaustive probing; $\rho = 1.000$ on primary crash targets, logging 5 unsupported host-omission caveats), confirming that tiering graph checks per commit, $I_{\mathrm{dyn}}$ per change set, shortlisted Docker probes at milestones and full sweeps periodically keeps verification tractable.

**Table 7.** Measured single-machine cost of twin services and counterpart ([P], last row [S1, S2, S2-rep])

| Artefact | Workload | Cost |
| --- | --- | --- |
| Change gate (analysis + checks) | ATM scale family, 29–444 components | 0.01–1.01 s |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152) | 0.06–0.45 s |
| Queue-flow simulator ($I_{\mathrm{dyn}}$) | per fault (`atm`/`av`); 5-seed whole corpus | 1.5–4.3 s (12.7 CPU-h) |
| Hybrid verification (in-process / Docker) | `tiny_system` (17); `atm` (39 screened, 8 probed $\times$ 3) | 54.2 s; 107.4 min |
| Counterpart sweeps (Docker + DDS) | 1 run; H2.3-rep (28); H2.1-rep (39); Study 2 (853); Study 1 (2,738) | $\approx$71 s; 34.9 m; 47.4 m; 18.0 h; $\approx$56 h |
