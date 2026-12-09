## Evaluation

We evaluate RQ1–RQ4 with provenance tags: **[P]** (prototype tests/runs), **[S1]** (registered Study 1), **[S2]** (Study 2, deviated; §5.2), **[S2-rep]** (blinded replications H2.1-rep, H2.3-rep; Tables S16, S20), **[PH]** (post-hoc analyses; Tables S11, S22–S24) and **[F]** (Docker follow-ups, ablations, controls and standalone DDS apps; Tables S13–S15, S17–S19, S21–S25). Our byte-reproducible corpus [15] spans a synthetic 74-component ATM model, a two-tier switch variant (`atm_two_tier`), a 5-member ATM scale family (29–444 components), eleven generated domain topologies, two excluded pilots (`tiny_system`, integration hub), five hand-curated OSS-inspired topologies (Autoware, EdgeX, Home Assistant, Train-Ticket, cloud microservices; §7.3) and two independently authored Cyclone DDS robotics applications (§6.3).

### RQ1: Consistency across twin artefacts

Consistency is *tested*, not formally proved: **135 automated tests** [P] (Table S6) verify WF1–WF3 enforcement across all 49 committed JSON files (40,164 structural edges), malformed-graph and cyclic-`uses` rejection, rule-by-rule `depends_on` parity across simulator and repositories, substrate separation, byte-identical scenario regeneration, M2S P1–P4 (34 tests), `hybrid-verify` contracts, blinding guards and baseline-relative drift checks. These tests caught and pin **three silent defects**: (1) a simulator re-derivation covering only one of seven rules (zeroing $I_M$); (2) an in-memory Rule 1 double count on topics reachable directly and via a library ($\Delta w = 0.374$ on `av`); and (3) a `trigger_policy` schema mismatch on the linear standalone DDS pipeline that silently defaulted `all_of` to `any_of`, causing a spurious $J = 0.50$ stall mismatch (§6.3).

### RQ2: Calibration identifiability, recovery and drift sensitivity

**Identifiability and blinded recovery [P, S1, S2, S2-rep].** On synthetic ATM, S2M recovers topic rates within 3%, service means/CVs within 1% and observable trigger policies at 100%, abstaining on staleness windows and periodic burstiness [P]; Study 1's unperturbed runs already had zero delivery error on 7/8 scenarios (H5 n.s.) [S1]. Under misspecification ($+50\%/-35\%$ on 40% of topic rates, $2\times$ busiest-host service time), calibration on three Docker counterparts cut delivery error by 77–96% with monotonic three-window EMA convergence (Table S8) [P]. Superseding Study 2's deviated H2.3 ($8.2\% \to 1.8\%$ [S2]), blinded **H2.3-rep** [S2-rep] (28/28 valid runs; Table S20) confirms S3 lowers disjoint delivery error on **14/14 topologies** (5-seed median $6.2\% \to 1.8\%$; HL $+0.078$, 95% confidence interval (CI) [$+0.021$, $+0.174$], $p = 0.00012$) while cutting p50 latency error $0.360 \to 0.284$. Because shifts act on shared-construction parameters (Table 4), H2.3-rep validates S2M as a parameter-recovery round trip through real Cyclone DDS rather than independent fidelity.

**Raw vs. baseline-relative drift detection [PH, F].** At declared defaults (Table S4), raw `detect_drift` flagged 100% of nominal baselines (Table S11c [PH]) because unmodelled single-machine transport offsets push baseline p50 errors past 25%. Because original Study 2 did not archive per-run traces, the Study 1 cross-validation drift pool evaluates held-out nominal reps 3–4 alongside eight post-Study-2 follow-up Docker runs re-executed and archived under Study 2's H2.3 misspecification settings [F], strictly disjoint from reps 0–2 baseline calibration (Table S14). Fitting `calibrate_tolerances` on three nominal runs suppresses scenario-level false positives to **0/11 unique topologies** (Clopper–Pearson 95% CI [0.0%, 28.5%]) with **11/11 rate+service TP** ([71.5%, 100%]; Table S14), but only by widening raw `latency_p50` tolerances to **57–105%** (median 72%; 104.8% on `microservices`, 99.4% on `healthcare`) and `latency_p95` to **45–86%**—reducing H2.3 latency-family recall to 5/8 (Study 1 CV) and 3/4 (fresh Docker).

Subtracting per-entity simulator bias via `detect_baseline_relative_drift` (§4.2, Table S24) eliminates this tolerance inflation: on Study 1 CV ($n = 8$) [PH], baseline-relative tolerances stay at the exact declared floors (**25.0% p50**, **35.0% p95** on 8/8), preserve **0/8 FP** (95% CI [0.0%, 36.9%]), and raise H2.3 latency-family recall from **5/8 (62.5%) to 8/8 (100%, [63.1%, 100%])**. Extending our pure service-slowdown dose-response sweep ($1.25\times$–$3.00\times$, zero rate shift; Table S19 + Table S24) [F] from 4 to **6 Docker topologies** by adding the two highest-tolerance models (`microservices` 103.4% and `healthcare` 102.6% raw p50 tolerances) confirms both the flaw in raw widening and its remedy: raw tolerances miss both high-tolerance topologies at $1.25\times$ (**2/6**) and $1.50\times$ (**4/6**), whereas baseline-relative drift keeps 25%/35% floors on all 6 topologies, doubles unsaturated $1.25\times$ ($u = 0.81$) pure latency-only recall (**2/6 $\to$ 4/6**, 0/6 delivery), and reaches **6/6 (100%)** latency recall by **1.50$\times$** (4/6 pure latency-only; 6/6 at $1.75\times$–$3.00\times$), with **0/11 same-session nominal FP** (0/8 Study 1 CV + 0/3 fresh `microservices`/`healthcare`/`tiny_system`; 1 cross-session FP occurred on saturated 101%-CPU `autoware` evaluated against week-old baselines, underscoring that nominal baselines must match host session conditions). Under a *periodic* $\to$ *all-of* shift, the residual diagnostic inferred *all-of* on 2/3 topologies and *any-of* on `atm` [P].

### RQ3: Agreement and divergence on independent behaviour

**Steady-state latency, broker-relay confound and controls [S1, S2, S2-rep, PH, F].** Superseding Study 2's deviated run ($37.6\% \to 25.8\%$ [S2]), blinded **H2.1-rep** [S2-rep] (39/39 valid runs; Table S16) confirms S2 lowers p50 error on **11/13** full-rate topologies (median $35.8\% \to 22.6\%$; HL $+0.150$, 95% CI [$+0.071$, $+0.228$], $p = 0.0012$), yet **4/13** remain above 25% and two (`healthcare`, `iot_smart_city`) worsen slightly (Figure 3). On p95 latency, S0 met 35% on 11/13 (29.1%) and S2 on **13/13** (24.1%). Under a pre-specified narrowing rule (narrowing H2.1 to CPU-saturated single-host emulation if $p \ge 0.05$, wins $< 8/10$ or $\mathrm{HL} < 0.05$), excluding the three topologies with Peak CPU p95 $> 80\%$ (`autoware_ros2` 101.1%, `edgex` 101.5%, `homeassistant` 102.3%) retains H2.1 on the $n = 10$ unsaturated topologies (Peak CPU p95 $\le 58.8\%$; 8/10 wins, median $37.9\% \to 23.7\%$, HL $+0.141$, 95% CI [$+0.040$, $+0.227$], $p = 0.0068$; Table S16). Dedicated P-core pinning kept Peak CPU at 101% (confirming intra-container GIL load, S2 winning 3/3), and a near-zero service-time control measured an unmodelled 0.65–3.36 ms DDS/OS floor (Table S18) [F].

![Figure 3](../../figures/fig4_latency.png)

**Figure 3.** Steady-state p50 latency error per topology in blinded H2.1-rep [S2-rep] (39/39 valid runs, 5-seed median), S0 (open) to S2 (filled); dashed line: 25% tolerance (4/13 above). †OSS-inspired; `cloud_microservices` ($\kappa = 0.74$) excluded

Decomposing S0 $\to$ S2 uncovers a crucial **broker-relay confound** (Table 5, Tables S21–S22):

- *Five-arm ablation and S2 regression diagnosis [PH, F]:* On the 39 archived sleep-stub traces (Table 5a), S1 already achieves 13/13 within 35% p95, RNG adds nothing, and **broker-relay stations alone (S2$_{\mathrm{brokers}}$) drive 97% of the p50 gain** ($p = 0.0017$), whereas host-CPU pools (S2$_{\mathrm{full}}$) add zero sleep-stub benefit ($p = 0.63$). Signed per-topic diagnosis (Table S22a) explains the two regressions: `healthcare` and `iot_smart_city` have the longest broker service times (59.1 ms and 38.8 ms vs. 2.7–3.1 ms on `edgex`/`atm`), causing S2$_{\mathrm{brokers}}$ to flip signed bias on routed topics from negative (S0: $-28.4\%$, $-22.5\%$) to positive ($+21.6\%$, $+13.3\%$), overshooting observed latency.
- *Native brokerless DDS control [F]:* Because OMG DDS is brokerless, H2.1-rep's sleep-stub gain reflects M2S-emulated broker relays (§4.1). Stripping all `Broker` vertices on four topologies (`atm`, `healthcare`, `iot_smart_city`, `realworld_edgex`; 24 Docker runs, Table S22b) confirms this: under `sleep` stubs, S0/S1 already attain 16.4–29.8% p50 error (21.0–24.7% p95 under S1) and S2$_{\mathrm{full}}$ adds no gain (25.5–28.6%). Under 1-core `cpu` caps (`cpu_cores=1`), however, S0/S1 degrade to 32.6–71.6% p50 error while S2$_{\mathrm{full}}$ cuts p50 error on **3/4 native brokerless topologies** (`iot_smart_city` $0.716 \to 0.342$, p95 $0.648 \to 0.268$; `atm` $0.689 \to 0.540$, p95 $0.512 \to 0.328$; `edgex` $0.337 \to 0.185$) while exposing non-preemptive queueing overshoots on `healthcare` ($0.326 \to 0.697$) and `edgex` p95 ($0.148 \to 1.914$).
- *Brokered 1-core CPU-contention diagnostic [F]:* Similarly, on four brokered topologies under `service_work="cpu"` (`cpu_cores=1`; Table 5b), S2$_{\mathrm{full}}$ cuts p95 error on 3/4 topologies and p50 error on the two most contended, yet large residuals remain (44–89% on `trainticket`/`edgex`) and S2$_{\mathrm{full}}$ degrades p50 at moderate load (`tiny_system`, `atm`) because Linux CFS time-shares preemptively whereas SimPy's `PriorityResource` serialises full service times.

**Table 5.** Causal decomposition of latency fidelity [F]: (a) five-arm ablation on archived sleep-stub H2.1-rep traces ($n = 13$, 5-seed median); (b) diagnostic 1-core CPU-bound contention control (`service_work="cpu"`, `cpu_cores=1`, 4 topologies $\times$ 3 reps; Tables S21–S22)

| Arm (cumulative additions) | Med p50 err | $\le 25\%$ | Med p95 err | $\le 35\%$ | Step p50 HL ($p$) |
| --- | --- | --- | --- | --- | --- |
| S0 (published $I_{\mathrm{dyn}}$) | 0.358 | 0/13 | 0.291 | 11/13 | — |
| S1 (+ DDS deadline semantics) | 0.335 | 1/13 | 0.220 | 13/13 | $+0.026$ ($0.0005$) |
| S1$_{\mathrm{rng}}$ (+ per-process RNG, replicas) | 0.361 | 0/13 | 0.226 | 13/13 | $-0.008$ ($0.85$) |
| **S2$_{\mathrm{brokers}}$ (+ broker-relay stations)** | **0.201** | 8/13 | **0.205** | 13/13 | **$+0.145$ ($0.0017$)** |
| S2$_{\mathrm{full}}$ (+ shared host-CPU pool) | 0.226 | 9/13 | 0.241 | 13/13 | $-0.004$ ($0.63$) |
| Topology (max stations/core; peak CPU) | S0 p50 | S2$_{\mathrm{brokers}}$ p50 | S2$_{\mathrm{full}}$ p50 | S2$_{\mathrm{brokers}}$ p95 | S2$_{\mathrm{full}}$ p95 |
| `tiny_system` (5/core; 82.1%) | 0.641 | **0.292** | 0.441 | 0.308 | **0.118** |
| `atm` (6/core; 91.4%) | 0.713 | **0.395** | 0.451 | **0.302** | 0.371 |
| `realworld_trainticket` (5/core; 104.7%) | 0.938 | 0.881 | **0.758** | 0.972 | **0.889** |
| `realworld_edgex` (8/core; 101.0%) | 0.741 | 0.516 | **0.227** | 0.801 | **0.661** |

*\**(a) Five-arm ablation on archived sleep-stub H2.1-rep traces ($n = 13$ full-rate topologies)***

*\**(b) Brokered 1-core CPU-bound diagnostic (`service_work="cpu"`, `cpu_cores=1` per host, 3 reps)***

**Partitions, crash tiers ($G_{\mathrm{an}}, I^*, I_{\mathrm{comp}}$ vs. $\mathbf{R** _{\mathrm{infra}}, I_{\mathrm{dyn}}$) and grey failure [S1, S2, PH, F].} Across seven Docker topologies (10 s `tc` host cuts plus a 10 s `SW0` switch crash on `atm_two_tier` exercising Rule 7; Table S13) [F], partitions exposed *two* competing unmodelled Cyclone DDS mechanisms: Simple Participant Discovery Protocol (SPDP) peer rediscovery lag (medians 0.21–4.39 s, extending `BEST_EFFORT` outages to 11.8–12.7 s) and Real-Time Publish–Subscribe (RTPS) reliable writer-cache retransmission on heal (shortening `RELIABLE` outages below 10 s, down to zero loss on a 3 s cut). Adding calibrated scalar $\hat\tau_{\mathrm{redisc}} = 0.59$ s improved held-out $I_{\mathrm{dyn}}$ impact error on 3/5 topologies and cross-loss on 2/5, showing both mechanisms must be modelled jointly.

On crashes, benchmarking all C1–C4 tiers against Study 1's archived observations ($n = 8$; Table S23) [PH] clarifies what each abstraction captures: QoS-weighted static/graph tiers—derived $G_{\mathrm{an}}$ weighted in-degree/PageRank (median $\rho = 0.399$–$0.441$ publisher, $0.641$–$0.649$ infrastructure), $I^*$ ($\rho = 0.485$ publisher) and $I_{\mathrm{comp}}$ throughput loss ($\rho = 0.467$ publisher, $0.493$ infrastructure)—rank by criticality $w(t)$ rather than raw message rate $r_t$. Once publication rates enter the model, closed-form $\mathbf{R}$ ($\rho = 0.931$ vs. S2 $0.916$; H1 inconclusive [S1]) and $\mathbf{R}_{\mathrm{infra}}$ (Figure 4: median $\rho$ 0.993 vs. S2 0.984 in 6/8; $J$ 1.000 vs. 0.939 in 8/8; 42/42 brokers stalling none; Table S11) match or exceed $I_{\mathrm{dyn}}$—proving Study 2's H2.2a/b ($\rho = 0.979$, $J = 1.000$ [S2]) reflects *shared-construction consistency*, not fidelity. Re-scoring Study 1 under Study 2's stall rule lifts `healthcare` $J$ from 0.28 to 0.90, and publisher omissions (H2.4) were not significant [S2].

![Figure 4](../../figures/fig5_infra.png)

**Figure 4.** Infrastructure crashes on Study 1 [S1, PH]: S2 (circle) vs. closed-form $\mathbf{R}_{\mathrm{infra}}$ (diamond) against observed counterpart; $\mathbf{R}_{\mathrm{infra}}$ matches or beats S2 on stalls in 8/8 and ranking in 6/8

**Two independently authored non-stub Cyclone DDS applications [F].** To probe beyond generated timing stubs, we evaluated two brokerless Cyclone DDS robotics apps using real Interface Definition Language (IDL) structs, SHA-256 CPU work, zero SaG imports and manual JSONL tracing:

1. *Four-container linear pipeline* (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`; Table S15): calibration from one 35 s trace cut disjoint delivery error to 0.000, p50 error $20.3 \to 0.368$ (above 25% due to the DDS/OS floor on sub-2 ms CPU work) and p95 error $28.9 \to 0.096$ (9.6%, within 35%). After fixing the `trigger_policy` defect (§6.1), reactive $I_{\mathrm{dyn}}$ matched all three host-crash impacts within 0.004 and stall sets exactly ($J = 1.0$), S2M recovered `planner` $\to$ `all_of` from the crash trace, and transferring $\hat\tau_{\mathrm{redisc}} = 0.59$ s cut 10 s partition outage error $1.70 \to 1.10$ s (2.26 s observed lag).
2. *Seven-container non-linear branching/fan-in mesh* (dual sensors `lidar`/`radar` feeding parallel `vision` (`all_of`) and `tracker` (`any_of`), converging into `planner` (`all_of`) and `safety` (`any_of`) before `actuator`; 6 crashable hosts, Table S25): calibration cut disjoint rate/delivery error to 0.000, p50 $8.35 \to 0.468$ and p95 $33.0 \to 0.389$ (sub-4 ms service times above the transport floor). Across all $n = 6$ host crashes (2 reps each), reactive $I_{\mathrm{dyn}}$ achieved **Spearman $\rho = 1.000$**, **exact selective stall sets ($J = 1.000$ on 6/6)**—capturing `H_tracker`'s dual cascade on `planner`+`safety`, `H_lidar`'s branch cascade on `vision`+`planner` while `tracker` survived on radar, and non-stalling `H_radar`/`H_planner` crashes—with max impact residual $\le 0.013$. S2M independently recovered **both** `planner_node` $\to$ `all_of` and `safety_node` $\to$ `any_of` from crash telemetry, and transferring $\hat\tau_{\mathrm{redisc}} = 0.59$ s on a 10 s `H_tracker` partition (2.46 s observed lag) cut outage error $1.37 \to 0.77$ s and cross-loss error $0.046 \to 0.026$.

Table 6 summarises all registered hypotheses, separating blinded confirmatory outcomes from deviated Study 2 rows.

**Table 6.** Registered hypotheses, blinded replications and evidence classes [S1, S2, S2-rep]. With $n/n$ wins, exact Wilcoxon returns its minimum attainable $p$, adding no information beyond the sign count

| Hypothesis | Wins | Effect: HL [95% CI] | Decision | Evidence type |
| --- | --- | --- | --- | --- |
| H1: S2 vs. S0, publisher ranking [S1] | 6/8 | $+0.014$ [$-0.002$, $+0.094$] | inconclusive | shared construction |
| **H2.1-rep**: p50 error S0 $-$ S2 [S2-rep]<sup>a</sup> | **11/13** | **$+0.150$ [$+0.071$, $+0.228$]** | **better** | partially independent<sup>b</sup> |
| **H2.3-rep**: delivery S2 $-$ S3 [S2-rep]<sup>a</sup> | **14/14** | **$+0.078$ [$+0.021$, $+0.174$]** | **confirmed** | parameter recovery |
| H2.2a: infrastructure $\rho - 0.85$ [S2]* | 14/14 | $+0.124$ [$+0.108$, $+0.139$] | consistent* (ref-matched) | consistency |
| H2.2b: infrastructure $J - 0.85$ [S2]* | 14/14 | $+0.150$ [$+0.150$, $+0.150$] | consistent* (ref-matched) | consistency |
| H2.4: omission vs. crash ref [S2]* | – | $+0.0003$ [$-0.0006$, $+0.0021$] | not significant* | independent |

*\**(a) Registered and blinded confirmatory studies [S1, S2-rep]***

*\**(b) Unreplicated Study 2 rows (deviated execution, Table S12) [S2]***

*\*Study 2 ran with protocol deviations (Table S12); H2.2a/b are matched by closed-form $\mathbf{R}_{\mathrm{infra}}$ (Figure 4). <sup>a</sup>Supersedes Study 2's deviated runs (H2.1: 11/13, HL $+0.135$; H2.3: 14/14, HL $+0.096$) with full blinding, validity checks and archived traces (39/39 and 28/28 valid; $n=10$ unsaturated H2.1-rep: 8/10, HL $+0.141$, $p=0.0068$). <sup>b</sup>Broker relays drive 97% of sleep-stub gain; native brokerless and CPU controls isolate host-CPU contention (Table 5, Table S22).*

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
