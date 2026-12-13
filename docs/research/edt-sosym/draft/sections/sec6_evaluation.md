## Evaluation

Provenance tags mark evidence sources throughout this section: **[P]** prototype tests and runs, **[S1]** registered Study 1, **[S2]** deviated Study 2 (§5.2), **[S2-rep]** blinded replications H2.1-rep and H2.3-rep (Online Resource 1, Tables S16, S20), **[PH]** post-hoc analyses (Tables S11, S22–S24), and **[F]** Docker follow-ups, ablations, controls, native MQTT evaluations and standalone apps (Tables S13–S15, S17–S19, S21–S27). Our byte-reproducible corpus [15] spans four subject groups: a synthetic 74-component ATM model with its switch variant (`atm_two_tier`) and 5-member scale family (29–444 components); eleven generated domain topologies plus two excluded pilot systems; five hand-curated OSS-inspired topologies (Autoware, EdgeX, Home Assistant, Train-Ticket and cloud microservices; §7.3); and three independently authored DDS and MQTT applications (§6.3).

### RQ1: Consistency across twin artefacts [P]

Consistency is tested rather than formally proved. A suite of 145 automated tests (Online Resource 1, Table S6) verifies WF1–WF3 enforcement across all 25 committed scenario and network JSON models (20,207 structural edges, including malformed-graph and cyclic-`uses` rejection), rule-by-rule `depends_on` parity across simulator and repositories, substrate separation, byte-identical regeneration, M2S P1–P4 across DDS and MQTT (44 tests), `hybrid-verify` contracts, blinding guards and nominal-relative drift checks. These checks caught and pinned three silent defects: incomplete simulator re-derivation (covering only one of seven rules and silently zeroing $I_M$ scores), Rule 1 double counting of topics reachable both directly and via a library (shifting weights up to $\Delta w = 0.374$ on `av`), and an unrecognised `trigger_policy` schema key on the linear standalone DDS pipeline that defaulted `all_of` to `any_of` (causing a spurious $J = 0.50$ stall mismatch; §6.3).

### RQ2: Calibration identifiability, recovery and drift sensitivity

**Identifiability and blinded recovery [P, S1, S2, S2-rep].** On synthetic ATM, S2M recovers topic rates within 3%, service means and CVs within 1%, and observable trigger policies at 100%, while abstaining on staleness windows and periodic burstiness. Study 1's unperturbed runs already had zero delivery error on 7 of 8 scenarios (H5 not significant). Under misspecification ($+50\%/-35\%$ on 40% of topic rates, $2\times$ busiest-host service time), calibration on three Docker counterparts cut delivery error by 77–96% with monotonic three-window EMA convergence (Online Resource 1, Table S8). Superseding deviated H2.3 ($8.2\% \to 1.8\%$), blinded H2.3-rep (28/28 valid; Table S20) confirms that calibrated S3 lowers disjoint delivery error on all 14 topologies: 5-seed median error drops from 6.2% to 1.8% (HL $+0.078$, 95% confidence interval (CI) [$+0.021$, $+0.174$], $p = 0.00012$), while median p50 latency error drops from 0.360 to 0.284. Because these perturbations act on shared-plan parameters (Table 5), H2.3-rep validates S2M as a parameter-recovery round trip through real Cyclone DDS rather than independent fidelity.

**Raw versus nominal-relative drift detection [PH, F, P].** Table 6 compares three batch drift detectors. Single-host transport offsets push raw simulator-versus-observation p50 errors past 25%, causing declared defaults to trigger false positives (FPs) on 100% of nominal baselines (Table S11c). Our Study 1 cross-validation (CV) pool pairs held-out nominal reps 3–4 against eight archived H2.3 Docker runs disjoint from reps 0–2 baseline fitting (Table S14). Noise-calibrated tolerances hold nominal FPs to 0/11 topologies (Clopper–Pearson 95% CI [0.0%, 28.5%]) with 11/11 rate-plus-service true positives ([71.5%, 100%]), but inflate raw p50 tolerances to 57–105% (median 72%; 104.8% on `microservices`, 99.4% on `healthcare`) and p95 to 45–86%, reducing H2.3 latency recall to 5/8 (Study 1 CV) and 3/4 (fresh Docker).

Nominal-relative drift (§4.2, Table S24) eliminates this inflation: on Study 1 CV ($n = 8$), tolerances remain at the declared 25%/35% floors on all eight topologies, FPs stay 0/8 (95% CI [0.0%, 36.9%]), and H2.3 latency recall rises from 5/8 to 8/8 ([63.1%, 100%]). In a pure service-slowdown sweep ($1.25\times$–$3.00\times$; Tables S19, S24) across six Docker topologies including high-tolerance `microservices` and `healthcare`, nominal-relative drift doubles unsaturated $1.25\times$ ($u = 0.81$) pure latency-only recall (2/6 to 4/6, 0/6 delivery) and reaches 6/6 by $1.50\times$ (Table 6). Same-session FPs remain 0/11, whereas one cross-session FP on saturated (101% CPU) `autoware` against week-old baselines shows that nominal references must match host session load. Under a *periodic* $\to$ *all-of* shift, the residual diagnostic recovered *all-of* on 2 of 3 topologies and *any-of* on `atm` [P].

**Table 6.** Comparison of batch drift detectors across Study 1 CV ($n=8$) and the 6-topology pure service-slowdown sweep ([PH, F]; Online Resource 1, Tables S11c, S14, S19, S24)

| Detector configuration | p50 / p95 tol. | Nominal FP | H2.3 lat. recall | $1.25\times$ lat. | $1.50\times$ lat. |
| --- | --- | --- | --- | --- | --- |
| Declared defaults (sim. vs. obs.) | 25% / 35% | 100% (fails) | — | — | — |
| Noise-calibrated (sim. vs. obs.) | 57–105% / 45–86% | 0/11 | 5/8 (62.5%) | 2/6 | 4/6 |
| **Nominal-relative (obs. vs. nom.)** | **25% / 35% (floor)** | **0/11 same-sess.<sup>a</sup>** | **8/8 (100%)** | **4/6** | **6/6 (100%)** |

*<sup>a</sup>0/8 Study 1 CV + 0/3 fresh Docker baselines; 1 cross-session FP occurred on saturated 101%-CPU `autoware` against week-old baselines.*

### RQ3: Agreement and divergence on independent behaviour

**Steady-state latency and the broker-relay confound [S1, S2, S2-rep, PH, F].** Superseding deviated H2.1 ($37.6\% \to 25.8\%$), blinded H2.1-rep (39/39 valid; Table S16) confirms that S2 lowers p50 error on 11 of 13 full-rate topologies (median $35.8\% \to 22.6\%$; HL $+0.150$, 95% CI [$+0.071$, $+0.228$], $p = 0.0012$), though 4 of 13 stay above 25% and two (`healthcare`, `iot_smart_city`) degrade slightly (Fig. 3). On p95, S0 meets 35% on 11/13 (median 29.1%) while S2 meets it on 13/13 (24.1%). Excluding the three topologies above 80% Peak CPU p95 (`autoware_ros2` 101.1%, `edgex` 101.5%, `homeassistant` 102.3%) under our pre-specified narrowing rule leaves $n = 10$ unsaturated topologies ($\le 58.8\%$ CPU), where H2.1 still holds (8/10 wins, $37.9\% \to 23.7\%$, HL $+0.141$, 95% CI [$+0.040$, $+0.227$], $p = 0.0068$). P-core pinning kept Peak CPU at 101% (confirming intra-container GIL load; S2 3/3), and a near-zero service-time control measured an unmodelled 0.65–3.36 ms DDS/OS floor (Table S18).

![Figure 3](../../figures/fig4_latency.png)

**Figure 3.** Steady-state p50 latency error per topology in blinded H2.1-rep [S2-rep] (39/39 valid runs, 5-seed median), S0 (open) to S2 (filled); dashed line: 25% tolerance (4/13 above). †OSS-inspired; `cloud_microservices` ($\kappa = 0.74$) excluded

Decomposing S0 $\to$ S2 reveals a *broker-relay confound* (Table 7; Online Resource 1, Tables S21–S22). In the five-arm ablation (Table 7a), broker-relay stations alone (S2$_{\mathrm{brokers}}$) produce 97% of the p50 gain ($p = 0.0017$) while host-CPU pools add zero sleep-stub benefit ($p = 0.63$). Because `BrokerRelay` sleeps for the plan's `service_mean_s` (§4.1), that gain reflects matching shared-plan sleep times rather than independent transport. Signed residuals (Table S22a) explain both regressions: `healthcare` (59.1 ms) and `iot_smart_city` (38.8 ms) have the longest plan broker times (vs. 2.7–3.1 ms on `edgex` and `atm`), flipping routed bias from negative under S0 ($-28.4\%$, $-22.5\%$) to positive overshoot ($+21.6\%$, $+13.3\%$).

Two controls separate genuine middleware and CPU contention. Stripping `Broker` vertices on four topologies (`atm`, `healthcare`, `iot_smart_city`, `realworld_edgex`; 24 Docker runs, Table S22b) yields native brokerless DDS: under sleep stubs, S0/S1 already reach 16.4–29.8% p50 error (21.0–24.7% p95 under S1) with no S2 gain (25.5–28.6%); under single-core CPU caps, S0/S1 degrade to 32.6–71.6% while S2 improves 3 of 4 topologies (`iot_smart_city` $0.716 \to 0.342$, `atm` $0.689 \to 0.540$, `edgex` $0.337 \to 0.185$) yet overshoots `healthcare` ($0.326 \to 0.697$) and `edgex` p95 ($0.148 \to 1.914$). On brokered single-core CPU caps (Table 7b), S2 similarly improves p95 on 3/4 and heavily contended p50 on 2/4 while degrading moderate-load p50 (`tiny_system`, `atm`) because SimPy's `PriorityResource` serialises full service times non-preemptively whereas Linux CFS time-shares.

**Table 7.** Causal decomposition of latency fidelity [PH, F]: (a) five-arm ablation on archived sleep-stub H2.1-rep traces ($n = 13$, 5-seed median); (b) diagnostic single-core CPU-bound contention control (1 core per host, 4 topologies $\times$ 3 reps; Online Resource 1, Tables S21–S22)

| Arm (cumulative additions) | Med p50 err | $\le 25\%$ | Med p95 err | $\le 35\%$ | Step p50 HL ($p$) |
| --- | --- | --- | --- | --- | --- |
| S0 (published $I_{\mathrm{dyn}}$) | 0.358 | 0/13 | 0.291 | 11/13 | — |
| S1 (+ DDS deadline semantics) | 0.335 | 1/13 | 0.220 | 13/13 | $+0.026$ ($0.0005$) |
| S1$_{\mathrm{rng}}$ (+ per-process RNG, replicas) | 0.361 | 0/13 | 0.226 | 13/13 | $-0.008$ ($0.85$) |
| **S2$_{\mathrm{brokers}}$ (+ broker-relay stations)** | **0.201** | 8/13 | **0.205** | 13/13 | **$+0.145$ ($0.0017$)** |
| S2 (+ shared host-CPU pool) | 0.226 | 9/13 | 0.241 | 13/13 | $-0.004$ ($0.63$) |
| Topology (max stations/core; peak CPU) | S0 p50 | S2$_{\mathrm{brokers}}$ p50 | S2 p50 | S2$_{\mathrm{brokers}}$ p95 | S2 p95 |
| `tiny_system` (5/core; 82.1%) | 0.641 | **0.292** | 0.441 | 0.308 | **0.118** |
| `atm` (6/core; 91.4%) | 0.713 | **0.395** | 0.451 | **0.302** | 0.371 |
| `realworld_trainticket` (5/core; 104.7%) | 0.938 | 0.881 | **0.758** | 0.972 | **0.889** |
| `realworld_edgex` (8/core; 101.0%) | 0.741 | 0.516 | **0.227** | 0.801 | **0.661** |

*\**(a) Five-arm ablation on archived sleep-stub H2.1-rep traces ($n = 13$ full-rate topologies)***

*\**(b) Brokered single-core CPU-bound diagnostic (`service_work="cpu"`, `cpu_cores=1`, 3 reps)***

**Network partitions and crash rankings [S1, S2, PH, F].** Across seven Docker topologies combining 10 s `tc` host cuts with a 10 s `SW0` switch crash on `atm_two_tier` exercising Rule 7 (Table S13), partitions exposed two competing Cyclone DDS behaviours: Simple Participant Discovery Protocol (SPDP) peer rediscovery added 0.21–4.39 s median lag (extending `BEST_EFFORT` outages to 11.8–12.7 s), whereas Real-Time Publish–Subscribe (RTPS) reliable writer-cache replay shortened `RELIABLE` outages below 10 s (down to zero loss on a 3 s cut). Adding scalar $\hat\tau_{\mathrm{redisc}} = 0.59$ s improved held-out $I_{\mathrm{dyn}}$ impact on 3 of 5 topologies and cross-loss on 2 of 5, confirming both mechanisms require joint modelling.

Benchmarking all model tiers against Study 1 observed crashes ($n = 8$; Table S23) separates criticality prioritisation from traffic loss. QoS-weighted static and graph tiers—$G_{\mathrm{an}}$ in-degree/PageRank ($\rho = 0.399$–$0.441$ publisher, $0.641$–$0.649$ infrastructure), $I^*$ ($\rho = 0.485$ publisher) and $I_{\mathrm{comp}}$ ($\rho = 0.467$ / $0.493$)—rank by $w(t)$ rather than raw rate $r_t$ (§7). Once rates enter, closed-form $\mathbf{R}$ ($\rho = 0.931$ vs. S2 $0.916$; H1 inconclusive) and $\mathbf{R}_{\mathrm{infra}}$ match or beat $I_{\mathrm{dyn}}$: in Fig. 4, $\mathbf{R}_{\mathrm{infra}}$ matches or beats S2 on ranking in 6/8 ($\rho = 0.993$ vs. $0.984$) and stall sets in 8/8 ($J = 1.000$ vs. $0.939$; 42/42 brokers stalling none; Table S11), confirming Study 2's H2.2a/b ($\rho = 0.979$, $J = 1.000$) as *shared-construction consistency*. Re-scoring Study 1 under Study 2's stall rule lifts `healthcare` $J$ from 0.28 to 0.90; publisher omissions (H2.4) were not significant.

![Figure 4](../../figures/fig5_infra.png)

**Figure 4.** Infrastructure crashes on Study 1 [S1, PH]: S2 (circle) vs. closed-form $\mathbf{R}_{\mathrm{infra}}$ (diamond) against observed counterpart; $\mathbf{R}_{\mathrm{infra}}$ matches or beats S2 on stalls in 8/8 and ranking in 6/8

**Native MQTT 5.0 brokered back-end [F].** To eliminate synthetic DDS relay sleeps, we compiled three brokered corpus topologies onto native Eclipse Mosquitto 2.0.21 via `–transport mqtt` (36.4 min; Table 8; Online Resource 1, Table S26): `realworld_homeassistant` (6 hosts, 3 brokers on `N0`), `realworld_edgex` (6 hosts, 3 brokers on `N0`) and `healthcare` (9 hosts, 3 brokers across `N3`/`N7`). Replacing Python relays with C Mosquitto cut peak CPU sharply ($102.3\% \to 40.9\%$ on `homeassistant`, $101.5\% \to 58.4\%$ on `edgex`) while exposing synthetic plan-time overshoot on `healthcare` (50.0–59.1 ms plan times vs. 5.5–11.6 ms real Mosquitto transit). Naively assigning observed sojourn $\bar{W}_b$ as broker service time triggered $\rho > 1$ queue blow-up on 315 Hz `homeassistant` `B0`; M/M/1 inversion (S3$_{\mathrm{transit}}$; §4.2) restored stability and beat S2 and S3$_{\mathrm{abstain}}$ across all three topologies on both p50 and p95 (Table 8).

Across 13 `mosquitto` `SIGKILL` and host `docker kill` probes, stall sets matched exactly ($J = 1.000$ on 13/13; 15/15 on `homeassistant` `N0`, 9/9 on `edgex` `N0`) and `edgex` impacts agreed within $\le 0.017$, yet two architectural divergences surfaced. On `homeassistant`, crashing `B0` exposed *standby-broker calibration blindness*: standby `B2` carried zero nominal traffic, so S2M abstained and kept its 6.08 ms plan time, saturating $I_{\mathrm{dyn}}$ on failover (0.899 vs. real 0.179, $\mathbf{R}_{\mathrm{infra}}$ 0.180). On `healthcare`, crashing `B0` or `N7` caused *broker-mediated replica split-brain*: replica heartbeats routed through `B0` disappeared, causing all 20 warm-standby replicas to promote together and double deliveries (obs $-0.142$ vs. sim 0.235; `N7` obs 0.353 vs. sim 0.552), a coupling hazard absent from peer-to-peer DDS. Under 10 s `tc` broker-host cuts, all cross-partition streams resumed (9/9, 11/11, 18/18) with 0.68–2.14 s keepalive reconnect lag, and QoS 1 buffering shortened `healthcare`'s outage to 6.20 s (Table 8).

**Table 8.** Native Eclipse Mosquitto 2.0.21 M2S back-end evaluation across three brokered corpus topologies ([F]; 35 s runs, 3 steady-state reps, 2 fault/partition reps; Online Resource 1, Table S26)

| Topology (CPU p95; cav.) | p50: S0 / S2 / S3$_{\mathrm{abs}}$ / **S3$_{\mathrm{trn}}$** | p95: S2 / **S3$_{\mathrm{trn}}$** | Crash $J$ | 10 s `tc` lag (outage) | Key independent finding |
| --- | --- | --- | --- | --- | --- |
| `homeassistant` (40.9%; 5) | .382 /.353 /.370 / **.317** | .314 / **.222** | 4/4, 1.00 | 0.68 s (9.17 s) | Standby `B2` abstention causes sim failover saturation (0.899 vs. 0.179) |
| `edgex` (58.4%; 6) | .772 /.705 /.672 / **.420** | .618 / **.391** | 4/4, 1.00 | 0.89 s (10.14 s) | 4/4 crash $\|\Delta I\| \le 0.017$; 2 unrouted topics logged as caveats |
| `healthcare` (6.8%; 5) | .290 /.470 /.511 / **.309** | .295 / **.196** | 5/5, 1.00 | 2.14 s (6.20 s) | Synthetic 59 ms overshoot fixed by S3$_{\mathrm{trn}}$; `B0` crash triggers 20-replica split-brain |

**Three independently authored applications [F].** Beyond generated stubs, we tested two brokerless Cyclone DDS robotics apps (real Interface Definition Language (IDL) structs) and one native MQTT IoT mesh (two official `eclipse-mosquitto:2.0` containers plus five `paho-mqtt` services), all running GIL-releasing SHA-256 CPU work with zero SaG imports and manual JSONL tracing (Table 9; Online Resource 1, Tables S15, S25, S27). On the four-container linear DDS pipeline (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`), single-trace calibration brought p95 error to 9.6% (p50 stayed 36.8% near the sub-2 ms DDS/OS floor); after the `trigger_policy` fix (§6.1), reactive $I_{\mathrm{dyn}}$ matched all three host crashes within 0.004 ($J = 1.000$) and recovered `planner` $\to$ `all_of`. On the seven-container branching/fan-in DDS mesh (dual sensors feeding parallel `all_of`/`any_of` stages into `planner` and `safety`, six crashable hosts), $I_{\mathrm{dyn}}$ achieved $\rho = 1.000$ and 6/6 exact selective stalls (distinguishing `H_tracker`'s dual cascade from `H_lidar`'s branch cascade and surviving disjunctive paths), while S2M recovered both conjunctive and disjunctive policies. Corpus-calibrated $\hat\tau_{\mathrm{redisc}} = 0.59$ s lowered 10 s partition outage error on both DDS apps, though observed SPDP lags remained 2.26–2.46 s.

In the seven-container Mosquitto MQTT IoT mesh, `temp_sensor` (QoS 0) and `motion_sensor` (QoS 1) route via `B_ingest` to `env_aggregator` (`any_of`) and `hvac_controller` (`all_of`), actuating `building_actuator` via `B_control` (two Mosquitto brokers plus four app hosts). While S3$_{\mathrm{abstain}}$ retained synthetic broker times (p50 error 3.44), M/M/1-inverted S3$_{\mathrm{transit}}$ placed both p50 (21.4%) and p95 (23.8%) inside the declared 25%/35% tolerances with zero delivery error (Table 9). Across all six crashes, $I_{\mathrm{dyn}}$ achieved $\rho = 1.000$, 6/6 exact stalls and max residual $\le 0.007$ (separating `H_broker_ingest`'s dual cascade, 0.988 vs. 0.995, from `H_broker_control`'s non-stalling cut, 0.164 vs. 0.165); S2M recovered `hvac_controller` $\to$ `all_of` and abstained on `env_aggregator` because no single crash entered both partial- and total-staleness states. Isolating `H_broker_ingest` for 10 s exposed 1.18 s reconnect lag (10.89 s outage), and transferring the out-of-sample MQTT corpus median lag ($\hat\tau_{\mathrm{mqtt}} = 0.89$ s; Table 8) cut outage error from 0.86 s to 0.03 s (Table 9).

**Table 9.** Validation on three independently written applications—two brokerless Cyclone DDS and one native `eclipse-mosquitto:2.0` MQTT 5.0 mesh ([F]; Online Resource 1, Tables S15, S25, S27). All use SHA-256 CPU work and zero SaG imports

| Application | Cal. error (deliv. / p50 / p95) | Crash $\rho$ | Stall $J$ (max res.) | Recovered policies | 10 s partition err |
| --- | --- | --- | --- | --- | --- |
| 4-container DDS pipeline (3 hosts) | 0.000 / $20.3\!\to\!0.368$ / $28.9\!\to\!0.096$ | —<sup>a</sup> | 3/3, $1.000$ ($\le 0.004$) | `planner` $\to$ `all_of` | $1.70\!\to\!1.10$ s (lag 2.26 s) |
| 7-container DDS mesh (6 hosts) | 0.000 / $8.35\!\to\!0.468$ / $33.0\!\to\!0.389$ | **1.000** | **6/6, 1.000** ($\le 0.013$) | `planner_node` $\to$ `all_of`; `safety_node` $\to$ `any_of` | $1.37\!\to\!0.77$ s<sup>b</sup> (lag 2.46 s) |
| 7-container MQTT IoT mesh (2 brokers + 4 hosts) | 0.000 / $7.81\!\to\!\mathbf{0.214}$ / $3.89\!\to\!\mathbf{0.238}$ | **1.000** | **6/6, 1.000** ($\le 0.007$) | `hvac_controller` $\to$ `all_of` (`env_aggregator` abstained<sup>c</sup>) | $0.86\!\to\!0.03$ s<sup>d</sup> (lag 1.18 s) |

*<sup>a</sup>Spearman $\rho$ omitted for $n < 5$ (§5.1). <sup>b</sup>Cross-loss error drops $0.046 \to 0.026$. <sup>c</sup>No single crash enters both partial- and total-staleness states for `any_of`. <sup>d</sup>Out-of-sample transfer of 3-topology MQTT median lag ($\hat\tau_{\mathrm{mqtt}} = 0.89$ s; rel-loss error $0.029 \to 0.001$; in-sample $\hat\tau = 1.18$ s gives 0.32 s).*

Table 10 summarises all registered hypotheses, separating blinded confirmatory replications from deviated Study 2 rows.

**Table 10.** Registered hypotheses, blinded replications and evidence classes [S1, S2, S2-rep]. With $n/n$ wins, exact Wilcoxon returns its minimum attainable $p$, adding no information beyond the sign count

| Hypothesis | Wins | Effect: HL [95% CI] | Decision | Evidence type |
| --- | --- | --- | --- | --- |
| H1: S2 vs. S0, publisher ranking [S1] | 6/8 | $+0.014$ [$-0.002$, $+0.094$] | inconclusive | shared construction |
| **H2.1-rep**: p50 error S0 $-$ S2 [S2-rep]<sup>a</sup> | **11/13** | **$+0.150$ [$+0.071$, $+0.228$]** | **better** | mostly shared plan<sup>b</sup> |
| **H2.3-rep**: delivery S2 $-$ S3 [S2-rep]<sup>a</sup> | **14/14** | **$+0.078$ [$+0.021$, $+0.174$]** | **confirmed** | parameter recovery |
| H2.2a: infrastructure $\rho - 0.85$ [S2]* | 14/14 | $+0.124$ [$+0.108$, $+0.139$] | consistent* (ref-matched) | consistency |
| H2.2b: infrastructure $J - 0.85$ [S2]* | 14/14 | $+0.150$ [$+0.150$, $+0.150$] | consistent* (ref-matched) | consistency |
| H2.4: omission vs. crash ref [S2]* | – | $+0.0003$ [$-0.0006$, $+0.0021$] | not significant* | independent |

*\**(a) Registered and blinded confirmatory studies [S1, S2-rep]***

*\**(b) Unreplicated Study 2 rows (deviated execution, Online Resource 1, Table S12) [S2]***

*\*Study 2 ran with protocol deviations (Table S12); H2.2a/b are matched by closed-form $\mathbf{R}_{\mathrm{infra}}$ (Fig. 4). <sup>a</sup>Supersedes Study 2's deviated runs (H2.1: 11/13, HL $+0.135$; H2.3: 14/14, HL $+0.096$) with full blinding, validity checks and archived traces (39/39 and 28/28 valid; $n=10$ unsaturated H2.1-rep: 8/10, HL $+0.141$, $p=0.0068$). <sup>b</sup>`BrokerRelay` sleeps for the shared plan's `service_mean_s` (§4.1), driving 97% of H2.1-rep's sleep-stub gain; only the extra DDS hop and the brokerless/CPU-capped controls probe independent middleware and OS contention (Table 7, Table S22).*

### RQ4: Cost of the twin's services and counterpart [P, S1, S2, S2-rep]

Single-machine costs span five orders of magnitude, from sub-second commit checks to multi-hour counterpart sweeps (Table 11). On `atm`, `hybrid-verify` screened 39 faults in simulation and probed 8 shortlisted targets on Docker in 107.4 min—roughly $5\times$ cheaper than exhaustive probing—attaining $\rho = 1.000$ on primary crash targets while logging five unsupported host-omission caveats. This tiering supports graph checks per commit, $I_{\mathrm{dyn}}$ screening per change set, shortlisted Docker probes at milestones and full sweeps periodically.

**Table 11.** Measured single-machine cost of twin services and counterpart ([P], last row [S1, S2, S2-rep])

| Artefact | Workload | Cost |
| --- | --- | --- |
| Change gate (analysis + checks) | ATM scale family, 29–444 components | 0.01–1.01 s |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152) | 0.06–0.45 s |
| Queue-flow simulator ($I_{\mathrm{dyn}}$) | per fault (`atm`/`av`); 5-seed whole corpus | 1.5–4.3 s (12.7 CPU-h) |
| Hybrid verification (in-process / Docker) | `tiny_system` (17); `atm` (39 screened, 8 probed $\times$ 3) | 54.2 s; 107.4 min |
| Emulated counterpart sweeps (Docker + DDS) | 1 run; H2.3-rep (28); H2.1-rep (39); Study 2 (853); Study 1 (2,738) | $\approx$71 s; 34.9 m; 47.4 m; 18.0 h; $\approx$56 h |
| Native MQTT sweeps (Docker + Mosquitto) | M2S 3-topology sweep (44 runs); 7-container standalone IoT mesh (18 runs) | 36.4 m; 12.9 m |
