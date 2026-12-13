## Evaluation

Each evaluation subsection and table carries provenance tags identifying the source of evidence. Specifically, **[P]** denotes prototype tests and runs, **[S1]** registered Study 1, **[S2]** deviated Study 2 (§5.2), and **[S2-rep]** the blinded replications H2.1-rep and H2.3-rep (Tables S16, S20). Post-hoc analyses carry **[PH]** (Tables S11, S22–S24), while Docker follow-ups, ablations, controls, native MQTT evaluations and standalone applications carry **[F]** (Tables S13–S15, S17–S19, S21–S27).

Our byte-reproducible corpus [15] spans four subject groups:

- A synthetic 74-component ATM model, its two-tier switch variant (`atm_two_tier`) and a 5-member ATM scale family (29–444 components).
- Eleven generated domain topologies plus two excluded pilot systems (`tiny_system` and an integration hub).
- Five hand-curated OSS-inspired topologies: Autoware, EdgeX, Home Assistant, Train-Ticket and cloud microservices (§7.3).
- Three independently authored applications: two brokerless Cyclone DDS robotics deployments and one seven-container native Mosquitto MQTT IoT mesh (§6.3).

### RQ1: Consistency across twin artefacts [P]

Consistency is *tested*, not formally proved. A suite of **145 automated tests** (Table S6) checks WF1–WF3 enforcement across all 25 committed scenario/network JSON models (20,207 structural edges), including malformed-graph and cyclic-`uses` rejection. The same suite verifies rule-by-rule `depends_on` parity across simulator and repositories, substrate separation, byte-identical regeneration, M2S properties P1–P4 across DDS and MQTT (44 tests), `hybrid-verify` contracts, replication blinding guards and nominal-relative drift checks.

These checks caught and permanently pinned **three silent defects**:

1. *Incomplete simulator re-derivation:* Re-derivation covered only one of the seven rules, silently zeroing change-ripple scores in $I_M$.
2. *Rule 1 double counting:* The in-memory repository double-counted topics reachable both directly and through a library, shifting weights by up to $\Delta w = 0.374$ on `av`.
3. *Trigger-policy schema mismatch:* On the linear standalone DDS pipeline, an unrecognised schema key silently defaulted `all_of` to `any_of`, creating a spurious $J = 0.50$ stall mismatch (§6.3).

### RQ2: Calibration identifiability, recovery and drift sensitivity

**Identifiability and blinded parameter recovery [P, S1, S2, S2-rep].** On synthetic ATM, S2M recovers topic rates within 3%, service means and CVs within 1%, and observable trigger policies at 100%, while abstaining on staleness windows and periodic burstiness. Study 1's unperturbed runs already had zero delivery error on 7 of 8 scenarios (H5 not significant). Under rate and service-time misspecification ($+50\%/-35\%$ on 40% of topic rates and $2\times$ busiest-host service time), calibration on three Docker counterparts cut delivery error by 77–96% with monotonic three-window EMA convergence (Table S8).

Superseding Study 2's deviated H2.3 ($8.2\% \to 1.8\%$), blinded **H2.3-rep** (28/28 valid runs; Table S20) confirms that calibrated S3 lowers disjoint delivery error on **14 of 14 topologies**. The 5-seed median delivery error drops from 6.2% to 1.8% (HL $+0.078$, 95% confidence interval (CI) [$+0.021$, $+0.174$], $p = 0.00012$), while median p50 latency error drops from 0.360 to 0.284. Because these perturbations act on shared-construction parameters (Table 5), H2.3-rep validates S2M as a parameter-recovery round trip through real Cyclone DDS rather than independent fidelity.

**Raw vs. nominal-relative drift detection [PH, F, P].** Table 6 compares three batch drift configurations. Because unmodelled single-machine transport offsets push baseline p50 latency errors past 25%, declared defaults flag 100% of nominal baselines (Table S11c). To evaluate held-out drift without relying on Study 2's unarchived runs, our Study 1 cross-validation (CV) pool pairs held-out nominal reps 3–4 against eight post-Study-2 Docker runs archived under H2.3 misspecification, strictly disjoint from reps 0–2 baseline fitting (Table S14).

Fitting noise-calibrated tolerances on three nominal runs lowers false positives to **0/11 unique topologies** (Clopper–Pearson 95% CI [0.0%, 28.5%]) with **11/11** rate-plus-service true positives ([71.5%, 100%]). However, it achieves this only by widening raw p50 tolerances to **57–105%** (median 72%; 104.8% on `microservices`, 99.4% on `healthcare`) and p95 tolerances to **45–86%**. That widening cuts H2.3 latency-family recall to 5/8 (Study 1 CV) and 3/4 (fresh Docker).

Comparing new observations directly against nominal observed baselines via nominal-relative drift (§4.2, Table S24) removes the simulator's constant offset from the check and eliminates tolerance inflation. On Study 1 CV ($n = 8$), tolerances remain at the exact declared floors (**25.0% p50**, **35.0% p95** on 8/8) while false positives stay at **0/8** (95% CI [0.0%, 36.9%]). Meanwhile, H2.3 latency recall rises from **5/8 (62.5%) to 8/8 (100%, [63.1%, 100%])**.

To isolate pure latency sensitivity with zero rate shift, we extended our service-slowdown sweep ($1.25\times$–$3.00\times$; Tables S19, S24) from four to **six Docker topologies** by adding the two highest-tolerance models (`microservices` and `healthcare`, whose raw p50 tolerances reached 103.4% and 102.6%). Raw noise-calibrated tolerances miss both high-tolerance topologies at $1.25\times$ (2/6) and $1.50\times$ (4/6). Nominal-relative drift keeps 25%/35% floors on all six topologies, doubles unsaturated $1.25\times$ ($u = 0.81$) pure latency-only recall from **2/6 to 4/6** (0/6 delivery), and reaches **6/6 (100%)** by **1.50$\times$** (4/6 pure latency-only; 6/6 through $3.00\times$). Same-session nominal false positives stay **0/11** (0/8 Study 1 CV plus 0/3 fresh `microservices`, `healthcare` and `tiny_system`). One cross-session false positive occurred on CPU-saturated (101%) `autoware` evaluated against week-old baselines, confirming that nominal baselines must match host session conditions. Separately, under a *periodic* $\to$ *all-of* shift, the residual diagnostic recovered *all-of* on 2 of 3 topologies and *any-of* on `atm` [P].

**Table 6.** Comparison of batch drift detectors across Study 1 CV ($n=8$) and the 6-topology pure service-slowdown sweep ([PH, F]; Tables S11c, S14, S19, S24)

| Detector configuration | p50 / p95 tol. | Nominal FP | H2.3 lat. recall | $1.25\times$ lat. | $1.50\times$ lat. |
| --- | --- | --- | --- | --- | --- |
| Declared defaults (sim. vs. obs.) | 25% / 35% | 100% (fails) | — | — | — |
| Noise-calibrated (sim. vs. obs.) | 57–105% / 45–86% | 0/11 | 5/8 (62.5%) | 2/6 | 4/6 |
| **Nominal-relative (obs. vs. nom.)** | **25% / 35% (floor)** | **0/11 same-sess.<sup>a</sup>** | **8/8 (100%)** | **4/6** | **6/6 (100%)** |

*<sup>a</sup>0/8 Study 1 CV + 0/3 fresh Docker baselines; 1 cross-session FP occurred on saturated 101%-CPU `autoware` against week-old baselines.*

### RQ3: Agreement and divergence on independent behaviour

**Steady-state latency and the broker-relay confound [S1, S2, S2-rep, PH, F].** Superseding Study 2's deviated run ($37.6\% \to 25.8\%$), blinded **H2.1-rep** (39/39 valid runs; Table S16) confirms that S2 lowers p50 latency error on **11 of 13** full-rate topologies (median $35.8\% \to 22.6\%$; HL $+0.150$, 95% CI [$+0.071$, $+0.228$], $p = 0.0012$). Even so, **4 of 13** stay above the 25% tolerance and two (`healthcare`, `iot_smart_city`) worsen slightly (Figure 3). On p95 latency, S0 meets 35% on 11/13 (median 29.1%) whereas S2 meets it on **13/13** (24.1%).

We also applied a pre-specified narrowing rule that restricts H2.1 to CPU-saturated emulation if excluding saturated topologies yields $p \ge 0.05$, fewer than 8/10 wins, or $\mathrm{HL} < 0.05$. Removing the three topologies with Peak CPU p95 $> 80\%$ (`autoware_ros2` 101.1%, `edgex` 101.5%, `homeassistant` 102.3%) leaves $n = 10$ unsaturated topologies (Peak CPU p95 $\le 58.8\%$). On this subset, H2.1 still holds with 8/10 wins, median error falling from 37.9% to 23.7%, and HL $+0.141$ (95% CI [$+0.040$, $+0.227$], $p = 0.0068$; Table S16). Dedicated P-core pinning kept Peak CPU at 101% (confirming intra-container GIL load, S2 winning 3/3), and a near-zero service-time control measured an unmodelled 0.65–3.36 ms DDS/OS floor (Table S18).

![Figure 3](../../figures/fig4_latency.png)

**Figure 3.** Steady-state p50 latency error per topology in blinded H2.1-rep [S2-rep] (39/39 valid runs, 5-seed median), S0 (open) to S2 (filled); dashed line: 25% tolerance (4/13 above). †OSS-inspired; `cloud_microservices` ($\kappa = 0.74$) excluded

Decomposing S0 $\to$ S2 reveals a crucial **broker-relay confound** (Table 7; Tables S21–S22):

- *Five-arm ablation and regression diagnosis:* Across the 39 archived sleep-stub traces (Table 7a), S1 already achieves 13/13 within 35% p95, per-process RNG adds nothing, and **broker-relay stations alone (S2$_{\mathrm{brokers}}$) drive 97% of the p50 gain** ($p = 0.0017$). Host-CPU pools (S2) add zero sleep-stub benefit ($p = 0.63$). Because `BrokerRelay` sleeps for the shared deployment plan's `service_mean_s` before forwarding (§4.1), this 97% gain reflects matching shared-plan broker sleep times rather than independent network transport. Signed per-topic analysis (Table S22a) also explains both regressions. Because `healthcare` and `iot_smart_city` have the longest plan broker service times (59.1 ms and 38.8 ms vs. 2.7–3.1 ms on `edgex` and `atm`), S2$_{\mathrm{brokers}}$ flips routed-topic bias from negative under S0 ($-28.4\%$, $-22.5\%$) to positive overshoot ($+21.6\%$, $+13.3\%$).
- *Native brokerless DDS control:* Because OMG DDS is natively brokerless, H2.1-rep's sleep-stub gain reflects M2S-emulated broker relays (§4.1). Stripping all `Broker` vertices on four topologies (`atm`, `healthcare`, `iot_smart_city`, `realworld_edgex`; 24 Docker runs, Table S22b) confirms this mechanism. Under sleep stubs, S0 and S1 already reach 16.4–29.8% p50 error (21.0–24.7% p95 under S1), and S2 adds no improvement (25.5–28.6%). Under single-core CPU caps, however, S0/S1 degrade to 32.6–71.6% p50 error while S2 cuts p50 error on **3 of 4 native brokerless topologies**. Specifically, error drops on `iot_smart_city` ($0.716 \to 0.342$, p95 $0.648 \to 0.268$), `atm` ($0.689 \to 0.540$, p95 $0.512 \to 0.328$) and `edgex` ($0.337 \to 0.185$). At the same time, it exposes non-preemptive queueing overshoots on `healthcare` ($0.326 \to 0.697$) and `edgex` p95 ($0.148 \to 1.914$).
- *Brokered single-core CPU-contention diagnostic:* On four brokered topologies under single-core CPU caps (Table 7b), S2 lowers p95 error on 3 of 4 topologies and p50 error on the two most contended. Yet large residuals remain (44–89% on `trainticket` and `edgex`), and S2 degrades p50 at moderate load (`tiny_system`, `atm`) because Linux CFS time-shares preemptively whereas SimPy's `PriorityResource` serialises full service times.

**Table 7.** Causal decomposition of latency fidelity [PH, F]: (a) five-arm ablation on archived sleep-stub H2.1-rep traces ($n = 13$, 5-seed median); (b) diagnostic single-core CPU-bound contention control (1 core per host, 4 topologies $\times$ 3 reps; Tables S21–S22)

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

**Network partitions and discovery dynamics [F].** Across seven Docker topologies—combining 10 s `tc` host cuts with a 10 s `SW0` switch crash on `atm_two_tier` exercising Rule 7 (Table S13)—partitions exposed *two* competing unmodelled Cyclone DDS mechanisms. First, Simple Participant Discovery Protocol (SPDP) peer rediscovery introduced 0.21–4.39 s median lag, extending `BEST_EFFORT` outages to 11.8–12.7 s. Second, Real-Time Publish–Subscribe (RTPS) reliable writer-cache retransmission on heal shortened `RELIABLE` outages below 10 s (down to zero loss on a 3 s cut). Adding a calibrated scalar delay $\hat\tau_{\mathrm{redisc}} = 0.59$ s improved held-out $I_{\mathrm{dyn}}$ impact error on 3 of 5 topologies and cross-loss on 2 of 5, confirming that both mechanisms must be modelled jointly.

**Crash rankings: graph tiers vs. closed-form references [S1, S2, PH].** Benchmarking every model tier ($G_{\mathrm{an}}$, $I^*$, $I_{\mathrm{comp}}$, $\mathbf{R}$, $\mathbf{R}_{\mathrm{infra}}$ and $I_{\mathrm{dyn}}$) against Study 1's archived observations ($n = 8$; Table S23) clarifies what each abstraction captures. QoS-weighted static and graph tiers—$G_{\mathrm{an}}$ weighted in-degree/PageRank (median $\rho = 0.399$–$0.441$ publisher, $0.641$–$0.649$ infrastructure), $I^*$ ($\rho = 0.485$ publisher) and $I_{\mathrm{comp}}$ throughput loss ($\rho = 0.467$ publisher, $0.493$ infrastructure)—rank by criticality $w(t)$ rather than raw message rate $r_t$. As discussed in §7, this low delivery-loss correlation reflects their design role in change-impact and criticality prioritisation rather than a modelling defect.

Once publication rates enter the model, closed-form $\mathbf{R}$ ($\rho = 0.931$ vs. S2 $0.916$; H1 inconclusive) and $\mathbf{R}_{\mathrm{infra}}$ match or exceed $I_{\mathrm{dyn}}$. As Figure 4 shows, $\mathbf{R}_{\mathrm{infra}}$ beats or ties S2 on ranking in 6 of 8 topologies (median $\rho = 0.993$ vs. $0.984$) and on stall sets in 8 of 8 ($J = 1.000$ vs. $0.939$; 42/42 brokers stalling none; Table S11). This proves Study 2's H2.2a/b ($\rho = 0.979$, $J = 1.000$) reflects *shared-construction consistency*, not independent fidelity. Re-scoring Study 1 under Study 2's stall rule lifts `healthcare` $J$ from 0.28 to 0.90, and publisher omissions (H2.4) were not significant.

![Figure 4](../../figures/fig5_infra.png)

**Figure 4.** Infrastructure crashes on Study 1 [S1, PH]: S2 (circle) vs. closed-form $\mathbf{R}_{\mathrm{infra}}$ (diamond) against observed counterpart; $\mathbf{R}_{\mathrm{infra}}$ matches or beats S2 on stalls in 8/8 and ranking in 6/8

**Native MQTT 5.0 brokered back-end [F].** To eliminate DDS `BrokerRelay` sleep stubs on naturally brokered models, we compiled three corpus topologies—`realworld_homeassistant` (6 hosts, 3 brokers on `N0`), `realworld_edgex` (6 hosts, 3 brokers on `N0`, 2 unrouted topics logged as fallback caveats) and `healthcare` (9 hosts, 3 brokers across `N3`/`N7`, one of H2.1-rep's synthetic-broker regressions)—onto native Eclipse Mosquitto 2.0.21 daemons via `–transport mqtt` (36.4 min total; Table 8; Table S26). Four independent cross-middleware findings emerged:

1. *Lower host CPU and synthetic-broker overshoot:* Replacing DDS relays with C Mosquitto cut peak CPU from 102.3% to 40.9% on `homeassistant` and from 101.5% to 58.4% on `edgex` (`healthcare`: 6.8%). On `healthcare`, synthetic plan broker times (50.0–59.1 ms) overshot real Mosquitto transit (5.5–11.6 ms), degrading p50 error from 0.290 (S0) to 0.470 (S2) and 0.511 (S3 with default internal-broker abstention).
2. *M/M/1-inverted black-box transit calibration:* Naively setting single-server broker service time to observed sojourn $\bar{W}_b$ caused $\rho > 1$ queue blow-up on 315 Hz `homeassistant` `B0`. Applying M/M/1 inversion (§4.2) restored stability and beat both S2 and S3$_{\mathrm{abstain}}$ on **3 of 3** topologies for both p50 and p95 latency (Table 8; `healthcare` p50 $0.511 \to 0.309$, p95 $0.306 \to 0.196$; `edgex` p50 $0.672 \to 0.420$).
3. *Native broker/host crashes expose two real architectural divergences:* Across all 13 individual `mosquitto` `SIGKILL` and host `docker kill` probes, stall sets matched exactly ($J = 1.000$ on 13/13; 15/15 stalls on `homeassistant` `N0`, 9/9 on `edgex` `N0`), and `edgex` impacts matched within $\le 0.017$ (4/4). However, crashing `homeassistant` `B0` exposed *standby-broker calibration blindness*: because standby `B2` carried zero nominal traffic, S2M abstained on `B2`, leaving its synthetic 6.08 ms plan time which saturated in $I_{\mathrm{dyn}}$ on failover (sim 0.899 vs. real Mosquitto 0.179, $\mathbf{R}_{\mathrm{infra}}$ 0.180). On `healthcare`, crashing `B0` or `N7` exposed *broker-mediated replica split-brain*: routing replica heartbeats through default broker `B0` caused all 20 warm-standby replicas to lose heartbeat visibility and promote concurrently, doubling deliveries (obs $-0.142$ vs. sim 0.235; `N7` obs 0.353 vs. sim 0.552)—a coupling hazard structurally absent from peer-to-peer DDS.
4. *TCP/MQTT partition recovery:* Across 10 s `tc` cuts isolating the primary broker host, 100% of cross-partition streams resumed (9/9, 11/11, 18/18) with 0.68–2.14 s TCP/MQTT keepalive reconnect lag (comparable in scale to DDS SPDP lag), while QoS 1 client buffering on low-rate `healthcare` shortened effective outage to 6.20 s (mirroring RTPS reliable replay).

**Table 8.** Native Eclipse Mosquitto 2.0.21 M2S back-end evaluation across three brokered corpus topologies ([F]; 35 s runs, 3 steady-state reps, 2 fault/partition reps; Table S26)

| Topology (CPU p95; cav.) | p50: S0 / S2 / S3$_{\mathrm{abs}}$ / **S3$_{\mathrm{trn}}$** | p95: S2 / **S3$_{\mathrm{trn}}$** | Crash $J$ | 10 s `tc` lag (outage) | Key independent finding |
| --- | --- | --- | --- | --- | --- |
| `homeassistant` (40.9%; 5) | .382 /.353 /.370 / **.317** | .314 / **.222** | 4/4, 1.00 | 0.68 s (9.17 s) | Standby `B2` abstention causes sim failover saturation (0.899 vs. 0.179) |
| `edgex` (58.4%; 6) | .772 /.705 /.672 / **.420** | .618 / **.391** | 4/4, 1.00 | 0.89 s (10.14 s) | 4/4 crash $\|\Delta I\| \le 0.017$; 2 unrouted topics logged as caveats |
| `healthcare` (6.8%; 5) | .290 /.470 /.511 / **.309** | .295 / **.196** | 5/5, 1.00 | 2.14 s (6.20 s) | Synthetic 59 ms overshoot fixed by S3$_{\mathrm{trn}}$; `B0` crash triggers 20-replica split-brain |

**Three independently authored applications: brokerless DDS and native MQTT [F].** To validate beyond generated timing stubs across both middleware paradigms, we built two brokerless Cyclone DDS robotics applications (real IDL structs) and one brokered native MQTT smart-building IoT mesh (two dedicated official `eclipse-mosquitto:2.0` containers and five `paho-mqtt` services), all using GIL-releasing SHA-256 CPU work, zero SaG imports and manual JSONL tracing (Table 9; Tables S15, S25, S27):

1. *Four-container linear DDS pipeline* (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`): Calibrating from one 35 s trace eliminated disjoint delivery error and brought p95 error to 9.6% (within 35%). Median p50 error remained at 36.8% because sub-2 ms CPU work sits near the DDS/OS transport floor. After fixing the `trigger_policy` defect (§6.1), reactive $I_{\mathrm{dyn}}$ matched all three host-crash impacts within 0.004 and stall sets exactly ($J = 1.000$), while S2M independently recovered `planner` $\to$ `all_of`.
2. *Seven-container branching/fan-in DDS mesh*: Dual sensors (`lidar`, `radar`) feed parallel `vision` (`all_of`) and `tracker` (`any_of`), converging into `planner` (`all_of`) and `safety` (`any_of`) before `actuator` (six crashable hosts, 2 reps each). Reactive $I_{\mathrm{dyn}}$ achieved **Spearman $\rho = 1.000$** and **exact selective stall sets ($J = 1.000$ on 6/6)** with max impact residual $\le 0.013$, distinguishing `H_tracker`'s dual cascade, `H_lidar`'s branch cascade and surviving disjunctive paths. S2M recovered **both** `planner_node` $\to$ `all_of` and `safety_node` $\to$ `any_of` from crash telemetry.
3. *Seven-container Mosquitto MQTT IoT mesh*: Dual sensors (`temp_sensor` QoS 0; `motion_sensor` QoS 1) route through official `eclipse-mosquitto:2.0` broker `B_ingest` into `env_aggregator` (`any_of`) and `hvac_controller` (`all_of`), which actuates `building_actuator` via a second Mosquitto broker `B_control` (six crash targets: two official Mosquitto containers + four app hosts, 2 reps each). Default S3$_{\mathrm{abstain}}$ left synthetic broker times (p50 error 3.44), whereas M/M/1-inverted S3$_{\mathrm{transit}}$ brought **both p50 (21.4%) and p95 (23.8%) inside declared 25%/35% tolerances** with 0.000 delivery error. Across all six crashes, reactive $I_{\mathrm{dyn}}$ achieved **Spearman $\rho = 1.000$**, **6/6 exact stall sets ($J = 1.000$)** and max residual $\le 0.007$—including `H_broker_ingest`'s full dual-service cascade (0.988 vs. 0.995) vs. `H_broker_control`'s non-stalling cut (0.164 vs. 0.165). S2M recovered `hvac_controller` $\to$ `all_of` and rightly abstained on `env_aggregator` per single trace because no single outage exercised both partial- and total-staleness states. Isolating broker host `H_broker_ingest` via 10 s `tc` drops exposed 1.18 s TCP/MQTT reconnect lag (10.89 s effective outage); transferring the out-of-sample three-topology MQTT corpus median lag ($\hat\tau_{\mathrm{mqtt}} = 0.89$ s; Table 8) cut outage error from 0.86 s ($\tau = 0$) to 0.03 s (in-sample $\hat\tau = 1.18$ s: 0.32 s).

In both DDS applications, transferring corpus-calibrated $\hat\tau_{\mathrm{redisc}} = 0.59$ s also cut 10 s partition outage error substantially (Table 9), though real SPDP lags remained 2.26–2.46 s.

**Table 9.** Validation on three independently written applications—two brokerless Cyclone DDS and one native `eclipse-mosquitto:2.0` MQTT 5.0 mesh ([F]; Tables S15, S25, S27). All use SHA-256 CPU work and zero SaG imports

| Application | Cal. error (deliv. / p50 / p95) | Crash $\rho$ | Stall $J$ (max res.) | Recovered policies | 10 s partition err |
| --- | --- | --- | --- | --- | --- |
| 4-container DDS pipeline (3 hosts) | 0.000 / $20.3\!\to\!0.368$ / $28.9\!\to\!0.096$ | —<sup>a</sup> | 3/3, $1.000$ ($\le 0.004$) | `planner` $\to$ `all_of` | $1.70\!\to\!1.10$ s (lag 2.26 s) |
| 7-container DDS mesh (6 hosts) | 0.000 / $8.35\!\to\!0.468$ / $33.0\!\to\!0.389$ | **1.000** | **6/6, 1.000** ($\le 0.013$) | `planner_node` $\to$ `all_of`; `safety_node` $\to$ `any_of` | $1.37\!\to\!0.77$ s<sup>b</sup> (lag 2.46 s) |
| 7-container MQTT IoT mesh (2 brokers + 4 hosts) | 0.000 / $7.81\!\to\!\mathbf{0.214}$ / $3.89\!\to\!\mathbf{0.238}$ | **1.000** | **6/6, 1.000** ($\le 0.007$) | `hvac_controller` $\to$ `all_of` (`env_aggregator` abstained<sup>c</sup>) | $0.86\!\to\!0.03$ s<sup>d</sup> (lag 1.18 s) |

*<sup>a</sup>Spearman $\rho$ omitted for $n < 5$ (§5.1). <sup>b</sup>Cross-loss error drops $0.046 \to 0.026$. <sup>c</sup>No single crash enters both partial- and total-staleness states for `any_of`. <sup>d</sup>Out-of-sample transfer of 3-topology MQTT median lag ($\hat\tau_{\mathrm{mqtt}} = 0.89$ s; rel-loss error $0.029 \to 0.001$; in-sample $\hat\tau = 1.18$ s gives 0.32 s).*

Table 10 summarises all registered hypotheses, separating blinded confirmatory outcomes from deviated Study 2 rows.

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

*\**(b) Unreplicated Study 2 rows (deviated execution, Table S12) [S2]***

*\*Study 2 ran with protocol deviations (Table S12); H2.2a/b are matched by closed-form $\mathbf{R}_{\mathrm{infra}}$ (Figure 4). <sup>a</sup>Supersedes Study 2's deviated runs (H2.1: 11/13, HL $+0.135$; H2.3: 14/14, HL $+0.096$) with full blinding, validity checks and archived traces (39/39 and 28/28 valid; $n=10$ unsaturated H2.1-rep: 8/10, HL $+0.141$, $p=0.0068$). <sup>b</sup>`BrokerRelay` sleeps for the shared plan's `service_mean_s` (§4.1), driving 97% of H2.1-rep's sleep-stub gain; only the extra DDS hop and the brokerless/CPU-capped controls probe independent middleware and OS contention (Table 7, Table S22).*

### RQ4: Cost of the twin's services and counterpart [P, S1, S2, S2-rep]

Table 11 spans sub-second commit checks to multi-hour sweeps. On `atm`, `hybrid-verify` probed 8 of 39 screened targets in 107.4 min—roughly $5\times$ cheaper than exhaustive probing—while attaining $\rho = 1.000$ on primary crash targets and logging 5 unsupported host-omission caveats. This cost ladder keeps verification tractable: run graph checks on every commit, $I_{\mathrm{dyn}}$ per change set, shortlisted Docker probes at milestones, and full counterpart sweeps periodically.

**Table 11.** Measured single-machine cost of twin services and counterpart ([P], last row [S1, S2, S2-rep])

| Artefact | Workload | Cost |
| --- | --- | --- |
| Change gate (analysis + checks) | ATM scale family, 29–444 components | 0.01–1.01 s |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152) | 0.06–0.45 s |
| Queue-flow simulator ($I_{\mathrm{dyn}}$) | per fault (`atm`/`av`); 5-seed whole corpus | 1.5–4.3 s (12.7 CPU-h) |
| Hybrid verification (in-process / Docker) | `tiny_system` (17); `atm` (39 screened, 8 probed $\times$ 3) | 54.2 s; 107.4 min |
| Emulated counterpart sweeps (Docker + DDS) | 1 run; H2.3-rep (28); H2.1-rep (39); Study 2 (853); Study 1 (2,738) | $\approx$71 s; 34.9 m; 47.4 m; 18.0 h; $\approx$56 h |
| Native MQTT sweeps (Docker + Mosquitto) | M2S 3-topology sweep (44 runs); 7-container standalone IoT mesh (18 runs) | 36.4 m; 12.9 m |
