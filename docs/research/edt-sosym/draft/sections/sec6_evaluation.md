## Evaluation

Our byte-reproducible evaluation corpus [15] spans 33 WF1–WF3-validated architectural models and three independently written applications: (i) a synthetic 74-component ATM model with its two-tier switch variant (`atm_two_tier`) and 5-member scale family (29–444 components); (ii) eleven generated domain topologies and five hand-curated OSS-inspired topologies (Autoware, EdgeX, Home Assistant, Train-Ticket and cloud microservices; §7.3); (iii) eight brand-new unseen confirmatory topologies (four brokerless DDS and four brokered MQTT in `data/scenarios_confirmatory/`); and (iv) three standalone DDS and Mosquitto applications (§6.3).

### RQ1: Consistency across twin artefacts

Consistency is verified via executable specification tests rather than formal proof. A suite of 151 automated tests (Online Resource 1, Table S6) verifies WF1–WF3 enforcement across all 33 models (20,207 structural edges on the 25 committed models plus all eight confirmatory models, including malformed-graph and cyclic-`uses` rejection), rule-by-rule `depends_on` parity across simulator and repositories, substrate separation, byte-identical regeneration, M2S P1–P4 across Cyclone DDS and native Mosquitto (44 tests), `hybrid-verify` contracts, two-phase AST blinding and single-core CPU-cap assertions (6 tests), and nominal-relative drift checks.

These checks caught and pinned three silent defects during development: incomplete simulator re-derivation (covering only one of seven rules and silently zeroing $I_M$ scores), Rule 1 double counting of topics reachable both directly and via a library (shifting weights up to $\Delta w = 0.374$ on `av`), and an unrecognised `trigger_policy` schema key on the linear standalone DDS pipeline that silently defaulted `all_of` to `any_of` (producing a spurious $J = 0.50$ stall mismatch; §6.3).

### RQ2: Calibration identifiability, recovery and drift accuracy

**Identifiability and blinded parameter recovery.** On synthetic ATM, S2M recovers topic rates within 3%, service means and CVs within 1%, and observable trigger policies at 100%, while abstaining on staleness windows and periodic burstiness. Under parameter misspecification ($+50\%/-35\%$ shifts on 40% of topic rates and $2\times$ busiest-host service time), iterative calibration on Docker counterparts cut delivery error by 77–96% with monotonic three-window EMA convergence (Table S8). In our blinded 14-topology replication (H2.3-rep, 28/28 valid runs; Table S20), calibrated S3 reduced disjoint evaluation delivery error on 14 of 14 topologies: 5-seed median error fell from 6.2% to 1.8% (HL $+0.078$, 95% CI [$+0.021$, $+0.174$], $p = 0.00012$) while median p50 latency error fell from 0.360 to 0.284. Because these perturbations modify shared-plan parameters (Table 5), this confirms S2M as a parameter-recovery round trip through real Cyclone DDS rather than independent fidelity.

**Cross-middleware nominal-relative drift detection (Confirmatory C-H3).** Constant single-host transport offsets push raw simulator-versus-observation p50 errors past 25%, causing declared default tolerances to trigger 100% false positives (FPs) on nominal baselines (Table S11c). Noise-calibrating tolerances against raw simulator residuals eliminates nominal FPs but inflates the p50 threshold drastically—to 46.5–184.9% across our confirmatory topologies (median 56.0%; reaching 184.9% on `healthcare` due to synthetic broker-time overshoot; Table S28c)—blunting sensitivity to genuine slowdowns.

In our blinded confirmatory study C-H3 ($n = 12$: six brokerless DDS + six native Mosquitto MQTT topologies, 60/60 valid runs; Table 7), nominal-relative drift (§4.2) confirmed both pre-registered criteria:

- **C-H3a (Confirmed):** Same-session nominal FPs were **0/12** (0.0%, Clopper–Pearson 95% CI [0.0%, 26.5%]: 0/6 DDS, 0/6 MQTT), while p50 and p95 tolerances remained at the exact declared **25.0% / 35.0%** floors on all 12 topologies—less than half the raw noise-calibrated p50 median of 56.0% (exact one-sided Wilcoxon $p = 0.000244$).
- **C-H3b (Confirmed):** Under a pure $1.50\times$ busiest-host service slowdown (unchanged topic rates), nominal-relative drift achieved **12/12** latency recall (100.0%, 95% CI [73.5%, 100%], exact binomial $p = 0.000244$), with 11/12 flagged strictly on latency (only `realworld_autoware_ros2_brokerless` also flagged delivery).

Although raw noise-calibrated tolerances also reached 12/12 at $1.50\times$ across C-H3's clean DDS/MQTT baselines, our exploratory 6-topology DDS dose-response sweep ($1.25\times$–$3.00\times$; Table S24) shows where the narrower 25% floor matters: at a subtler $1.25\times$ slowdown ($u = 0.81$), nominal-relative drift doubled pure latency-only recall from 2/6 to 4/6 (and raised Study 1 CV H2.3 recall from 5/8 to 8/8; Online Resource 1, Table S24). One cross-session FP observed in that sweep on saturated (101% CPU) `autoware` against week-old baselines confirms that nominal references must reflect current host session load. Under a *periodic* $\to$ *all-of* shift, the residual diagnostic recovered *all-of* on 2 of 3 topologies and *any-of* on `atm`.

**Table 7.** Batch drift detection across confirmatory C-H3 ($n = 12$: 6 brokerless DDS + 6 native Mosquitto MQTT, 60/60 valid runs; Online Resource 1, Table S28c) and exploratory DDS dose-response ($n = 6$; Table S24)

| Detector configuration | C-H3 p50 tol. (med) | C-H3 p95 tol. | C-H3 FP | C-H3 $1.50\times$ lat. | Expl. $1.25\times$ lat. |
| --- | --- | --- | --- | --- | --- |
| Declared defaults (sim. vs. obs.) | 25.0% | 35.0% | 100% (fails) | — | — |
| Raw noise-calibrated (sim. vs. obs.) | 46.5–184.9% (56.0%) | 46.2–79.1% | 0/12 | 12/12 | 2/6 |
| **Nominal-relative (obs. vs. nom.)** | **25.0% (floor)** | **35.0% (floor)** | **0/12** | **12/12<sup>a</sup>** | **4/6** |

*<sup>a</sup>11/12 triggered strictly on latency; exact Wilcoxon comparing p50 tolerances: $p = 0.000244$. Same-session FPs are 0/6 on brokerless DDS and 0/6 on native MQTT.*

### RQ3: Agreement and divergence on independent behaviour

**Brokerless single-core CPU contention (Confirmatory C-H1).** Removing synthetic DDS broker relays isolates genuine OS scheduling under CPU contention. In confirmatory C-H1 ($n = 8$ brokerless Cyclone DDS topologies—four unseen generated and four existing—32/32 valid runs with verified Docker `cpus=1` per host and GIL-releasing `service_work="cpu"`, peak CPU p95 65.1–101.6%; Table S28a), adding SimPy's shared host-CPU pools (S2) over independent per-app stations (S1) *falsified* our hypothesis on both median and tail latency (Fig. 3):

- **C-H1a (p50, not confirmed):** S2 improved only **1/8** topologies (`conf_dds_robotics`, $0.428 \to 0.107$), while median p50 error worsened from **0.349** (S1) to **0.677** (S2) (HL $-0.246$, 95% CI [$-0.541$, $+0.058$], $p_{\mathrm{Holm}} = 0.980$).
- **C-H1b (p95, statistically significant degradation):** S2 improved **0/8** topologies, degrading median p95 error from **0.244** (S1) to **0.861** (S2) (HL $-0.650$, 95% CI [$-1.222$, $-0.247$], two-sided $p_{\mathrm{Holm}} = 0.0156$).
- **Calibrated secondary contrast (S3$_{\mathrm{S1}}$ vs. S3$_{\mathrm{S2}}$):** Calibrating independent per-app stations on a disjoint CPU-capped trace (S3$_{\mathrm{S1}}$) absorbed Linux Completely Fair Scheduler (CFS) time-sharing cleanly, achieving median p50 error **0.286** (4/8 inside 25%) and median p95 error **0.119** (**7/8 inside 35%**, range 0.064–0.379; Fig. 3). By contrast, calibrating shared host pools (S3$_{\mathrm{S2}}$) double-counted CFS contention already embedded in the observed service times, inflating median errors to 1.193 (p50) and 1.727 (p95; 0/8 wins on p95, HL $-1.498$, $p = 0.0078$; Table S28a).

The mechanism is structural: Linux CFS preemptively time-shares a single core in millisecond quanta across co-located threads, whereas SimPy's non-preemptive `PriorityResource` serialises each job to completion, causing severe head-of-line blocking at the tail. A near-zero service-time control additionally measured a 0.65–3.36 ms DDS/OS transport floor (Table S18).

![Figure 3](../../figures/fig3_ch1_cpu.png)

**Figure 3.** Confirmatory C-H1 on eight brokerless single-core CPU-capped Cyclone DDS topologies (32/32 valid runs, 5-seed median): arrows trace S1 (open circle) to non-preemptive host-CPU pool S2 (filled circle), which worsens p50 in 7/8 and significantly degrades p95 in 8/8 ($p_{\mathrm{Holm}} = 0.0156$); calibrated independent stations S3$_{\mathrm{S1}}$ (triangle) bring 7/8 tails inside the 35% dashed tolerance. $^{\star}$Unseen confirmatory topology

**Native Eclipse Mosquitto MQTT 5.0 back-end (Confirmatory C-H2 and broker faults).** Compiling brokered architectures onto native C Mosquitto 2.0.21 eliminated the Python relay overhead (cutting peak CPU from 102.3% to 37.0–40.9% on `homeassistant` and from 101.5% to 47.1–58.4% on `edgex`). In confirmatory C-H2 ($n = 8$: four unseen generated + four existing brokered topologies, 32/32 valid runs; Table 8), M/M/1-inverted transit calibration (S3$_{\mathrm{transit}}$, Eq. (3)) preserved $\rho < 1$ queue stability across all eight topologies (median delivery error **0.007** $\le 0.05$; whereas naive $\bar{W}_b$ assignment caused queue blow-up on 315 Hz `homeassistant` `B0`) and achieved the lowest overall median p50 error (0.300 vs. S0 0.356, S2 0.351, S3$_{\mathrm{abstain}}$ 0.358). However, 4-way Holm confirmatory tests did *not* establish universal superiority across all eight topologies (4/8 p50 wins, HL $+0.044$, $p_{\mathrm{Holm}} = 0.922$; 3/8 p95 wins, $p_{\mathrm{Holm}} = 1.000$).

Inspection of Table 8 reveals a sharp **4-versus-4 regime boundary**:

- On all **4/4 existing heterogeneous or misspecified models** (`homeassistant`, `edgex`, `healthcare`, `integration_hub`), where plan broker times diverged markedly from real Mosquitto transit (e.g. 50.0–59.1 ms plan vs. 8.6–14.6 ms observed on `healthcare`; 1.9–2.7 ms vs. 24.8–29.3 ms on `edgex`), S3$_{\mathrm{transit}}$ beat both S2 and S3$_{\mathrm{abstain}}$ on p50 in 4/4 (and p95 in 3/4), bringing `healthcare` (24.7% / 21.0%) and `integration_hub` (24.2% / 23.9%) inside the declared 25%/35% tolerances.
- On all **4/4 unseen generated balanced topologies**, default plan broker times (5.0–11.3 ms) already approximated observed single-host Mosquitto+client transit (6.6–16.2 ms), so S2 and S3$_{\mathrm{abstain}}$ attained 10.3–32.1% p50 error (19.6–30.7% p95), whereas M/M/1 exponential inversion slightly underpredicted periodic-arrival (M/D/1-like) transit (25.0–38.5% p50).

Thus, S3$_{\mathrm{transit}}$ should be enabled when observed broker transit diverges materially from nominal plan service times, while default abstention remains preferable when nominal broker parameters are already well calibrated.

**Table 8.** Confirmatory C-H2 on eight native Eclipse Mosquitto 2.0.21 MQTT 5.0 topologies (32/32 valid runs, 5-seed median; Online Resource 1, Table S28b). Bold marks the lowest error between S2, S3$_{\mathrm{abstain}}$ and S3$_{\mathrm{transit}}$

| Topology (CPU p95) | Plan / Obs. ms | p50: S2 / S3$_{\mathrm{abs}}$ / S3$_{\mathrm{trn}}$ | p95: S2 / S3$_{\mathrm{abs}}$ / S3$_{\mathrm{trn}}$ | Deliv. err | Regime |
| --- | --- | --- | --- | --- | --- |
| `conf_mqtt_building`$^{\star}$ (18.0%) | 5.0–9.3 / 15.2–16.2 | .321 / **.310** /.385 | **.287** /.307 /.373 | .002 | Balanced (M/D/1) |
| `conf_mqtt_grid`$^{\star}$ (13.7%) | 9.3–9.8 / 6.6–12.9 | .254 / **.245** /.288 | .218 / **.198** /.327 | .005 | Balanced (M/D/1) |
| `conf_mqtt_warehouse`$^{\star}$ (17.3%) | 6.1–10.9 / 8.8–15.5 | **.162** /.183 /.250 | .202 / **.198** /.251 | .008 | Balanced (M/D/1) |
| `conf_mqtt_clinic`$^{\star}$ (14.0%) | 9.5–11.3 / 6.8–12.5 | .120 / **.103** /.312 | .219 / **.196** /.313 | .006 | Balanced (M/D/1) |
| `homeassistant` (37.0%) | 2.1–6.1 / 3.0–10.1 | .449 /.416 / **.314** | .343 / **.306** /.353 | .007 | Misspecified (win) |
| `edgex` (47.1%) | 1.9–7.7 / 1.4–29.3 | .694 /.680 / **.428** | .523 /.599 / **.436** | .010 | Misspecified (win) |
| `healthcare` (7.1%) | 50.0–59.1 / 8.6–14.6 | .467 /.406 / **.247** | .269 /.268 / **.210** | .032 | Misspecified (win) |
| `integration_hub` (14.3%) | 5.8–11.6 / 2.7–14.7 | .381 /.415 / **.242** | .326 /.378 / **.239** | .032 | Misspecified (win) |
| **Median ($n = 8$)** | — | .351 /.358 / **.300** | **.278** /.287 /.320 | **.007** | 4/4 misspec. win |

*$^{\star}$Unseen confirmatory topology. S0 medians: 0.356 (p50), 0.247 (p95). Delivery error reported for S3$_{\mathrm{transit}}$ ($\le 0.05$ stability bound).*

Across 13 `mosquitto` `SIGKILL` and host `docker kill` probes on three brokered topologies (44-run native MQTT fault sweep, 36.4 min; Table S26), stall sets matched exactly ($J = 1.000$ on 13/13; 15/15 on `homeassistant` `N0`, 9/9 on `edgex` `N0`) and `edgex` impacts agreed within $\le 0.017$, yet two genuine architectural divergences surfaced:

1. *Standby-broker calibration blindness:* On `homeassistant`, crashing active broker `B0` failed traffic over to idle standby `B2`; because `B2` carried zero nominal traffic, S2M abstained and retained its 6.08 ms plan time, saturating $I_{\mathrm{dyn}}$ on failover (0.899 vs. observed 0.179, $\mathbf{R}_{\mathrm{infra}}$ 0.180).
2. *Broker-mediated replica split-brain:* On `healthcare`, crashing `B0` or `N7` severed replica heartbeats routed through `B0`, causing all 20 warm-standby replicas to promote simultaneously and double deliveries (observed $-0.142$ vs. simulated 0.235; `N7` observed 0.353 vs. simulated 0.552), a coupling hazard absent from peer-to-peer DDS.

**Network partitions and model-tier crash benchmarks.** Across ten topologies spanning both middlewares (seven DDS topologies including a 10 s `SW0` switch crash exercising Rule 7 on `atm_two_tier`, plus three native Mosquitto topologies; Tables S13, S26), 10 s `tc` host cuts exposed parallel recovery and buffering trade-offs. On Cyclone DDS, Simple Participant Discovery Protocol (SPDP) peer rediscovery added 0.21–4.39 s median lag (extending `BEST_EFFORT` outages to 11.8–12.7 s), whereas Real-Time Publish–Subscribe (RTPS) reliable writer-cache replay shortened `RELIABLE` outages below 10 s (down to zero loss on a 3 s cut); adding scalar $\hat\tau_{\mathrm{redisc}} = 0.59$ s improved held-out $I_{\mathrm{dyn}}$ impact on 3 of 5 topologies and cross-loss on 2 of 5. On native Mosquitto, all cross-partition streams resumed (9/9, 11/11, 18/18) with 0.68–2.14 s TCP/MQTT keepalive reconnect lag, while QoS 1 buffering shortened `healthcare`'s outage to 6.20 s. Both middlewares therefore require joint rediscovery and reliable-buffering models.

Benchmarking all model tiers against observed crashes ($n = 8$; Table S23) separates criticality prioritisation from message-volume loss. QoS-weighted static and graph tiers—$G_{\mathrm{an}}$ in-degree/PageRank ($\rho = 0.399$–$0.441$ publisher, $0.641$–$0.649$ infrastructure), $I^*$ ($\rho = 0.485$ publisher) and $I_{\mathrm{comp}}$ ($\rho = 0.467$/$0.493$)—rank by $w(t)$ rather than raw rate $r_t$ (§7). Once rates enter, closed-form $\mathbf{R}$ ($\rho = 0.931$ vs. S2 0.916) and $\mathbf{R}_{\mathrm{infra}}$ match or beat $I_{\mathrm{dyn}}$: in Fig. 4, $\mathbf{R}_{\mathrm{infra}}$ matches or beats S2 on ranking in 6/8 ($\rho = 0.993$ vs. 0.984) and stall sets in 8/8 ($J = 1.000$ vs. 0.939; 42/42 brokers stalling none), confirming open-loop crash agreement as *shared-construction consistency*.

![Figure 4](../../figures/fig5_infra.png)

**Figure 4.** Open-loop infrastructure crashes ($n = 8$ topologies; Online Resource 1, Table S11): S2 (circle) vs. closed-form $\mathbf{R}_{\mathrm{infra}}$ (diamond) against observed counterpart; $\mathbf{R}_{\mathrm{infra}}$ matches or beats S2 on stalls in 8/8 and ranking in 6/8

**Three independently authored applications.** Beyond generated stubs, we validated the twin on two brokerless Cyclone DDS robotics apps (real Interface Definition Language (IDL) structs) and one native MQTT IoT mesh (two official `eclipse-mosquitto:2.0` containers plus five `paho-mqtt` services), all running GIL-releasing SHA-256 CPU work with zero SaG imports and manual JSONL tracing (Table 9; Tables S15, S25, S27). On the four-container linear DDS pipeline (`sensor` $\to$ `perception` $\to$ `planner` $\to$ `monitor`), single-trace calibration brought p95 error to 9.6% (p50 stayed 36.8% near the sub-2 ms DDS/OS floor); after the `trigger_policy` fix (§6.1), reactive $I_{\mathrm{dyn}}$ matched all three host crashes within 0.004 ($J = 1.000$) and recovered `planner` $\to$ `all_of`. On the seven-container branching/fan-in DDS mesh (six crashable hosts), $I_{\mathrm{dyn}}$ achieved $\rho = 1.000$ and 6/6 exact selective stalls (distinguishing `H_tracker`'s dual cascade from `H_lidar`'s branch cascade and surviving disjunctive paths), while S2M recovered both `all_of` and `any_of` policies. Corpus-calibrated $\hat\tau_{\mathrm{redisc}} = 0.59$ s lowered 10 s partition outage error on both DDS apps (though observed SPDP lags remained 2.26–2.46 s).

In the seven-container Mosquitto MQTT IoT mesh, `temp_sensor` (QoS 0) and `motion_sensor` (QoS 1) route via `B_ingest` to `env_aggregator` (`any_of`) and `hvac_controller` (`all_of`), actuating `building_actuator` via `B_control`. While S3$_{\mathrm{abstain}}$ retained synthetic broker times (p50 error 3.44), M/M/1-inverted S3$_{\mathrm{transit}}$ placed both p50 (21.4%) and p95 (23.8%) inside the declared 25%/35% tolerances with zero delivery error (Table 9). Across all six crashes, $I_{\mathrm{dyn}}$ achieved $\rho = 1.000$, 6/6 exact stalls and max residual $\le 0.007$ (separating `H_broker_ingest`'s dual cascade, 0.988 vs. 0.995, from `H_broker_control`'s non-stalling cut, 0.164 vs. 0.165); S2M recovered `hvac_controller` $\to$ `all_of` and abstained on `env_aggregator` because no single crash entered both partial- and total-staleness states. Isolating `H_broker_ingest` for 10 s exposed 1.18 s reconnect lag (10.89 s outage), and transferring the out-of-sample 3-topology MQTT median lag ($\hat\tau_{\mathrm{mqtt}} = 0.89$ s; Table S26) cut outage error from 0.86 s to 0.03 s.

**Table 9.** Validation on three independently written applications—two brokerless Cyclone DDS and one native `eclipse-mosquitto:2.0` MQTT 5.0 mesh (Online Resource 1, Tables S15, S25, S27). All use SHA-256 CPU work and zero SaG imports

| Application | Cal. error (deliv. / p50 / p95) | Crash $\rho$ | Stall $J$ (max res.) | Recovered policies | 10 s partition err |
| --- | --- | --- | --- | --- | --- |
| 4-container DDS pipeline (3 hosts) | 0.000 / $20.3\!\to\!0.368$ / $28.9\!\to\!0.096$ | —<sup>a</sup> | 3/3, $1.000$ ($\le 0.004$) | `planner` $\to$ `all_of` | $1.70\!\to\!1.10$ s (lag 2.26 s) |
| 7-container DDS mesh (6 hosts) | 0.000 / $8.35\!\to\!0.468$ / $33.0\!\to\!0.389$ | **1.000** | **6/6, 1.000** ($\le 0.013$) | `planner_node` $\to$ `all_of`; `safety_node` $\to$ `any_of` | $1.37\!\to\!0.77$ s<sup>b</sup> (lag 2.46 s) |
| 7-container MQTT IoT mesh (2 brokers + 4 hosts) | 0.000 / $7.81\!\to\!\mathbf{0.214}$ / $3.89\!\to\!\mathbf{0.238}$ | **1.000** | **6/6, 1.000** ($\le 0.007$) | `hvac_controller` $\to$ `all_of` (`env_aggregator` abstained<sup>c</sup>) | $0.86\!\to\!0.03$ s<sup>d</sup> (lag 1.18 s) |

*<sup>a</sup>Spearman $\rho$ omitted for $n < 5$ (§5.1). <sup>b</sup>Cross-loss error drops $0.046 \to 0.026$. <sup>c</sup>No single crash enters both partial- and total-staleness states for `any_of`. <sup>d</sup>Out-of-sample transfer of 3-topology MQTT median lag ($\hat\tau_{\mathrm{mqtt}} = 0.89$ s; rel-loss error $0.029 \to 0.001$; in-sample $\hat\tau = 1.18$ s gives 0.32 s).*

Table 10 summarises all pre-registered confirmatory claims alongside their evidence class.

**Table 10.** Summary of pre-registered confirmatory hypotheses across brokerless Cyclone DDS and native Mosquitto MQTT 5.0 (Online Resource 1, Tables S20, S28)

| Claim | Wins | Effect / 95% CI | $p$ | Outcome | Evidence class |
| --- | --- | --- | --- | --- | --- |
| C-H1a: DDS 1-core p50 (S1 vs. S2) | 1/8 | HL $-0.246$ [$-0.541, +0.058$] | 0.980<sup>a</sup> | not confirmed | indep. (OS/DDS) |
| C-H1b: DDS 1-core p95 (S1 vs. S2) | 0/8 | HL $-0.650$ [$-1.222, -0.247$] | **0.0156**<sup>a</sup> | **S2 degrades p95** | indep. (OS/DDS) |
| C-H2a/b: MQTT p50 (S3$_{\mathrm{trn}}$ vs. S2/S3$_{\mathrm{abs}}$) | 4/8 | HL $+0.044$ [$-0.113, +0.203$] | 0.922<sup>b</sup> | regime-dep. (4/4 misspec.) | indep. (Mosquitto) |
| C-H2c/d: MQTT p95 (S3$_{\mathrm{trn}}$ vs. S2/S3$_{\mathrm{abs}}$) | 3/8 | HL $-0.011$ [$-0.095, +0.073$] | 1.000<sup>b</sup> | not confirmed | indep. (Mosquitto) |
| **C-H3a**: Drift same-sess. FP (DDS+MQTT) | **0/12** | 95% CI [0.0%, 26.5%]; tol 25% | **0.00024**<sup>c</sup> | **confirmed** | indep. (DDS+MQTT) |
| **C-H3b**: Drift $1.50\times$ lat. recall | **12/12** | 95% CI [73.5%, 100%] | **0.00024**<sup>d</sup> | **confirmed** | indep. (DDS+MQTT) |
| **Perturbation recovery**: deliv. (S2 vs. S3) | **14/14** | HL $+0.078$ [$+0.021, +0.174$] | **0.00012** | **confirmed** | parameter recovery |

*<sup>a</sup>2-way Holm exact Wilcoxon (one-sided p50, two-sided p95). <sup>b</sup>4-way Holm exact Wilcoxon (C-H2a/c CIs shown; C-H2b/d: [$-0.126, +0.177$] / [$-0.098, +0.111$]). <sup>c</sup>One-sided exact Wilcoxon comparing nominal-relative (25.0%) vs. raw (56.0%) p50 tolerances. <sup>d</sup>Exact one-sided binomial test vs. 0.50.*

### RQ4: Cost of twin services and counterpart

Single-machine costs span five orders of magnitude, from sub-second commit checks to multi-hour counterpart sweeps (Table 11). On `atm`, `hybrid-verify` screened 39 faults in simulation and probed 8 shortlisted targets on Docker in 107.4 min—roughly $5\times$ cheaper than exhaustive probing—attaining $\rho = 1.000$ on primary crash targets while logging five unsupported host-omission caveats. This tiering supports graph checks per commit, $I_{\mathrm{dyn}}$ screening per change set, shortlisted Docker probes at milestones and full confirmatory sweeps periodically.

**Table 11.** Measured single-machine cost of twin services and containerised counterpart sweeps

| Artefact | Workload | Cost |
| --- | --- | --- |
| Change gate (analysis + checks) | ATM scale family, 29–444 components | 0.01–1.01 s |
| Graph simulators ($I^*, I_{\mathrm{comp}}$) | 5-seed / exhaustive sweep, `atm` (74) / `av` (152) | 0.06–0.45 s |
| Queue-flow simulator ($I_{\mathrm{dyn}}$) | per fault (`atm`/`av`); 5-seed whole corpus | 1.5–4.3 s (12.7 CPU-h) |
| Hybrid verification (in-process / Docker) | `tiny_system` (17); `atm` (39 screened, 8 probed $\times$ 3) | 54.2 s; 107.4 min |
| Confirmatory suite (DDS + Mosquitto) | C-H1 (32) + C-H2 (32) + C-H3 (60) = 124 runs | 95.3 min ($\approx$46 s/run) |
| Native MQTT fault & standalone sweeps | 3-topology crash/partition (44 runs); IoT mesh (18 runs) | 36.4 min; 12.9 min |
| Preliminary DDS sweeps | 1 run; H2.3-rep (28); H2.1-rep (39); Study 1 (2,738) | $\approx$71 s; 34.9 m; 47.4 m; $\approx$56 h |
