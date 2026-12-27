# Pre-registration: Do the Current Simulators Match Observed Behaviour Better?

**Note (2026-12-27):** This file records pre-specified protocols. They were not registered in an external registry.

**Status: FROZEN 2026-11-16 9f84aad9.**

- **What freezing means.** The file is registered when it is committed with this line changed to `FROZEN <date> <commit>`. That commit must come before any study number exists.
- **The only runs allowed before freezing** are the pilot runs in §8. They measure capacity and noise only, never agreement between a simulator and the testbed.
- **What is exploratory.** Anything not listed below as primary or secondary is exploratory and must be reported as such.

Background: [simulation-extensions.md §3](../../simulation-extensions.md#3-emulated-testbed-calibration-and-fidelity) describes the testbed. The structure of this file follows the [placement pre-registration](../placement/PREREGISTRATION.md).

---

## 1. Motivation and scope

The default I\*, I_dyn and I_comp outputs have not changed since the JSS submission, so that comparison says nothing about accuracy. The only comparison with observed behaviour so far is a smoke test on `tiny_system`, with single runs and no per-component ranking. This study asks whether the opt-in simulator models agree better with an emulated DDS system than the published engine does.

### What the testbed can and cannot test

The testbed shares parts of its model with the simulators, so some agreement is guaranteed by construction. This limits every claim in the study.

| Testbed part | Independent of the simulator? | Consequence |
|---|---|---|
| Delivery, discovery and liveliness in Cyclone DDS; OS scheduling; real elapsed time; container kills | **Yes** | This is what the study can test |
| Topic rates, service-time means, queue bounds, failover rule, placement | **No**, from the same plan | Agreement here is not evidence |
| Trigger policies (reactive behaviour) | **No**, `policy_for` is shared | Agreement between the reactive model and a reactive testbed is circular |
| Late-sample handling | **No**, the agent is told which rule to apply | The study never treats an engine-mode testbed as truth (§3) |
| Applications | **No**, they are stubs | No result covers real application behaviour |

**The strongest possible conclusion is about timing and transport fidelity on an emulated system under declared behaviour.** No outcome can show that real systems behave this way, or that the labels are correct for production ([L7](../../failure-simulation.md#15-known-limitations)).

## 2. Population

**The unit of analysis is the scenario.** Components, seeds and repetitions are not independent units, and pairing on them would be pseudo-replication.

| Block | Scenarios | n |
|---|---|---|
| Generated corpus | av, iot_smart_city, financial_trading, healthcare, hub_and_spoke, microservices, enterprise, telecom_ran, industrial_scada, realtime_gaming, logistics_fleet | 11 |
| ATM | `atm_system` | 1 |
| **Candidate total** | | **12** |

**Excluded:** `tiny_system` and `integration_hub_migration_system` (pilot only, §8), `xlarge_system` (fixture, 50 hosts), `atm_two_tier_system` (not in the corpus). Hand-authored real-world models are excluded because they have no scenario file in `data/scenarios/`.

### Capacity gate

The testbed runs Python stubs on one machine (20 cores, 30 GB), with one container per host. Load is messages handled per second by the busiest host (`study.host_loads`), counting what its apps receive and emit and counting routed topics twice for the relay:

| Scenario | Busiest host, msg/s | Hosts | | Scenario | Busiest host, msg/s | Hosts |
|---|---:|---:|---|---|---:|---:|
| healthcare | 31 | 9 | | logistics_fleet | 687 | 19 |
| iot_smart_city | 62 | 31 | | telecom_ran | 711 | 21 |
| enterprise | 173 | 41 | | realtime_gaming | 874 | 13 |
| microservices | 262 | 16 | | atm | 2,074 | 8 |
| industrial_scada | 468 | 26 | | av | 2,170 | 9 |
| hub_and_spoke | 610 | 13 | | financial_trading | 18,368 | 7 |

Host counts include the `h_default` container for components with no `RUNS_ON`.

**Rate scaling.** A scenario whose busiest host exceeds the capacity B_h from §8 runs at κ = B_h / (its busiest host's load), with κ ≤ 1:
- every topic rate is multiplied by κ;
- every service time and `deadline_ms` is divided by κ;
- run length follows §4.

This keeps utilisation unchanged, but not the ratio of transport delay to service time, so **latency results count only at κ = 1**. The simulators and the testbed run the same scaled copy. The committed datasets are never modified.

**Inclusion.** A scenario enters the study if both hold, from a 60 s fault-free run with no simulator comparison:
- κ ≥ 0.2;
- topic-rate median relative error ≤ 5% against the scaled rates, and CPU p95 ≤ 80% of one core in every container, sampled only between the end of warm-up and the end of the run.

Exclusions are decided and recorded before any fault run, and reported with their reason.

**Minimum n.** With n < 6 included scenarios, the study reports descriptively and makes no confirmatory claim (§9).

## 3. Observed conditions

Both conditions use `qos_semantics="dds"`, so the agent imposes no latency drop.

| Condition | Trigger policies | Role |
|---|---|---|
| **O-open** | All apps `periodic`, matching the published engine's assumption | **Confirmatory.** All simulator arms are judged here, so behaviour is not what separates them |
| **O-react** | From the plan (`policy_for`) | **Descriptive only**, because agreement with the reactive arm is circular (§1) |

## 4. Protocol

| Parameter | Value |
|---|---|
| Mode | `--mode docker`, one container per host, image pinned by digest, `cyclonedds==11.0.1` |
| Start | Every host creates its DDS entities and reports ready; all then start sending at one instant, 5 s after the last is ready. Time 0 is that instant |
| Run length | 60 / κ s, with the fault at the midpoint and the first 5 / κ s dropped as warm-up |
| Fault | Permanent crash of one target: app via control file (all instances), broker via control file, host via `docker kill` |
| Repetitions | 3 per target per condition, independently seeded, in a seeded random order |
| Baselines | 5 fault-free runs per scenario per condition. An extra fault-free run with its own seed supplies calibration data only |
| Machine | One machine, serial runs, no other workload. Host CPU is logged in every run |

**Targets.** Chosen before any run from `data/scenarios` alone, with seed 20261105:
- up to 30 publishing applications (no outcome is used), stratified by sole versus shared publisher on at least one topic;
- up to 5 sinks, as a negative control;
- all brokers and all hosts.

**Sinks stay out of the primary metric.** A sink's impact is near 0 by definition, so including sinks would inflate rank agreement through tied zeros.

**Observed impact.** I_obs(v) uses the I_dyn definition: pre-fault minus post-fault delivery rate over surviving readers, excluding the faulted component's own receipts, unclamped, with the same guard band as the engine. Its value is the mean over the 3 repetitions.

**Estimated cost, at κ = 1.** At most 683 targets × 3 repetitions × about 80 s including startup is about 46 hours per condition, or about 4 days for both. κ < 1 lengthens runs. If the pilot projects more than 14 days of machine time, the application cap falls from 30 to 20 before freezing.

## 5. Simulator arms

All arms use the same scaled scenario, target utilisation 0.65, and seeds 42, 123, 456, 789 and 2024. Their value is the seed mean.

| Arm | `behavior_model` | `deployment_model` | `qos_semantics` | Other | Scored targets |
|---|---|---|---|---|---|
| **S0** published | `open_loop` | `none` | `engine` | shared RNG | Applications |
| **S1** | `open_loop` | `none` | `dds` | shared RNG | Applications |
| **S2** current | `open_loop` | `stations` | `dds` | `per_process` RNG, `replica_aware` | Applications, brokers, hosts |
| **S3** calibrated | as S2 | as S2 | as S2 | plus `telemetry_profile` from the separate fault-free run | Applications, brokers, hosts |
| **S4** reactive | `reactive` | `stations` | `dds` | as S2 | O-react only |
| **R** reference | closed-form rate expansion ([Eq. 7](../../failure-simulation.md#14-research-context)) | — | — | no simulation | Applications |
| **N** instrument check | S2 scores with target labels shuffled, 1,000 permutations | — | — | — | Applications |

I\* and I_comp measure other constructs and are not arms. Their rank agreement with I_obs is exploratory.

## 6. Primary hypothesis

**H1.** Under O-open, S2 ranks publishing applications closer to I_obs than S0 does.

**Effect per scenario.** d_s = ρ_s(S2, I_obs) − ρ_s(S0, I_obs), with ρ_s the Spearman correlation on the scenario's publishing applications.

**Test.**
- One-sided exact Wilcoxon signed-rank test on {d_s}, α = 0.05.
- **Effect sizes:** the Hodges–Lehmann median of d with a 95% CI, and the matched-pairs rank-biserial correlation.
- **Equivalence:** TOST with two one-sided Wilcoxon tests against ±δ, each at α = 0.05, with δ from §8.

**Decision table.** The headline is chosen by this table, not after the fact.

| Superiority p < 0.05 | TOST p < 0.05 | Outcome | Headline |
|---|---|---|---|
| yes | — | **Better** | Under declared behaviour, the current model tracks an emulated DDS system's component ranking better than the published engine, by HL = … [CI]. |
| no | yes | **Equivalent** | Within ±δ, the current model and the published engine rank components equally well against an emulated DDS system. The added machinery does not change rankings under these conditions. |
| no | no | **Inconclusive** | The study cannot distinguish the two models. |

A negative HL with a CI excluding 0 is reported as **Worse**, using a two-sided p-value.

**Inconclusive remains possible, stated in advance.** On the pilot's `integration_hub_migration_system` (§8), the mean leave-one-repetition-out ρ of I_obs on itself was 0.90 (SD 0.007). Three publishers stand clear of the others. The other 17 lie between 0.014 and 0.038, yet are ordered consistently across repetitions (ρ 0.84–0.86 within that group alone). On this scenario, observed noise leaves room for ρ_s up to about 0.90 and resolves differences near δ = 0.05. A first round on the testbed before its replica-heartbeat fix gave 0.89 (§8).

An earlier pilot run on the same scenario gave 0.56, with the 17 low-impact publishers reordered from one repetition to the next. Its traces were not archived and the difference is unexplained. So the ceiling is measured again on every scenario in the study (C_s, §7), not assumed from the pilot.

Inconclusive is still possible for two reasons:
- other scenarios may be noisier than this pilot;
- with n = 9 included scenarios (§8), only a few losses are tolerated (§9).

An Inconclusive result is reported as the table states it, and is not evidence that the two models are equal. Repetitions are not added after any comparison has been seen.

## 7. Secondary and descriptive analyses

**Secondary family** (Holm, α = 0.05, two-sided exact Wilcoxon on scenarios, all under O-open):

| ID | Question | Statistic | Note |
|---|---|---|---|
| H2 | Is the published engine's ranking valid in absolute terms? | ρ_s(S0, I_obs) − 0.70 | 0.70 is the existing `spearman` gate |
| H3 | Does S2 beat its own first-order reference? | ρ_s(S2, I_obs) − ρ_s(R, I_obs) | If not, the simulation adds no ranking value over a formula |
| H4 | Does S0 beat that reference? | ρ_s(S0, I_obs) − ρ_s(R, I_obs) | Tests the published oracle's added value |
| H5 | Does calibration help? | Per-scenario median per-reader delivery error, S2 − S3 | Calibration data never come from the evaluated runs |

**Descriptive, no test:**
- **Noise ceiling C_s:** the mean leave-one-repetition-out ρ of I_obs on itself. Every ρ_s is reported next to C_s, because no simulator can be expected to exceed it reliably.
- **Attribution:** S1 versus S0 separates the QoS rule from the deployment model.
- **Delivery error:** per-reader median error for S0, S1 and S2. S0 is disadvantaged by construction because its latency drop is absent from O-open, so this is not evidence of ranking quality.
- **Brokers and hosts:** ρ and stall-set Jaccard for S2 and S3. There is no comparator, because S0 cannot observe these faults.
- **Sinks:** absolute I_obs and I_dyn, as the negative control.
- **Instrument check:** the null distribution from arm N. If the median ρ_s(N) lies outside ±0.10, the metric or pipeline is faulty, and confirmatory results are withheld until the cause is found and reported.
- **Scaling check:** ρ(S0 on the scaled copy, S0 on the committed scenario), and ρ_s against κ.
- **Latency:** p50 and p95 error at κ = 1 only.
- **DDS statuses:** `compare_dds_status` for S2 on a sample of 5 faults per scenario.
- **O-react:** S4 and S0 against I_obs, reported as *the cost of assuming open-loop behaviour if the system is reactive*. **It must not be reported as evidence that reactive modelling is more accurate.**

### What each result allows us to say

| Result | Allowed claim | Not allowed |
|---|---|---|
| H1 Better | The current model matches emulated rankings better under declared behaviour | "Labels are more accurate" for real systems; "prediction validation improved" |
| H1 Equivalent | The added models do not change rankings here | "The new models are useless", since brokers, hosts and gray failures are outside H1 |
| H2 holds | Published I_dyn rankings hold up on an emulated system | That I_dyn is valid for production |
| H3 fails | Against this testbed, simulation adds no ranking value over Eq. 7 | That simulation never adds value |

## 8. Pilot and δ

**Pilot instances:** `tiny_system` and `integration_hub_migration_system`, which are outside the population. No pilot run is compared with a simulator.

**The pilot sets:**
- **B_h:** the highest per-host delivery load at which a load ramp keeps rate error ≤ 5% and CPU p95 ≤ 80% of one core in every container, taken as the lower of the two pilot scenarios.
- **δ** = max(0.05, the median, over pilot instances with at least 10 publishing Applications, of the SD of leave-one-repetition-out ρ on I_obs). It is a noise measure, never an effect. Only `integration_hub_migration_system` qualifies, with 20; `tiny_system` has 3, too few for rank noise to be measured. This rule was set before that scenario's SD was known.
- **Machine time:** the projected total, using the §4 rule.

**Recording.** B_h, δ, the included scenarios and their κ are written into this section in the freezing commit.

### Pilot results (2026-11-16)

Recorded before freezing and confirmed unchanged by the freezing commit. No run below was compared with a simulator. Artifacts are in `results/fidelity_study/` (`pilot/`, `capacity.json`).

**Testbed version.** These runs use per-app replica heartbeats (`runtime.replica_partition`). A first round on 2026-11-15 used one shared heartbeat partition. That round's every replicated instance heard every other app's heartbeats, N² × 5 deliveries per second that `study.host_loads` does not count. On `enterprise` (190 replica instances) standbys lost their peers' heartbeats and published beside them all run. The first round is archived in `results/fidelity_study/pre-heartbeat-fix/`; its figures are listed at the end of this subsection.

**Load ramps** (`fidelity_study.py ramp`, fault-free, 40 s per step, stopping at the first failing step):

| Pilot | Multipliers | Highest passing load, msg/s | First failing load, msg/s | Cause |
|---|---|---:|---:|---|
| `tiny_system` | 1, 2, 5, 10, 20, 50, 100, 150 | 3,033 (CPU p95 74%) | 4,550 | CPU p95 87% |
| `integration_hub_migration_system` | 1, 2, 5–10, 12 | 3,445 (CPU p95 76%) | 4,134 | CPU p95 85% |

Rate error was 0 at every step; CPU was the binding limit in both pilots. A finer `tiny_system` grid between 3,033 and 4,550 would change no candidate's κ.

- **B_h = 3,033 msg/s.**
- **CPU noise.** `tiny_system` at 100× drew CPU p95 57% in the first round and 74% here, though the heartbeat change barely touches it (8 replica instances). The CPU gate therefore carries run-to-run noise of about ±15 points.

**Noise** (`fidelity_study.py noise`, κ = 1, 20 publishing Applications × 3 repetitions, 60 of 60 runs valid, about 71 s per run): leave-one-repetition-out ρ = 0.899, 0.902, 0.913.

- **SD = 0.007, so δ = max(0.05, 0.007) = 0.05.**
- **Noise ceiling on this scenario: 0.90.** Three publishers stand clear of the others, and the other 17 lie between 0.014 and 0.038, ordered consistently (ρ 0.84–0.86 within that group alone). An earlier pilot gave 0.56; its traces are not archived and the difference is unexplained. §6 and §13 decision 3 use this figure and record the earlier one.

**Inclusion** (`fidelity_study.py capacity --capacity 3033`, one 60 / κ s fault-free run each, gate as in §2):

| Scenario | κ | Median rate error | Peak container CPU p95 | Included |
|---|---:|---:|---:|:---:|
| healthcare | 1 | 0 | 8% | yes |
| iot_smart_city | 1 | 0 | 11% | yes |
| microservices | 1 | 0 | 25% | yes |
| hub_and_spoke | 1 | 0 | 36% | yes |
| industrial_scada | 1 | 0 | 38% | yes |
| telecom_ran | 1 | 0 | 43% | yes |
| logistics_fleet | 1 | 0 | 43% | yes |
| realtime_gaming | 1 | 0 | 44% | yes |
| atm | 1 | 0 | 69% | yes |
| av | 1 | 0 | 108% | **no**: CPU gate |
| enterprise | 1 | 0.10 (max 0.66) | 67% | **no**: rate gate |
| financial_trading | 0.165 | — | — | **no**: κ < 0.2 |

- **n = 9**, all at κ = 1, so latency results count for every included scenario (§2). No included scenario had a replica takeover before the end of its run, and in each one every publishing host's data reached at least one other host.
- `av` stays below B_h in msg/s yet saturates one container (N1, 92.6% in the first round): per-message CPU cost differs across scenarios, so B_h does not predict the CPU gate everywhere. Running `av` at a lower κ is not in §2 and would need an amendment before freezing.
- `enterprise` fails for two reasons. (1) Split-brain: 30 replicated apps publish from both instances. Takeovers now occur only in the first 7 s (17, against 247 spread over the whole run in the first round). (2) Discovery: 6 of 39 publishing hosts (N0, N2, N7, N29, N31, N32) exchanged no data with any other host for the whole run, and N5's data reached no one; every replicated app whose primary is on N0 is among the 30. The start barrier waits until every host has created its DDS entities, not until they have matched. The first round had one such host (N5). No other scenario has any. Making `enterprise` runnable needs a match-aware start barrier and is not attempted before freezing.

**First round (shared heartbeat partition, 2026-11-15).** B_h = 2,756 (`integration_hub_migration_system` passed at 2,756, failed at 3,100; `tiny_system` passed at 4,550). Noise ceiling 0.89, SD 0.032, δ = 0.05. The same 9 scenarios were included, with peak CPU p95 up to 75% (telecom_ran); `av` failed at 92.6% CPU and `enterprise` at median rate error 0.345 with split-brain in 70 apps.

**Machine time.** 508 targets (the §4 rule) × 3 repetitions × 2 conditions, plus 11 fault-free runs per scenario, is 3,147 runs. At the noise pilot's measured 71 s per run that is about 62 hours, or about 70 hours at the §4 estimate of 80 s, before §10 reruns. This is under the 14-day limit, so the application cap stays at 30.

## 9. Attainable-p floor (exact Wilcoxon signed-rank)

"k smallest losses" means the losing scenarios are the k with the smallest |d_s|.

| n | one-sided, 0 losses | 1 | 2 | 3 | two-sided, 0 losses | 1 | 2 | 3 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 0.016 | 0.031 | 0.078 | 0.22 | 0.031 | 0.062 | 0.16 | 0.44 |
| 8 | 0.0039 | 0.0078 | 0.020 | 0.055 | 0.0078 | 0.016 | 0.039 | 0.11 |
| 10 | 0.00098 | 0.0020 | 0.0049 | 0.014 | 0.0020 | 0.0039 | 0.0098 | 0.027 |
| 12 | 0.00024 | 0.00049 | 0.0012 | 0.0034 | 0.00049 | 0.00098 | 0.0024 | 0.0068 |

**Consequence.** At n = 6, H1 is testable, but no member of the four-test Holm family can reach significance, because Holm's first threshold is 0.0125. The secondary family needs n ≥ 8, and at n = 8 a test can pass Holm's first threshold only with no losses, and its second (0.0167) with at most one. Below n = 8 it is reported descriptively.

## 10. Exclusions and failures

- **Failed run:** a container crash outside the injected fault, a run whose pre-fault rate error exceeds 10%, or a missing trace. It is rerun up to twice with a new seed, and every failure is reported.
- **Lost target:** a target without 3 valid repetitions is dropped from all arms.
- **Lost scenario:** a scenario losing more than 10% of its targets, or left with fewer than 10 publishing applications, is excluded and reported.
- **Undefined correlation:** a constant vector makes ρ_s undefined, and the scenario is dropped from that contrast and reported. It is never coerced to 0.
- **Blinding:** no comparison between a simulator and I_obs is computed until all runs finish. Progress monitoring reads run validity only.
- **Fixed after freezing:** no seed, target, arm, δ, κ, threshold or metric may change without an amendment in §12.

## 11. Artifacts

- **Runner:** `reproduce/fidelity_study.py`, with fingerprinted resume.
- **Analysis:** `reproduce/fidelity_significance.py`, tested on synthetic traces before freezing.
- **Outputs:** `results/fidelity_study/`. This directory is untracked; the artifacts are archived on Zenodo together with the raw traces.

**Tooling status.**

| Item | Status |
|---|---|
| I_obs from a trace (`fidelity.observed_impact`), checked against the engine's `i_dyn` | Built. Largest difference 0.0002 on `atm`; up to about 0.03 at 1 Hz on `tiny`, because whole samples are counted |
| Open-loop plans, rate scaling, Eq. 7, target selection, CPU logging, load ramp, multi-replica crash test | Built and tested |
| Arms S0–S4 (`study.simulate_arm`), including the S3 profile path | Built and tested |
| S3's calibrator (`TelemetryCalibrator`) | Fits service times on deadline drops as well as deliveries (PR #123), so it is no longer biased low where deadlines drop samples. It recovers rates, service times and trigger policies from a simulated trace (`tests/test_calibration_identifiability.py`). Neither condition here drops late samples (§3, `qos_semantics="dds"`), so the change does not alter this study's calibration data |
| Runner: `ramp`, `noise`, `capacity`, `sweep`, `simulate`, with §10 validity checks and reruns | Built. `sweep` and `simulate` refuse to run until this file is frozen |
| Analysis: per-scenario contrasts, §6 decision table, Holm, arm N, ceiling, §7 descriptives | Built. Refuses to run until the sweep and the arms are complete |
| End-to-end check | Whole pipeline tested on the in-process transport, on a fixture outside the population |
| Docker path of the new `sweep` code | Exercised on `tiny_system`: a baseline, an application crash, a host crash and the calibration run, all valid |

## 12. Amendments

### Amendment 1: liveness of standby-only hosts (2026-11-21, before any simulator comparison)

**Status when written.**
- **Sweep progress:** the sweep had finished five of the nine scenarios: iot_smart_city, healthcare, hub_and_spoke, microservices and telecom_ran. It had also started `industrial_scada`, with 5 baselines and 44 fault runs recorded, all in condition O-open.
- **Blinding:** no simulator arm had been run and no comparison with I_obs had been computed (§10 "Blinding"). The diagnosis below used only:
  - the validity fields of the run records (`valid`, `failures`);
  - the deployment plan;
  - one host's raw telemetry log from the run in progress, read for timing only.
- **No outcome known:** nothing that bears on H1–H5 was known when this amendment was written.

**What prompted it.**
- **The failures:** in `industrial_scada`, 31 of the first 80 attempts failed the §10 validity check (2 of 7 baseline attempts and 29 of 73 fault-run attempts). Every one failed for the same reason: `host stopped early: N4`, with N4's last log record 0.1–1.0 s after the run started.
- **Effect so far:** target A22 lost one repetition after three failed attempts. At this rate the §10 lost-scenario rule (more than 10% of targets lost) would exclude the scenario.
- **The cause is the check, not the host.** Both apps on N4 are hot-standby replicas:
  - A21 also runs on N10, and A117 also runs on N16.
  - In both cases the other replica has the lower id, so it is the active instance under the testbed's replica rule (`saag/testbed/runtime.py`).
  - A warm standby "neither serves nor emits", so a healthy N4 has nothing to log once it has started.
- **Why runs passed only sometimes:** N4 passed when its log happened to contain a late record, such as a DDS `requested_deadline_missed` status from a standby reader or deliveries after a takeover. That makes validity, and therefore which targets are lost, depend on incidental timing rather than on whether N4 was running.
- **Scope of the problem:** among the nine included scenarios, N4 of `industrial_scada` is the only host on which every component is a standby replica and no broker runs. No other host is affected.

**Original rule (§10 "Failed run", as implemented in `study.run_validity`).** Every host's telemetry log must exist and be non-empty. Its last record must lie within max(5 s, 10% of the run) of the end of the trace, except for a host that is the fault target.

**Amended rule.**
- **Standby-only hosts:** a *standby-only host* runs no broker, and every app on it is replicated with a lower-id replica on another host. Its log must still exist and be non-empty. Whether it stopped early is decided by container liveness instead of log recency: the host's container must appear in the `docker stats` samples already taken for CPU logging (§2) within max(5 s, 10% of the run) of the end.
- **Every other host:** the original rule applies unchanged.
- **Rest of §10:** the pre-fault rate-error bound, the two reruns and the lost-target and lost-scenario rules are unchanged.

**Scope and re-run.**
- **Where the new rule changes anything:** it differs from the original rule only on standby-only hosts. Among the nine scenarios the only such host is `industrial_scada`'s N4, so the classification of every run already recorded in the other five scenarios is unchanged.
- **Re-running industrial_scada:** its runs recorded under the original rule are set aside, but kept and reported. The scenario is re-run from scratch, baselines and fault runs, in both conditions. It uses the registered seeds, target order and repetitions, so every run of the scenario is classified under one rule.
- **Run order:** `industrial_scada` is run last. Moving it changes no seed: seeds are keyed by scenario, condition, target and repetition, not by execution order.

**Cost of the amendment.**
- **Machine time:** re-running `industrial_scada` adds the roughly 1.7 h already spent on it under the original rule.
- **Blind spot:**
  - A standby-only host whose agent hangs while its container keeps running would now pass the check. Such a host emits nothing even when healthy, so the original rule could not distinguish this case either.
  - When a standby-only host takes over during a fault run, its deliveries are checked by the unchanged pre-fault rate-error bound and by the trace itself.
- **Reported in the paper:**
  - the number of `industrial_scada` attempts rejected under the original rule;
  - the fact that the scenario was re-run under this amendment.

**Implementation.**
- **Code changes:**
  - `study.standby_only_hosts(plan)` defines a standby-only host.
  - `study.CpuSampler.last_seen()` gives each container's last `docker stats` sample.
  - `measured_run` passes those last-seen times to `study.run_validity`, which applies the amended rule to standby-only hosts. Without them (local mode), the original rule applies.
- **Tests** in `tests/test_fidelity_study.py`:
  - `test_amendment_1_judges_a_standby_only_host_by_container_liveness`: the original rule rejects a silent but live standby host, and the amended rule accepts it.
  - `test_amendment_1_leaves_active_hosts_on_the_log_rule`: a host that is not standby-only is still judged by its log.
  - `test_amendment_1_changes_only_industrial_scada_n4`: across the nine included scenarios, `industrial_scada`'s N4 is the only standby-only host.
- **Run order:** the session runner's `--defer` option runs `industrial_scada` last.
- **Commit:** this text and the code change are registered together, in the commit that adds this section.

### Amendment 2: `industrial_scada` withdrawn (2026-11-22, before any simulator comparison)

**Status when written.**
- **Sweep progress:** eight of the nine scenarios were finished in both conditions or about to be: iot_smart_city, healthcare, hub_and_spoke, microservices, telecom_ran, realtime_gaming and logistics_fleet were finished and retained under §10, and `atm` was in its last O-react runs. `industrial_scada` had no runs under Amendment 1; its runs under the original rule were set aside (Amendment 1).
- **Blinding:** no simulator arm had been run and no comparison with I_obs had been computed. The only data read were the validity fields of the run records.
- **No outcome known:** nothing that bears on H1–H5 was known, for `industrial_scada` or for any other scenario.

**Decision.** `industrial_scada` is withdrawn from the study. The study's author took this decision to finish the study without the scenario's full re-run under Amendment 1 (about 400 runs, 7–8 h of machine time). It is a decision about cost, not about the scenario's data: the scenario's observed impacts were never compared with any simulator, and no simulator arm is run on it.

**Consequences.**
- **n = 8** included scenarios, all at κ = 1. The §8 inclusion table is otherwise unchanged.
- **§9 floors at n = 8:** H1 one-sided p can reach 0.0039 with no losses, 0.0078 with one, 0.020 with two and 0.055 with three. The secondary family remains testable: at n = 8 a test passes Holm's first threshold (0.0125) only with no losses, and its second (0.0167) with at most one.
- **§6 decision table, δ, arms, seeds, targets, metrics and every other rule:** unchanged.

**Reported in the paper.**
- That `industrial_scada` passed the §2 inclusion gate and was withdrawn after freezing, by this amendment, for the reason above.
- The 80 attempts made on it under the original rule (49 run records, 31 attempts rejected by the check that Amendment 1 corrected), which are kept but not analysed.
- That the study has n = 8, not the n = 9 stated in §6 and §8.

**Implementation.**
- `reproduce/fidelity_study.py` defines `EXCLUDED = {"industrial_scada": "Amendment 2"}`; `included()` drops it, so `simulate` runs no arm on it.
- `included()` also keeps only the §2 candidates. `results/fidelity_study/capacity.json` was rewritten on 2026-11-17, after freezing, by exploratory capacity checks that added five `realworld_*` scenarios outside §2. Before this amendment `simulate` would have run arms on them. The nine §8 rows in that file are unchanged (all included, κ = 1).
- `reproduce/fidelity_significance.py` uses the same `included()`.
- `reproduce/fidelity_sweep_session.py` drops it from its scenario list and writes `sweep/COMPLETE` once the remaining eight are done.
- Test: `test_amendment_2_withdraws_industrial_scada_everywhere` in `tests/test_fidelity_study.py`.
- **Commit:** this text and the code change are registered together, in the commit that adds this section, before `simulate` is run.

## 13. Design decisions

Settled by the study's author before freezing:

1. **Scaling floor: κ ≥ 0.2.** It keeps enough samples per window. At the pilot's capacity limit it is expected to exclude `financial_trading`, subject to the §2 capacity check.
2. **Primary arm: S2, the full current model.** H1 tests the model as a whole, so a win cannot be credited to one of its parts. S1 versus S0 is reported descriptively, to show how much of the gap comes from the DDS rule alone.
3. **Repetitions: 3 per target per condition.** The recorded noise pilot (§8) gave a ceiling of 0.90, with low-impact publishers ordered consistently across 3 repetitions. Each extra repetition would add about 20 hours of machine time (§8) without a matching gain in rank stability. This decision was first taken on an earlier pilot that gave 0.56, for a different reason: more repetitions would not separate the low-impact group. The decision is unchanged and its reason is replaced; §6 records both figures.


---

# Part II — Study 2: Expanded Independent Dimensions (Frozen 2026-11-24)

**Status: FROZEN 2026-11-24** (archived historical protocol; executed with deviations disclosed in `RESULTS_V2.md`, superseded on H2.1 and H2.3 by Parts III–IV below).

- **Population:** $n = 13$ full-rate ($\kappa = 1$) topologies (`iot_smart_city`, `healthcare`, `hub_and_spoke`, `microservices`, `telecom_ran`, `realtime_gaming`, `logistics_fleet`, `atm`, `industrial_scada`, `realworld_autoware_ros2`, `realworld_edgex`, `realworld_homeassistant`, `realworld_trainticket`) plus `realworld_cloud_microservices` ($\kappa = 0.744$, non-latency hypotheses only; $n = 14$ total).
- **Hypotheses:** Primary **H2.1** (`S2` vs. `S0` steady-state p50 latency error, one-sided exact Wilcoxon, $n = 13$); Holm-corrected secondary **H2.2a/b** (infrastructure crash $\rho$ and stall Jaccard $J$ vs. 0.85, $n = 14$), **H2.3** (perturbed calibration `S2` vs. `S3` delivery error, $n = 14$), **H2.4** (top-3 publisher omissions vs. crash reference, $n = 14$).
- **Pre-freeze fix:** `stalled_in_trace` updated to incorporate `1.5 * max_pre_gap` to prevent sub-1 Hz integer-second false stalls (`healthcare` `A4`).

---

# Part III — Faithful Blinded Replication: H2.1 (Frozen 2026-12-01)

**Status: FROZEN (2026-12-01)** — Commit `b8143b02`, runner `reproduce/h2_1_faithful_replication.py`, results `RESULTS_H2_1.md`.

- **Safeguards:** Global seeded random run order (`H21_SEED = 20261201`), 39 full-rate Docker + Cyclone DDS runs ($13 \times 3$, `duration_s = 60.0`, `warmup_s = 5.0`), Study 1 §10 + Amendment 1 validity checks with up to 2 retries, strict two-phase blinding (`sweep` has zero simulator/stats imports; `analyze` requires sealed `manifest.json` + verified SHA-256 gzip archives), 5-seed simulator aggregation (`SIM_SEEDS = (42, 123, 456, 789, 2024)`).
- **Primary test (`H2.1-rep`):** One-sided exact Wilcoxon on $d_i = \mathrm{err}_{\mathrm{S0},i} - \mathrm{err}_{\mathrm{S2},i}$ ($n = 13$, $\alpha = 0.05$), HL + 95% CI, TOST ($\delta = \pm 0.05$), plus 25% p50 and 35% p95 tolerance attainment.

---

# Part IV — Faithful Blinded Replication: H2.3 (Frozen 2026-12-08)

**Status: FROZEN (2026-12-08)** — Runner `reproduce/h2_3_faithful_replication.py`, results `RESULTS_H2_3.md`.

> **Provenance correction note (2026-12-22):** Git history shows that `H2.3-rep` was executed on dirty working tree `dbfab5bb` (`2026-12-08T21:53:09Z`–`22:28:01Z`, sealed `22:28:02Z`) and committed ~20.3 h post-run in `555e10ee` (`2026-12-09T18:53:36Z`); `555e10ee` is therefore a post-run commit rather than a pre-execution freeze commit, and no independent pre-execution timestamp exists (full timeline and `dbfab5bb..555e10ee` diff in `docs/research/edt-sosym/SUPPLEMENT.md`, Table S5c).

- **Safeguards:** Global seeded random run order (`H23_SEED = 20261208`), 28 perturbed Docker + Cyclone DDS runs ($14 \times 2$ disjoint `cal` and `eval` runs under $+50\%/-35\%$ topic rate shifts on 40% of topics + $2\times$ busiest-host service time; `duration_s = 60.0`, `warmup_s = 5.0`), full validity checks, gzip + SHA-256 archiving, strict two-phase blinding, 5-seed simulator aggregation.
- **Primary test (`H2.3-rep`):** Paired `S2` vs. `S3` per-reader delivery error on disjoint `eval` traces ($n = 14$, exact Wilcoxon + HL 95% CI). Scoped as a parameter-recovery round trip through real Cyclone DDS rather than independent fidelity.

---

# Part V — Final Cross-Middleware Confirmatory Study: C-H1, C-H2, C-H3 (Frozen 2026-12-14)

**Status: FROZEN (2026-12-14)** — Committed prior to executing `reproduce/confirmatory_study.py sweep`. No simulator comparison or statistical test runs until all scheduled runs are finalized, validity-checked, SHA-256 gzip-archived, and sealed in `results/confirmatory_study/manifest.json`.

> **Provenance correction note (2026-12-22):** The original line above ("Committed prior to executing") is preserved unmodified for auditability, but Git history shows that Part V was executed on dirty working tree `b475250c` (`2026-12-14T20:03:00Z`–`21:38:08Z`, sealed `21:38:08Z`) and committed together with its 124-run results ~5.9 h post-run in `f27323d7` (`2026-12-15T03:34:27Z`; pushed `03:34:32Z`). Local `data/scenarios_confirmatory/MANIFEST.json` records `generated_at: 2026-12-14T18:10:35Z` (~1.9 h before first run), which is a local file timestamp rather than an independent pre-execution timestamp; see `docs/research/edt-sosym/SUPPLEMENT.md`, Table S5c for the full timeline and `b475250c..f27323d7` diff.
>
> **Repository mapping (post-Part-VI archival note):** On `main`, this exact 124-run Part V runner (restored verbatim from commit `f27323d7`) is preserved as `reproduce/confirmatory_study_part5.py`, reading/writing the archived Part V directory `results/confirmatory_study_v1_20261214/` and `docs/research/fidelity/CONFIRMATORY_RESULTS.md`. The later Part VI exploratory follow-up (160 runs) resides in `reproduce/confirmatory_study.py`.

## 1. Motivation & Design Principles

Preliminary studies (Parts I–IV and post-hoc ablations) revealed that emulating `Broker` vertices over brokerless Cyclone DDS via `BrokerRelay` sleep stubs drove 97% of sleep-stub latency gains, while exposing three core independent research questions requiring clean, forward-designed confirmation on **unseen topologies, fresh seeds, and strictly disjoint calibration/evaluation runs**:
1. **C-H1:** Effect of shared host-CPU pools (`S2`) vs. independent stations (`S1`) on **brokerless Cyclone DDS** under **true Docker single-core CPU caps (`cpus: 1`)**.
2. **C-H2:** Superiority of **M/M/1-inverted black-box transit calibration (`S3_transit`)** over uncalibrated `S2` and default internal-broker abstention (`S3_abstain`) on **native Eclipse Mosquitto MQTT 5.0**.
3. **C-H3:** **Nominal-relative drift detection** same-session false-positive control and $1.50\times$ pure slowdown detection recall across **both brokerless DDS and native MQTT**, compared directly against raw noise-calibrated tolerances (`calibrate_tolerances`).

To keep the frozen corpus (`data/scenarios/MANIFEST.json`) untouched, **8 brand-new topologies** (4 brokerless DDS + 4 brokered MQTT) are generated into `data/scenarios_confirmatory/` using fresh seeds (`9101–9104` and `9201–9204`) and validated under WF1–WF3 prior to execution.

## 2. Safeguards (Enforced in Code & Unit Tests)

1. **Register first:** `reproduce/confirmatory_study.py` refuses to execute unless this file contains `**Status: FROZEN (2026-12-14)`.
2. **Strict two-phase blinding:** `reproduce/confirmatory_study.py` has zero top-level simulator, calibrator, fidelity-comparison, or statistical imports (verified by AST test in `tests/test_confirmatory_study.py`). Phase 2 (`analyze`) refuses to run unless `manifest.json` is `"sealed"` and every archived trace passes SHA-256 verification.
3. **Fresh seeds & strictly disjoint calibration/evaluation:** Every `(study, scenario, role, rep)` receives a unique deterministic seed derived from `CONF_SEED = 20261214`; calibration traces (`cal` / `nom_0..2`) are strictly disjoint from evaluation traces (`eval_0..2` / `nom_eval` / `slow_150`).
4. **True Docker `cpus: 1` enforcement (C-H1):** Every C-H1 host node sets `cpu_cores = 1` and builds with `service_work="cpu"`; pre-flight checks assert `"cpus": 1` on every service in `docker-compose.yml`.
5. **Validity checks with bounded reruns:** `returncode == 0`, host/container liveness, and median topic publication rate error $\le 10\%$; up to 2 retries (`MAX_ATTEMPTS = 3`) logged in `attempts.jsonl`.
6. **Simulator aggregation:** 5-seed median (`SIM_SEEDS = (42, 123, 456, 789, 2024)`).

> **Deviation note (2026-12-23):** The raw comparator in C-H3 was computed with `seed = 42` only (`reproduce/confirmatory_study_part5.py`, `calibrate_tolerances` call), not with the 5-seed median stated in item 6. C-H1 and C-H2 follow item 6. Part VI repeated the C-H3 raw comparison with five seeds and reached the same conclusion.

> **Execution note (2026-12-23):** The reported Part V sweep (`2026-12-14T20:03:00Z`–`21:38:08Z`) is the second complete sweep. A first 124-run sweep (`18:12Z`–`20:01Z`, 115 valid) was discarded and deleted because a path error in the runner had written empty trace archives. Analysis stopped on the empty traces, so no simulator comparison was obtained. Before the repeat, the path error was fixed and the validity check in item 5 was changed: hosts that carry only native Mosquitto brokers and/or standby replicas are judged by container liveness (`standby_only_hosts()` in `saag/testbed/study.py`). The old rule had rejected all 9 runs of `conf_mqtt_clinic`. Hypotheses, arms, seeds and decision criteria were not changed. The "~1.9 h before first run" in the correction note above refers to the first reported run; the discarded runs began about one minute after the topologies were generated. Source: local session log, not independent evidence. Full timeline: `docs/research/edt-sosym/SUPPLEMENT.md`, Table S5c(f).

## 3. Hypotheses, Populations, Parameters & Decision Criteria

### C-H1: Brokerless Single-Core CPU-Capped Host-CPU Pools (Native Cyclone DDS)
- **Population ($n = 8$ brokerless topologies, zero `Broker` vertices):**
  - 4 brand-new generated topologies (`conf_dds_robotics`, `conf_dds_avionics`, `conf_dds_telemetry`, `conf_dds_factory`; 5–8 hosts, 16–32 apps, 14–22 topics).
  - 4 existing topologies stripped of brokers and run with fresh seeds (`atm_brokerless`, `realworld_autoware_ros2_brokerless`, `realworld_edgex_brokerless`, `realworld_homeassistant_brokerless` — all zero unhosted libraries, ensuring exact 1-core Docker/SimPy host-CPU parity).
- **Parameters:** `transport="dds"`, `service_work="cpu"`, `cpus=1` per host container, $u_s = \min(0.65,\, 0.75 / \max_h N_{\text{stations}}(h))$ so busiest host targets $\approx 75\%$ single-core utilization, `qos_semantics="dds"`, `open_loop=True`, `duration_s = 35.0`, `warmup_s = 5.0`. Disjoint runs per topology: 1 `cal` + 3 `eval` $\Rightarrow$ **32 Docker runs**, globally shuffled.
- **Arms:** Primary: uncalibrated `S1` (independent stations) vs. `S2` (shared 1-core `PriorityResource` host-CPU pool). Secondary: disjointly calibrated `S3_S1` vs. `S3_S2` (fitted on `cal`, evaluated on `eval_0..2`).
- **Tests & Decision Criteria ($\alpha = 0.05$, Holm-corrected across C-H1a & C-H1b):**
  - **C-H1a (Primary — p50 error):** One-sided exact Wilcoxon signed-rank test on $\Delta_{50,i} = e_{50}(\mathrm{S1}) - e_{50}(\mathrm{S2})$. **Confirmed** iff $p_{\mathrm{Holm}} < 0.05$, $\mathrm{HL} > 0$, and $\ge 6/8$ topologies improve; otherwise classified as **mixed / non-preemptive vs. CFS mismatch**.
  - **C-H1b (Secondary — p95 tail error):** Two-sided exact Wilcoxon test on $\Delta_{95,i} = e_{95}(\mathrm{S1}) - e_{95}(\mathrm{S2})$, explicitly testing whether non-preemptive queueing improves or overshoots preemptive Linux CFS tails.

### C-H2: Native Mosquitto MQTT 5.0 M/M/1 Transit Calibration (`S3_transit` vs. `S2` & `S3_abstain`)
- **Population ($n = 8$ brokered native Mosquitto topologies):**
  - 4 brand-new generated topologies (`conf_mqtt_building`, `conf_mqtt_grid`, `conf_mqtt_warehouse`, `conf_mqtt_clinic`; 5–8 hosts, 2–3 brokers, 18–36 apps, 15–26 topics).
  - 4 existing brokered topologies run with fresh seeds (`realworld_homeassistant`, `realworld_edgex`, `healthcare`, `integration_hub_migration`).
- **Parameters:** `transport="mqtt"` (unmodified native `mosquitto` 2.0.21 C daemons, `paho-mqtt` 2.1.0, `saag-testbed-mqtt:latest`), `qos_semantics="dds"`, `open_loop=True`, `duration_s = 35.0`, `warmup_s = 5.0`. Disjoint runs per topology: 1 `cal` + 3 `eval` $\Rightarrow$ **32 Docker runs**, globally shuffled.
- **Arms:** `S2` (uncalibrated synthetic plan broker times), `S3_abstain` (disjoint S2M calibration abstaining on internal broker service time), `S3_transit` (disjoint S2M calibration applying M/M/1 sojourn inversion $S_b = \min(\bar{W}_b / (1 + \lambda_b \bar{W}_b),\, 0.80/\lambda_b)$ from `saag.transit_ms`), plus `S0` logged descriptively.
- **Tests & Decision Criteria ($\alpha = 0.05$, 4-way Holm correction across C-H2a–d):**
  - **C-H2a:** `S3_transit` $<$ `S2` on p50 error (one-sided exact Wilcoxon, $n = 8$).
  - **C-H2b:** `S3_transit` $<$ `S3_abstain` on p50 error (one-sided exact Wilcoxon, $n = 8$).
  - **C-H2c:** `S3_transit` $<$ `S2` on p95 error (one-sided exact Wilcoxon, $n = 8$).
  - **C-H2d:** `S3_transit` $<$ `S3_abstain` on p95 error (one-sided exact Wilcoxon, $n = 8$).
  - **Confirmed** per comparison iff $p_{\mathrm{Holm}} < 0.05$, $\mathrm{HL} > 0$, and median `S3_transit` delivery error $\le 0.05$ (confirming $\rho_b < 1$ queue stability).

### C-H3: Nominal-Relative Drift Detection Across DDS and MQTT (Same-Session FP & $1.50\times$ Slowdown Recall)
- **Population ($n = 12$ topologies across both middleware paradigms):**
  - 6 brokerless Cyclone DDS topologies: `conf_dds_robotics`, `conf_dds_avionics`, `conf_dds_telemetry`, `conf_dds_factory`, `atm_brokerless`, `realworld_autoware_ros2_brokerless`.
  - 6 native Mosquitto MQTT topologies: `conf_mqtt_building`, `conf_mqtt_grid`, `conf_mqtt_warehouse`, `conf_mqtt_clinic`, `realworld_homeassistant`, `healthcare`.
- **Parameters:** `qos_semantics="dds"`, `open_loop=True`, `service_work="sleep"`, `duration_s = 35.0`, `warmup_s = 5.0`. Same-session block per topology (topology order globally shuffled; 5 disjoint runs per topology):
  - 3 nominal baseline fitting runs (`nom_0`, `nom_1`, `nom_2`) $\to$ fits both `calibrate_baseline_relative_tolerances` (nominal-relative) and `calibrate_tolerances` (raw simulator-vs-observed baseline comparator, `margin = 1.25`, `quantile = 0.85`).
  - 1 held-out same-session nominal test run (`nom_eval`) $\to$ evaluates **FP**.
  - 1 held-out pure $1.50\times$ service-time slowdown run (`slow_150`, zero rate shift, applied to every application station) $\to$ evaluates **TP** (latency-family recall & pure latency-only recall).
  - Total: $12 \times 5 =$ **60 Docker runs**.
- **Tests & Decision Criteria:**
  - **C-H3a (Same-session FP control):** Confirmed iff nominal-relative same-session FP $\le 1/12$ ($\le 8.3\%$, target `0/12`, reported with Clopper–Pearson 95% CI) while median calibrated p50 tolerance stays $\le 0.30$ (vs. raw noise-calibrated p50 tolerance).
  - **C-H3b ($1.50\times$ slowdown recall & tolerance efficiency):** Confirmed iff nominal-relative latency-family recall $\ge 10/12$ ($\ge 83.3\%$, exact one-sided binomial test against $0.50$, $p < 0.02$), nominal-relative recall $\ge$ raw recall, and nominal-relative p50 tolerances are strictly narrower than raw tolerances (one-sided exact Wilcoxon $p < 0.01$).

## 4. Grand Compute Budget

| Study | Topologies | Runs | Estimated Wall Time |
|---|---:|---:|---:|
| C-H1 (Brokerless 1-core CPU DDS) | 8 | 32 | ~25 min |
| C-H2 (Native Mosquitto MQTT calibration) | 8 | 32 | ~25 min |
| C-H3 (Cross-middleware drift: DDS + MQTT) | 12 | 60 | ~42 min |
| **Total** | **16 unique** | **124** | **~95 min** |

---

# Part VI — Revised Cross-Middleware Confirmatory Study: H1, H2, H3 (Frozen 2026-12-16)

**Status: FROZEN (2026-12-16)** — Committed on a clean git tree (`dirty: false`) prior to executing `reproduce/confirmatory_study.py sweep`. No simulator comparison or statistical test executes until all 160 scheduled Docker runs pass validity checks, are archived with SHA-256 checksums, and are sealed in `results/confirmatory_study/manifest.json`. Part V's earlier 124-run outputs are archived separately in `results/confirmatory_study_v1_20261214/`.

> **Repository mapping (post-run reporting note):** Because Part VI was designed after Part V's outcomes were known and reused Part V's 16 topologies, the SoSyM manuscript reports Part VI only descriptively (Table S5b). Its runner `reproduce/confirmatory_study.py` writes its markdown summary to `docs/research/fidelity/CONFIRMATORY_RESULTS_PART6.md` so Part V's `CONFIRMATORY_RESULTS.md` is never overwritten.

> **Clarification note (2026-12-23):** Item 1 below states that calibrated shared-CPU pools "double-count Linux CFS contention". This is a possible explanation, not an established cause. It can apply only to the calibrated pools (`S3_S2`), not to the uncalibrated `S2` arm of C-H1, which uses planned service times. See Table S29 of `docs/research/edt-sosym/SUPPLEMENT.md`.

## 1. Motivation & Revisions Over Part V

Auditing Part V revealed three experimental confounds and one protocol-hygiene gap resolved here before final execution:
1. **H1 (Single-core CPU-capped brokerless DDS):** Setting $u_s = 0.75 / \max_h N_{\text{stations}}(h)$ without rate scaling pushed 3/8 containers to 101% CPU saturation while shrinking median service time to 0.4–2.5 ms (inside the 0.65–3.36 ms DDS/OS transport floor), and logging only wall-clock `service_ms` caused calibrated shared-CPU pools to double-count Linux CFS contention. Part VI caps busiest-host planned CPU burn at $u_{\text{burn}} = 0.65$ with uniform rate scaling $\kappa_s \le 1$ so median planned service time sits at $\ge 10\text{ ms}$, logs true CPU thread demand (`saag.service_cpu_ms`), and adds an exact work-conserving **preemptive processor-sharing (`S2_PS`)** host-CPU arm alongside non-preemptive FIFO (`S2_FIFO`) and independent stations (`S1`).
2. **H2 (Native Mosquitto MQTT 5.0 broker calibration):** M/M/1 sojourn inversion (`S3_transit`) systematically underpredicted periodic-arrival (`D/M/1`-like) native Mosquitto latencies because Mosquitto's per-message forwarding time is microseconds while observed `transit_ms` is mostly fixed TCP/client-loop offset with heavy-tailed scheduling spikes. Part VI adds an empirical **non-queueing median transit delay arm (`S3_delay`)** alongside `S3_transit`, `S3_abstain`, `S2`, and `S0`, reports signed `sim/obs` bias, and evaluates both **Stratum A (nominal model plans)** and **Stratum B (controlled strictly-stable broker-plan misspecification: $\rho = 0.88$ slow prior on even indices, $0.20\times$ fast prior on odd indices)** offline on the identical sealed native Mosquitto traces (removing post-hoc subgrouping).
3. **H3 (Cross-middleware nominal-relative drift):** Part V tested only a global $1.50\times$ slowdown (where raw noise-calibrated tolerances tied at 12/12), used a single simulator seed (`42`) for the raw comparator, and ran 1 held-out nominal run per topology. Part VI evaluates the raw comparator on the **5-seed simulator median**, runs **2 held-out same-session nominal runs** per topology ($n = 12$ scenarios / $24$ runs), and evaluates **three distinct slowdown regimes** in the same session: localized busiest-host $1.50\times$ (`slow_150_host`), global $1.50\times$ (`slow_150_global`), and moderate global $1.25\times$ (`slow_125_global`).
4. **Protocol integrity:** `require_frozen()` enforces both `**Status: FROZEN (2026-12-16)` and a clean git working tree (`dirty: false`) before `sweep` starts.

## 2. Safeguards (Enforced in Code & Unit Tests)

1. **Register on a clean commit first:** `reproduce/confirmatory_study.py` refuses to run unless this file contains `**Status: FROZEN (2026-12-16)` and `git status --porcelain` is empty.
2. **Strict two-phase blinding:** Zero top-level simulator, calibrator, fidelity, or statistical imports (verified by AST test in `tests/test_confirmatory_study.py`). Phase 2 (`analyze`) requires `manifest.json["status"] == "sealed"` and 100% SHA-256 verification.
3. **Fresh seeds & strictly disjoint calibration/evaluation:** Every `(study, scenario, role, rep)` receives a unique deterministic seed derived from `CONF_SEED = 20261216`; calibration traces are strictly disjoint from evaluation traces.
4. **True Docker `cpus: 1` enforcement (H1):** Every H1 host node sets `cpu_cores = 1` and `service_work = "cpu"`; pre-flight checks assert `"cpus": 1` on every service in `docker-compose.yml`.
5. **Validity checks with bounded reruns:** `returncode == 0`, host/container liveness, and median topic publication rate error $\le 10\%$; up to 2 retries (`MAX_ATTEMPTS = 3`) logged in `attempts.jsonl`.
6. **Simulator aggregation:** 5-seed median (`SIM_SEEDS = (42, 123, 456, 789, 2024)`) across all three studies (H1, H2, and H3).

## 3. Hypotheses, Populations, Parameters & Decision Criteria

### H1: Brokerless Single-Core CPU-Capped Host-CPU Pools (Native Cyclone DDS)
- **Population ($n = 8$ brokerless topologies, zero `Broker` vertices):**
  - 4 unseen generated topologies (`conf_dds_robotics`, `conf_dds_avionics`, `conf_dds_telemetry`, `conf_dds_factory` in `data/scenarios_confirmatory/`).
  - 4 existing topologies stripped of brokers (`atm_brokerless`, `realworld_autoware_ros2_brokerless`, `realworld_edgex_brokerless`, `realworld_homeassistant_brokerless`).
- **Parameters:** `transport="dds"`, `service_work="cpu"`, `cpus=1` per host container, busiest-host planned CPU burn $u_{\text{burn}} = 0.65$ ($u_s = \min(0.65,\, 0.65 / \max_h N_{\text{stations}}(h))$), uniform rate scaling $\kappa_s \le 1$ (with $0.5\,\text{Hz}$ topic floor) so median planned service time is $\ge 10\,\text{ms}$, `qos_semantics="dds"`, `open_loop=True`, `duration_s = 35.0`, `warmup_s = 5.0`. Disjoint runs per topology: 1 `cal` + 3 `eval` $\Rightarrow$ **32 Docker runs**, globally shuffled.
- **Arms:** Uncalibrated: `S1` (independent stations), `S2_FIFO` (non-preemptive 1-core `PriorityResource`), `S2_PS` (exact preemptive 1-core `ProcessorSharingResource`). Disjointly calibrated on `cal`: `S3_S1` (fitted on wall-clock `service_ms`), `S3_S2_FIFO` and `S3_S2_PS` (fitted on true CPU demand `service_cpu_ms`).
- **Tests & Decision Criteria ($\alpha = 0.05$, Holm-corrected across the 4 primary uncalibrated tests H1a–H1d):**
  - **H1a (Non-preemptive vs. independent, p50):** Two-sided exact Wilcoxon on $e_{50}(\mathrm{S1}) - e_{50}(\mathrm{S2\_FIFO})$.
  - **H1b (Non-preemptive vs. independent, p95):** Two-sided exact Wilcoxon on $e_{95}(\mathrm{S1}) - e_{95}(\mathrm{S2\_FIFO})$.
  - **H1c (Preemptive PS vs. non-preemptive FIFO, p50):** One-sided exact Wilcoxon testing $e_{50}(\mathrm{S2\_PS}) < e_{50}(\mathrm{S2\_FIFO})$.
  - **H1d (Preemptive PS vs. non-preemptive FIFO, p95):** One-sided exact Wilcoxon testing $e_{95}(\mathrm{S2\_PS}) < e_{95}(\mathrm{S2\_FIFO})$.
  - **Secondary (reported with exact Wilcoxon & HL 95% CIs):** `S2_PS` vs. `S1` (two-sided p50/p95), `S3_S1` vs. `S1` (p50/p95), and `S3_S2_PS` vs. `S3_S1` / `S3_S2_FIFO` (p50/p95), plus signed `sim/obs` ratios.

### H2: Native Mosquitto MQTT 5.0 Black-Box Broker Transit Calibration
- **Population ($n = 8$ brokered native Mosquitto topologies):**
  - 4 unseen generated topologies (`conf_mqtt_building`, `conf_mqtt_grid`, `conf_mqtt_warehouse`, `conf_mqtt_clinic`).
  - 4 existing brokered topologies (`realworld_homeassistant`, `realworld_edgex`, `healthcare`, `integration_hub_migration`).
- **Parameters:** `transport="mqtt"` (unmodified native `mosquitto` 2.0.21 C daemons, `paho-mqtt` 2.1.0), `qos_semantics="dds"`, `open_loop=True`, `service_work="sleep"`, `duration_s = 35.0`, `warmup_s = 5.0`. Disjoint runs per topology: 1 `cal` + 3 `eval` $\Rightarrow$ **32 Docker runs**, globally shuffled.
- **Arms:** `S0` (no broker stations, descriptive), `S2` (uncalibrated plan broker times), `S3_abstain` (disjoint calibration abstaining on broker time), `S3_transit` (M/M/1 sojourn inversion, Eq. 2), `S3_delay` (empirical non-queueing median `transit_ms` offset).
- **Two Pre-Registered Strata (evaluated offline on the identical 32 sealed native Mosquitto runs):**
  - **Stratum A (Nominal model plans):** Tests whether `S3_transit` (4-way Holm one-sided exact Wilcoxon vs. `S2` and `S3_abstain` on p50/p95) or `S3_delay` (parallel 4-way Holm family vs. `S2` and `S3_abstain` on p50/p95) dominates under default generated/declared plans, subject to median delivery error $\le 0.05$.
  - **Stratum B (Controlled misspecified broker plans):** Model-side broker `capacity_msgs_s` perturbed to a strictly stable high-load slow prior ($\rho = 0.88$, `mult = 0.88 / 0.65` $\approx 4\times$ M/M/1 sojourn) on even-indexed topologies (`0, 2, 4, 6`) and an under-estimated fast prior (`0.20×` service time, $\rho = 0.13$) on odd-indexed topologies (`1, 3, 5, 7`), testing whether `S3_transit` and `S3_delay` recover accuracy over `S2` and `S3_abstain` (4-way Holm per calibration mode, $\alpha = 0.05$, median delivery error $\le 0.05$).
  - Signed `sim/obs` ratios and `S0` p50/p95 errors are reported alongside every stratum.

### H3: Cross-Middleware Nominal-Relative Drift Detection (DDS + MQTT)
- **Population ($n = 12$ topologies: 6 brokerless DDS + 6 native Mosquitto MQTT):**
  - DDS: `conf_dds_robotics`, `conf_dds_avionics`, `conf_dds_telemetry`, `conf_dds_factory`, `atm_brokerless`, `realworld_autoware_ros2_brokerless`.
  - MQTT: `conf_mqtt_building`, `conf_mqtt_grid`, `conf_mqtt_warehouse`, `conf_mqtt_clinic`, `realworld_homeassistant`, `healthcare`.
- **Parameters:** `qos_semantics="dds"`, `open_loop=True`, `service_work="sleep"`, `duration_s = 35.0`, `warmup_s = 5.0`. Topology order globally shuffled; each topology's **8 runs** execute contiguously in one same-session block:
  - 3 nominal fitting runs (`nom_0`, `nom_1`, `nom_2`) $\to$ fits `calibrate_baseline_relative_tolerances` (nominal-relative) and `calibrate_tolerances` (`raw`, evaluated against the **5-seed median** `S2` simulator reference across `SIM_SEEDS`, `margin = 1.25`, `quantile = 0.85`).
  - 2 held-out same-session nominal runs (`nom_eval_0`, `nom_eval_1`) $\to$ evaluates same-session **FP** (both scenario-level `/12` and run-level `/24`).
  - 1 held-out localized busiest-host $1.50\times$ slowdown (`slow_150_host`, zero rate shift; busiest host defined deterministically by highest subscribed-topic count, tie-broken by active subscriber count then host ID).
  - 1 held-out global $1.50\times$ slowdown (`slow_150_global`, zero rate shift, all application stations).
  - 1 held-out moderate global $1.25\times$ slowdown (`slow_125_global`, zero rate shift, all application stations).
  - Total: $12 \times 8 =$ **96 Docker runs**.
- **Tests & Decision Criteria:**
  - **H3a (Same-session FP control):** Confirmed iff scenario-level FP $\le 1/12$, run-level FP $\le 1/24$ (reported with Clopper–Pearson 95% CIs), and median nominal-relative p50 tolerance $\le 0.30$.
  - **H3b ($1.50\times$ recall & tolerance efficiency):** Confirmed iff nominal-relative latency-family recall $\ge 10/12$ on `slow_150_global` (exact one-sided binomial $p < 0.02$ vs. $0.50$), nominal-relative p50 tolerances are strictly narrower than 5-seed `raw` tolerances (one-sided exact Wilcoxon $p < 0.01$), and nominal-relative recall $\ge$ `raw` recall on `slow_150_global`, `slow_150_host`, and `slow_125_global` (with paired exact McNemar comparisons reported for `slow_150_host` and `slow_125_global`).

## 4. Grand Compute Budget (Part VI)

| Study | Topologies | Runs | Estimated Wall Time |
|---|---:|---:|---:|
| H1 (Brokerless 1-core CPU-capped DDS) | 8 | 32 | ~25 min |
| H2 (Native Mosquitto MQTT, Strata A & B) | 8 | 32 | ~25 min |
| H3 (Cross-middleware drift: DDS + MQTT) | 12 | 96 | ~68 min |
| **Total** | **16 unique** | **160** | **~118 min** |

