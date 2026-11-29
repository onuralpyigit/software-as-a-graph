## 4. Bidirectional Transformations: Model-to-System and System-to-Model

### 4.1 Model to system (M2S): generating the executable counterpart

To satisfy R4 prior to deployment, the exogenous M2S transformation compiles one model instance into a Docker + Cyclone DDS deployment (one container per modelled host) in three stages (Figure 2). Every message traverses real Cyclone DDS 11.0.1 wire protocols, Linux bridge networking, OS scheduling and kernel-level `tc`/`docker` faults, with only application business logic replaced by timing stubs. Full QoS/chaos tables and harness notes (including opt-in CPU-bound service burn and payload carrying at $\approx 12$ ns/byte) are provided in [SUPPLEMENT.md](../../SUPPLEMENT.md) Tables S2–S3.

```mermaid
flowchart LR
    G["Model G<br/>scenario JSON"] -->|resolve| P["Deployment plan<br/>deployment.json"]
    P -->|emit| C["Build context<br/>Dockerfile, compose file,<br/>pinned framework copy"]
    C -->|up| R["Running system<br/>one container per host"]
    F["Fault specifications"] -->|compile| A["Chaos plan<br/>timed actions"]
    P --> A
    A --> R
```

**Figure 2:** The model-to-system transformation. All runtime semantics are resolved once into `deployment.json`; the chaos plan compiles from the same fault specifications that the simulators consume.

1. **Deployment plan:** resolves topic rates, QoS contracts, broker routes, host residents, replicas, trigger policies and mean service times (sized to the 0.65 default utilisation) once into `deployment.json` using the same functions that configure the simulators. Any disagreements therefore stem from timing and transport rather than divergent model readings.
2. **Middleware mapping and stub runtime:** maps topic QoS contracts (reliability, durability, history depth, deadline, priority, payload size, 1 s automatic liveliness lease) to Cyclone DDS policies as unit-testable plain data (Supplement Table S2). Two structural concepts are explicitly emulated: *brokers* compile to relay processes bridging ingress and egress partitions with 1 s active/standby lease failover (relay endpoints are excluded from application DDS status); *replicas* run one instance per host with the lowest ID active and warm standbys taking over after 1 s. Each stub runs publisher threads, a single shared worker thread servicing bounded queues, and a dedicated DDS *WaitSet poller thread* (avoiding the Python GIL stalls that listener callbacks on DDS receive threads would otherwise cause).
3. **Pinned build context, unified faults and trace links:** emits a Dockerfile, Compose file (shared bridge with `NET_ADMIN`), pinned Cyclone DDS 11.0.1 and a framework code snapshot. One `FaultSpec` list drives both simulators and chaos compilation (Supplement Table S3): `docker kill`/`pause` for hosts, 0.1 s-polled control files for application/broker faults, and `tc` ingress drops over the shared `connects_to` reachability module for link/device partitions. Unsupported faults (e.g. buffer leaks, redelivery storms, host-level omissions) are logged in machine-readable `caveats` and are never silently skipped. Containers, DDS topics, control files and telemetry all carry modelled element IDs to provide auditable traceability (Bordeleau et al., 2020; Michael et al., 2025) by construction.

### 4.2 System to model (S2M): telemetry, calibration and identifiability

The S2M transformation maps observed traces into a *calibrated profile* overriding declared values in $I_{\mathrm{dyn}}$ (R5), recording provenance per fitted value and abstaining when telemetry cannot identify a parameter. Both $I_{\mathrm{dyn}}$ and the counterpart emit the same OpenTelemetry-shaped JSON-lines schema (seven operational event types—`publish`, `deliver`, `deadline_miss`, `drop`, `forward`, `state`, `status`—plus `health` for operational summaries; full specification and exact estimator thresholds in Supplement §S3), thereby eliminating dual-parser drift.

In the post-warm-up window, the calibrator fits five parameter groups: (1) *outage-robust topic rates* (active duration minus crash silence gaps); (2) *application and broker service times* (exponential or lognormal derived from `deliver`+`deadline_miss` and `forward` events respectively, with `deadline_miss` included to avoid the 45% survivor bias observed on ATM); (3) *workload burstiness* (periodic, Poisson or MMPP via inter-arrival CV and Fano-factor segmentation); (4) *trigger policies* (*periodic*, *any-of*, *all-of* or `k_of_n:K`) derived from emission rates across input-freshness states when discriminating outages occur, abstaining otherwise; and (5) *incremental EMA updates* (`update_profile`, $\alpha = 0.5$) for rolling re-calibration. Semantically mismatched slots used by other simulators (e.g. per-edge failure correlations) are intentionally left blank.

We verify parameter recovery as automated CI tests (Table 3) on the 74-component ATM scenario (60 s fault-free and 200 s staggered-outage traces) plus small synthetic unit round trips (2–5 apps, one seed). The negative rows are a first-class modelling result: post-deployment periodic traces cannot narrow staleness windows or latent burstiness, so twin conclusions sensitive to them must retain that uncertainty.

**Table 3:** Parameter recovery: simulate with known parameters, calibrate the trace and compare `[P]`. (a) ATM identifiability experiment. (b) Unit round trips on small synthetic systems (one seed).

| Parameter | Recovered? | Evidence |
|---|---|---|
| *(a) ATM scenario (74 components)* | | |
| Topic rates | yes | median relative error 3% (outage-robust on fault traces) |
| App service mean & CV | yes | median relative error 1%; all 30 apps within $\le 3.6$ SE |
| Trigger policy | yes, if observable | 16–17 of 17 apps with inputs/outputs answered, 100% correct across true staleness windows of 2, 3 or 6 periods |
| Staleness window | no | no estimator; not determined by trace |
| Workload burstiness | no, if periodic | periodic declared workload leaves burst ratio unobservable |
| *(b) Unit round trips* | | |
| Broker service mean & CV | yes | from `forward` events of simulator and testbed relays |
| `k_of_n:K` trigger policy | yes | $K = 2$ identified on 3-input app from partial-outage ramp |
| Workload burstiness (MMPP) | yes, if bursty | burst ratio 4.0 recovered in 1.5–6.0; burst fraction 0.1 in 0.02–0.35; zero false positives on periodic/Poisson traces |

---

← [§3 Requirements, Metamodel and Twin Architecture](sec3_architecture.md) | [Index](../draft.md) | [§5 Fidelity Assessment and Pre-Registered Studies](sec5_fidelity.md) →
