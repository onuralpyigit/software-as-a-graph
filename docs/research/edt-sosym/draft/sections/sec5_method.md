## Independence-Aware Fidelity Assessment

This section presents our main contribution (**C3**): a method for deciding how much of the agreement between a DTP and its generated counterpart counts as fidelity evidence. Because the counterpart is compiled from $\mathcal{G}$, treating every agreement as fidelity would be circular [58]. The method asks three questions, one per step (Fig. 3). Only agreement that passes all three counts.

![Figure 3](../../figures/fig3_decision.png)

**Figure 3.** The assessment method as a decision path for one compared quantity, such as crash impact or p95 latency. Only agreement that passes all three steps counts as fidelity evidence

### Step 1: classify mechanisms before comparing traces

Each counterpart mechanism is assigned to one of three classes (Table 5):

- *Independent:* the behaviour comes from real middleware or the operating system, and the model does not prescribe it.
- *Shared:* the simulator and the counterpart read the same value or rule from the deployment plan.
- *Stubbed:* the counterpart replaces the real mechanism with a placeholder.

Some quantities combine classes. Latency is the main case: scheduling and transport are independent, but service times come from the shared plan or from calibration. Agreement on such a quantity is only a candidate for fidelity evidence, and Step 3 decides.

**Table 5.** Classification of counterpart mechanisms (C3)

| Counterpart part | Class | What agreement means | Evaluated by |
| --- | --- | --- | --- |
| Middleware delivery, discovery, liveliness, forwarding and reconnection; Linux networking and CPU scheduling; elapsed time; process kills and network cuts | Independent | Candidate for fidelity evidence | C-H1, C-H2, partitions |
| Topic rates, service times, emulated DDS broker relays, queue bounds, failover rule, placement | Shared (same plan) | Agreement by shared construction | Crashes; parameter recovery |
| Trigger policies and handling of late messages | Shared (same configuration) | Agreement by shared construction | Cascades in the standalone applications |
| Application logic | Stubbed | Nothing: real business logic is not tested | Standalone applications, in part |
| End-to-end latency | Independent and shared | Candidate, subject to Step 3 | C-H1, C-H2, latency baseline |

### Step 2: compare one simulated and one observed trace

Each report compares an $I_{\mathrm{dyn}}$ trace with a counterpart trace in three dimensions:

1. **Steady state:** relative errors per topic or reader, checked against the tolerances of Eq. (5).
2. **Fault response:** the observed impact $I_{\mathrm{obs}}(v)$ applies Eq. (1) to counterpart traces. Rankings are compared with Spearman's $\rho$ (only for $n \ge 5$ targets). The sets of publishers that fall silent, called stall sets, are compared with Jaccard similarity $J$. A publisher counts as stalled when it stays silent until the end of the run for at least $\max(1\,\text{s}, 3/\hat r, 1.5\cdot\text{max pre-fault gap})$, where $\hat r$ is its own rate before the fault.
3. **Middleware status:** the number of entities that report liveliness, deadline or sample-loss events. Mosquitto exposes no equivalent counters, so this dimension covers DDS only.

### Step 3: test the agreement against closed-form baselines

A closed-form baseline answers the question “could we have known this without simulating?” It may use the same inputs as the simulator version it is compared with, but no simulated time and no queues. If the baseline predicts the observations about as well as the simulator does, the agreement is not counted as fidelity evidence. We use one baseline per quantity:

- **Crashes:** $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ (Eqs. (2) and (3)). For applications with reactive triggers, we also apply the declared trigger policies, which $\mathbf{R}_{\mathrm{infra}}$ ignores.
- **Latency:** a *service-time baseline*. It predicts the p50 and p95 latency of a topic as quantiles of its subscribers' service-time distributions, weighted equally. On MQTT, it adds the service time of the broker. It ignores queueing and transport.

Both extensions, the trigger policies and the service-time baseline, were added after the main results were known.

“About as well” needs a margin. For latency, we fixed the rule before computing the baseline. The simulator adds value only if it lowers the median relative error by more than 0.05 (Hodges–Lehmann estimate over topologies) and a one-sided exact Wilcoxon test gives $p < 0.05$. A difference of at most 0.05 is not counted as added value; it does not prove equivalence. This test covers all topologies of a block together, whereas the tolerance of Step 2 is checked for each topology. A result can therefore count for some topologies only. For crashes, we had set no margin, so the comparison there is our judgement. We recommend that future studies fix baselines and margins in their protocol. A margin should be small compared with the tolerance of Step 2.

Our companion manuscript uses related formulas to check whether a *ranker* merely restates a simulator [18]. Here, the *simulator* itself is tested against observations.

### The method applied to the running example

Consider again the crash of the `perception` host. The simulator predicts an impact of 0.498, and 0.498 was observed. A plain comparison would call this excellent fidelity. Under our method, the crash result depends on placement and trigger policies, which are *shared* (Step 1). Step 3 confirms this: the baseline with the declared policies gives 0.500. The agreement shows that both sides execute the same plan, and no more.

The latency of the same pipeline is a different case. After calibration, its p95 error was 0.096, well within the 35% tolerance (Step 2). Latency includes independent transport and scheduling, so it is a candidate (Step 1). For Step 3, we had to repeat the runs, because the original traces had been overwritten. In the repeat, the p95 error was 0.153 for the simulator and 0.197 for the service-time baseline. This advantage is below our margin of 0.05, so the result is not counted. Calibrated service times alone would have given a similar estimate.
