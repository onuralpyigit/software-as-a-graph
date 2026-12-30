## Independence-Aware Fidelity Assessment

Because the counterpart is compiled from $\mathcal{G}$, treating every agreement with it as fidelity would be circular [56]. Our main contribution (**C3**) is a method that decides in three steps which agreement counts as fidelity evidence for the simulator (Fig. 3). Steps 1 and 2 ask whether the agreement concerns behaviour that the model does not prescribe, and whether it is close enough. Step 3 asks a different question: does the simulator add predictive value over a simple formula? We count only agreement that passes all three steps. A result that fails only Step 3 does not show that the simulator is unfaithful. It shows that the agreement cannot be credited to the simulated dynamics, because a formula without them does about as well.

![Figure 3](../../figures/fig3_decision.png)

**Figure 3.** The assessment method as a decision path for one compared quantity, such as crash impact or p95 latency. Only agreement that passes all three steps is counted. Step 3 tests added predictive value; failing it does not show that the simulator is unfaithful

### Step 1: classify mechanisms before comparing traces

Each counterpart mechanism is assigned to one of three classes before any traces are compared (Table 5). A mechanism is *independent* if its behaviour comes from real middleware or the operating system and the model does not prescribe it. It is *shared* if the simulator and the counterpart read the same value or rule from the deployment plan, and *stubbed* if the counterpart replaces the real mechanism with a placeholder.

Some quantities combine classes. In latency, scheduling and transport are independent, whereas service times come from the shared plan or from calibration. Step 2 can still show agreement on such a quantity, and Step 3 then tests whether simulation adds value beyond the service times alone.

**Table 5.** Classification of counterpart mechanisms (C3)

| Counterpart part | Class | What agreement means | Evaluated by |
| --- | --- | --- | --- |
| Middleware delivery, discovery, liveliness, forwarding and reconnection; Linux networking and CPU scheduling; elapsed time; process kills and network cuts | Independent | Candidate for fidelity evidence | C-H1, C-H2, partitions |
| Topic rates, service times, emulated DDS broker relays, queue bounds, failover rule, placement | Shared (same plan) | Agreement by shared construction | Crashes; parameter recovery |
| Trigger policies and handling of late messages | Shared (same configuration) | Agreement by shared construction | Cascades in the standalone applications |
| Application logic | Stubbed | Nothing: real business logic is not tested | Standalone applications, in part |
| End-to-end latency | Independent and shared | Candidate, subject to Step 3 | C-H1, C-H2, latency baseline |

### Step 2: compare one simulated and one observed trace

Each report compares an $I_{\mathrm{dyn}}$ trace with a counterpart trace in three dimensions. For the *steady state*, relative errors per topic or reader are checked against the tolerances of Eq. (5). Eq. (5) is a strict criterion for a whole trace. In Section 7, we use a weaker summary for each latency metric: a topology is within tolerance if the median relative error over its topics (then the median over simulator seeds and evaluation runs) is at most $\varepsilon_m$. Up to half of its topics may therefore exceed the tolerance, and we do not claim that such a topology satisfies Eq. (5). For the *fault response*, the observed impact $I_{\mathrm{obs}}(v)$ applies Eq. (1) to counterpart traces. Impact rankings are compared with Spearman's $\rho$ (only for $n \ge 5$ targets), and the sets of publishers that fall silent, called stall sets, with Jaccard similarity $J$. A publisher counts as stalled when it stays silent until the end of the run for at least $\max(1\,\text{s}, 3/\hat r, 1.5\cdot\text{max pre-fault gap})$, where $\hat r$ is its own rate before the fault. The *middleware status*, for DDS only, counts the entities that report liveliness, deadline or sample-loss events.

### Step 3: test the agreement against closed-form baselines

A closed-form baseline asks “could we have known this without simulating?” It may use the same inputs as the simulator version it is compared with, but no simulated time and no queues. If it predicts the observations about as well as the simulator, the agreement is not counted. On mixed quantities like latency, Step 3 separates simulated dynamics from service times alone; on crashes, a plan-only baseline confirms that the shared plan suffices.

For crashes, the baselines are $\mathbf{R}$ and $\mathbf{R}_{\mathrm{infra}}$ (Eqs. (2) and (3)); for applications with reactive triggers, we also apply the declared trigger policies, which $\mathbf{R}_{\mathrm{infra}}$ ignores. For latency, a *service-time baseline* predicts the p50 and p95 latency of a topic as quantiles of its subscribers' service-time distributions, weighted equally. On MQTT, it adds the service time of the broker. Both the policy extension and this baseline were added after the main results were known.

“About as well” needs a margin. For latency, we fixed the rule before computing the baseline: the simulator adds value only if it lowers the median relative error by more than 0.05 (Hodges–Lehmann estimate over topologies) and a one-sided exact Wilcoxon test gives $p < 0.05$. A difference of at most 0.05 is not counted as added value, which does not prove equivalence. This test covers all topologies of a block together, whereas the tolerance of Step 2 is checked for each topology, so a result can count for some topologies only. For crashes, we had set no margin, and the comparison there is our judgement. In future studies, baselines and margins should be fixed in the protocol, and the margin should be small compared with the tolerance of Step 2.

Our companion manuscript uses related formulas to check whether a *ranker* merely restates a simulator [18]; here, the *simulator* is tested.

### The method applied to the running example

Consider again the crash of the `perception` host, for which the simulator predicts an impact of 0.498 and 0.498 was observed. A plain comparison would call this excellent fidelity, but the result depends on placement and trigger policies, which are *shared* (Step 1), and the baseline with the declared policies gives 0.500 (Step 3). The agreement shows only that both sides execute the same plan.

Latency in the same pipeline includes independent transport and scheduling, so it is a candidate (Step 1). After calibration, the p95 error was 0.096, well within the 35% tolerance (Step 2). For Step 3, we had to repeat the runs, because the original traces had been overwritten. In the repeat, the p95 error was 0.153 for the simulator and 0.197 for the service-time baseline. This advantage is below our margin of 0.05, so the result is not counted.
