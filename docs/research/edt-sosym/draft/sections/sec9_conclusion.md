## Conclusion

Before deployment, a digital twin prototype can often be compared only with a counterpart generated from the same model. For this situation, we presented an *independence-aware fidelity assessment method* (**C3**), which classifies mechanisms as independent, shared or stubbed and tests simulator results against closed-form baselines. It builds on a graph metamodel (**C1**) and on generated DDS and MQTT counterparts with trace-based calibration (**C2**).

The method changed what we can claim. Crash agreement reflected shared construction and matched closed-form baselines. On DDS, calibrated tail latency met tolerance on seven of eight topologies, but a service-time formula did nearly as well, showing no clear added value. Limited post hoc added-value fidelity remains: median latency on four of eight DDS topologies and tail latency on seven of eight MQTT topologies. Neither timing improvement was confirmed, and drift detection is monitoring, not fidelity.

These findings are limited to a single workstation and to generated or hand-curated models. Future work will extend the evaluation to several hosts and further middleware, improve the CPU, broker and partition models, and study the transition to a deployed twin instance. When a model and its counterpart share an origin, their agreement should be assessed for independence before it is called fidelity.
