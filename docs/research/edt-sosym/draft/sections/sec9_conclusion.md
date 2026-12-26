## Conclusion

Before deployment, a digital twin prototype can often be compared only with a counterpart generated from the same model. For this situation, we presented an *independence-aware fidelity assessment method* (**C3**). It classifies mechanisms as independent, shared or stubbed, and tests simulator results against closed-form baselines. The method builds on a single graph metamodel (**C1**) and on generated DDS and MQTT counterparts with trace-based calibration (**C2**).

The method changed what we can claim. Crash results and tail latency both appeared to show strong agreement, but simple baselines explained them about as well. Only median latency showed a clear benefit of simulation, with insufficient accuracy on half of the DDS topologies. Neither proposed improvement of simulator timing was confirmed. The drift detector met its criteria, but it is a monitor, not fidelity evidence.

These findings are limited to a single workstation and to generated or hand-curated models. Future work will extend the evaluation to several hosts and further middleware, improve the CPU, broker and partition models, and study the transition to a deployed twin instance. More generally, when a model and its counterpart share the same origin, their agreement should be assessed for independence before it is reported as fidelity.
