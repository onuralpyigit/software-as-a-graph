# Independent Native MQTT 5.0 / Eclipse Mosquitto Smart-Building IoT Mesh

Independently authored 7-container native MQTT 5.0 smart-building IoT deployment with **zero `saag` imports**, two dedicated official `eclipse-mosquitto:2.0` broker containers (`H_broker_ingest`, `H_broker_control`), and five `paho-mqtt` 2.1.0 Python services executing GIL-releasing SHA-256 CPU work across conjunctive (`all_of`) and disjunctive (`any_of`) reactive triggers.

## Architecture (`architecture.json`)
- **Brokers:** `B_ingest` (`H_broker_ingest`, routes `temp_readings`, `motion_events`, `env_state`), `B_control` (`H_broker_control`, routes `hvac_cmd`).
- **Services:** `temp_sensor` (10 Hz, QoS 0), `motion_sensor` (20 Hz, QoS 1), `env_aggregator` (`any_of`, 8 Hz, QoS 1), `hvac_controller` (`all_of`, 15 Hz, QoS 1), `building_actuator` (sink).

## Reproduce Validation
```bash
python3 reproduce/independent_mqtt_iot_eval.py --duration 35 --warmup 5
```
Results are saved to `results/independent_mqtt_iot_eval/results.json` (Online Resource 1, Table S27).
