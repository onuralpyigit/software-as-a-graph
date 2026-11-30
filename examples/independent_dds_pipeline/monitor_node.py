"""Independent Cyclone DDS monitor node: consumes object_tracks + control_cmd and logs deliveries."""
from __future__ import annotations

import os
import time

from cyclonedds.core import InstanceState, ReadCondition, SampleState, ViewState, WaitSet
from cyclonedds.domain import DomainParticipant
from cyclonedds.sub import DataReader, InvalidSample
from cyclonedds.topic import Topic
from cyclonedds.util import duration

from common import JsonlLogger, SensorMsg, cpu_work, make_qos, wait_for_start


def main() -> None:
    domain_id = int(os.environ.get("DDS_DOMAIN_ID", "77"))
    dp = DomainParticipant(domain_id)
    r_tracks = DataReader(dp, Topic(dp, "indep_object_tracks", SensorMsg),
                          qos=make_qos(reliable=True, depth=20, deadline_ms=250))
    r_cmd = DataReader(dp, Topic(dp, "indep_control_cmd", SensorMsg),
                       qos=make_qos(reliable=True, depth=20, deadline_ms=250))

    ws = WaitSet(dp)
    c_tracks = ReadCondition(r_tracks, SampleState.Any | ViewState.Any | InstanceState.Any)
    c_cmd = ReadCondition(r_cmd, SampleState.Any | ViewState.Any | InstanceState.Any)
    ws.attach(c_tracks)
    ws.attach(c_cmd)

    log = JsonlLogger(f"{os.environ['TELEMETRY_DIR']}/H_monitor.jsonl", "monitor")
    t0, dur = wait_for_start()
    stop_at = t0 + dur

    while time.time() < stop_at:
        ws.wait(duration(milliseconds=20))
        for topic_name, reader, cond in (("object_tracks", r_tracks, c_tracks), ("control_cmd", r_cmd, c_cmd)):
            for s in reader.take(N=32, condition=cond):
                if isinstance(s, InvalidSample):
                    continue
                t_in = time.time()
                cpu_work(bytes(s.payload), iterations=500)
                t_out = time.time()
                log.emit(
                    "saag.deliver", topic_name,
                    **{
                        "saag.publisher": s.publisher,
                        "saag.latency_ms": (t_out - s.created_unix_s) * 1000.0,
                        "saag.service_ms": (t_out - t_in) * 1000.0,
                        "messaging.message.id": s.seq,
                    },
                )

    log.close()


if __name__ == "__main__":
    main()
