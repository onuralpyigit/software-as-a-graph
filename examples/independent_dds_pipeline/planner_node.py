"""Independent Cyclone DDS planner node: consumes object_tracks + imu_data, computes trajectory, emits control_cmd."""
from __future__ import annotations

import os
import time

from cyclonedds.core import InstanceState, ReadCondition, SampleState, ViewState, WaitSet
from cyclonedds.domain import DomainParticipant
from cyclonedds.pub import DataWriter
from cyclonedds.sub import DataReader, InvalidSample
from cyclonedds.topic import Topic
from cyclonedds.util import duration

from common import JsonlLogger, SensorMsg, cpu_work, make_qos, wait_for_start


def main() -> None:
    domain_id = int(os.environ.get("DDS_DOMAIN_ID", "77"))
    dp = DomainParticipant(domain_id)
    r_tracks = DataReader(dp, Topic(dp, "indep_object_tracks", SensorMsg),
                          qos=make_qos(reliable=True, depth=20, deadline_ms=250))
    r_imu = DataReader(dp, Topic(dp, "indep_imu_data", SensorMsg),
                       qos=make_qos(reliable=False, depth=20, deadline_ms=150))
    w_cmd = DataWriter(dp, Topic(dp, "indep_control_cmd", SensorMsg),
                       qos=make_qos(reliable=True, depth=20, deadline_ms=250))

    ws = WaitSet(dp)
    c_tracks = ReadCondition(r_tracks, SampleState.Any | ViewState.Any | InstanceState.Any)
    c_imu = ReadCondition(r_imu, SampleState.Any | ViewState.Any | InstanceState.Any)
    ws.attach(c_tracks)
    ws.attach(c_imu)

    log = JsonlLogger(f"{os.environ['TELEMETRY_DIR']}/H_planner.jsonl", "planner")
    t0, dur = wait_for_start()
    stop_at = t0 + dur
    seq = 0
    last_imu = 0.0

    while time.time() < stop_at:
        ws.wait(duration(milliseconds=20))
        for s in r_imu.take(N=64, condition=c_imu):
            if isinstance(s, InvalidSample):
                continue
            t_in = time.time()
            cpu_work(bytes(s.payload), iterations=400)
            t_out = time.time()
            last_imu = t_out
            log.emit(
                "saag.deliver", "imu_data",
                **{
                    "saag.publisher": s.publisher,
                    "saag.latency_ms": (t_out - s.created_unix_s) * 1000.0,
                    "saag.service_ms": (t_out - t_in) * 1000.0,
                    "messaging.message.id": s.seq,
                },
            )
        for s in r_tracks.take(N=32, condition=c_tracks):
            if isinstance(s, InvalidSample):
                continue
            t_in = time.time()
            digest = cpu_work(bytes(s.payload), iterations=2500)
            t_out = time.time()
            log.emit(
                "saag.deliver", "object_tracks",
                **{
                    "saag.publisher": s.publisher,
                    "saag.latency_ms": (t_out - s.created_unix_s) * 1000.0,
                    "saag.service_ms": (t_out - t_in) * 1000.0,
                    "messaging.message.id": s.seq,
                },
            )
            if t_out - last_imu <= 0.5:
                seq += 1
                w_cmd.write(SensorMsg(seq=seq, publisher="planner",
                                      created_unix_s=t_out, payload=list(digest * 4)))
                log.emit("saag.publish", "control_cmd", **{"messaging.message.id": seq})

    log.close()


if __name__ == "__main__":
    main()
