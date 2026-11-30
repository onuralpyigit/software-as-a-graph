"""Independent Cyclone DDS perception node: consumes lidar_scan + imu_data, computes features, emits object_tracks."""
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
    r_lidar = DataReader(dp, Topic(dp, "indep_lidar_scan", SensorMsg),
                         qos=make_qos(reliable=True, depth=20, deadline_ms=200))
    r_imu = DataReader(dp, Topic(dp, "indep_imu_data", SensorMsg),
                       qos=make_qos(reliable=False, depth=20, deadline_ms=150))
    w_tracks = DataWriter(dp, Topic(dp, "indep_object_tracks", SensorMsg),
                          qos=make_qos(reliable=True, depth=20, deadline_ms=250))

    ws = WaitSet(dp)
    c_lidar = ReadCondition(r_lidar, SampleState.Any | ViewState.Any | InstanceState.Any)
    c_imu = ReadCondition(r_imu, SampleState.Any | ViewState.Any | InstanceState.Any)
    ws.attach(c_lidar)
    ws.attach(c_imu)

    log = JsonlLogger(f"{os.environ['TELEMETRY_DIR']}/H_perception.jsonl", "perception")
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
            cpu_work(bytes(s.payload), iterations=600)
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
        for s in r_lidar.take(N=32, condition=c_lidar):
            if isinstance(s, InvalidSample):
                continue
            t_in = time.time()
            digest = cpu_work(bytes(s.payload), iterations=3500)
            t_out = time.time()
            log.emit(
                "saag.deliver", "lidar_scan",
                **{
                    "saag.publisher": s.publisher,
                    "saag.latency_ms": (t_out - s.created_unix_s) * 1000.0,
                    "saag.service_ms": (t_out - t_in) * 1000.0,
                    "messaging.message.id": s.seq,
                },
            )
            # Event-driven fusion: emit object_tracks only when IMU is fresh (within 0.5 s)
            if t_out - last_imu <= 0.5:
                seq += 1
                w_tracks.write(SensorMsg(seq=seq, publisher="perception",
                                         created_unix_s=t_out, payload=list(digest * 8)))
                log.emit("saag.publish", "object_tracks", **{"messaging.message.id": seq})

    log.close()


if __name__ == "__main__":
    main()
