"""Independent Cyclone DDS sensor node (publishes lidar_scan @ 10 Hz and imu_data @ 20 Hz)."""
from __future__ import annotations

import os
import threading
import time

from cyclonedds.domain import DomainParticipant
from cyclonedds.pub import DataWriter
from cyclonedds.topic import Topic

from common import JsonlLogger, SensorMsg, make_qos, wait_for_start


def main() -> None:
    domain_id = int(os.environ.get("DDS_DOMAIN_ID", "77"))
    dp = DomainParticipant(domain_id)
    t_lidar = Topic(dp, "indep_lidar_scan", SensorMsg)
    t_imu = Topic(dp, "indep_imu_data", SensorMsg)
    w_lidar = DataWriter(dp, t_lidar, qos=make_qos(reliable=True, depth=20, deadline_ms=200))
    w_imu = DataWriter(dp, t_imu, qos=make_qos(reliable=False, depth=20, deadline_ms=150))
    log = JsonlLogger(f"{os.environ['TELEMETRY_DIR']}/H_sensor.jsonl", "sensor")

    t0, dur = wait_for_start()
    stop_at = t0 + dur

    def _pub_loop(writer, topic_name: str, hz: float, payload_len: int) -> None:
        payload = list(bytes(range(256)) * (payload_len // 256 + 1))[:payload_len]
        seq = 0
        period = 1.0 / hz
        nxt = t0
        while True:
            now = time.time()
            if now >= stop_at:
                break
            if nxt > now:
                time.sleep(nxt - now)
            ts = time.time()
            if ts >= stop_at:
                break
            seq += 1
            writer.write(SensorMsg(seq=seq, publisher="sensor", created_unix_s=ts, payload=payload))
            log.emit("saag.publish", topic_name, **{"messaging.message.id": seq})
            nxt += period

    th1 = threading.Thread(target=_pub_loop, args=(w_lidar, "lidar_scan", 10.0, 2048))
    th2 = threading.Thread(target=_pub_loop, args=(w_imu, "imu_data", 20.0, 256))
    th1.start()
    th2.start()
    th1.join()
    th2.join()
    log.close()


if __name__ == "__main__":
    main()
