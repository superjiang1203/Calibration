"""Static IMU tilt observations for pivot calibration."""

import threading
from collections import deque
from contextlib import contextmanager

import numpy as np
from ..imu_calibration.alignment import gravity_rotation, refit_translation, stationary_up
from ..imu_calibration.rion import read_stream, select_port


@contextmanager
def sample_imu(port, baud, address):
    import serial
    from serial.tools import list_ports

    history = deque(maxlen=256)
    lock = threading.Lock()
    stopping = threading.Event()
    port = select_port(port, list_ports.comports())
    with serial.Serial(port, baud, timeout=0.02, write_timeout=0.2) as device:
        print(f"竖轴定位 · IMU406 已打开 {port}，请停稳后采集。", flush=True)

        def read():
            try:
                for item in read_stream(device, address, lambda *_: None, stop=stopping.is_set):
                    with lock:
                        history.append(item)
            except OSError as error:
                with lock:
                    history.clear()
                print(f"竖轴定位 · IMU406 串口读取失败：{error}", flush=True)

        def capture(frame_us):
            stamp = frame_us / 1000
            with lock:
                packets = [p for p in history if stamp - 500 <= p["host_timestamp_ms"] <= stamp + 30]
            sample = {"up": None, "frame_host_timestamp_us": frame_us, "packets": packets}
            if (len(packets) < 4 or stamp - packets[-1]["host_timestamp_ms"] > 100
                    or packets[-1]["host_timestamp_ms"] - packets[0]["host_timestamp_ms"] < 200):
                return dict(sample, rejection="没有足够的同期 IMU 数据，请确认串口连接并停稳。")
            acc = np.asarray([p["acceleration_g"] for p in packets])
            norm = np.linalg.norm(acc, axis=1)
            gyro = np.asarray([p["angular_velocity_deg_s"] for p in packets])
            if np.any((norm < .85) | (norm > 1.15)) or np.max(np.linalg.norm(gyro, axis=1)) > 2:
                return dict(sample, rejection="IMU 检测到运动，请停稳后采集。")
            direction = stationary_up(acc / norm[:, None])
            return dict(sample, up=direction.tolist())

        worker = threading.Thread(target=read, daemon=True)
        worker.start()
        try:
            yield capture
        finally:
            stopping.set()
            worker.join(timeout=1)


def assist_pose(rotation, translation, imu_up, mount, camera_up, obj, pix, k, d, threshold):
    rotation, angle = gravity_rotation(rotation, mount @ imu_up, camera_up)
    translation, rms = refit_translation(rotation, translation, obj, pix, k, d, threshold)
    return rotation, translation, rms, angle
