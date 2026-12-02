"""Read-only IMU telemetry state and explicitly labelled display alignment."""

import math
import threading
import time
from collections import deque

import cv2
import numpy as np

from .alignment import StartupAlignment


def quaternion_matrix(wxyz):
    q = np.asarray(wxyz, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-6:
        raise ValueError("Expected a finite nonzero WXYZ quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class ImuState:
    def __init__(self, source="icm42670"):
        self.lock = threading.Lock()
        self.samples = {}
        self.source = source
        self.available_sources = ("rion_imu406",) if source == "rion_imu406" else ("icm42670", "jy931")
        self.alignment = None
        self.mount_alignment = None
        self.history = deque(maxlen=600)
        self.reference_revision = 0
        self.connected = False
        self.received = 0.0
        self.jy_status = None
        self.rion_status = None
        self.count = 0
        self.arrivals = {}
        self.startup_alignment = StartupAlignment()

    def feed(self, packet):
        kind = packet.get("type")
        now = time.monotonic()
        with self.lock:
            if kind == "attitude":
                source = packet.get("source")
                if source not in self.available_sources:
                    raise ValueError("Unknown IMU source")
                r = quaternion_matrix(packet["quaternion_wxyz"])
                q = np.asarray(packet["quaternion_wxyz"], float)
                lag = float(packet.get("relay_age_ms", 0))
                if not math.isfinite(lag) or not 0 <= lag <= 10000:
                    raise ValueError("Invalid sample age")
                timestamp_key = "host_timestamp_ms" if source == "rion_imu406" else "device_timestamp_ms"
                timestamp = int(packet[timestamp_key])
                old = self.samples.get(source)
                # Reboot/wrapped device time invalidates a display reference.
                if (old and source == self.source
                        and (timestamp < old[timestamp_key] or now - old["received"] > 2)):
                    self.alignment = None
                    self.mount_alignment = None
                    self.history.clear()
                    self.reference_revision += 1
                self.samples[source] = dict(
                    quaternion_wxyz=(q / np.linalg.norm(q)).tolist(),
                    matrix=r.tolist(),
                    valid=bool(packet.get("valid", False)),
                    received=now,
                    relay_age_ms=lag,
                )
                self.samples[source][timestamp_key] = timestamp
                if self.samples[source]["valid"]:
                    self.history.append((now - lag / 1000, {
                        "source": source, "matrix": r.tolist(), "timestamp_ms": timestamp,
                        "reference_revision": self.reference_revision,
                        "angular_velocity_deg_s": packet.get("angular_velocity_deg_s"),
                        "acceleration_g": packet.get("acceleration_g"),
                        "quaternion_wxyz": self.samples[source]["quaternion_wxyz"],
                        "host_monotonic_s": now - lag / 1000,
                        "rion_euler_deg": packet.get("rion_euler_deg"),
                        "raw_frame_hex": packet.get("raw_frame_hex"),
                    }))
                    if source == "rion_imu406":
                        self.startup_alignment.feed(timestamp / 1000, r, packet["angular_velocity_deg_s"],
                                                    packet["acceleration_g"])
                if source == "rion_imu406":
                    for key in ("acceleration_g", "angular_velocity_deg_s"):
                        self.samples[source][key] = packet[key]
                self.count += 1
                self.arrivals.setdefault(source, deque(maxlen=150)).append(now)
                self.samples[source]["sdk_receive_hz"] = float(
                    packet.get("sdk_receive_hz", 0)
                )
                self.connected = True
            elif kind == "connection":
                if self.connected and not packet.get("connected"):
                    self.reference_revision += 1
                self.connected = bool(packet.get("connected"))
                if not self.connected:
                    self.alignment = None
                    self.mount_alignment = None
                    self.history.clear()
            elif kind == "jy931_status":
                self.jy_status = {
                    k: packet.get(k)
                    for k in (
                        "device_timestamp_ms",
                        "valid_flags",
                        "checksum_error_count",
                    )
                }
            elif kind == "rion_status" and self.source == "rion_imu406":
                self.rion_status = {key: packet.get(key) for key in ("state", "message")}
                if self.rion_status["state"] == "disconnected":
                    self.startup_alignment.restart()
                    if self.connected:
                        self.reference_revision += 1
                    self.connected = False
                    self.alignment = None
                    self.mount_alignment = None
                    self.history.clear()
                    self.samples.pop(self.source, None)
                    self.arrivals.pop(self.source, None)
            else:
                raise ValueError("Unknown telemetry packet")
            self.received = now

    def snapshot(self):
        now = time.monotonic()
        with self.lock:
            sources = {}
            for source, p in self.samples.items():
                s = {k: v for k, v in p.items() if k != "received"}
                s["sample_age_ms"] = round(
                    (now - p["received"]) * 1000 + p["relay_age_ms"], 1
                )
                s["fresh"] = s["sample_age_ms"] < 500 and s["valid"]
                arrivals = self.arrivals[source]
                s["server_receive_hz"] = (
                    round((len(arrivals) - 1) / (arrivals[-1] - arrivals[0]), 1)
                    if len(arrivals) > 1
                    and arrivals[-1] > arrivals[0]
                    and now - arrivals[-1] < 1
                    else 0.0
                )
                # ZYX convention, R = Rz(yaw) Ry(pitch) Rx(roll).
                r = np.array(p["matrix"])
                s["roll_pitch_yaw_deg"] = np.rad2deg(
                    [
                        math.atan2(r[2, 1], r[2, 2]),
                        math.atan2(-r[2, 0], math.hypot(r[0, 0], r[1, 0])),
                        math.atan2(r[1, 0], r[0, 0]),
                    ]
                ).tolist()
                sources[source] = s
            selected = sources.get(self.source)
            registered = self.alignment is not None
            display = None
            if (
                selected
                and selected["fresh"]
                and self.connected
                and now - self.received < 2
            ):
                r = np.array(selected["matrix"])
                if self.mount_alignment is not None:
                    world, mount = self.mount_alignment
                    display = (world @ r @ mount.T).tolist()
                else:
                    display = ((self.alignment @ r) if registered else r).tolist()
            return dict(
                source=self.source,
                reference_revision=self.reference_revision,
                available_sources=self.available_sources,
                connected=self.connected and now - self.received < 2,
                sources=sources,
                selected=selected,
                display_matrix=display,
                display_mode=("mount_calibration" if self.mount_alignment is not None
                              else "single_pose_alignment" if registered else "raw_unregistered"),
                absolute_orientation_comparison_valid=False,
                received_samples=self.count,
                jy931_status=self.jy_status,
                rion_status=self.rion_status,
                timing_note="Host-receive alignment; camera and IMU are not hardware synchronized",
                note="Mount calibration estimates the fixed rotation between IMU and marker axes.",
            )

    def align(self, visual_rotation):
        s = self.snapshot()
        if not s["display_matrix"]:
            raise ValueError("No fresh valid IMU attitude")
        with self.lock:
            if self.source != s["source"]:
                raise ValueError("IMU source changed; retry")
            self.alignment = (
                np.asarray(visual_rotation) @ np.array(s["selected"]["matrix"]).T
            )
            self.mount_alignment = None

    def sample_near(self, captured):
        with self.lock:
            candidates = ((abs(stamp - captured), sample) for stamp, sample in self.history
                          if sample["source"] == self.source)
            gap, sample = min(candidates, default=(float("inf"), None), key=lambda item: item[0])
            selected = self.samples.get(self.source)
            if gap <= 0.12 and self.connected and selected and selected["valid"]:
                return dict(sample, host_time_difference_ms=gap * 1000)

    def selected_source(self):
        with self.lock:
            return self.source

    def samples_between(self, start, stop, source):
        with self.lock:
            return [sample for stamp, sample in self.history
                    if start <= stamp <= stop and sample["source"] == source]

    def apply_mount(self, result):
        with self.lock:
            selected = self.samples.get(self.source)
            if (self.source != result["source"] or not self.connected
                    or self.reference_revision != result["reference_revision"]
                    or not selected or not selected["valid"]
                    or time.monotonic() - selected["received"] + selected["relay_age_ms"] / 1000 > 0.5):
                raise ValueError("IMU 已断开或姿态参考系已改变。")
            self.alignment = None
            self.mount_alignment = (np.asarray(result["camera_from_imu_world"]),
                                    np.asarray(result["marker_from_imu"]))

    def reset(self, source=None):
        with self.lock:
            if source is not None:
                if source not in self.available_sources:
                    raise ValueError("Unknown IMU source")
                if source != self.source:
                    self.reference_revision += 1
                    self.history.clear()
                self.source = source
            self.alignment = None
            self.mount_alignment = None
            self.startup_alignment.start(None)


def project_imu_axes(sample, t, k, d, length=35.0):
    if not sample or sample.get("display_matrix") is None:
        return None
    r = np.asarray(sample["display_matrix"], float)
    points = np.vstack([np.zeros(3), np.eye(3) * length]) @ r.T + np.asarray(t).reshape(
        3
    )
    if not np.isfinite(points).all() or points[:, 2].min() <= 1:
        return None
    return cv2.projectPoints(points, np.zeros(3), np.zeros(3), k, d)[0].reshape(-1, 2)
