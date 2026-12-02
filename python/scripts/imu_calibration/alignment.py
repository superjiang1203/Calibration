"""Align a fresh IMU reference to a synchronized visual pose."""

import hashlib
import json
from collections import deque
from threading import Lock

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .report_path import resolve_report


def load_mount(report_path, geometry_path):
    report = json.loads(resolve_report(report_path).read_text(encoding="utf-8-sig"))
    result = next((row for row in (report.get("calibration"), report.get("replayed_calibration"))
                   if isinstance(row, dict) and row.get("method") == "static_accelerometer_gravity"
                   and row.get("passed") is True), None)
    geometry_bytes = geometry_path.read_bytes()
    matches = report.get("geometry_sha256") == hashlib.sha256(geometry_bytes).hexdigest()
    # Pivot export adds a tip offset without changing the marker coordinate frame.
    if not matches and isinstance(report.get("geometry"), str):
        original = yaml.safe_load(report["geometry"])
        current = yaml.safe_load(geometry_bytes)
        matches = (
            isinstance(original, dict)
            and original.get("marker_positions") == current.get("marker_positions")
            and original.get("reference_marker_id") == current.get("reference_marker_id")
            and original.get("instrument", {}).get("marker_dictionary")
            == current.get("instrument", {}).get("marker_dictionary")
        )
    if not matches:
        raise ValueError(f"IMU 安装报告绑定的 Marker 几何与所选 YAML 不匹配：{geometry_path}")
    if result is None:
        raise ValueError(f"Marker 几何匹配，但所选 IMU 安装报告没有通过验证的结果：{report_path}")
    matrix = np.asarray(result.get("marker_from_imu"), dtype=float)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix), 1, atol=1e-6)):
        raise ValueError("IMU 安装报告不含有效旋转矩阵。")
    return matrix


def refit_translation(rotation, translation, obj, pix, k, d, threshold):
    rvec = cv2.Rodrigues(rotation)[0]

    def residual(t):
        return (cv2.projectPoints(obj, rvec, t, k, d)[0].reshape(-1, 2) - pix).ravel()

    fit = least_squares(residual, translation, loss="soft_l1", f_scale=threshold)
    rms = float(np.sqrt(np.mean(np.sum(fit.fun.reshape(-1, 2)**2, axis=1))))
    if not fit.success or rms > threshold or np.min((obj @ rotation.T + fit.x)[:, 2]) <= 0:
        raise ValueError("IMU 辅助姿态重投影未通过。")
    return fit.x, rms


def gravity_rotation(visual, marker_up, camera_up):
    """Map measured up to camera up while preserving the visual heading."""
    current_up = visual @ marker_up
    angle = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(current_up, camera_up)), current_up @ camera_up))
    if angle > 2:
        raise ValueError("视觉与 IMU 倾斜差超过 2°。")
    marker_forward = np.eye(3)[0] - marker_up[0] * marker_up
    camera_forward = visual[:, 0] - (camera_up @ visual[:, 0]) * camera_up
    marker_norm, camera_norm = np.linalg.norm(marker_forward), np.linalg.norm(camera_forward)
    if min(marker_norm, camera_norm) < 1e-3:
        raise ValueError("导航棒 X 轴接近竖直，无法稳定确定航向。")
    marker_forward /= marker_norm
    camera_forward /= camera_norm
    marker_basis = np.column_stack((marker_forward, np.cross(marker_up, marker_forward), marker_up))
    camera_basis = np.column_stack((camera_forward, np.cross(camera_up, camera_forward), camera_up))
    return camera_basis @ marker_basis.T, float(angle)


def stationary_up(directions):
    vectors = np.asarray(directions)
    mean = vectors.mean(axis=0)
    magnitude = np.linalg.norm(mean)
    if magnitude < .9 or np.min(vectors @ (mean / magnitude)) < np.cos(np.deg2rad(.5)):
        raise ValueError("IMU 竖直方向还在变化，请停稳。")
    return mean / magnitude


class StartupAlignment:
    """Collect a stationary startup window, then anchor IMU attitude to vision."""

    duration = 5.0
    max_gap = .35

    def __init__(self):
        self.lock = Lock()
        self.mount = None
        self.mode = "full"
        self.camera_up = None
        self.samples = deque(maxlen=256)
        self._clear()

    def _clear(self):
        self.samples.clear()
        self.world = None
        self.still_since = None
        self.still_attitude = None

    def start(self, mount, mode="full", camera_up=None):
        with self.lock:
            self._clear()
            self.mount = mount
            self.mode = mode
            self.camera_up = camera_up

    def restart(self):
        with self.lock:
            self._clear()

    def feed(self, stamp, matrix, gyro, acceleration):
        with self.lock:
            if self.mount is None:
                return
            speed, force = np.linalg.norm(gyro), np.linalg.norm(acceleration)
            if not np.isfinite([speed, force]).all():
                return
            if self.samples:
                last_stamp, last, last_speed, _ = self.samples[-1]
                gap = stamp - last_stamp
                if gap <= 0:
                    return
                step = (np.rad2deg(Rotation.from_matrix(last.T @ matrix).magnitude())
                        if self.mode == "full" else 0)
                if gap > self.max_gap or step > .65 + max(speed, last_speed) * gap * 1.5:
                    self._clear()
            up = np.asarray(acceleration) / force if speed <= 2 and .85 <= force <= 1.15 else None
            self.samples.append((stamp, matrix, speed, up))
            if self.mode == "tilt":
                return
            if self.world is not None:
                return
            if speed > 2 or not .85 <= force <= 1.15:
                self.still_since = self.still_attitude = None
            elif (self.still_since is None or np.rad2deg(
                    Rotation.from_matrix(self.still_attitude.T @ matrix).magnitude()) > .5):
                self.still_since, self.still_attitude = stamp, matrix

    def pose(self, captured, visual_rotation, now):
        with self.lock:
            if not self.samples or now - self.samples[-1][0] > self.max_gap:
                self._clear()
                return None
            stamp, imu, _, _ = min(self.samples, key=lambda row: abs(row[0] - captured))
            if abs(stamp - captured) > .06:
                return None
            if self.mode == "tilt":
                window = [row for row in self.samples if stamp - .35 <= row[0] <= stamp]
                if (visual_rotation is None or len(window) < 4 or stamp - window[0][0] < .20
                        or any(row[3] is None for row in window)):
                    return None
                marker_up = self.mount @ stationary_up([row[3] for row in window])
                camera_up = self.camera_up
                if camera_up is None:
                    # The camera must stay fixed during this preview session.
                    camera_up = visual_rotation @ marker_up
                rotation, _ = gravity_rotation(visual_rotation, marker_up, camera_up)
                self.camera_up = camera_up
                return rotation
            if self.world is None:
                if (visual_rotation is None or self.still_since is None
                        or stamp - self.still_since < self.duration):
                    return None
                self.world = visual_rotation @ self.mount @ imu.T
            return self.world @ imu @ self.mount.T

    def status(self, now):
        with self.lock:
            if self.mount is None:
                return None
            if not self.samples or now - self.samples[-1][0] > self.max_gap:
                return {"phase": "waiting_imu", "seconds": 0, "mode": self.mode}
            if self.mode == "tilt":
                return {"phase": "aligned" if self.camera_up is not None else "waiting_gravity",
                        "seconds": 0, "mode": self.mode}
            if self.world is not None:
                return {"phase": "aligned", "seconds": self.duration, "mode": self.mode}
            elapsed = self.samples[-1][0] - self.still_since if self.still_since is not None else 0
            return {"phase": "waiting_vision" if elapsed >= self.duration else "stabilizing",
                    "seconds": min(elapsed, self.duration), "mode": self.mode}
