"""Multi-pose rotation calibration for an IMU rigidly mounted to a target."""

import math
import time
from collections import deque
from threading import Lock

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


MIN_TRAIN = 8
MIN_VALIDATION = 4
MAX_RMS_DEG = 0.25
MAX_ERROR_DEG = 0.5
MAX_TIP_RMS_MM = 0.25
MAX_TIP_ERROR_MM = 0.5


def angular_statistics(errors):
    return {"rms": float(np.sqrt(np.mean(errors**2))), "max": float(np.max(errors)),
            "individual": errors.tolist()}


def solve_mount(samples, tip_offset=None):
    train = [s for s in samples if s["split"] == "train"]
    validation = [s for s in samples if s["split"] == "validation"]
    if len(train) < MIN_TRAIN or len(validation) < MIN_VALIDATION:
        raise ValueError(f"至少需要 {MIN_TRAIN} 个训练姿态和 {MIN_VALIDATION} 个独立验证姿态。")
    vision = Rotation.from_matrix([s["camera_from_marker"] for s in train])
    imu = Rotation.from_matrix([s["world_from_imu"] for s in train])
    relative_vision, relative_imu = [], []
    for i in range(len(train) - 1):
        a = vision[i].inv() * vision[i+1:]
        b = imu[i].inv() * imu[i+1:]
        usable = ((a.magnitude() >= math.radians(10)) & (a.magnitude() <= math.radians(170))
                  & (b.magnitude() >= math.radians(10)) & (b.magnitude() <= math.radians(170)))
        relative_vision.extend(a.as_rotvec()[usable])
        relative_imu.extend(b.as_rotvec()[usable])
    if len(relative_imu) < MIN_TRAIN:
        raise ValueError("有效旋转变化不足。请增加幅度较大的多轴姿态。")
    for axes in (relative_vision, relative_imu):
        singular = np.linalg.svd(axes, compute_uv=False)
        if singular[1] < 0.2 * singular[0]:
            raise ValueError("旋转主要集中在同一轴。请绕不同方向倾斜和滚转靶标。")

    marker_from_imu, _ = Rotation.align_vectors(relative_vision, relative_imu)
    camera_from_world = (vision * marker_from_imu * imu.inv()).mean()

    def residual(parameters):
        mount = Rotation.from_rotvec(parameters[:3])
        world = Rotation.from_rotvec(parameters[3:])
        return (vision.inv() * world * imu * mount.inv()).as_rotvec().ravel()

    fit = least_squares(residual, np.r_[marker_from_imu.as_rotvec(), camera_from_world.as_rotvec()],
                        loss="soft_l1", f_scale=math.radians(1.5), max_nfev=150)
    if not fit.success:
        raise ValueError(f"安装旋转未收敛。{fit.message}")
    mount = Rotation.from_rotvec(fit.x[:3])
    world = Rotation.from_rotvec(fit.x[3:])

    def score(rows, orientation, reference):
        measured = Rotation.from_matrix([s["camera_from_marker"] for s in rows])
        predicted = reference * Rotation.from_matrix([s["world_from_imu"] for s in rows]) * orientation.inv()
        report = {"rotation_error_deg": angular_statistics(np.rad2deg((measured.inv() * predicted).magnitude()))}
        if tip_offset is not None:
            report["tip_orientation_difference_mm"] = angular_statistics(
                np.linalg.norm(predicted.apply(tip_offset) - measured.apply(tip_offset), axis=1)
            )
        return report

    training = score(train, mount, world)
    testing = score(validation, mount, world)
    baseline = score(validation, Rotation.identity(), vision[0] * imu[0].inv())
    metrics = testing["rotation_error_deg"]
    angle_passed = metrics["rms"] <= MAX_RMS_DEG and metrics["max"] <= MAX_ERROR_DEG
    tip_passed = False
    tip_length = float(np.linalg.norm(tip_offset)) if tip_offset is not None else 0.0
    if tip_length > 0:
        bounds = 2 * tip_length * np.sin(np.deg2rad(metrics["individual"]) / 2)
        bound_metrics = angular_statistics(bounds)
        testing["tip_rotation_bound_mm"] = bound_metrics
        tip_passed = bound_metrics["rms"] <= MAX_TIP_RMS_MM and bound_metrics["max"] <= MAX_TIP_ERROR_MM
    return {
        "passed": angle_passed and tip_passed,
        "angle_passed": angle_passed,
        "tip_passed": tip_passed,
        "marker_from_imu": mount.as_matrix().tolist(),
        "camera_from_imu_world": world.as_matrix().tolist(),
        "training": training, "validation": testing, "single_pose_validation": baseline,
        "limits_deg": {"rms": MAX_RMS_DEG, "max": MAX_ERROR_DEG},
        "tip_rotation_bound_limits_mm": {"rms": MAX_TIP_RMS_MM, "max": MAX_TIP_ERROR_MM},
    }


class MountSession:
    def __init__(self, geometry_sha256, tip_offset):
        self.lock = Lock()
        self.recent = deque(maxlen=180)
        self.samples = []
        self.result = None
        self.geometry_sha256 = geometry_sha256
        self.tip_offset = tip_offset

    def observe(self, captured, visual, imu):
        # A rejected frame interrupts the stationary window.
        with self.lock:
            self.recent.append((captured, visual, imu))

    def clear_window(self):
        with self.lock:
            self.recent.clear()

    def status(self):
        with self.lock:
            training = sum(s["split"] == "train" for s in self.samples)
            return {"training": training, "validation": len(self.samples) - training,
                    "min_training": MIN_TRAIN, "min_validation": MIN_VALIDATION,
                    "tip_available": self.tip_offset is not None,
                    "result": ({key: self.result[key] for key in (
                        "passed", "angle_passed", "tip_passed", "validation", "single_pose_validation",
                        "limits_deg", "tip_rotation_bound_limits_mm")}
                               if self.result is not None else None)}

    def export(self):
        with self.lock:
            return {"schema_version": 1, "geometry_sha256": self.geometry_sha256,
                    "tip_offset_mm": self.tip_offset, "samples": list(self.samples),
                    "calibration": self.result}

    def reset(self):
        with self.lock:
            self.recent.clear()
            self.samples.clear()
            self.result = None

    def capture(self, split, source, camera_epoch):
        if split not in ("train", "validation"):
            raise ValueError("请选择训练或验证姿态。")
        now = time.monotonic()
        with self.lock:
            if len(self.samples) >= 150:
                raise ValueError("本次已采集 150 个姿态，请求解或重新开始。")
            if self.samples and self.samples[0]["source"] != source:
                raise ValueError("IMU 数据源已改变，请重新开始。")
            if self.samples and self.samples[0]["camera_epoch"] != camera_epoch:
                raise ValueError("相机已重新连接，请清空采样后重新开始。")
            window = []
            for captured, visual, imu in reversed(self.recent):
                if (now - captured > 1.25 or visual is None or visual["camera_epoch"] != camera_epoch
                        or imu is None or imu["source"] != source):
                    break
                window.append((captured, visual, imu))
            window.reverse()
            if (len(window) < 4 or now - window[-1][0] > 0.4 or window[-1][0] - window[0][0] < 0.35
                    or len({i["timestamp_ms"] for _, _, i in window}) < 3):
                raise ValueError("请停稳靶标，让至少两个非共面码和 IMU 数据稳定可见后重试。")
            revisions = {i["reference_revision"] for _, _, i in window}
            if len(revisions) != 1 or (self.samples and self.samples[0]["reference_revision"] not in revisions):
                raise ValueError("IMU 姿态参考系已改变，请重新开始。")
            visual = Rotation.from_rotvec([v["rotation_rodrigues"] for _, v, _ in window])
            imu = Rotation.from_matrix([i["matrix"] for _, _, i in window])
            positions = np.asarray([v["translation_mm"] for _, v, _ in window])
            means = visual.mean(), imu.mean()
            angular_rates = [i["angular_velocity_deg_s"] for _, _, i in window
                             if i["angular_velocity_deg_s"] is not None]
            if (any(np.max((mean.inv() * rotations).magnitude()) > math.radians(0.8)
                    for mean, rotations in zip(means, (visual, imu)))
                    or np.max(np.linalg.norm(positions - positions.mean(axis=0), axis=1)) > 1.5
                    or (angular_rates and np.max(np.linalg.norm(angular_rates, axis=1)) > 2.0)):
                raise ValueError("姿态还在变化，请停稳后再采样。")
            for previous in self.samples:
                if (Rotation.from_matrix(previous["camera_from_marker"]).inv() * means[0]).magnitude() < math.radians(8):
                    raise ValueError("与已采样的姿态太接近，请转动至少 8° 后停稳。")
            self.samples.append({
                "split": split, "source": source, "camera_from_marker": means[0].as_matrix().tolist(),
                "world_from_imu": means[1].as_matrix().tolist(), "translation_mm": positions.mean(axis=0).tolist(),
                "frames": len(window), "window_ms": (window[-1][0] - window[0][0]) * 1000,
                "max_host_pair_gap_ms": max(i["host_time_difference_ms"] for _, _, i in window),
                "max_fit_rmse_px": max(v["fit_rmse_px"] for _, v, _ in window),
                "visible_ids": sorted({mid for _, v, _ in window for mid in v["visible_ids"]}),
                "reference_revision": next(iter(revisions)),
                "camera_epoch": camera_epoch,
            })
            self.result = None

    def solve(self, camera_epoch):
        with self.lock:
            if self.samples and self.samples[0]["camera_epoch"] != camera_epoch:
                raise ValueError("相机已重新连接，请清空采样后重新开始。")
            result = solve_mount(self.samples, self.tip_offset)
            self.result = dict(result, schema_version=1, geometry_sha256=self.geometry_sha256,
                               source=self.samples[0]["source"], tip_offset_mm=self.tip_offset,
                               reference_revision=self.samples[0]["reference_revision"])
            return self.result
