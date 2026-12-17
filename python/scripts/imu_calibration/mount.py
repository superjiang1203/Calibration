"""Multi-pose rotation calibration for an IMU rigidly mounted to a target."""

import json
import math
import time
from collections import deque
from threading import Lock

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from ..session_storage import timestamp_directory
from .report_path import LEGACY_REPORT_NAME, REPORT_NAME


MIN_TRAIN = 8
MIN_VALIDATION = 4
MAX_RMS_DEG = 0.25
MAX_ERROR_DEG = 0.5
MAX_TIP_RMS_MM = 0.25
MAX_TIP_ERROR_MM = 0.5


def angular_statistics(errors):
    return {"rms": float(np.sqrt(np.mean(errors**2))), "max": float(np.max(errors)),
            "individual": errors.tolist()}


def fit_gravity(rows):
    vision = np.asarray([row["camera_from_marker"] for row in rows])
    imu_up = np.asarray([row["imu_up"] for row in rows])
    linear = np.stack([np.kron(v, u) for v, u in zip(vision, imu_up)])
    _, _, basis = np.linalg.svd((linear - linear.mean(axis=0)).reshape(-1, 9), full_matrices=False)
    seed = basis[-1].reshape(3, 3)
    if np.linalg.det(seed) < 0:
        seed = -seed
    left, _, right = np.linalg.svd(seed)
    rotation = Rotation.from_matrix(left @ right)
    up = np.einsum("nij,nj->ni", vision, rotation.apply(imu_up)).mean(axis=0)
    up /= max(np.linalg.norm(up), 1e-12)

    def residual(parameters):
        mount = Rotation.from_rotvec(parameters[:3])
        direction = parameters[3:]
        norm = np.linalg.norm(direction)
        delta = np.einsum("nij,nj->ni", vision, mount.apply(imu_up)) - direction / max(norm, 1e-12)
        # Soft-L1 on the norm of each pose residual, with equal weight per pose.
        scale = math.radians(0.5)
        weight = np.sqrt(2 / (1 + np.sqrt(1 + np.sum(delta**2, axis=1) / scale**2)))
        return np.r_[(delta * weight[:, None]).ravel(), norm - 1]

    result = least_squares(residual, np.r_[rotation.as_rotvec(), up], max_nfev=150)
    if not result.success:
        raise ValueError("重力方向安装标定未收敛。")
    rotation = Rotation.from_rotvec(result.x[:3])
    up = result.x[3:] / np.linalg.norm(result.x[3:])
    # Right perturbation of S gives d(V_i S u_i)/dδ = -V_i S [u_i]×.
    # Center the Jacobians to eliminate the shared, unknown camera up direction.
    cross_columns = np.cross(imu_up[:, :, None], np.eye(3)[None, :, :], axisa=1, axisb=1, axisc=1)
    jacobian = -(vision @ rotation.as_matrix() @ cross_columns)
    tangent_jacobian = (np.eye(3) - np.outer(up, up)) @ (jacobian - jacobian.mean(axis=0))
    singular = np.linalg.svd(tangent_jacobian.reshape(-1, 3), compute_uv=False)
    if singular[-1] < max(0.05 * singular[0], 1e-6):
        raise ValueError("重力方向约束退化，请补采不同轴向的倾斜姿态。")
    return rotation, up, singular


def solve_gravity(samples):
    train = [row for row in samples if row["split"] == "train"]
    validation = [row for row in samples if row["split"] == "validation"]
    if len(train) < MIN_TRAIN or len(validation) < MIN_VALIDATION:
        raise ValueError(f"至少需要 {MIN_TRAIN} 个训练姿态和 {MIN_VALIDATION} 个独立验证姿态。")
    mount, up, singular = fit_gravity(train)

    def score(rows):
        predicted = np.einsum("nij,nj->ni", [row["camera_from_marker"] for row in rows],
                              mount.apply([row["imu_up"] for row in rows]))
        errors = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(predicted, up), axis=1), predicted @ up))
        return {"gravity_error_deg": angular_statistics(errors)}

    influence = []
    for index, row in enumerate(train):
        try:
            reduced, _, _ = fit_gravity(train[:index] + train[index + 1:])
            change = math.degrees((mount.inv() * reduced).magnitude())
            influence.append({"pose": row["pose"], "mount_change_deg": change})
        except ValueError as error:
            influence.append({"pose": row["pose"], "error": str(error)})
    testing = score(validation)
    errors = testing["gravity_error_deg"]
    stable = all(row.get("mount_change_deg", math.inf) <= MAX_ERROR_DEG for row in influence)
    return {
        "method": "static_accelerometer_gravity",
        "passed": stable and errors["rms"] <= MAX_RMS_DEG and errors["max"] <= MAX_ERROR_DEG,
        "marker_from_imu": mount.as_matrix().tolist(), "camera_up": up.tolist(),
        "training": score(train), "validation": testing, "leave_one_pose_out": influence,
        "observability_singular_values": singular.tolist(), "influence_passed": stable,
        "limits_deg": {"rms": MAX_RMS_DEG, "max": MAX_ERROR_DEG, "single_pose_influence": MAX_ERROR_DEG},
    }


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
    def __init__(self, geometry_sha256, tip_offset, geometry=None, report_path=None, camera_type=None):
        self.lock = Lock()
        self.recent = deque(maxlen=180)
        self.samples = []
        self.result = None
        self.geometry_sha256 = geometry_sha256
        self.tip_offset = tip_offset
        self.geometry = geometry
        self.report_path = report_path
        self.attempts = []
        self.phase = "train"
        self.solve_error = None
        self.finished = False
        self.camera_type = camera_type
        self.camera_epoch = None
        self.reference_revision = None
        self.resumed = False

    def resume(self, source):
        if source != "rion_imu406":
            raise ValueError("跨会话续采目前仅支持瑞芬 IMU406 重力标定。")
        report = json.loads(self.report_path.read_text(encoding="utf-8-sig"))
        if (report.get("schema_version") != 2 or report.get("geometry_sha256") != self.geometry_sha256
                or report.get("camera_type") not in (None, self.camera_type)):
            raise ValueError("会话与当前几何 YAML 或相机类型不匹配。")
        samples = report["samples"]
        if not samples or any(row.get("source") != source or row.get("imu_up") is None for row in samples):
            raise ValueError("会话没有可继续使用的瑞芬重力样本。")
        self.samples = samples
        self.attempts = report["attempts"]
        phase = report.get("phase")
        self.phase = phase if phase in ("train", "validation") else "train"
        self.solve_error = report.get("solve_error")
        self.result = report.get("calibration")
        self.resumed = True

    def observe(self, captured, visual, imu, image):
        # A rejected frame interrupts the stationary window.
        with self.lock:
            while self.recent and captured - self.recent[0][0] > 1.25:
                self.recent.popleft()
            self.recent.append((captured, visual, imu, image))

    def clear_window(self):
        with self.lock:
            self.recent.clear()

    def status(self):
        with self.lock:
            training = sum(s["split"] == "train" for s in self.samples)
            return {"training": training, "validation": len(self.samples) - training,
                    "min_training": MIN_TRAIN, "min_validation": MIN_VALIDATION,
                    "tip_available": self.tip_offset is not None, "phase": self.phase,
                    "finished": self.finished, "has_data": bool(self.samples or self.attempts),
                    "solve_error": self.solve_error, "resumed": self.resumed,
                    "report_path": str(self.report_path) if self.report_path else None,
                    "result": ({key: self.result[key] for key in (
                        "method", "passed", "validation", "single_pose_validation", "limits_deg",
                        "tip_rotation_bound_limits_mm", "leave_one_pose_out", "influence_passed")
                        if key in self.result}
                               if self.result is not None else None)}

    def _report(self):
        return {"schema_version": 2, "geometry_sha256": self.geometry_sha256,
                "geometry": self.geometry, "tip_offset_mm": self.tip_offset, "camera_type": self.camera_type,
                "samples": list(self.samples), "attempts": list(self.attempts), "phase": self.phase,
                "calibration": self.result, "solve_error": self.solve_error, "finished": self.finished}

    def export(self):
        with self.lock:
            return self._report()

    def _save(self):
        if self.report_path is not None and (self.samples or self.attempts):
            from ..sensor_capture.vcamera import write_factory_intrinsics

            self.report_path.parent.mkdir(parents=True, exist_ok=True)
            keys = ("image_size", "camera_matrix", "distortion_coefficients")
            cameras = {}
            for attempt in self.attempts:
                for frame in attempt.get("frames", ()):
                    vision = frame.get("vision") or {}
                    if all(key in vision for key in keys):
                        intrinsics = {key: vision[key] for key in keys}
                        cameras.setdefault(json.dumps(intrinsics), intrinsics)
            for index, intrinsics in enumerate(cameras.values(), 1):
                name = "camera_intrinsics.yml" if index == 1 else f"camera_intrinsics_{index}.yml"
                path = self.report_path.parent / name
                if not path.exists():
                    write_factory_intrinsics(intrinsics, path)
            with self.report_path.with_suffix(".tmp").open("w", encoding="utf-8") as output:
                json.dump(self._report(), output, ensure_ascii=False, allow_nan=False)
            self.report_path.with_suffix(".tmp").replace(self.report_path)

    def reset(self):
        with self.lock:
            self.recent.clear()
            self.samples.clear()
            self.result = None
            self.solve_error = None
            self.finished = False
            self.resumed = False
            self.camera_epoch = self.reference_revision = None
            self.attempts.clear()
            self.phase = "train"
            if self.report_path is not None and self.report_path.exists():
                parent = self.report_path.parent
                root = parent.parent if self.report_path.name in (REPORT_NAME, LEGACY_REPORT_NAME) else parent
                self.report_path = timestamp_directory(root, create=False) / REPORT_NAME

    def next_group(self):
        with self.lock:
            if self.phase != "train":
                raise ValueError("已在验证组。")
            self._change_phase("validation")

    def previous_group(self):
        with self.lock:
            if self.phase != "validation":
                raise ValueError("已在训练组。")
            self._change_phase("train")

    def _change_phase(self, phase):
        self.phase = phase
        self.recent.clear()

    def finish(self):
        with self.lock:
            self.finished = True
            try:
                self._save()
            except OSError:
                self.finished = False
                raise

    def capture(self, split, source, camera_epoch, imu_history, save_frame=None, fit_vision=None):
        now = time.monotonic()
        with self.lock:
            if split is not None and split != self.phase:
                raise ValueError("采样组已改变，请刷新状态后重试。")
            split = self.phase
            if len(self.samples) >= 150:
                raise ValueError("本次已采集 150 个姿态，请求解或重新开始。")
            if self.samples and self.samples[0]["source"] != source:
                raise ValueError("IMU 数据源已改变，请重新开始。")
            if self.camera_epoch is not None and self.camera_epoch != camera_epoch:
                raise ValueError("相机已重新连接，请清空采样后重新开始。")
            window = [(t, v, i, image) for t, v, i, image in self.recent if 0 <= now - t <= 1.25]
            records = [{"capture_monotonic_s": t, "vision": v, "imu": i, "rejection": None}
                       for t, v, i, _ in window]
            attempt = {"pose": len(self.attempts) + 1, "split": split, "source": source,
                       "requested_wall_time_ns": time.time_ns(), "frames": records,
                       "imu_packets": imu_history(now - 1.25, now, source)}
            self.attempts.append(attempt)
            try:
                if save_frame is not None and self.report_path is not None:
                    if not window:
                        raise ValueError("No camera frames available in the sampling window.")
                    for row, (_, _, _, image) in zip(records, window):
                        row["raw_frame"] = save_frame(image, self.report_path, attempt["pose"],
                                                      row["vision"]["sequence"])
                    attempt["raw_frame"] = records[-1]["raw_frame"]
                if fit_vision is not None:
                    for row, (_, vision, _, image) in zip(records, window):
                        if vision is not None:
                            row["vision"] = fit_vision(image, vision)
                self._capture_pose(records, attempt, source, camera_epoch, now)
            except (OSError, ValueError) as error:
                attempt["error"] = str(error)
                raise ValueError(str(error)) from error
            finally:
                self._save()

    def _capture_pose(self, records, attempt, source, camera_epoch, requested):
        gravity = source == "rion_imu406"
        revision = self.reference_revision
        candidates = []
        for row in records:
            v, i = row["vision"], row["imu"]
            if v is None or v["camera_epoch"] != camera_epoch or v["quality_rejection"]:
                row["rejection"] = (v or {}).get("quality_rejection") or "camera_epoch"
            elif i is None or i["source"] != source:
                row["rejection"] = "imu_pair_unavailable"
            elif revision is not None and i["reference_revision"] != revision:
                row["rejection"] = "imu_reference_changed"
            elif i["angular_velocity_deg_s"] is not None and np.linalg.norm(i["angular_velocity_deg_s"]) > 2:
                row["rejection"] = "gyro_motion"
            elif gravity and (i["acceleration_g"] is None
                              or not 0.85 <= np.linalg.norm(i["acceleration_g"]) <= 1.15):
                row["rejection"] = "acceleration_outside_static_range"
            else:
                candidates.append(row)
        if len(candidates) < 4:
            raise ValueError("有效配对帧不足。请停稳并让至少两个非共面码持续可见。")
        v = [row["vision"] for row in candidates]
        i = [row["imu"] for row in candidates]
        rotations = Rotation.from_rotvec([item["rotation_rodrigues"] for item in v])
        positions = np.asarray([item["translation_mm"] for item in v])
        imu = Rotation.from_matrix([item["matrix"] for item in i])
        # Select the frame supported by the largest set of neighbors.
        matrix = rotations.as_matrix().reshape(-1, 9)
        dots = matrix @ matrix.T
        close = (dots >= 1 + 2 * math.cos(math.radians(0.8)))
        close &= np.linalg.norm(positions[:, None] - positions[None, :], axis=2) <= 1.5
        if gravity:
            acceleration = np.asarray([item["acceleration_g"] for item in i])
            directions = acceleration / np.linalg.norm(acceleration, axis=1, keepdims=True)
            close &= directions @ directions.T >= math.cos(math.radians(0.8))
        else:
            matrix = imu.as_matrix().reshape(-1, 9)
            close &= matrix @ matrix.T >= 1 + 2 * math.cos(math.radians(0.8))
        close &= np.equal.outer([item["reference_revision"] for item in i],
                                [item["reference_revision"] for item in i])
        keep = close[np.argmax(close.sum(axis=1))]
        for row, kept in zip(candidates, keep):
            if not kept:
                row["rejection"] = "outside_stationary_consensus"
        window = [row for row, kept in zip(candidates, keep) if kept]
        span = window[-1]["capture_monotonic_s"] - window[0]["capture_monotonic_s"]
        if (len(window) < max(4, math.ceil(0.6 * len(records))) or span < 0.35
                or requested - window[-1]["capture_monotonic_s"] > 0.4
                or len({row["imu"]["timestamp_ms"] for row in window}) < 3):
            raise ValueError("稳定帧比例或时长不足，请停稳后重采。")
        vision_mean = rotations[keep].mean()
        for previous in self.samples:
            if (Rotation.from_matrix(previous["camera_from_marker"]).inv() * vision_mean).magnitude() < math.radians(8):
                raise ValueError("与已采样的姿态太接近，请转动至少 8° 后停稳。")
        imu_up = None
        if gravity:
            # Count each paired IMU sample once, even when multiple frames share it.
            acceleration = {row["imu"]["timestamp_ms"]: row["imu"]["acceleration_g"] for row in window}
            mean = np.mean(list(acceleration.values()), axis=0)
            imu_up = (mean / np.linalg.norm(mean)).tolist()
        self.samples.append({
            "pose": attempt["pose"], "split": attempt["split"], "source": source,
            "camera_from_marker": vision_mean.as_matrix().tolist(),
            "world_from_imu": imu[keep].mean().as_matrix().tolist(),
            "imu_up": imu_up, "translation_mm": positions[keep].mean(axis=0).tolist(),
            "frames": len(window), "window_ms": span * 1000,
            "max_host_pair_gap_ms": max(row["imu"]["host_time_difference_ms"] for row in window),
            "max_fit_rmse_px": max(row["vision"]["fit_rmse_px"] for row in window),
            "visible_ids": sorted({mid for row in window for mid in row["vision"]["visible_ids"]}),
            "reference_revision": window[0]["imu"]["reference_revision"],
            "camera_epoch": camera_epoch,
        })
        attempt["accepted"] = True
        self.camera_epoch = camera_epoch
        self.reference_revision = window[0]["imu"]["reference_revision"]
        self.result = None
        self.solve_error = None

    def solve(self, camera_epoch):
        with self.lock:
            if self.camera_epoch is not None and self.camera_epoch != camera_epoch:
                raise ValueError("相机已重新连接，请清空采样后重新开始。")
            gravity = self.samples and self.samples[0]["source"] == "rion_imu406"
            try:
                result = solve_gravity(self.samples) if gravity else solve_mount(self.samples, self.tip_offset)
            except ValueError as error:
                self.result = None
                self.solve_error = str(error)
                self._save()
                raise
            self.solve_error = None
            self.result = dict(result, schema_version=2, geometry_sha256=self.geometry_sha256,
                               source=self.samples[0]["source"], tip_offset_mm=self.tip_offset,
                               reference_revision=self.samples[0]["reference_revision"])
            self._save()
            return self.result
