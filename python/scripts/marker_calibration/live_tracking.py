"""Project calibrated marker corners and the pivot tip onto a live preview."""

import cv2
import numpy as np
import yaml

from ..imu_calibration.alignment import load_mount
from ..imu_calibration.attitude import ImuState
from .marker_io import create_detector, load_camera, refine_marker_corners
from ..sensor_intrinsics.detection import prepare_gray8
from .navigation_tracking import NavigationTracking
from .pose_ekf import PoseEKF
from .preview_pose_filter import PreviewPoseFilter
from .tip_roi import make_tip_roi


DIRECT_DICTIONARIES = ("DICT_APRILTAG_36h11", "DICT_ARUCO_ORIGINAL") + tuple(
    f"DICT_{bits}X{bits}_{size}" for bits in range(4, 8) for size in (50, 100, 250, 1000)
)


class LiveMarkerDetection:
    def __init__(self, dictionary):
        self.detector = create_detector(dictionary)

    def overlay(self, image, preview, _adapter):
        gray = prepare_gray8(image)
        search_scale = min(1.0, 2048 / max(gray.shape))
        search = cv2.resize(gray, None, fx=search_scale, fy=search_scale) if search_scale < 1 else gray
        # Reproduce the linear 99th percentile without partitioning a copy of the image.
        counts = cv2.calcHist([search], [0], None, [256], [0, 256]).ravel()
        rank = 0.99 * (search.size - 1)
        lower = int(rank)
        lo, hi = np.searchsorted(counts.cumsum(), [lower + 1, int(np.ceil(rank)) + 1])
        high = lo + (rank - lower) * (hi - lo)
        if 0 < high < 160:
            search = cv2.convertScaleAbs(search, alpha=min(4.0, 220.0 / high))
        if search_scale < 1 and image.ndim == 2:
            search = cv2.GaussianBlur(search, (3, 3), 0.5)
        corners, ids, _ = self.detector.detectMarkers(search)
        display = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR) if preview.ndim == 2 else preview.copy()
        if ids is not None:
            points = refine_marker_corners(gray, dict(enumerate(corner / search_scale for corner in corners)))
            scale = np.asarray(preview.shape[1::-1]) / np.asarray(image.shape[1::-1])
            scaled = [(corner * scale).astype(np.float32).reshape(1, 4, 2) for corner in points.values()]
            cv2.aruco.drawDetectedMarkers(display, scaled, ids)
        return display


class LiveTracking:
    def __init__(self, geometry, intrinsics, imu_mount=None):
        document = yaml.safe_load(geometry.read_text(encoding="utf-8-sig"))
        self.points = {int(mid): np.asarray(points, np.float64)
                       for mid, points in document["marker_positions"].items()}
        if not self.points or any(p.shape != (4, 3) or not np.isfinite(p).all() for p in self.points.values()):
            raise ValueError("Geometry YAML must contain four finite 3D corners for each marker.")
        dictionary = document["instrument"]["marker_dictionary"]
        self.tracker = NavigationTracking(dictionary, self.points)
        self.tracking_adapter = None
        self.tip = None
        if document.get("tip_offset_source") == "fixed_sphere_center_multi_pose_pivot":
            self.tip = np.asarray(document["tip_offset"], np.float64)
            if self.tip.shape != (3,) or not np.isfinite(self.tip).all():
                raise ValueError("Invalid calibrated tip_offset.")
        self.camera = load_camera(intrinsics) if intrinsics else None
        self.uses_yaml = intrinsics is not None
        self.adapter = None
        self.tip_roi = (None, "no_pose", None)
        self.imu = None
        self.ekf = None
        self.preview_filter = None
        if imu_mount is not None:
            if self.tip is None:
                raise ValueError("IMU 辅助需要带已标定末端的几何 YAML。")
            self.ekf = PoseEKF(load_mount(imu_mount, geometry))
            self.preview_filter = PreviewPoseFilter()
            self.imu = ImuState("rion_imu406")

    def reset(self):
        self.tracker.reset()
        if self.ekf is not None:
            self.ekf.reset()
            self.preview_filter.reset()

    def configure_camera(self, adapter):
        if not self.uses_yaml and self.adapter is not adapter:
            factory = adapter.metadata().get("sdk_intrinsics")
            if not factory:
                raise ValueError("Vcamera SDK did not provide RGB intrinsics.")
            self.camera = {
                "matrix": np.asarray(factory["camera_matrix"], np.float64),
                "distortion": np.asarray(factory["distortion_coefficients"], np.float64),
                "image_size": factory["image_size"],
            }
            self.adapter = adapter

    def overlay(self, image, preview, adapter, captured=None):
        self.tip_roi = (None, "no_pose", None)
        if self.tracking_adapter is not adapter:
            self.reset()
            self.tracking_adapter = adapter
        self.configure_camera(adapter)
        if list(image.shape[1::-1]) != list(self.camera["image_size"]):
            raise ValueError("Live image size differs from the tracking intrinsics.")
        display = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR) if preview.ndim == 2 else preview
        detection_image = image if image.dtype == np.uint8 else prepare_gray8(image)
        k, d = self.camera["matrix"], self.camera["distortion"]
        observations, fit = self.tracker.track(detection_image, k, d)
        measured = dict(observations)
        scale = np.asarray(display.shape[1::-1]) / np.asarray(image.shape[1::-1])
        tip_pose = None
        visual_pose = None
        tip_source = "Visual"
        message = "Marker tracking: no reliable pose"
        lines = []
        if fit is not None:
            r, t = fit
            rotation = cv2.Rodrigues(r)[0]
            visual_pose = (rotation, t.ravel())

            def project(points):
                return cv2.projectPoints(points, r, t, k, d)[0].reshape(-1, 2)

            accepted = []
            residuals = []
            for mid, pixels in measured.items():
                observed = np.rint(pixels * scale).astype(np.int32)
                cv2.polylines(display, [observed], True, (255, 180, 30), 1, cv2.LINE_AA)
                projected = project(self.points[mid])
                rms = np.sqrt(np.mean(np.sum((projected - pixels)**2, axis=1)))
                residuals.append(rms)
                if rms <= 3 and np.all((self.points[mid] @ rotation.T + t.ravel())[:, 2] > 0):
                    accepted.append(mid)
                    polygon = np.rint(projected * scale).astype(np.int32)
                    cv2.polylines(display, [polygon], True, (50, 230, 80), 2, cv2.LINE_AA)
                    cv2.putText(display, str(mid), tuple(polygon[0]), cv2.FONT_HERSHEY_SIMPLEX, .6, (50, 230, 80), 2)
            if accepted:
                tip_pose = visual_pose
                message = "IDs: " + ", ".join(map(str, accepted)) + " | measured: cyan / projected: green"
                angles = cv2.RQDecomp3x3(rotation)[0]
                lines.append("Visual target XYZ mm: " + " ".join(f"{value:.2f}" for value in t.ravel()))
                lines.append("Visual target RPY deg: " + " ".join(f"{value:.2f}" for value in angles))
                lines.append(f"Fit RMS (all detected IDs): {np.sqrt(np.mean(np.square(residuals))):.2f} px")
                axes = np.vstack((np.zeros(3), 15 * np.eye(3)))
                if np.all((axes @ rotation.T + t.ravel())[:, 2] > 0):
                    pixels = np.rint(project(axes) * scale).astype(np.int32)
                    for end, color in zip(pixels[1:], ((0, 0, 255), (0, 255, 0), (255, 120, 0))):
                        cv2.arrowedLine(display, tuple(pixels[0]), tuple(end), color, 2, cv2.LINE_AA)
                if len(measured) >= 3:
                    held = max(measured)
                    support = {mid: pixels for mid, pixels in measured.items() if mid != held}
                    check = self.tracker.solve(list(support.items()), k, d)
                    held_line = f"Holdout ID {held}: pose unavailable"
                    if check is not None:
                        hr, ht = check
                        hold_rotation = cv2.Rodrigues(hr)[0]
                        valid = all(
                            np.all((self.points[mid] @ hold_rotation.T + ht.ravel())[:, 2] > 0)
                            and np.mean(np.sum((cv2.projectPoints(self.points[mid], hr, ht, k, d)[0].reshape(-1, 2)
                                                - pixels)**2, axis=1)) <= 9
                            for mid, pixels in support.items()
                        )
                        if valid and np.all((self.points[held] @ hold_rotation.T + ht.ravel())[:, 2] > 0):
                            predicted = cv2.projectPoints(self.points[held], hr, ht, k, d)[0].reshape(-1, 2)
                            delta = predicted - measured[held]
                            held_line = f"Holdout ID {held}: {np.sqrt(np.mean(np.sum(delta**2, axis=1))):.2f} px RMS"
                    lines.append(held_line)
                else:
                    lines.append("Holdout RMS: show at least 3 IDs")
                if self.tip is None:
                    lines.append("Tip not calibrated")
        if self.ekf is not None:
            samples = self.imu.samples_between(captured - 0.5, captured, "rion_imu406") if captured is not None else []
            tip_pose = self.ekf.step(captured, samples, visual_pose)
            sample = samples[-1] if samples and self.ekf.status == "ekf_visual" else None
            tip_pose = self.preview_filter.step(captured, tip_pose, visual_pose, sample)
            if self.ekf.status == "ekf_prediction":
                tip_source = "EKF prediction"
            elif self.ekf.status == "ekf_visual":
                tip_source = "EKF visual + IMU"
            else:
                tip_source = "Visual (IMU unavailable)"
        if tip_pose is not None and self.tip is not None:
            r, t = tip_pose
            xyz = r @ self.tip + t
            if np.isfinite(xyz).all() and xyz[2] > 0:
                projected = cv2.projectPoints(xyz.reshape(1, 3), np.zeros(3), np.zeros(3), k, d)[0][0, 0]
                self.tip_roi = make_tip_roi(image, projected)
                xy = projected * scale
                if np.all(xy >= 0) and np.all(xy < display.shape[1::-1]):
                    cv2.drawMarker(display, tuple(np.rint(xy).astype(int)), (30, 90, 255),
                                   cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
                lines.append(f"{tip_source} tip XYZ mm: " + " ".join(f"{value:.1f}" for value in xyz))
        return self.with_hud(display, [message, *lines])

    @staticmethod
    def with_hud(display, lines):
        if display.ndim == 2:
            display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
        # Keep the HUD height fixed so tracking loss cannot change MP4 dimensions.
        hud = np.full((180, display.shape[1], 3), 20, np.uint8)
        for row, line in enumerate(lines):
            cv2.putText(hud, line, (12, 21 + row * 21),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (40, 240, 255), 1, cv2.LINE_AA)
        return np.vstack((hud, display))
