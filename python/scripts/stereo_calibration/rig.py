"""Fixed Galaxy pair. All physical poses are in the raw left camera frame (mm)."""

from pathlib import Path
import shutil

import cv2
import numpy as np
from scipy.optimize import least_squares

LABELS = ("galaxy_left", "galaxy_right")
PAIR = "pair_galaxy_left_to_galaxy_right_extrinsics.yml"
FILES = ("sensor_galaxy_left_intrinsics.yml", "sensor_galaxy_right_intrinsics.yml", PAIR)


def pair_profile():
    from ..workflow.config import load_config

    profile = load_config("configs/extrinsics/galaxy_pair.json", capture_only=True)
    if tuple(s["label"] for s in profile["sensors"]) != LABELS:
        raise ValueError("Galaxy Stereo 配置必须按 galaxy_left、galaxy_right 排列。")
    return profile


def normalized(points, camera):
    return cv2.undistortPoints(np.asarray(points, float).reshape(-1, 1, 2),
                               camera["matrix"], camera["distortion"]).reshape(-1, 2)


class StereoRig:
    def __init__(self, cameras, transform):
        self.cameras = cameras
        self.transform = np.asarray(transform, float)
        r, t = self.transform[:3, :3], self.transform[:3, 3]
        if (not np.isfinite(self.transform).all() or np.linalg.norm(t) < 1e-6 or
                not np.allclose(r.T @ r, np.eye(3), atol=1e-6) or np.linalg.det(r) <= 0):
            raise ValueError("无效双目旋转或基线。")
        x, y, z = t / np.linalg.norm(t)
        # OpenCV stores left -> right. For column rays a (left), b (right): b.T E a = 0.
        self.essential = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]) @ r
        self.inverse_k = [np.linalg.inv(c["matrix"]) for c in cameras]

    def epipolar_errors(self, left, right):
        """Symmetric point-to-line RMS in each eye's undistorted pixel coordinates."""
        a, b = (cv2.convertPointsToHomogeneous(normalized(p, c)).reshape(-1, 3)
                for p, c in zip((left, right), self.cameras))
        line_r = a @ self.essential.T
        residual = np.abs(np.sum(line_r * b, axis=1))
        # Convert line normals to native pixel units, including unequal focal lengths.
        distances = []
        for line, inv in zip((b @ self.essential, line_r), self.inverse_k):
            norm = np.linalg.norm((line @ inv)[:, :2], axis=1)
            if np.any(norm < 1e-12):
                raise ValueError("角点位于极点附近，无法确定极线。")
            distances.append(residual / norm)
        return np.hypot(*distances) / np.sqrt(2)

    @classmethod
    def load(cls, source):
        from ..marker_calibration.marker_io import load_camera
        from .verification import _transform

        folder = Path(source)
        if folder.name == PAIR:
            folder = folder.parent
        if not all((folder / name).is_file() for name in FILES):
            raise ValueError(f"请指定 Galaxy Stereo 标定结果目录，需要左右内参和 {PAIR}。")
        cameras = [load_camera(folder / f) for f in FILES[:2]]
        transform, _ = _transform(folder / PAIR)
        rig = cls(cameras, transform)
        fs = cv2.FileStorage(str(folder / PAIR), cv2.FILE_STORAGE_READ)
        try:
            if not fs.isOpened():
                raise ValueError("无法读取双目外参。")
            if fs.getNode("validation_status").string() == "not_performed":
                print("Galaxy Stereo 外参仅使用训练组，未进行独立验证。", flush=True)
        finally:
            fs.release()
        rig.folder = folder
        return rig

    def tracking_preview(self, sensors):
        """Use sensor binning only for full-resolution MER3 stereo tracking."""
        if not (len(sensors) == 2 and all(
                tuple(cam["image_size"]) == (4504, 4504) and
                (s.get("width"), s.get("height")) == (4504, 4504) and
                s.get("galaxy_backend", "gxipy") == "gxipy"
                for s, cam in zip(sensors, self.cameras))):
            return self, sensors
        # 2252 binned pixels, cropped at the far edge to the SDK's 8 px increment.
        # A 2x2 group's centre is at (2x+0.5, 2y+0.5) in full sensor pixels.
        scale = np.array([[.5, 0, -.25], [0, .5, -.25], [0, 0, 1.]])
        cameras = [dict(cam, matrix=scale @ cam["matrix"], image_size=[2248, 2248])
                   for cam in self.cameras]
        sources = [dict(s, width=2248, height=2248, offset_x=0, offset_y=0,
                        preview_binning=2) for s in sensors]
        return StereoRig(cameras, self.transform), sources

    def copy_to(self, directory):
        if Path(directory).resolve() == self.folder.resolve():
            return
        for name in FILES:
            shutil.copyfile(self.folder / name, directory / name)

    def check_image(self, index, image):
        if tuple(self.cameras[index]["image_size"]) != image.shape[1::-1]:
            raise ValueError(f"{LABELS[index]} 图像尺寸与标定内参不符。")

    def project_right(self, points, left_pose, rvec):
        """Raw right pixels and derivatives w.r.t. left XYZ and left Rodrigues pose."""
        right = self.cameras[1]
        left_xyz = points @ left_pose[:3, :3].T + left_pose[:3, 3]
        xyz = left_xyz @ self.transform[:3, :3].T + self.transform[:3, 3]
        pixels, jac = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3),
                                       right["matrix"], right["distortion"])
        jp = jac[:, 3:6].reshape(-1, 2, 3) @ self.transform[:3, :3]
        jpose = None
        if rvec is not None:
            dr = cv2.Rodrigues(rvec)[1].reshape(3, 3, 3)
            angular = np.einsum("arc,nc->nra", dr, points)
            jpose = np.concatenate([jp @ angular, jp], axis=2).reshape(-1, 6)
        return pixels.reshape(-1, 2), jp, jpose

    def refine_pose(self, points, pixels, seed, *, loss="linear"):
        """One shared six-parameter pose for board checks and live tracking."""
        left = self.cameras[0]
        measured = np.asarray(pixels, dtype=float).reshape(-1)
        cached_x = cached = None

        def evaluate(x):
            nonlocal cached_x, cached
            if cached_x is None or not np.array_equal(cached_x, x):
                pose = np.eye(4)
                pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(x[:3])[0], x[3:]
                uv, jl = cv2.projectPoints(points, x[:3], x[3:], left["matrix"], left["distortion"])
                other, _, jr = self.project_right(points, pose, x[:3])
                cached = (np.r_[uv.ravel(), other.ravel()] - measured, np.vstack((jl[:, :6], jr)))
                cached_x = x.copy()
            return cached

        return least_squares(lambda x: evaluate(x)[0].copy(), seed, jac=lambda x: evaluate(x)[1].copy(),
                             loss=loss, x_scale="jac", max_nfev=20)

    def triangulate(self, left, right):
        a, b = (normalized(p, c) for p, c in zip((left, right), self.cameras))
        h = cv2.triangulatePoints(np.eye(3, 4), self.transform[:3], a.T, b.T)
        if np.any(np.abs(h[3]) < 1e-10):
            return None
        xyz = (h[:3] / h[3]).T
        if (not np.isfinite(xyz).all() or np.any(xyz[:, 2] <= 0)
                or np.any(xyz @ self.transform[2, :3] + self.transform[2, 3] <= 0)):
            return None
        return xyz
