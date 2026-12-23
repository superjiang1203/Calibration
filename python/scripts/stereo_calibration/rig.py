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


def rectify(left, right, transform):
    """Rectified pixels share the left image size, even for different native resolutions."""
    r, t = transform[:3, :3], transform[:3, 3]
    if (not np.isfinite(transform).all() or np.linalg.norm(t) < 1e-6 or
            not np.allclose(r.T @ r, np.eye(3), atol=1e-6) or np.linalg.det(r) <= 0):
        raise ValueError("无效双目旋转或基线。")
    size = tuple(left["image_size"])
    scale = np.asarray(size) / right["image_size"]
    kr = np.diag([*scale, 1.]) @ right["matrix"]
    rl, rr, pl, pr, q, _, _ = cv2.stereoRectify(
        left["matrix"], left["distortion"], kr, right["distortion"], size,
        r, t.reshape(3, 1), flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    if not all(np.isfinite(a).all() for a in (rl, rr, pl, pr, q)) or min(pl[0, 0], pl[1, 1]) <= 0:
        raise ValueError("无法构建有效极线校正，请检查两侧视野、焦距和外参。")
    axis = "horizontal" if abs(pr[0, 3]) > abs(pr[1, 3]) else "vertical"
    return dict(R1=rl, R2=rr, P1=pl, P2=pr, Q=q, disparity_axis=axis)


def rectified(points, camera, rect, side):
    return cv2.undistortPoints(np.asarray(points, float).reshape(-1, 1, 2),
                               camera["matrix"], camera["distortion"],
                               R=rect[f"R{side}"], P=rect[f"P{side}"]).reshape(-1, 2)


def epipolar_errors(left, right, cameras, rect):
    a, b = (rectified(p, c, rect, i) for i, (p, c) in enumerate(zip((left, right), cameras), 1))
    return (a-b)[:, 1 if rect["disparity_axis"] == "horizontal" else 0]


class StereoRig:
    def __init__(self, cameras, transform):
        self.cameras = cameras
        self.transform = np.asarray(transform, float)
        self.rect = rectify(*cameras, self.transform)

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
            for key in ("R1", "R2", "P1", "P2", "Q"):
                node = fs.getNode(key)
                if not node.empty() and not np.allclose(node.mat(), rig.rect[key], atol=1e-5):
                    raise ValueError("双目内外参不匹配，请使用同一批标定结果。")
            if fs.getNode("validation_status").string() == "not_performed":
                print("Galaxy Stereo 外参仅使用训练组，未进行独立验证。", flush=True)
        finally:
            fs.release()
        rig.folder = folder
        return rig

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
        a, b = (rectified(p, c, self.rect, i) for i, (p, c) in
                enumerate(zip((left, right), self.cameras), 1))
        h = cv2.triangulatePoints(self.rect["P1"], self.rect["P2"], a.T, b.T)
        if np.any(np.abs(h[3]) < 1e-10):
            return None
        xyz = (h[:3] / h[3]).T @ self.rect["R1"]
        if (not np.isfinite(xyz).all() or np.any(xyz[:, 2] <= 0)
                or np.any(xyz @ self.transform[2, :3] + self.transform[2, 3] <= 0)):
            return None
        return xyz
