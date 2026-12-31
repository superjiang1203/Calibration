"""One rigid target pose in raw left-camera coordinates, using both eyes."""

from collections import Counter

import cv2
import numpy as np

from .geometry import matrix_pose, project, transform
from .live_tracking import LiveTracking, tracking_geometry
from .navigation_tracking import NavigationTracking


# Gross left/right mismatch only, independent of the pose reprojection limit.
MAX_MATCH_EPIPOLAR_RMS_PX = 6.0


def align(obj, xyz):
    a, b = obj.mean(axis=0), xyz.mean(axis=0)
    u, _, vt = np.linalg.svd((obj-a).T @ (xyz-b))
    rot = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    return np.r_[cv2.Rodrigues(rot)[0].ravel(), b - rot @ a]


def fit_pose(rig, geometry, left, right, *, limit=3.0):
    """Triangulate common IDs, then minimize distorted raw-pixel residuals. No pose averaging."""
    matched = []
    for mid in sorted(left.keys() & right.keys() & geometry.keys()):
        a, b = left[mid], right[mid]
        try:
            gaps = rig.epipolar_errors(a, b)
        except ValueError:  # Epipole: no unique line for this ID.
            gaps = None
        if gaps is not None and (not np.isfinite(gaps).all() or np.sqrt(np.mean(gaps**2)) > MAX_MATCH_EPIPOLAR_RMS_PX):
            continue
        xyz = rig.triangulate(a, b)
        if xyz is not None:
            matched.append((mid, xyz))
    while matched:
        ids, xyz = zip(*matched)
        obj = np.concatenate([geometry[i] for i in ids])
        pixels = [np.concatenate([side[i] for i in ids]) for side in (left, right)]
        seed = align(obj, np.concatenate(xyz))
        extr = rig.transform

        result = rig.refine_pose(obj, pixels, seed, loss="soft_l1")
        pose = matrix_pose(result.x[:3], result.x[3:])
        if not result.success or any(np.any(transform(t, obj)[:, 2] <= 0) for t in (pose, extr @ pose)):
            return None
        err = result.fun.reshape(2, len(ids), 4, 2)
        rms = np.sqrt(np.mean(np.sum(err**2, axis=3), axis=2))
        if np.all(rms < limit):
            return pose, dict(zip(ids, rms.max(axis=0).tolist())), np.sqrt(np.mean(rms**2, axis=1))
        matched.pop(int(np.argmax(rms.max(axis=0))))
    return None


class StereoTracking:
    def __init__(self, geometry_path, rig):
        self.rig = rig
        dictionary, self.points, self.tip = tracking_geometry(geometry_path)
        self.trackers = [NavigationTracking(dictionary, self.points, full_resolution=True) for _ in rig.cameras]
        self.reset()

    def reset(self):
        for tracker in self.trackers:
            tracker.reset()
        self.solution = None
        self.observed = [{}, {}]

    def process(self, images):
        self.solution = None
        for i, (tracker, image) in enumerate(zip(self.trackers, images)):
            self.rig.check_image(i, image)
            observations = tracker.detect(cv2.GaussianBlur(image, (5, 5), .7))
            counts = Counter(mid for mid, _ in observations)
            self.observed[i] = {mid: px for mid, px in observations if counts[mid] == 1}
        self.solution = fit_pose(self.rig, self.points, *self.observed)

    def draw(self, index, image, preview, delta):
        display = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR) if preview.ndim == 2 else preview
        scale = np.asarray(display.shape[1::-1]) / np.asarray(image.shape[1::-1])
        lines = ["Waiting for paired frames" if delta is None else f"Host dt {delta:.1f} ms"]
        if self.solution is not None:
            pose, used, rms = self.solution
            eye = self.rig.transform @ pose if index else pose
            camera = self.rig.cameras[index]
            for mid in used:
                pixels = project(self.points[mid], eye, camera)
                outline = np.rint(pixels * scale).astype(np.int32)
                cv2.polylines(display, [outline], True, (66, 235, 172), 2)
                if np.ptp(outline, axis=0).min() >= 32:
                    cv2.putText(display, str(mid), tuple(outline[0]), 0, .53, (70, 240, 255), 2)
            axes = project(np.vstack([np.zeros(3), 16*np.eye(3)]), eye, camera)
            axes = np.rint(axes * scale).astype(np.int32)
            for end, color in zip(axes[1:], [(0,0,255), (0,255,0), (255,100,30)]):
                cv2.line(display, tuple(axes[0]), tuple(end), color, 2)
            lines[0] += f"  RMS L/R {rms[0]:.2f}/{rms[1]:.2f} px"
            lines.append("IDs: " + ", ".join(map(str, sorted(used))))
            lines.append("Left XYZ mm: %.2f %.2f %.2f" % tuple(pose[:3, 3]))
            if self.tip is not None:
                tip = transform(pose, self.tip)
                pt = project(self.tip[None], eye, camera)[0]
                cv2.drawMarker(display, tuple(np.rint(pt*scale).astype(int)), (0, 70, 255), cv2.MARKER_CROSS, 18, 2)
                lines.append("Tip in left mm: %.2f %.2f %.2f" % tuple(tip))
        else:
            lines.append("Stereo pose unavailable")
        return LiveTracking.with_hud(display, lines)
