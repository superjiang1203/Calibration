"""Ten-second preview diagnostics in native image pixels."""

from collections import Counter
from pathlib import Path
from threading import Lock
import time

import cv2
import numpy as np

from ..session_storage import PROJECT_ROOT, session_path
from .marker_io import load_camera


# Scale cancels in a single marker's perspective projection.
_SQUARE = np.array([[-.5, .5, 0], [.5, .5, 0], [.5, -.5, 0], [-.5, -.5, 0]])


def sdk_camera(adapter):
    factory = adapter.metadata().get("sdk_intrinsics")
    if not factory:
        raise ValueError("Vcamera SDK 未提供 RGB 内参。")
    return {
        "matrix": np.asarray(factory["camera_matrix"], np.float64),
        "distortion": np.asarray(factory["distortion_coefficients"], np.float64),
        "image_size": factory["image_size"],
    }


def project_square(pixels, camera):
    k, d = camera["matrix"], camera["distortion"]
    try:
        ok, r, t = cv2.solvePnP(_SQUARE, np.ascontiguousarray(pixels, np.float64), k, d)
        if ok and np.all(_SQUARE @ cv2.Rodrigues(r)[0][2] + t.flat[2] > 0):
            return cv2.projectPoints(_SQUARE, r, t, k, d)[0].reshape(4, 2)
    except cv2.error:
        pass
    return None


class CornerMeasurement:
    duration = 10.0

    def __init__(self, tracking, sensor):
        self.tracking = tracking
        self.source = "geometry" if hasattr(tracking, "points") else sensor
        self.lock = Lock()
        self.path = ""
        self.started = None
        self.running = False
        self.error = ""
        self.frames = 0
        self.seen = Counter()
        self.valid = Counter()
        self.squares = {}
        self.samples = []
        if self.source == "galaxy":
            output = PROJECT_ROOT / "output"
            for name in ("sensor_galaxy_gray_intrinsics.yml", "camera_intrinsics.yml"):
                latest = max(output.glob("*/" + name), default=None)
                if latest:
                    self.path = latest.relative_to(PROJECT_ROOT).as_posix()
                    break

    def start(self, path):
        with self.lock:
            if self.running:
                return False
            if self.source == "galaxy":
                self.path = path.strip()
            self.camera = None
            self.frames = 0
            self.seen.clear()
            self.valid.clear()
            self.squares.clear()
            self.samples.clear()
            self.error = ""
            self.started = time.monotonic()
            self.running = True
            return True

    def cancel(self, reason):
        with self.lock:
            if self.running:
                self.error = reason
                self.running = False

    def _direct_camera(self, reader, image):
        if self.source == "galaxy":
            path = session_path(Path(self.path))
            if path.suffix.lower() not in (".yaml", ".yml") or not path.is_file():
                raise ValueError("请指定执行主机上有效的 Galaxy 内参 YAML。")
            camera = load_camera(path)
        else:
            with reader.device():
                camera = sdk_camera(reader.adapter)
        if list(image.shape[1::-1]) != list(camera["image_size"]):
            raise ValueError("内参分辨率与当前相机原图不符。")
        return camera

    def record(self, captured, image, reader):
        # Only the capture worker calls record. Keep file and device I/O out of the status lock.
        if not self.running or captured < self.started:
            return
        camera = self.camera
        if self.source != "geometry" and camera is None:
            camera = self._direct_camera(reader, image)
        with self.lock:
            if not self.running or captured < self.started:
                return
            if captured >= self.started + self.duration:
                self.running = False
                return
            self.camera = camera
            self.frames += 1
            observations = self.tracking.observations
            counts = Counter(mid for mid, _ in observations)
            self.seen.update(counts.keys())
            for mid, pixels in observations:
                if counts[mid] != 1:
                    continue
                predicted = (self.tracking.projections.get(mid) if self.source == "geometry"
                             else project_square(pixels, self.camera))
                if predicted is None:
                    continue
                squared = np.sum((predicted - pixels) ** 2, axis=1)
                if not np.isfinite(squared).all():
                    continue
                self.valid[mid] += 1
                self.squares[mid] = self.squares.get(mid, 0) + squared
                self.samples.append([self.frames, round(captured - self.started, 6), int(mid),
                                     *np.sqrt(squared).tolist()])

    def status(self):
        with self.lock:
            elapsed = time.monotonic() - self.started if self.started is not None else 0
            # The next capture closes the window so polling never drops an in-flight frame.
            rows = [
                [int(mid), self.valid[mid], self.seen[mid],
                 *(np.sqrt(self.squares[mid] / self.valid[mid]).tolist() if self.valid[mid] else [None] * 4)]
                for mid in sorted(self.seen)
            ]
            return dict(source=self.source, path=self.path, started=self.started, running=self.running,
                        remaining=max(0, self.duration - elapsed), frames=self.frames, error=self.error, rows=rows)
