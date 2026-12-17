"""Ten-second stability of decoded corners in native image pixels."""

from collections import Counter, defaultdict
from threading import Lock
import time

import cv2
import numpy as np

from ..sensor_intrinsics.detection import prepare_gray8


def refine_observations(image, observations):
    """Check convergence from two seeds because cornerSubPix can return its input on failure."""
    if not observations:
        return []
    gray = prepare_gray8(image)
    result = []
    for mid, pixels in observations:
        seed = np.asarray(pixels, np.float32)
        shortest = np.linalg.norm(seed - np.roll(seed, 1, axis=0), axis=1).min()
        # Bound the search by the shortest projected edge to avoid nearby cells.
        limit = min(8, int(shortest / 8))
        refined = np.full_like(seed, np.nan)
        for radius in dict.fromkeys((min(5, limit), limit)):
            if radius < 2:
                break
            starts = np.vstack((seed, seed + np.float32([.5, -.5])))
            a, b = np.split(cv2.cornerSubPix(gray, starts, (radius, radius), (-1, -1),
                                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .001)), 2)
            converged = np.linalg.norm(a - b, axis=1) < .05
            update = converged & np.isnan(refined[:, 0])
            refined[update] = a[update]
            if np.isfinite(refined).all():
                break
        result.append((mid, refined))
    return result


class CornerMeasurement:
    duration = 10.0

    def __init__(self):
        self.lock = Lock()
        self.started = None
        self.running = False
        self._reset()

    def _reset(self):
        self.frames = 0
        self.error = ""
        self.seen = Counter()
        self.samples = []
        self.rows = []

    def start(self):
        with self.lock:
            if self.running:
                return False
            self._reset()
            self.started = time.monotonic()
            self.running = True
            return True

    def cancel(self, reason):
        with self.lock:
            if self.running:
                self.error = reason
                self.running = False

    def record(self, captured, observations):
        with self.lock:
            if not self.running or captured < self.started:
                return
            if captured >= self.started + self.duration:
                self.rows = self._summary()
                self.running = False
                return
            self.frames += 1
            counts = Counter(mid for mid, _ in observations)
            self.seen.update(counts.keys())
            for mid, pixels in observations:
                points = np.asarray(pixels, dtype=np.float64)
                if counts[mid] != 1 or points.shape != (4, 2) or not np.isfinite(points).all():
                    continue
                self.samples.append([self.frames, round(captured - self.started, 6), int(mid),
                                     *points.ravel().tolist()])

    def _summary(self):
        by_id = defaultdict(list)
        for sample in self.samples:
            by_id[sample[2]].append(sample)
        rows = []
        for mid in sorted(self.seen):
            samples = by_id[mid]
            n = len(samples)
            rms = step = peak = [None] * 4
            if n >= 2:
                data = np.asarray(samples)
                points = data[:, 3:].reshape(n, 4, 2)
                offset = points - points[0]
                squared = np.sum((offset - offset.mean(axis=0)) ** 2, axis=2)
                rms = np.sqrt(squared.mean(axis=0)).tolist()
                peak = np.sqrt(squared.max(axis=0)).tolist()
                # Never bridge a missed detection or an ambiguous ID.
                delta = np.diff(points, axis=0)[np.diff(data[:, 0]) == 1]
                if len(delta):
                    step = np.sqrt(np.sum(delta ** 2, axis=2).mean(axis=0)).tolist()
            for j in range(4):
                rows.append([int(mid), j, n, self.seen[mid], self.frames,
                             round(100 * n / self.frames, 2), rms[j], step[j], peak[j]])
        return rows

    def status(self):
        with self.lock:
            elapsed = time.monotonic() - self.started if self.started is not None else 0
            return dict(started=self.started, running=self.running, ids=len(self.seen),
                        remaining=max(0, self.duration - elapsed), frames=self.frames,
                        error=self.error, rows=self.rows)
