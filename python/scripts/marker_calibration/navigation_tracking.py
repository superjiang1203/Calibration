"""Visual tracking matched to neuro_navi's MarkedObjectMarkerModel defaults."""

import time

import cv2
import numpy as np


class NavigationTracking:
    def __init__(self, dictionary, points, preprocess):
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        parameters.cornerRefinementWinSize = 2
        parameters.adaptiveThreshWinSizeMin = parameters.adaptiveThreshWinSizeMax = 15
        parameters.adaptiveThreshConstant = 7
        parameters.useAruco3Detection = False
        parameters.minMarkerPerimeterRate = 0.01
        parameters.maxMarkerPerimeterRate = 2.0
        parameters.minSideLengthCanonicalImg = 16
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), parameters)
        self.points = points
        self.preprocess = preprocess
        self.reset()

    def reset(self):
        self.last_pose = None
        self.bounds = self.center = self.timestamp = None
        self.shift = np.zeros(2)
        self.misses = 0

    def _roi(self, image_size):
        if self.bounds is None:
            return None
        low, high = self.bounds
        margin = max(120, 2 * max(1, *(high - low)))
        expand = np.minimum(np.abs(self.shift), 200)
        start = np.maximum(0, np.floor(low - margin - expand + self.shift)).astype(int)
        stop = np.minimum(image_size, np.ceil(high + margin + expand + self.shift)).astype(int)
        if np.any(stop - start < 10) or np.all(stop - start >= image_size):
            return None
        return start, stop

    def detect(self, image):
        image_size = np.asarray(image.shape[1::-1])
        roi = self._roi(image_size)
        corners = ids = None
        if roi is not None:
            (x, y), (right, bottom) = roi
            crop = image[y:bottom, x:right]
            corners, ids, _ = self.detector.detectMarkers(crop)
            corners, ids = self._redetect(crop, corners, 80)
            if ids is None:
                self.misses += 1
                if self.misses < 6:
                    return []
                self.misses = 0
            else:
                self.misses = 0
                corners = [corner + np.array([x, y], np.float32) for corner in corners]
        if ids is None:
            scale = min(1.0, 2048 / max(image_size))
            search = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image
            if scale < 1:
                corners, ids, _ = self.detector.detectMarkers(search)
                corners = [corner * np.float32(1 / scale) for corner in corners]
                if corners:
                    corners, ids = self._redetect(image, corners, 120)
            else:
                corners, ids, _ = self.detector.detectMarkers(self.preprocess(image))
        measured = [(int(mid), corner.reshape(4, 2).astype(np.float64))
                    for mid, corner in zip(ids.ravel(), corners) if mid in self.points] if ids is not None else []
        now = time.monotonic()
        if measured:
            points = np.concatenate([corners for _, corners in measured])
            low, high = points.min(axis=0), points.max(axis=0)
            center = (low + high) / 2
            self.shift = center - self.center if self.center is not None and now > self.timestamp else np.zeros(2)
            start = np.floor(low)
            self.bounds = start, np.maximum(start + 1, np.ceil(high))
            self.center = center
        else:
            self.bounds = self.center = None
            self.shift = np.zeros(2)
            if ids is None:
                self.misses = 0
        self.timestamp = now
        return measured

    def _redetect(self, image, proposed, context):
        if proposed:
            x, y, w, h = cv2.boundingRect(np.concatenate(proposed).reshape(-1, 2))
            left, top = max(0, x - context), max(0, y - context)
            crop = image[top:y + h + context, left:x + w + context]
        else:
            left = top = 0
            crop = image
        corners, ids, _ = self.detector.detectMarkers(self.preprocess(crop))
        return [corner + np.array([left, top], np.float32) for corner in corners], ids

    def solve(self, measured, k, d, previous=None):
        if not measured:
            return None
        objects = np.concatenate([self.points[mid] for mid, _ in measured])
        pixels = np.concatenate([corners for _, corners in measured])

        def rms(r, t):
            delta = cv2.projectPoints(objects, r, t, k, d)[0].reshape(-1, 2) - pixels
            return np.sqrt(np.mean(np.sum(delta**2, axis=1)))

        if previous is not None:
            try:
                r, t = cv2.solvePnPRefineVVS(objects, pixels, k, d, *[v.copy() for v in previous])
                if rms(r, t) <= 3.0:
                    return r, t
            except cv2.error:
                pass
        try:
            ok, r, t = cv2.solvePnP(objects, pixels, k, d, flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:
            return None
        if ok and np.isfinite(t[2, 0]) and t[2, 0] > 0 and rms(r, t) <= 3.0:
            return r, t
        return None

    def track(self, image, k, d):
        try:
            measured = self.detect(image)
        except cv2.error:
            self.reset()
            return [], None
        self.last_pose = self.solve(measured, k, d, self.last_pose)
        return measured, self.last_pose
