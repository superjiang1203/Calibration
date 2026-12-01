"""Fit the ruby sphere's image silhouette near the projected tip."""

import cv2
import numpy as np

from ..sensor_intrinsics.detection import prepare_gray8


def fit_silhouette(image, expected):
    gray = cv2.GaussianBlur(prepare_gray8(image), (3, 3), .65)
    masks = [cv2.Canny(gray, 25, 65, L2gradient=True)]
    if image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8:
        blue, green, red = cv2.split(image.astype(np.int16))
        # Ruby chroma can recover the outer boundary on an RGB image even
        # when the gray-level contrast is weak.
        ruby = (red - np.maximum(blue, green) >= 16).astype(np.uint8) * 255
        masks.insert(0, cv2.morphologyEx(ruby, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))

    height, width = gray.shape
    for mask in masks:
        candidates = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if len(contour) < 15:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if x <= 0 or y <= 0 or x + w >= width or y + h >= height:
                continue
            center, diameters, angle = cv2.fitEllipse(contour)
            center = np.asarray(center)
            radii = np.asarray(diameters) / 2
            if radii.min() < 3 or radii.max() > 40 or radii.min() / radii.max() < .72:
                continue
            if np.linalg.norm(center - expected) > max(4, .6 * radii.max()):
                continue
            # A partial arc or shaft edge can yield a plausible ellipse
            # numerically. Require both a filled contour and boundary coverage.
            area_ratio = cv2.contourArea(contour) / (np.pi * np.prod(radii))
            if not .82 <= area_ratio <= 1.18:
                continue
            radians = np.deg2rad(angle)
            c, s = np.cos(radians), np.sin(radians)
            boundary = (contour.reshape(-1, 2) - center) @ np.array([[c, -s], [s, c]]) / radii
            error = np.sqrt(np.mean((np.linalg.norm(boundary, axis=1) - 1)**2))
            if error <= .10:
                candidates.append((center, diameters, angle))
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            break
    return None


def fit_gray_arc(image, expected):
    """Recover a circular boundary interrupted by the shaft or dark reflections."""
    gray = prepare_gray8(image)
    low, high = np.percentile(gray, (5, 98))
    if high - low < 6:
        return None
    gray = np.clip((gray.astype(np.float32) - low) * (255 / (high - low)), 0, 255).astype(np.uint8)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.05)
    guesses = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=7,
                               param1=75, param2=12, minRadius=4, maxRadius=39)
    if guesses is None:
        return None

    y, x = np.nonzero(cv2.Canny(gray, 37.5, 75))
    points = np.column_stack((x, y))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)[y, x]
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)[y, x]
    gradient = np.column_stack((gx, gy))
    gradient /= np.maximum(np.linalg.norm(gradient, axis=1, keepdims=True), 1)
    candidates = []
    for cx, cy, radius in guesses[0]:
        seed = np.array([cx, cy], dtype=np.float64)
        if np.linalg.norm(seed - expected) > max(12, radius + 4):
            continue
        center = seed
        for _ in range(2):
            delta = points - center
            lengths = np.linalg.norm(delta, axis=1)
            alignment = np.sum(gradient * delta, axis=1) / np.maximum(lengths, 1)
            near = (np.abs(lengths - radius) <= 2) & (np.abs(alignment) >= .72)
            # A real boundary has a consistent gradient polarity around the
            # sphere. Shaft edges or nearby lettering often have mixed polarity.
            inward = near & (alignment < 0)
            outward = near & (alignment > 0)
            selected = delta[inward if inward.sum() >= outward.sum() else outward]
            if len(selected) < 12:
                break
            step, _, rank, _ = np.linalg.lstsq(
                np.column_stack((2 * selected, np.ones(len(selected)))),
                np.sum(selected**2, axis=1), rcond=None)
            if rank < 3 or step[2] <= 0:
                break
            center = center + step[:2]
            radius = np.sqrt(step[2] + step[:2] @ step[:2])
        else:
            delta = selected - step[:2]
            sectors = np.floor((np.arctan2(delta[:, 1], delta[:, 0]) + np.pi) * 12 / (2 * np.pi)).astype(int) % 12
            coverage = len(np.unique(sectors))
            residual = np.sqrt(np.mean((np.linalg.norm(delta, axis=1) - radius)**2))
            height, width = gray.shape
            if (coverage >= 9 and residual <= .75 and 3.5 <= radius <= 40
                    and np.linalg.norm(center - seed) <= 3
                    and np.linalg.norm(center - expected) <= max(4, .6 * radius)
                    and np.all((center - radius >= 1) & (center + radius < [width - 1, height - 1]))):
                candidates.append((coverage, residual, center, radius))
    candidates.sort(key=lambda candidate: (-candidate[0], candidate[1]))
    if not candidates:
        return None
    coverage, _, center, radius = candidates[0]
    if any(other_coverage >= coverage - 1 and np.linalg.norm(other - center) > 3
           for other_coverage, _, other, _ in candidates[1:]):
        return None
    return center, (2 * radius, 2 * radius), 0.


def make_tip_roi(image, projected):
    width, height = image.shape[1::-1]
    if not np.isfinite(projected).all() or not np.all((projected >= 0) & (projected < [width, height])):
        return None, "offscreen", None
    x, y = np.rint(projected).astype(int)
    left, top = max(0, x - 48), max(0, y - 48)
    crop = image[top:y + 49, left:x + 49]
    expected = projected - [left, top]
    fit = fit_silhouette(crop, expected)
    if fit is None:
        fit = fit_gray_arc(crop, expected)
    display = crop if crop.dtype == np.uint8 and crop.ndim == 3 else cv2.cvtColor(
        prepare_gray8(crop), cv2.COLOR_GRAY2BGR)
    scale = 4
    display = cv2.resize(display, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

    def enlarged(point):
        return tuple(np.rint((point + .5) * scale - .5).astype(int))

    predicted = enlarged(expected)
    distance = None
    if fit is not None:
        center, diameters, angle = fit
        observed = enlarged(center)
        axes = tuple(np.rint(np.asarray(diameters) * scale / 2).astype(int))
        cv2.ellipse(display, observed, axes, angle, 0, 360, (90, 230, 60), 1, cv2.LINE_AA)
        cv2.line(display, predicted, observed, (235, 245, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(display, observed, (90, 230, 60), cv2.MARKER_TILTED_CROSS, 16, 1, cv2.LINE_AA)
        distance = float(np.linalg.norm(center - expected))
    cv2.drawMarker(display, predicted, (30, 90, 255), cv2.MARKER_CROSS, 22, 1, cv2.LINE_AA)
    return display, "fitted" if fit is not None else "unfitted", distance
