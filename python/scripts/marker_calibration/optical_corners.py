"""Subpixel ArUco grid fit for the full-resolution Galaxy monochrome stream.

Clipping and blur can displace the measured black/white transitions.
Opposite polarities of the printed internal grid separate this displacement
from the eight parameters of a planar homography. No metric side is assumed.
"""

from functools import lru_cache
import math

import cv2
import numpy as np


_SQUARE = np.array([[0, 0], [6, 0], [6, 6], [0, 6]], np.float32)
_SCAN = np.linspace(-1., 1., 25)


def optical_sigma(profile):
    """Equivalent in-focus diffraction + pixel aperture width, in sensor pixels."""
    if (not isinstance(profile, dict) or profile.get('method') != 'aruco_grid_v1'
            or profile.get('lens') not in ('HN-P-1224-20M-C1.1/1', 'HN-P-1224-20M-C 1/1')):
        raise ValueError('Unsupported marker optical profile')
    for key, low, high in [('f_number', 2.4, 16), ('wavelength_nm', 380, 1000), ('pixel_pitch_um', 1, 20)]:
        value = profile.get(key)
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f'Invalid marker_optics.{key}')
    diffraction = 1.028 * profile['wavelength_nm'] * .001 * profile['f_number']
    return math.hypot(diffraction / (2.355 * profile['pixel_pitch_um']), 1 / math.sqrt(12))


def session_optics(sensor, dictionary, metadata=None, *, geometry=None):
    """Older sessions carry device settings but no lens description."""
    recorded = ((metadata or {}).get('sensors') or [sensor])[0]
    profile = (geometry.get('marker_optics') if geometry is not None else
               recorded.get('marker_optics', sensor.get('marker_optics')))
    if not profile or dictionary != 'DICT_4X4_100' or recorded.get('sensor_type') != 'galaxy':
        return None
    capture = recorded.get('capture_metadata', {})
    features = capture.get('features', {})
    model = features.get('device_model') or capture.get('device_info', {}).get('model_name')
    if ((model and model != 'MER3-2020-42U3DM') or recorded.get('stream', 'gray') != 'gray'
            or any(features.get(k, 1) != 1 for k in ('binning_horizontal', 'binning_vertical',
                                                      'decimation_horizontal', 'decimation_vertical'))):
        return None
    optical_sigma(profile)
    return profile


@lru_cache(maxsize=100)
def _transitions(mid):
    # OpenCV returns corners in decoded order. Include the one-cell border and
    # the exterior white margin. The normals always point from black to white.
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    cells = cv2.aruco.generateImageMarker(dictionary, mid, 6) > 0
    parts = []
    for transpose in (False, True):
        mask = cells.T if transpose else cells
        jump = np.diff(np.pad(mask.astype(int), ((0, 0), (1, 1)), constant_values=1), axis=1)
        row, col = np.nonzero(jump)
        point = np.column_stack((col, row + .5))
        normal = np.column_stack((jump[row, col], np.zeros(len(row))))
        if transpose:
            point, normal = point[:, ::-1], normal[:, ::-1]
        parts.append((point, normal, (col == 0) | (col == 6)))
    point, normal, outer = (np.concatenate(items) for items in zip(*parts))
    tangent = np.column_stack((-normal[:, 1], normal[:, 0]))
    # Stay away from module intersections, where the 1D edge model fails.
    offsets = np.linspace(-.26, .26, 7)
    samples = point[:, None] + tangent[:, None] * offsets[None, :, None]
    return (samples.reshape(-1, 2), np.repeat(normal, len(offsets), axis=0),
            np.repeat(tangent, len(offsets), axis=0), np.repeat(outer, len(offsets)))


def _warp(points, homography):
    return cv2.perspectiveTransform(points[:, None], homography)[:, 0]


def refine_grid(gray, mid, seed, sigma):
    """Return None for unresolved grids; mixing in biased seeds corrupts the BA."""
    p = np.asarray(seed, np.float64).reshape(4, 2)
    edges = np.roll(p, -1, axis=0) - p
    lengths = np.linalg.norm(edges, axis=1)
    if (not 0 <= mid < 100 or lengths.min() < 31 or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p >= gray.shape[::-1])
            or cv2.contourArea(p.astype('f'), oriented=True) <= 0 or not cv2.isContourConvex(p.astype('f'))):
        return None
    samples, normal, tangent, outer = _transitions(int(mid))
    center, scale = p.mean(0), lengths.max() / 2
    q, bias = p, 0.
    for iteration in range(4):
        H = cv2.getPerspectiveTransform(_SQUARE, q.astype('f'))
        points = _warp(samples, H)
        direction = _warp(samples + tangent, H) - points
        n = np.column_stack((direction[:, 1], -direction[:, 0]))
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        pitch = ((_warp(samples + normal * .2, H) - points) * n).sum(1) * 5
        # Optics bound the search range, not the sign or magnitude of the bias.
        radius = np.clip(.4 * pitch, 3 * sigma, 8 * sigma)
        scan = radius[:, None] * _SCAN
        xy = points[:, None] + n[:, None] * scan[:, :, None]
        endpoints = xy[:, [0, -1]]
        inside = ((endpoints >= 0) & (endpoints < np.array(gray.shape[::-1]) - 1)).all(axis=(1, 2))
        values = cv2.remap(gray, xy.astype('f'), None, cv2.INTER_LINEAR).astype(float)
        dark, light = values[:, :3].mean(1), values[:, -3:].mean(1)
        usable = inside & (light - dark > 35) & (pitch > 8 * sigma)
        if usable.sum() < 75 or (usable & ~outer).sum() < 16:
            return None
        level = (dark + light) / 2
        j = np.argmax(values >= level[:, None], axis=1).clip(1, len(_SCAN) - 1)
        i = np.arange(len(values))
        start = values[i, j - 1]
        frac = np.clip((level - start) / np.maximum(1, values[i, j] - start), 0, 1)
        offset = scan[i, j - 1] + frac * 2 * radius / (len(_SCAN) - 1)

        # Project the incremental homography Jacobian onto each edge normal.
        # The last column is the shared signed half-intensity crossing offset.
        uv = (points - center) / scale
        x, y = uv.T
        dot = (uv * n).sum(1)
        jac = np.column_stack((n[:, 0] * x, n[:, 0] * y, n[:, 0],
                               n[:, 1] * x, n[:, 1] * y, n[:, 1],
                               -dot * x, -dot * y, np.ones_like(x)))
        residual = offset - bias
        weights = usable / np.sqrt(1 + (residual / (.8 if not iteration else .18)) ** 2)
        weighted = jac.T * weights
        normal_eq = weighted @ jac
        try:
            if np.linalg.cond(normal_eq) > 1e7:
                return None
            step = np.linalg.solve(normal_eq + np.diag([.01] * 6 + [0., 0., .1]), weighted @ residual)
        except np.linalg.LinAlgError:
            return None
        uv = (q - center) / scale
        denom = 1 + uv @ step[6:8] / scale
        if np.min(denom) <= .1:
            return None
        q = center + (scale * uv + uv @ step[:6].reshape(2, 3)[:, :2].T + step[[2, 5]]) / denom[:, None]
        bias += step[8]
        if (not np.isfinite(q).all() or np.max(np.linalg.norm(q - p, axis=1)) > 5
                or not cv2.isContourConvex(q.astype('f'))):
            return None
    # Even the compressed direction needs room for two separate transitions.
    edges = np.roll(q, -1, axis=0) - q
    next_edges = np.roll(edges, -1, axis=0)
    heights = (edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]) / np.linalg.norm(edges, axis=1)
    if heights.min() / 6 <= 8 * sigma:
        return None
    return q
