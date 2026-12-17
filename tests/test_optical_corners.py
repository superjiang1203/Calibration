"""Regression coverage for the Galaxy ArUco black/white edge model."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import yaml

from python.scripts.marker_calibration import geometry, marker_io
from python.scripts.marker_calibration.optical_corners import optical_sigma, refine_grid, session_optics
from python.scripts.marker_calibration.validation import load_geometries


class OpticalCornerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = marker_io.load_config(marker_io.DEFAULT_CONFIG)
        cls.sensor = cls.config["sensor"]
        cls.optics = cls.sensor["marker_optics"]
        cls.family = "DICT_4X4_100"

    def test_clipped_projective_marker(self):
        # Render at five times the pixel density, blur before ADC saturation.
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
        source = cv2.aruco.generateImageMarker(dictionary, 54, 600).astype(np.float32) / 255
        corners = np.array([[36., 28.], [158., 42.], [145., 143.], [28., 132.]], np.float32)
        origin = np.array([[0., 0.], [600., 0.], [600., 600.], [0., 600.]], np.float32) - .5
        homography = cv2.getPerspectiveTransform(origin, (corners + .5) * 5 - .5)
        image = cv2.warpPerspective(source, homography, (1500, 1250), borderValue=1.)
        image = cv2.resize(cv2.GaussianBlur(image, (0, 0), 6.), (300, 250), interpolation=cv2.INTER_AREA)
        for white in (180, 500, 750):
            with self.subTest(white=white):
                gray = np.clip(20 + (white - 20) * image, 0, 255).astype(np.uint8)
                found, _ = marker_io.detect(gray, marker_io.create_detector(self.family), self.optics)
                self.assertIn(54, found)
                self.assertLess(np.linalg.norm(found[54] - corners, axis=1).max(), .2)

    def test_lightweight_preview_and_calibration_are_separate(self):
        from python.scripts.imu_calibration import preview
        from python.scripts.marker_calibration.live_tracking import LiveMarkerDetection
        from python.scripts.marker_calibration.marker_session import live_preview

        gray = np.full((600, 800), 255, np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
        gray[180:420, 280:520] = cv2.aruco.generateImageMarker(dictionary, 54, 240)
        detector = marker_io.create_detector(self.family, preview=True)
        self.assertEqual(detector.getDetectorParameters().cornerRefinementMethod, cv2.aruco.CORNER_REFINE_NONE)
        with patch.object(marker_io, 'refine_grid', wraps=refine_grid) as grid:
            image, ids, duplicates = live_preview(gray, detector, max_dimension=400)
            self.assertEqual(list(ids), [54])
            self.assertFalse(duplicates)
            direct = LiveMarkerDetection(self.family)
            direct.overlay(gray, image, None)
            self.assertEqual(direct.observations[0][0], 54)
            observed, _ = preview.detect(gray, detector, [54], maximum=400)
            np.testing.assert_allclose(observed[54].mean(0), [399.5, 299.5], atol=1.)
            grid.assert_not_called()
            found, _ = marker_io.detect(gray, marker_io.create_detector(self.family), self.optics)
            self.assertIn(54, found)
            grid.assert_called_once()

    def test_unresolved_grid_not_used_as_a_measurement(self):
        p = np.array([[10, 10], [100, 10], [100, 100], [10, 100]], float)
        gray = np.zeros((120, 120), np.uint8)
        self.assertIsNone(refine_grid(gray, 54, p, optical_sigma(self.optics)))
        rejected = []
        self.assertEqual(marker_io.refine_marker_corners(gray, {54: p}, self.optics, rejected), {})
        self.assertEqual(rejected, [54])
        self.assertIn(54, marker_io.refine_marker_corners(gray, {54: p}))

    def test_camera_and_legacy_guard(self):
        self.assertAlmostEqual(optical_sigma(self.optics), .76, places=2)
        self.assertEqual(session_optics(self.sensor, self.family), self.optics)
        self.assertIsNone(session_optics(self.sensor, self.family, geometry={}))
        self.assertIsNone(session_optics(self.sensor, "DICT_APRILTAG_36h11"))
        for sensor in ({"sensor_type": "vcamera"}, {"sensor_type": "galaxy",
                        "capture_metadata": {"features": {"binning_horizontal": 2}}}):
            self.assertIsNone(session_optics(self.sensor, self.family, {"sensors": [sensor]}))

    def test_joint_pose_before_removing_third_face(self):
        square = np.array([[-7., -7., 0.], [7., -7., 0.], [7., 7., 0.], [-7., 7., 0.]])
        points = {i: square @ cv2.Rodrigues(np.array([0., .7 * i, 0.]))[0].T
                  + [17. * i, 0., -6. * abs(i)] for i in (-1, 0, 1)}
        camera = dict(matrix=np.array([[4400., 0., 2240.], [0., 4400., 2240.], [0., 0., 1.]]),
                      distortion=np.zeros(5))
        r, t = np.array([.05, .15, .1]), np.array([5., 6., 540.])
        pose = geometry.matrix_pose(r, t)
        for shift, recover in ((.7, True), (8., False)):
            with self.subTest(shift=shift):
                pixels = {i: geometry.project(p, pose, camera) for i, p in points.items()}
                pixels[1][:, 0] += shift
                # Fix the inlier proposal so OpenCV versions exercise the same case.
                proposal = (True, r, t, np.arange(8).reshape(-1, 1))
                with patch.object(cv2, "solvePnPRansac", return_value=proposal), \
                        patch.object(cv2, "solvePnPGeneric", return_value=(0, (), (), None)):
                    fitted, rms = geometry.marker_pose_consensus(pixels, points, camera)
                self.assertEqual(max(rms.values()) < .5, recover)
                for i in points:
                    diff = geometry.project(points[i], fitted, camera) - pixels[i]
                    self.assertAlmostEqual(rms[i], np.sqrt(np.mean(np.sum(diff**2, axis=1))))

    def test_geometry_round_trip(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "geometry.yaml"
            points = {i: np.array([[0., 0., i], [1., 0., i], [1., 1., i], [0., 1., i]]) for i in [89, 90]}
            marker_io.save_geometry(path, points, 90, self.config, optimization_method="test", optics=self.optics)
            _, marker = load_geometries(path)
            self.assertEqual(marker["marker_optics"], self.optics)
            self.assertEqual(session_optics(self.sensor, self.family, geometry=marker), self.optics)
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            doc.pop("marker_optics")
            (path.parent / "legacy.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_geometries(path.parent)
