import unittest
from unittest.mock import patch

import cv2
import numpy as np

from python.scripts.marker_calibration.corner_measurement import CornerMeasurement, refine_observations
from python.scripts.marker_calibration.live_tracking import LiveMarkerDetection


class CornerMeasurementTest(unittest.TestCase):
    def test_subpixel_motion_and_failed_refinement(self):
        image = np.full((200, 200), 255, np.uint8)
        image[40:160, 40:160] = 0
        image = cv2.GaussianBlur(image, (7, 7), 1.2)
        seed = np.array([[40, 40], [159, 40], [159, 159], [40, 159]], np.float32)
        m = CornerMeasurement()
        m.start()
        for i, dx in enumerate((0, .25)):
            shifted = cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, 0]]), (200, 200))
            m.record(m.started + i, refine_observations(shifted, [(7, seed)]))
        m.record(m.started + 2, refine_observations(np.zeros_like(image), [(7, seed)]))
        m.record(m.started + 10, [])
        for row in m.rows:
            self.assertEqual(row[2:5], [2, 3, 3])
            self.assertAlmostEqual(row[7], .25, delta=.08)

    def test_displacement_and_gaps(self):
        m = CornerMeasurement()
        m.start()
        t = m.started
        p = np.zeros((4, 2))
        m.record(t, [(7, p), (8, p)])
        p[0] = [3, 4]
        m.record(t + 1, [(7, p)])
        m.record(t + 2, [(7, p), (7, p)])
        m.record(t + 3, [(8, p)])
        m.record(t + 10, [(7, p)])
        self.assertEqual(m.rows[0], [7, 0, 2, 3, 4, 50, 2.5, 5, 2.5])
        self.assertEqual(m.rows[1][-3:], [0, 0, 0])
        self.assertEqual(m.rows[4][-3:], [2.5, None, 2.5])
        self.assertEqual(m.samples[0][3:5], [0, 0])
        self.assertTrue(m.start())
        self.assertFalse(m.samples or m.rows)
        m.record(m.started, [(7, p)])
        m.record(m.started + 10, [])
        self.assertEqual(m.rows[0][-3:], [None] * 3)

    def test_direct_detection_without_camera_or_pose(self):
        for name in ('DICT_4X4_100', 'DICT_APRILTAG_36h11'):
            dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
            image = np.pad(cv2.aruco.generateImageMarker(dictionary, 7, 240), 180,
                           constant_values=255)
            detector = LiveMarkerDetection(name)
            m = CornerMeasurement()
            m.start()
            with patch.object(cv2, 'solvePnP', side_effect=AssertionError):
                for i in range(2):
                    detector.overlay(image, image, None)
                    m.record(m.started + i, detector.observations)
                m.record(m.started + 10, [])
            self.assertEqual(len(m.rows), 4)
            self.assertEqual(m.rows[0], [7, 0, 2, 2, 2, 100, 0, 0, 0])
