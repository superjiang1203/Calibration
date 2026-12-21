import unittest
from unittest.mock import patch

import cv2
import numpy as np

from python.scripts.marker_calibration import pivot, pivot_uncertainty as pu


class PivotUncertaintyTest(unittest.TestCase):
    def setUp(self):
        self.camera = dict(matrix=np.array([[4400., 0., 2200.], [0., 4400., 2200.], [0., 0., 1.]]),
                           distortion=np.array([.05, -.1, .001, .002, 0.]))
        square = np.array([[-7., 7., 0.], [7., 7., 0.], [7., -7., 0.], [-7., -7., 0.]])
        self.geo = {90: square, 82: square[:, [0, 2, 1]] + [0., 10., -22.], 83: square + 15}
        self.r = cv2.Rodrigues(np.array([.8, -.4, .1]))[0]
        self.t = np.array([15., 50., 550.])

    def project(self, r, t):
        return {i: cv2.projectPoints(self.geo[i], cv2.Rodrigues(r)[0], t,
                                     self.camera["matrix"], self.camera["distortion"])[0].reshape(-1, 2)
                for i in (90, 82)}

    def test_pose_map_uses_right_increments_distortion_and_lm_inliers(self):
        idx = np.array([2, 3, 6, 0, 1, 4, 7])
        pixels = self.project(self.r, self.t)
        pixels[90][1] += 50  # corner 5 is not an LM inlier
        cov, sens, rss, dof = pu.pose_model(self.r, self.t, pixels, idx, self.camera, self.geo, shared=True)
        self.assertEqual(dof, 8)
        self.assertLess(rss, 1e-18)
        np.testing.assert_allclose(sens[:, 12:24], 0)  # unseen ID 83
        np.testing.assert_allclose(sens[:, 27:30], 0)  # excluded ID 90 corner

        def sample(delta):
            r = self.r @ cv2.Rodrigues(delta[:3])[0]
            u = self.project(r, self.t + delta[3:])
            return np.concatenate([u[82], u[90]])[idx].ravel()

        h = 1e-5
        jac = np.column_stack([(sample(d) - sample(-d)) / (2*h) for d in np.eye(6) * h])
        np.testing.assert_allclose(cov, np.linalg.inv(jac.T @ jac), rtol=1e-5, atol=1e-9)
        # Translating all local corners by v is absorbed by a camera translation -R v.
        common_shift = sens.reshape(6, -1, 3).sum(axis=1)
        np.testing.assert_allclose(common_shift, np.vstack((np.zeros((3, 3)), -self.r)), atol=1e-10)

    def test_shared_geometry_matches_dense_gls(self):
        rng = np.random.default_rng(31)
        design = rng.normal(size=(12, 3, 7))
        blocks = np.stack([np.diag(row) for row in rng.uniform(.1, 1., (12, 3))])
        factors = rng.normal(size=(12, 3, 8))
        flat = factors.reshape(36, -1)
        full = flat @ flat.T + np.diag(blocks.diagonal(axis1=1, axis2=2).ravel())
        data = np.linalg.solve(np.linalg.cholesky(full), design.reshape(-1, 7))
        expected = np.linalg.lstsq(data[:, :6], data[:, 6], rcond=None)[0]
        np.testing.assert_allclose(pu.generalized_fit(blocks, design, factors), expected, atol=1e-11)

    def test_weighting_learns_from_training_without_discarding_frames(self):
        rng = np.random.default_rng(42)
        r = np.stack([cv2.Rodrigues(v)[0] for v in rng.normal(size=(75, 3))])
        tip = np.array([0., 1., -175.])
        noise = np.full((len(r), 3), .012)
        noise[np.arange(len(r)), np.arange(len(r)) % 3] = .32
        t = self.t - r @ tip + rng.normal(size=noise.shape) * noise
        models = [(np.diag([1e-12]*3 + list(v**2)), None, 10., 10) for v in noise]
        p, c, _ = pivot.solve_pivot(r, t, .5)
        x, info = pu.select_fit(r, t, models, None, np.r_[p, c], pivot.solve_pivot, .5)
        self.assertEqual(info["method"], "directional")
        self.assertLess(np.linalg.norm(x[:3] - tip), np.linalg.norm(p - tip))

    def test_missing_noise_retains_original_estimate(self):
        rng = np.random.default_rng(21)
        r = np.stack([cv2.Rodrigues(v)[0] for v in rng.normal(size=(20, 3))])
        t = self.t - r @ np.array([0., 1., -175.])
        models = [(np.eye(6), None, 0., 10)] * len(r)
        p, c, _ = pivot.solve_pivot(r, t, .5)
        base = np.r_[p, c]
        x, info = pu.select_fit(r, t, models, None, base, pivot.solve_pivot, .5)
        self.assertEqual(info["method"], "baseline")
        np.testing.assert_array_equal(x, base)

    def test_one_bad_block_cannot_choose_weights_for_all_frames(self):
        # A predictor that only fits the last (large-error) block improves
        # overall squared error but degrades the other four blocks.
        r = np.tile(np.eye(3), (20, 1, 1))
        t = np.zeros((20, 3))
        t[-4:, 0] = .6
        base = np.zeros(6)
        biased = np.array([0., 0., 0., .1, 0., 0.])

        def solve(*args):
            return base[:3], base[3:], np.ones(3)

        with patch.object(pu, "weighted_fit", return_value=biased):
            x, info = pu.select_fit(r, t, [None]*20, None, base, solve, .5)
        self.assertEqual(info["better_blocks"]["frame"], 1)
        self.assertLess(info["training_cv_rms_mm"]["frame"], info["training_cv_rms_mm"]["baseline"])
        np.testing.assert_array_equal(x, base)
