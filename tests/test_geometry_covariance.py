"""Regression tests for BA uncertainty in the exported navigation-stick frame."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from python.scripts.marker_calibration import checkerboard as b
from python.scripts.marker_calibration.cli import solve_targets
from python.scripts.marker_calibration.geometry_covariance import (
    estimate_corner_covariance, load_corner_covariance,
)
from python.scripts.marker_calibration.planar import MeasuredQuadrilateral, PlanarJointProblem


def synthetic_problem(measured=False):
    rng = np.random.default_rng(4)
    board = b.object_board((6, 5), 35.)
    k = np.array([[2400., 0, 960], [0, 2400., 540], [0, 0, 1.]])
    d = np.zeros(5)
    poses = {9: np.eye(4), 7: b.pose([.1, .7, .25, 20, 1, 8])}
    models = {i: MeasuredQuadrilateral(15., 15.1, 15.2, 14.9) for i in poses} if measured else {}
    shapes = {i: np.array([models[i].initial if measured else np.log(15.)]) for i in poses}
    groups = {(0, "C"): b.pose([.05, -.1, .25, 40, 70, -45])}
    frames = []
    for i in range(14):
        cam = b.pose(np.r_[rng.normal(0, .15, 3), rng.uniform(-150, 10, 2), 600.])
        corners = {}
        for mid, pose in poses.items():
            points = models[mid](shapes[mid]) if measured else b.square(15.)
            pix = b.project(points, cam @ groups[0, "C"] @ pose, k, d)
            corners[mid] = pix + rng.normal(0, .04, pix.shape)
        pixels = b.project(board, cam, k, d)
        frames.append(dict(image=f"{i}.png", group=0, camera=cam, markers=corners, corners=corners,
                           board=pixels + rng.normal(0, .02, pixels.shape),
                           board_inliers=np.ones(len(board), bool)))
    return PlanarJointProblem(frames, {"C": [7, 9]}, {"C": 9}, poses, shapes, groups, board, k, d,
                              True, equal_edges=not measured, measured_shapes=models)


class GeometryCovarianceTest(unittest.TestCase):
    def test_corner_derivative_including_reference_shape(self):
        for measured in (False, True):
            problem = synthetic_problem(measured)
            jac = problem.corner_jacobian()

            def corners(x):
                poses, shapes, _, _ = problem.unpack(x)
                return np.concatenate([
                    b.transform(poses[mid], problem.measured_shapes.get(mid, problem.shape_points)(shapes[mid]))
                    for mid in sorted(shapes)
                ]).ravel()

            for index in range(jac.shape[1]):
                step = np.zeros_like(problem.x)
                step[index] = 1e-6
                numeric = (corners(problem.x + step) - corners(problem.x - step)) / (2e-6)
                np.testing.assert_allclose(jac[:, index], numeric, atol=1e-7)

    def test_schur_matches_dense_sandwich(self):
        problem = synthetic_problem()
        covariance = estimate_corner_covariance(problem)
        residual, jac = problem.evaluate(problem.x)
        jac = jac.toarray()
        weight = 1 / np.sqrt(1 + (residual / problem.soft_l1_scale_px) ** 2)
        h = jac.T @ ((weight**3)[:, None] * jac)
        groups = np.split(jac * (weight * residual)[:, None], np.cumsum(problem.frame_sizes)[:-1])
        scores = np.array([block.sum(axis=0) for block in groups])
        corner_jac = problem.corner_jacobian()
        influence = np.linalg.solve(h, scores.T)[:corner_jac.shape[1]]
        factors = corner_jac @ influence
        expected = factors @ factors.T * len(groups) / (len(groups) - 1)
        np.testing.assert_allclose(covariance, expected, rtol=1e-7, atol=1e-12)
        self.assertGreater(np.linalg.norm(covariance[:12, 12:]), 0)
        np.testing.assert_allclose(covariance[12:].reshape(4, 3, -1).mean(axis=0), 0, atol=1e-12)

    def test_unobserved_marker_does_not_get_zero_uncertainty(self):
        problem = synthetic_problem()
        for frame in problem.frames:
            del frame["markers"][7]
        with self.assertRaisesRegex(ValueError, "Unobservable"):
            estimate_corner_covariance(problem)

    def test_geometry_export_binds_covariance_to_exact_corners(self):
        p = synthetic_problem()
        config = dict(marker=dict(ids=[9, 7], reference_marker_id=9, length_source="checkerboard",
                                  checkerboard=dict(square_size_mm=35.)),
                      calibration=dict(max_nfev=100, max_board_pnp_rmse_px=.5,
                                       min_view_angle_deg=3, max_observation_rmse_px=.5),
                      output=dict(filename="tool.yaml", instrument={}, tip_offset=[0., 0., 0.]))
        with tempfile.TemporaryDirectory() as tmp, patch(
            "python.scripts.marker_calibration.checkerboard_geometry.prepare_board_views",
            return_value=(p.board, p.frames, []),
        ):
            root = Path(tmp)
            path = root / "tool.yaml"
            self.assertIsNone(load_corner_covariance(path, p.geometry0))
            self.assertEqual(solve_targets(root, None, config, dict(matrix=p.k, distortion=p.d),
                                           None, root, [], [], []), 0)
            geometry = yaml.safe_load(path.read_text(encoding="utf-8"))["marker_positions"]
            cov = load_corner_covariance(path, geometry)
            self.assertIsNotNone(cov)
            self.assertEqual(cov.shape, (24, 24))
            geometry[7][0][0] += .001
            self.assertIsNone(load_corner_covariance(path, geometry))
            path.with_suffix(".covariance.npz").write_bytes(b"truncated")
            self.assertIsNone(load_corner_covariance(path, geometry))
