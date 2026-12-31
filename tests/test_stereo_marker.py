"""Stereo geometry, distorted pixels and rig frame conventions."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from python.scripts.marker_calibration import checkerboard as b
from python.scripts.marker_calibration.checkerboard_geometry import fit_board_geometry
from python.scripts.marker_calibration.geometry import project, transform, validate_held_markers
from python.scripts.marker_calibration.stereo_tracking import fit_pose, StereoTracking
from python.scripts.stereo_calibration.rig import FILES, StereoRig, pair_profile
from python.scripts.stereo_calibration.pairwise import _save_bundle
from python.scripts.sensor_capture.preview_frames import PairedFrames
from test_geometry_covariance import synthetic_problem


def rig_for_problem(problem, vertical=False):
    left = dict(matrix=problem.k, distortion=problem.d, image_size=[1920, 1080])
    right = dict(matrix=np.array([[2320., 0, 954], [0, 2300., 520], [0, 0, 1.]]),
                 distortion=np.array([-.1, .028, .0001, -.0003, .03]), image_size=[1920, 1080])
    return StereoRig([left, right], b.pose([.01, -.04, .001, *([1, -80] if vertical else [-80, 1]), .5]))


def observations(p, rig):
    poses, shapes, groups, cameras = p.unpack(p.x)
    geometry = {i: transform(poses[i], p.measured_shapes.get(i, p.shape_points)(s))
                for i, s in shapes.items()}
    for f, cam in zip(p.frames, cameras):
        pose = cam @ groups[0, "C"]
        right = rig.transform @ cam
        f.update(rig=rig, right_image="right/" + f["image"], right_board_inliers=f["board_inliers"].copy(),
                 right_board=project(p.board, right, rig.cameras[1]),
                 right_corners={i: project(pts, rig.transform @ pose, rig.cameras[1])
                                for i, pts in geometry.items()})
    return geometry, pose


def write_rig(root, rig):
    outputs = [(root / name, dict(camera_matrix=cam["matrix"], distortion_coefficients=cam["distortion"].reshape(1, -1),
                                  image_width=1920, image_height=1080))
               for name, cam in zip(FILES, rig.cameras)]
    _save_bundle(outputs + [(root / FILES[-1], dict(R=rig.transform[:3, :3],
                                                     T=rig.transform[:3, 3:], baseline_mm=float(np.linalg.norm(rig.transform[:3, 3])), Q=np.eye(4)))])


class StereoMarkerTest(unittest.TestCase):
    def test_tracking_binning_preserves_ray_and_original_calibration(self):
        rig = rig_for_problem(synthetic_problem())
        for cam in rig.cameras:
            cam["image_size"] = [4504, 4504]
        sensors = [dict(width=4504, height=4504) for _ in range(2)]
        preview, sources = rig.tracking_preview(sensors)
        self.assertEqual(sources[1]["preview_binning"], 2)
        self.assertEqual(sensors[1]["width"], 4504)
        for old, new in zip(rig.cameras, preview.cameras):
            self.assertEqual(new["image_size"], [2248, 2248])
            raw = old["matrix"] @ np.array([.05, -.1, 1.])
            small = new["matrix"] @ np.array([.05, -.1, 1.])
            np.testing.assert_allclose(small[:2] * 2 + .5, raw[:2])
        np.testing.assert_array_equal(preview.transform, rig.transform)
        self.assertIs(preview.tracking_preview(sources)[0], preview)

    def test_native_pixel_distance(self):
        cam = dict(matrix=np.diag([1000., 1200., 1.]), distortion=np.zeros(5))
        for axis in (0, 1):
            extr = np.eye(4)
            extr[axis, 3] = -80
            rig = StereoRig([cam, cam], extr)
            delta = np.array([[20., 3.]]) if axis == 0 else np.array([[3., 20.]])
            np.testing.assert_allclose(rig.epipolar_errors(delta, np.zeros_like(delta)), [3.])

    def test_direct_initialization_and_raw_pose(self):
        for vertical in (True, False):
            p = synthetic_problem()
            rig = rig_for_problem(p, vertical)
            geometry, expected = observations(p, rig)
            right = p.frames[-1]["right_corners"]
            left = {i: project(pts, expected, rig.cameras[0]) for i, pts in geometry.items()}
            self.assertLess(np.max(abs(rig.epipolar_errors(left[7], right[7]))), 1e-5)
            np.testing.assert_allclose(rig.triangulate(left[7], right[7]), transform(expected, geometry[7]), atol=1e-5)
            pose, used, rms = fit_pose(rig, geometry, left, right)
            np.testing.assert_allclose(pose, expected, atol=1e-6)
            self.assertLess(max(rms), 1e-6)
            self.assertEqual(set(used), {7, 9})
            self.assertIsNone(fit_pose(rig, geometry, left, {}))
            self.assertIsNone(fit_pose(rig, geometry, right, left))
            # The coarse match gate must not tighten with validation RMS.
            with patch.object(rig, "epipolar_errors", return_value=np.full(4, 2.0)):
                self.assertIsNotNone(fit_pose(rig, geometry, left, right, limit=0.5))
            with patch.object(rig, "epipolar_errors", return_value=np.full(4, 7.0)):
                self.assertIsNone(fit_pose(rig, geometry, left, right, limit=5.0))
            damaged = {**right, 9: right[9] + 5}
            rows, _ = validate_held_markers([dict(image="pair", rig=rig, corners=left, right_corners=damaged)],
                                             geometry, rig.cameras[0])
            self.assertEqual(rows[0]["support_ids"], [7])
            self.assertAlmostEqual(rows[0]["rmse_px"], 5., places=4)

    def test_fixed_rig_jacobian_and_fit(self):
        for measured in (False, True):
            p = synthetic_problem(measured)
            rig = rig_for_problem(p)
            geometry, _ = observations(p, rig)
            res, jac = p.evaluate(p.x)
            self.assertEqual(len(res), 4 * (len(p.board) + 8) * len(p.frames))
            self.assertEqual(sum(p.frame_sizes), len(res))
            for direction in np.random.default_rng(25).normal(size=(3, len(p.x))):
                step = direction * 1e-6
                derivative = (p.evaluate(p.x + step)[0] - p.evaluate(p.x - step)[0]) / 2e-6
                np.testing.assert_allclose(jac @ direction, derivative, atol=1e-5)
            if not measured:
                xyz, _, _, report = fit_board_geometry(
                    p.frames, [7, 9], dict(reference_marker_id=9, checkerboard=dict(square_size_mm=35.)),
                    p.board, rig.cameras[0], dict(max_nfev=100, max_board_pnp_rmse_px=.5,
                                                  min_view_angle_deg=3, max_observation_rmse_px=.5))
                self.assertTrue(report["passed"])
                np.testing.assert_allclose(xyz[7], geometry[7], atol=.1)

    def test_rig_roundtrip_and_preview(self):
        p = synthetic_problem()
        rig = rig_for_problem(p)
        geometry, pose = observations(p, rig)
        self.assertEqual([s["sensor_index"] for s in pair_profile()["sensors"]], [1, 2])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_rig(root, rig)
            loaded = StereoRig.load(root / FILES[-1])
            np.testing.assert_allclose(loaded.transform, rig.transform)
            path = root / "geometry.yaml"
            path.write_text(json.dumps(dict(marker_positions={i: a.tolist() for i, a in geometry.items()},
                                            instrument=dict(marker_dictionary="DICT_4X4_100"),
                                            tip_offset_source="fixed_sphere_center_multi_pose_pivot",
                                            tip_offset=[0, 0, -100])), encoding="utf-8")
            tracker = StereoTracking(path, loaded)
            image = np.zeros((1080, 1920), np.uint8)
            f = p.frames[-1]
            with patch.object(tracker.trackers[0], 'detect', return_value=list(f["corners"].items())), \
                 patch.object(tracker.trackers[1], 'detect', return_value=list(f["right_corners"].items())):
                tracker.process([image, image])
            self.assertIsNotNone(tracker.solution)
            self.assertLess(np.linalg.norm(tracker.solution[0][:3, 3] - pose[:3, 3]), .2)
            for index in range(2):
                self.assertEqual(tracker.draw(index, image, image[::2, ::2], 2).ndim, 3)
            with self.assertRaises(ValueError):
                tracker.process([image[::2], image])

    def test_pair_calibration_exports_consumable_rig(self):
        from python.scripts.stereo_calibration import pairwise
        from python.scripts.stereo_calibration.rig import LABELS

        p = synthetic_problem()
        rig = rig_for_problem(p)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_rig(root, rig)
            from python.scripts.session_storage import sensor_image_directories
            sensors = [dict(label=key, sensor_type='galaxy', stream='gray') for key in LABELS]
            dirs = sensor_image_directories(sensors)
            images, points, pairs = {}, {}, []
            for i, label in enumerate(LABELS):
                images[label] = []
                (root / dirs[label]).mkdir()
                sensors[i]["image_directory"] = dirs[label]
                for j, f in enumerate(p.frames):
                    path = f"{dirs[label]}/{j}.png"
                    images[label].append(path)
                    pose = rig.transform @ f["camera"] if i else f["camera"]
                    uv = project(p.board, pose, rig.cameras[i])
                    points[root / path] = pairwise.Observation(str(root / path), uv.astype(np.float32), (1920, 1080))
            for j in range(len(p.frames)):
                pairs.append(dict(images={key: images[key][j] for key in LABELS},
                                  split='train' if j < 12 else 'test',
                                  timestamp_basis='host_receive', capture_delta_ms=120.))
            meta = dict(schema_version=2, sensors=sensors, images=images, pairs=pairs, saved_views=pairs,
                        board=dict(pattern_cols=6, pattern_rows=5, square_size_mm=35),
                        capture_split="train", capture_mode="host_paired_galaxy")
            (root / "capture_metadata.json").write_text(json.dumps(meta), encoding="utf8")
            options = dict(use_known_intrinsics=True, max_pair_delta_ms=15, min_views=5,
                           fixed_intrinsics={key: str(root / FILES[i]) for i, key in enumerate(LABELS)})
            with patch.object(pairwise, "_detect_image", side_effect=lambda path, *_: (points[path], {"status": "detected"})):
                report = pairwise.calibrate_session(root, root / 'result', options, 'sensor_extrinsics')
            self.assertTrue(report['passed'])
            self.assertFalse(report['training_only'])
            calibrated = StereoRig.load(root / 'result')
            np.testing.assert_allclose(calibrated.transform, rig.transform, atol=1e-3)
            self.assertLess(report["pairs"][0]["epipolar_rms_px"], .001)

    def test_joint_board_reorders_right_and_rejects_motion(self):
        p = synthetic_problem()
        rig = rig_for_problem(p)
        observations(p, rig)
        f = p.frames[0]
        opts = dict(max_outlier_fraction=.2, max_board_pnp_rmse_px=.5)
        with patch.object(b, "detect_full_board", return_value=f["right_board"][::-1]):
            pose, pixels, _ = b.stereo_board_pose(p.board, (6, 5), f["board"], f["camera"], None, rig, opts)
        np.testing.assert_allclose(pixels, f["right_board"])
        self.assertLess(np.linalg.norm(pose[:3, 3] - f["camera"][:3, 3]), .2)
        with patch.object(b, "detect_full_board", return_value=f["right_board"] + 4):
            with self.assertRaisesRegex(ValueError, "双目棋盘不一致"):
                b.stereo_board_pose(p.board, (6, 5), f["board"], f["camera"], None, rig, opts)

    def test_pair_capture_and_offline_detection(self):
        from python.scripts.marker_calibration.marker_io import detect_session, select_capture_camera
        from python.scripts.marker_calibration.marker_session import _capture_session
        from python.scripts.sensor_capture.preview import CaptureView
        from python.scripts.stereo_calibration.rig import LABELS

        rig = rig_for_problem(synthetic_problem())
        config = dict(marker=dict(ids=[7, 9], dictionary="DICT_4X4_100"),
                      validation_ids={9: [7, 9]}, geometry_files={}, capture_type="marker_validation")
        imgs = {}
        for i, key in enumerate(LABELS):
            img = np.full((1080, 1920), 255, np.uint8)
            for mid, x in [(9, 800), (7, 1100)]:
                x -= 200*i
                img[410:530, x:x+120] = cv2.aruco.generateImageMarker(
                    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100), mid, 120)
            imgs[key] = img
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_rig(root, rig)
            select_capture_camera(config, "galaxy_pair", root)
            session = root / "session"
            view = CaptureView()
            view.web = True
            def prepare(adapters, groups):
                for group in groups.values():
                    adapter = MagicMock()
                    adapter.metadata.return_value = {}
                    adapters.append((adapter, group))
                return True

            view.prepare_sources = prepare
            view.key = MagicMock(side_effect=[32, 27])
            with patch.object(PairedFrames, "__init__", return_value=None), \
                 patch.object(PairedFrames, "fps", {}, create=True), \
                 patch.object(PairedFrames, "close"), \
                 patch.object(PairedFrames, "read", return_value=(imgs, dict(zip(LABELS, (11000, 131000))), 120)):
                count = _capture_session(config, session, rig.cameras[0], False, view)
            self.assertEqual(count, 1, view.logs)
            views, ids, dropped, _ = detect_session(session, config, rig.cameras[0])
            self.assertFalse(dropped)
            self.assertEqual(set(views[0]["right_corners"]), set(ids))
            self.assertEqual(set(views[0]["corners"]), set(ids))
            path = session / "capture_metadata.json"
            meta = json.loads(path.read_text(encoding="utf8"))
            meta["saved_views"][0]["right_host_timestamp_us"] += 50000
            path.write_text(json.dumps(meta), encoding="utf8")
            self.assertFalse(detect_session(session, config, rig.cameras[0])[2])

    def test_live_preview_blocks_unpaired_frames_and_saves_nothing(self):
        from python.scripts.sensor_intrinsics.checkerboard_session import _capture_session
        from python.scripts.sensor_capture.preview import CaptureView
        from python.scripts.stereo_calibration.rig import LABELS

        config = pair_profile()
        tracking = MagicMock()
        tracking.ekf = None
        tracking.draw.side_effect = lambda index, image, preview, delta: preview
        config.update(board=None, mode="camera_preview", live_tracking=tracking)
        view = CaptureView()
        view.web = True
        view.key = MagicMock(side_effect=[32, -1, 27])
        def open_pair(adapters, groups):
            adapters.extend((MagicMock(), group) for group in groups.values())
            return True
        view.prepare_sources = open_pair
        images = {name: np.zeros((240, 320), np.uint8) for name in LABELS}
        with tempfile.TemporaryDirectory() as tmp, patch(
                "python.scripts.sensor_capture.preview_frames.PairedFrames") as readers:
            reader = readers.return_value
            reader.fps = dict.fromkeys(LABELS, None)
            reader.read.side_effect = [({LABELS[0]: images[LABELS[0]]}, {LABELS[0]: 1000}, None),
                                       (images, dict(zip(LABELS, (2000, 62000))), 60),
                                       (images, dict(zip(LABELS, (75000, 76000))), 1)]
            session = Path(tmp) / "preview"
            _capture_session(config, session, view)
            self.assertEqual(tracking.process.call_count, 2)
            self.assertTrue(view.pair_ready)
            self.assertFalse(session.exists())

    def test_pair_accepts_skew_without_reuse(self):
        with patch('python.scripts.sensor_capture.preview_frames.PreviewFrames') as stream:
            frames = PairedFrames([(i, [dict(label=i)]) for i in ("left", "right")], 1000)
            stream.return_value.take.side_effect = [(1, 1, 1., 30), (1, 2, 1.03, 30),
                                                    (2, 3, 1.033, 30), None, None, (2, 4, 1.2, 30)]
            images, _, delta = frames.read()
            self.assertEqual(images, dict(left=1, right=2))
            self.assertGreater(delta, 15)
            self.assertEqual(frames.read()[0], dict(left=3))
            self.assertEqual(frames.read()[0], dict(left=3, right=4))
            self.assertFalse(frames.pending)
            frames.close()
