import json
import io
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from python.scripts.stereo_calibration import pairwise
from python.scripts.workflow.config import load_config


class StereoLimitsTest(unittest.TestCase):
    def test_training_only_export_and_preset_roundtrip(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            config = load_config()
            k = np.array([[4400., 0, 2252], [0, 4400., 2252], [0, 0, 1]])
            obj = pairwise.create_object_points((11, 8), 35.)
            sensors, images, points = [], {}, {}
            for side, item in enumerate(config['sensors']):
                label = item['label']
                (root / label).mkdir()
                model = dict(camera_matrix=k.tolist(), distortion_coefficients=[0.] * 5, image_size=[4504, 4504])
                sensors.append(dict(label=label, image_directory=label, sensor_type=item['sensor_type'],
                                    stream=item['stream'], capture_metadata=dict(sdk_intrinsics=model)))
                images[label] = []
                for i in range(6):
                    name = f'{label}/{i}.png'
                    images[label].append(name)
                    rot = np.array([.07*i, .12-.08*i, .1*i])
                    t = np.array([-200.+30*i+side*60, -110., 750.+45*i])
                    pts = cv2.projectPoints(obj, rot, t, k, None)[0].reshape(-1, 2)
                    points[root / name] = pairwise.Observation(str(root / name), pts, (4504, 4504))
            pairs = [dict(images={l: paths[i] for l, paths in images.items()}, split='train') for i in range(6)]
            meta = dict(schema_version=2, sensors=sensors, images=images, board=dict(pattern_cols=11,
                        pattern_rows=8, square_size_mm=35), pairs=pairs, capture_split='train',
                        saved_views=pairs, capture_mode='static_board_sequential_reads')
            (root / 'capture_metadata.json').write_text(json.dumps(meta), encoding='utf8')
            def detect(path, *_):
                return points[path], {'status': 'detected'}
            with patch.object(pairwise, '_detect_image', detect):
                result = pairwise.calibrate_session(root, root / 'result', {'min_views': 3}, 'sensor_extrinsics')
            self.assertTrue(result['training_only'])
            self.assertTrue(result['passed'], result['pairs'])
            self.assertEqual(len(result['output_files']), 3)
            self.assertLess(result['pairs'][0]['training_reprojection']['max_rmse_px'], .01)
            pairs[-1]['split'] = 'test'
            (root / 'capture_metadata.json').write_text(json.dumps(meta), encoding='utf8')
            def missing_test(path, *args):
                if path.name == '5.png':
                    return None, {'status': 'complete_checkerboard_not_found'}
                return detect(path, *args)
            with patch.object(pairwise, '_detect_image', missing_test):
                invalid = pairwise.calibrate_session(root, root / 'invalid', {'min_views': 3}, 'sensor_extrinsics')
            self.assertFalse(invalid['training_only'])
            self.assertFalse(invalid['passed'])
            self.assertFalse(invalid['output_files'])
            preset = root / 'pair.json'
            preset.write_text(json.dumps(dict(schema_version=2, mode='sensor_extrinsics', board=meta['board'],
                sensors=[dict(label=x['label'], sensor_config=x['sensor_config']) for x in config['sensors']])), encoding='utf8')
            yaml = root / 'result/sensor_galaxy_gray_intrinsics.yml'
            load_config(preset, stereo_galaxy=str(yaml))
            self.assertEqual(load_config(preset)['calibration']['fixed_intrinsics']['galaxy_gray'], str(yaml))
            before = preset.read_bytes()
            with self.assertRaises(ValueError):
                load_config(preset, stereo_galaxy=str(root / 'missing.yml'))
            self.assertEqual(before, preset.read_bytes())
            load_config(preset, stereo_galaxy='auto')
            self.assertFalse(load_config(preset)['calibration']['use_known_intrinsics'])

    def test_studio_and_legacy_options(self):
        legacy = dict(max_view_rmse_px=1, max_validation_rmse_px=2,
                      max_outlier_fraction=.2, reject_outliers=False)
        for opts in (load_config()['calibration'], pairwise._options(legacy)):
            self.assertNotIn('max_outlier_fraction', opts)
            self.assertTrue(opts['reject_outliers'])
            self.assertEqual(opts['max_view_rmse_px'], .5)
            limit = opts['max_validation_rmse_px']
            self.assertEqual(limit, 1)
            for value, expected in ((None, False), (.9999, True), (1, False), (1.1, False)):
                self.assertEqual(pairwise._validation_passes({'max_rmse_px': value}, limit), expected)

    def test_reject_above_twenty_percent_and_exact_boundary(self):
        views = [SimpleNamespace(path=Path(f'{i}.png'), error=e)
                 for i, e in enumerate([.4999, .1, .2, .5, .7, 1.2])]
        opts = pairwise._options({'min_views': 3})
        report = {'rejected_training_views': []}

        def fit(retained, *args):
            return SimpleNamespace(rms=.2, per_view_errors=[v.error for v in retained])

        with patch.object(pairwise, '_fixed_fit', fit):
            kept, _ = pairwise._fit_intrinsics_with_rejection(
                views, None, None, opts, report, Path('.'), 'camera', fixed={})
            self.assertEqual(kept, views[:3])
            self.assertEqual(len(report['rejected_training_views']), 3)
            with self.assertRaisesRegex(ValueError, '补拍'):
                pairwise._fit_intrinsics_with_rejection(
                    views[1:4], None, None, opts, {'rejected_training_views': []},
                    Path('.'), 'camera', fixed={})
