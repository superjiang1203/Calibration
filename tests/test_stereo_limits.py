from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from python.scripts.stereo_calibration import pairwise
from python.scripts.workflow.config import load_config


class StereoLimitsTest(unittest.TestCase):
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
