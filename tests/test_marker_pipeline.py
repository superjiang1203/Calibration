import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from python.scripts.marker_calibration import marker_session as ms


class Camera:
    index = 0

    def read(self, timeout_ms):
        time.sleep(0.005)
        self.index += 1
        return np.full((240, 320), self.index % 256, np.uint8)

    def metadata(self):
        return {'features': {'gain_db': 15}}

    def close(self):
        pass


class MarkerPipelineTest(unittest.TestCase):
    def test_preview_continues_while_saving_selected_frame_and_exit_drains(self):
        view = ms.CaptureView()
        view.web = True
        view.prepare = lambda adapters, opener: adapters.append((Camera(), [])) or True
        config = dict(sensor=dict(sensor_type='galaxy', stream='gray'),
                      marker=dict(dictionary='DICT_4X4_100', ids=[89, 90]),
                      capture_type='marker_pivot', camera_parameters=Path(__file__),
                      _config_path='test', pivot_imu_capture=lambda stamp: {'stamp': stamp})
        release = threading.Event()
        displayed = []
        write = ms.write_image

        def slow_write(path, image):
            self.assertTrue(release.wait(3))
            self.assertTrue(np.all(image == displayed[0]))
            write(path, image)

        def preview(image, *args, **kwargs):
            displayed.append(int(image[0, 0]))
            return np.zeros((240, 320, 3), np.uint8), {89: None, 90: None}, []

        def key():
            if len(displayed) == 1:
                view.save.set()
            if len(displayed) == 4:
                self.assertTrue(view.saving)
                release.set()
                return 27
            return original_key()

        original_key = view.key
        view.key = key
        with tempfile.TemporaryDirectory() as tmp, patch.object(ms, 'live_preview', preview), \
                patch.object(ms, 'write_image', slow_write), patch.object(ms, 'detect_gray') as decode:
            session = Path(tmp) / 'session'
            count = ms._capture_session(config, session, {'image_size': [320, 240]}, False, view)
            self.assertEqual(count, 1)
            decode.assert_not_called()
            record, = json.loads((session / 'capture_metadata.json').read_text(encoding='utf-8'))['saved_views']
            self.assertEqual(record['imu_tilt']['stamp'], record['frame_host_timestamp_us'])
            self.assertEqual(record['ids_source'], 'preview')
            self.assertTrue((session / record['image']).is_file())
            self.assertFalse(view.saving)
