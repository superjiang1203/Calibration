import io
import os
import unittest
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from python.scripts.sensor_capture.preview import CaptureView
from python.scripts.workflow.daily_log import DailyLog


class DailyLogTest(unittest.TestCase):
    def test_append_across_launches_and_rollover(self):
        with TemporaryDirectory() as root, patch("python.scripts.workflow.daily_log.datetime") as clock:
            folder = Path(root) / "logs"
            clock.now.return_value = datetime(2026, 12, 31, 23, 59, 58)
            DailyLog(folder).write("studio", "启动")
            second = DailyLog(folder)
            second.write("pivot", "竖轴定位 password=hidden")
            clock.now.return_value = datetime(2027, 1, 1)
            second.write("marker", "标定")
            previous = (folder / "2026-12-31.log").read_text(encoding="utf-8")
            self.assertEqual(len(previous.splitlines()), 2)
            self.assertIn("启动", previous)
            self.assertIn("竖轴定位", previous)
            self.assertNotIn("hidden", previous)
            self.assertIn("标定", (folder / "2027-01-01.log").read_text(encoding="utf-8"))

    def test_log_failure_does_not_stop_capture(self):
        with TemporaryDirectory() as root, redirect_stderr(io.StringIO()) as errors:
            blocked = Path(root) / "file"
            blocked.touch()
            log = DailyLog(blocked)
            log.write("studio", "one")
            log.write("studio", "two")
            self.assertEqual(len(errors.getvalue().splitlines()), 1)

    def test_preview_reports_windows_and_final_partial_interval(self):
        with patch.dict(os.environ, CALIBRATION_CAPTURE_WEB="1"):
            view = CaptureView()
        with patch("time.monotonic", side_effect=[1., 6., 7.]), redirect_stdout(io.StringIO()) as out:
            view.browser_rate = (5., "24")
            view.record_frame(.9, .92, .95)
            self.assertFalse(out.getvalue())
            view.record_frame(5.9, 5.92, 5.95)
            view.record_frame(6.9, 6.92, 6.95)
            view.report_rates()
            view.report_rates()
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("browser_fps=24", lines[0])
        self.assertIn("max_gap_ms=5000.0", lines[0])
        self.assertIn("frames=1", lines[1])
