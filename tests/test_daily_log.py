import io
import os
import sys
from types import SimpleNamespace
import unittest
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from python.scripts.sensor_capture.preview import CaptureView
from python.scripts.workflow.daily_log import DailyLog, run_cli
from python.scripts.workflow.studio import Studio


class DailyLogTest(unittest.TestCase):
    def test_studio_logs_worker_without_launch_noise_or_console_truncation(self):
        with TemporaryDirectory() as root, patch("python.scripts.workflow.studio.PROJECT_ROOT", Path(root)):
            studio = Studio(SimpleNamespace(ssh=None), {})
            folder = Path(root) / "logs"
            self.assertFalse(folder.exists())
            studio.mode = "stereo"
            studio.task_log = studio.daily
            output = "  首行\n" + "训练图\n" * 120 + "PERF preview\n验证不通过\n"
            with redirect_stdout(io.StringIO()):
                studio.monitor(SimpleNamespace(stdout=io.StringIO(output), wait=lambda: 1, pid=123))
            text = next(folder.glob("*.log")).read_text(encoding="utf-8")
            self.assertIn("  首行", text)
            self.assertEqual(text.count("训练图"), 120)
            self.assertIn("验证不通过", text)
            self.assertIn("code=1", text)
            self.assertNotIn("PERF", text)
            self.assertIn("PERF", next((folder / "diagnostics").glob("*.log")).read_text(encoding="utf-8"))

    def test_stereo_releases_capture_and_streams_before_exit(self):
        with TemporaryDirectory() as root, redirect_stdout(io.StringIO()) as console:
            studio = Studio(SimpleNamespace(ssh=None), {})
            studio.mode = "stereo"
            studio.task_log = DailyLog(Path(root))
            output = "CALIBRATION_CAPTURE_PORT=5000\nCALIBRATION_CHECKERBOARD_PHASE=solve\n[1/70] 检测中\n"

            def wait():
                state = studio.snapshot()
                self.assertTrue(state["running"])
                self.assertIsNone(state["url"])
                self.assertEqual(state["phase"], "solve")
                self.assertEqual(state["logs"], ["[1/70] 检测中"])
                self.assertEqual(console.getvalue(), "[1/70] 检测中\n")
                return 0

            studio.process = SimpleNamespace(stdout=io.StringIO(output), wait=wait, pid=123)
            studio.monitor(studio.process)

    def test_cli_tees_both_streams_once(self):
        def command():
            print("验证", 0.123)
            print("失败", file=sys.stderr, end="")
            return 1

        with TemporaryDirectory() as root, patch.dict(os.environ, {}, clear=True), \
                patch.object(sys, "argv", ["calibrate.py", "verify"]), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(run_cli(command, Path(root)), 1)
            self.assertEqual(out.getvalue(), "验证 0.123\n")
            self.assertEqual(err.getvalue(), "失败")
            os.environ["CALIBRATION_EMBEDDED"] = "1"
            run_cli(command, Path(root))
            text = next(Path(root).glob("*.log")).read_text(encoding="utf-8")
            self.assertEqual(text.count("验证 0.123"), 1)
            self.assertEqual(text.count("失败"), 1)
            self.assertIn("code=1", text)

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
