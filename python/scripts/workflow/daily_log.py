"""Append task console output to the launch host's local calendar day."""

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import traceback
import os
import re
import sys
from threading import Lock


class DailyLog:
    def __init__(self, directory):
        self.directory = directory
        self.lock = Lock()
        self.failed = False

    def write(self, source, message):
        with self.lock:
            now = datetime.now().astimezone()
            path = self.directory / f"{now:%Y-%m-%d}.log"
            text = str(message).replace("\r", " ").replace("\n", " ")
            text = re.sub(r"(?i)\b(password|token|secret)(\s*[:=]\s*|\s+)\S+", r"\1=***", text)
            line = f"{now.isoformat(timespec='milliseconds')} [{os.getpid()}] [{source}] {text}\n"
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8", errors="backslashreplace") as stream:
                    stream.write(line)
                self.failed = False
            except OSError as error:
                if not self.failed:
                    print(f"日志写入失败 {path}: {error}", file=sys.__stderr__ if isinstance(sys.stderr, _Tee) else sys.stderr)
                self.failed = True


class _Tee:
    def __init__(self, stream, log, source):
        self.stream = stream
        self.log = log
        self.source = source
        self.pending = ""

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, text):
        written = self.stream.write(text)
        *lines, self.pending = (self.pending + text).split("\n")
        for line in lines:
            self.log.write(self.source, line.rstrip("\r"))
        return written

    def flush(self):
        self.stream.flush()
        if self.pending:
            self.log.write(self.source, self.pending)
            self.pending = ""


def run_cli(main, directory):
    # Studio already collects the worker pipe. SSH wrappers relay it to the launcher.
    args = sys.argv[1:]
    if (args[:1] in (["studio"], ["inspect-vcamera"]) or "-h" in args or "--help" in args
            or os.environ.get("CALIBRATION_EMBEDDED") == "1"
            or "CALIBRATION_PROJECT_ROOT" in os.environ and "CALIBRATION_EMBEDDED" in os.environ):
        return main()
    log = DailyLog(directory)
    source = "cli"
    log.write(source, "=== 开始 calibrate.py " + " ".join(args) + " ===")
    out, err = _Tee(sys.stdout, log, source), _Tee(sys.stderr, log, source)
    code = 1
    try:
        with redirect_stdout(out), redirect_stderr(err):
            code = main()
            return code
    except SystemExit as exc:
        code = exc.code
        raise
    except BaseException:
        for line in traceback.format_exc().splitlines():
            log.write(source, line)
        raise
    finally:
        out.flush()
        err.flush()
        log.write(source, f"=== 结束 code={code} ===")
