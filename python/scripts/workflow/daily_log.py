"""Append Studio and worker events to the launch host's local calendar day."""

from datetime import datetime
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
                    print(f"日志写入失败 {path}: {error}", file=sys.stderr)
                self.failed = True
