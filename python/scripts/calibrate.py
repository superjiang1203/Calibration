#!/usr/bin/env python3
"""Run sensor calibration using the selected workflow JSON."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

sys.dont_write_bytecode = True

if __package__:
    from .workflow.cli import main
else:
    from python.scripts.workflow.cli import main


if __name__ == "__main__":
    from python.scripts.session_storage import PROJECT_ROOT
    from python.scripts.workflow.daily_log import run_cli

    raise SystemExit(run_cli(main, PROJECT_ROOT / "logs"))
