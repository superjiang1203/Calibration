"""Naming and compatibility for IMU installation reports."""

from datetime import datetime, timedelta, timezone
import re

REPORT_NAME = "IMU_rotation.json"
LEGACY_REPORT_NAME = "imu_mount_report.json"


def resolve_report(path):
    if not path.exists():
        for directory in (path, *path.parents):
            match = re.fullmatch(r"imu_mount_([0-9]{19})", directory.name)
            if match:
                seconds, nanos = divmod(int(match[1]), 10**9)
                stamp = datetime.fromtimestamp(seconds, timezone(timedelta(hours=8)))
                renamed = directory.with_name(stamp.strftime("%Y%m%d_%H%M%S_") + f"{nanos // 1000:06d}")
                if renamed.is_dir():
                    path = renamed / path.relative_to(directory)
                break
    if path.is_dir():
        path = path / REPORT_NAME
    if path.is_file():
        return path
    if path.name in (REPORT_NAME, LEGACY_REPORT_NAME):
        alternate = path.with_name(LEGACY_REPORT_NAME if path.name == REPORT_NAME else REPORT_NAME)
    elif path.name == "imu_alignment_replay.json":
        alternate = path.parent / "replay" / REPORT_NAME
    else:
        return path
    return alternate if alternate.is_file() else path
