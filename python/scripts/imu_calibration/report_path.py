"""Naming and compatibility for IMU installation reports."""

REPORT_NAME = "IMU_rotation.json"
LEGACY_REPORT_NAME = "imu_mount_report.json"


def resolve_report(path):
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
