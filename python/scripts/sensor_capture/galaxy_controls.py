"""Camera exposure and gain controls and saved readback values."""

import hashlib
import json
import math
import os
from pathlib import Path
from uuid import uuid4

CAMERA_SETTINGS = {
    "exposure_us": ("ExposureTime", "ExposureAuto", "set_exposure_time_us"),
    "gain": ("Gain", "GainAuto", "set_gain"),
}


def photometry_path(key, root=None, scope=None):
    root = Path(root or os.environ.get("CALIBRATION_PROJECT_ROOT") or Path.cwd())
    if scope is None:
        scope = os.environ.get("CALIBRATION_STUDIO_MODE", "")
    digest = hashlib.sha256(f"{scope}/{key}".encode("utf-8")).hexdigest()[:24]
    return root / "configs" / "studio.local" / f"photometry_{digest}.json"


def save_photometry(path, settings):
    values = {key: float(limits["cur"]) for key, limits in settings.items()
              if key in CAMERA_SETTINGS and math.isfinite(float(limits["cur"]))}
    if values:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(values), encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def restore_photometry(path, read, apply, log, overrides=()):
    settings = read()
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        previous = {}
    for key, value in (previous.items() if isinstance(previous, dict) else ()):
        if key in overrides or key not in settings or not isinstance(value, (int, float)):
            continue
        try:
            # Apply even when the first readback matches, to restore manual mode.
            apply(key, value)
        except Exception as error:
            log(f"恢复 {key} 失败：{error}")
    return read() if previous else settings


def camera_settings(camera):
    return {
        key: camera.get_float_range(feature)
        for key, (feature, _, _) in CAMERA_SETTINGS.items()
        if camera.feature_is_available(feature)
    }


def validate_setting(feature, limits, value):
    if not math.isfinite(value) or not limits["min"] <= value <= limits["max"]:
        raise ValueError(
            f"{feature}: {limits['min']}–{limits['max']} {limits.get('unit', '')}"
        )


def apply_camera_setting(camera, key, value):
    feature, automatic, setter = CAMERA_SETTINGS[key]
    validate_setting(feature, camera.get_float_range(feature), value)
    manual = not camera.feature_is_available(automatic) or (
        camera.get_enum(automatic)["symbolic"] == "Off"
    )
    if manual and camera.feature_is_writable(feature):
        try:
            camera.set_float(feature, value, live=True)
            return
        except Exception:
            pass
    # Some camera modes lock these nodes during acquisition.
    camera.stream_off()
    try:
        getattr(camera, setter)(value)
    finally:
        camera.stream_on()
