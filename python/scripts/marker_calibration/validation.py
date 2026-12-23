"""Independent leave-one-marker-out validation with frozen instrument geometry."""

import json

import numpy as np
import yaml

from ..session_storage import PROJECT_ROOT, session_path, timestamp_directory, write_json
from .cli import quality_summary
from .geometry import validate_held_markers
from .marker_io import detect_session, load_camera, load_config, select_capture_camera


def load_geometries(source):
    paths = sorted(source.glob("*.yaml")) if source.is_dir() else [source]
    targets, ids = {}, set()
    dictionary = None
    optics = None
    for path in paths:
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
            if source.is_dir() and (not isinstance(doc, dict) or "marker_positions" not in doc):
                continue
            points = {int(mid): np.asarray(value, float) for mid, value in doc["marker_positions"].items()}
            ref = int(doc["reference_marker_id"])
            family = doc["instrument"]["marker_dictionary"]
        except (yaml.YAMLError, KeyError, TypeError, AttributeError, ValueError) as error:
            raise ValueError(f"无法读取几何 YAML {path}，{error}") from error
        if ref not in points or len(points) < 2 or any(
                p.shape != (4, 3) or not np.isfinite(p).all() for p in points.values()):
            raise ValueError(f"几何角点或参考码无效，{path}")
        if ids.intersection(points) or (dictionary and family != dictionary):
            raise ValueError("同时验证的几何文件须使用同一码字典，且各棒 ID 不得重复。")
        if targets and optics != doc.get("marker_optics"):
            raise ValueError("请分别验证使用不同角点模型的几何文件。")
        optics = doc.get("marker_optics")
        dictionary = family
        ids.update(points)
        targets[ref] = (path, points)
    if not targets:
        raise ValueError("所选目录没有几何 YAML。")
    marker = {"dictionary": dictionary, "ids": sorted(ids)}
    if optics:
        marker["marker_optics"] = optics
    return targets, marker


def validate_geometry(args):
    source = session_path(args.calibration_dir)
    targets, marker = load_geometries(source)
    config = load_config(args.config)
    config.update(marker=marker, capture_type="marker_validation", capture_title="几何验证 · 每棒至少两个码",
                  geometry_files={ref: str(path) for ref, (path, _) in targets.items()},
                  validation_ids={ref: sorted(points) for ref, (_, points) in targets.items()})
    print(f"固定几何验证，顶部 ID {sorted(targets)}。无需棋盘，每支棒至少两个码，建议三个以上。", flush=True)
    if args.session is None:
        from .marker_session import capture_session

        select_capture_camera(config, args.camera, args.camera_intrinsics)
        if config["camera_parameters"] and not args.camera_intrinsics:
            sibling = (source if source.is_dir() else source.parent) / "camera_intrinsics.yml"
            if sibling.is_file():
                config["camera_parameters"] = sibling
        params = config["camera_parameters"]
        session = timestamp_directory(PROJECT_ROOT / "data", create=False)
        if not capture_session(config, session, load_camera(params) if params else None):
            print("未保存验证图。")
            return 0
    else:
        session = session_path(args.session)
    metadata = json.loads((session / "capture_metadata.json").read_text(encoding="utf-8-sig"))
    if metadata.get("calibration_type") != "marker_validation":
        raise ValueError("请指定独立验证会话，不能使用标定图自验。")
    if metadata["marker"]["dictionary"] != marker["dictionary"]:
        raise ValueError("验证会话的码字典与几何文件不一致。")
    camera_path = session / "camera_params.yml"
    camera = load_camera(camera_path)
    output = timestamp_directory(PROJECT_ROOT / "output")
    (output / "camera_intrinsics.yml").write_bytes(camera_path.read_bytes())
    views, _, dropped, rejected = detect_session(session, config, camera, output / "detections")
    reports = {}
    for ref, (path, points) in targets.items():
        frames = []
        for view in views:
            corners = {mid: px for mid, px in view["corners"].items() if mid in points}
            if len(corners) >= 2:
                frames.append(dict(view, corners=corners))
        observations, skips = validate_held_markers(frames, points, camera)
        missing = sorted(points.keys() - {row["id"] for row in observations})
        checks = {
            "validation_complete": bool(observations) and not skips,
            "validation_marker_coverage": not missing,
            "positive_depth": all(row["positive_depth"] for row in observations),
            "validation_reprojection": all(row["rmse_px"] <= config["calibration"]["max_validation_rmse_px"]
                                           for row in observations),
        }
        summary = quality_summary(dict(validation_observations=observations, validation_skips=skips,
                                       checks=checks), session, dropped, [r for r in rejected if r["id"] in points])
        summary.update(geometry=str(path), missing_ids=missing)
        reports[ref] = summary
        if eyes := summary.get('validation_eye_rms_px'):
            print(f"双目验证，左 RMS {eyes['left']:.4f} px，右 RMS {eyes['right']:.4f} px。", flush=True)
        result = summary["validation"]
        worst = result["worst_image"]
        message = (f'RMS {result["rms_px"]:.3f} px，最大 {worst["image"]} {worst["rms_px"]:.3f} px'
                   if worst else "无有效验证观测")
        print(f'顶部 {ref}，{message}，未验证 ID {missing}，检查 {summary["failed_checks"] or "通过"}', flush=True)
    passed = all(report["passed"] for report in reports.values())
    write_json(output / "marker_validation.json", dict(session=str(session), passed=passed, targets=reports))
    print(f"Results: {output}", flush=True)
    return 0 if passed else 1
