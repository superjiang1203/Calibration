"""Public workflow entry: configured capture, independent intrinsics, and extrinsics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..session_storage import session_path, timestamp_directory
from ..remote import add_target_arguments, run_workflow
from .config import DEFAULT_CONFIG, PROJECT_ROOT, load_config, load_preview_config


def _check_session_geometry(session: Path, config: dict) -> None:
    metadata_path = session / "capture_metadata.json"
    if not metadata_path.is_file():
        raise ValueError(f"No capture_metadata.json in {session}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    if not isinstance(metadata, dict):
        raise ValueError(f"Capture metadata must be an object: {metadata_path}")
    source_board = metadata["board"]
    board_keys = ("pattern_cols", "pattern_rows", "square_size_mm")
    if (not isinstance(source_board, dict) or
            any(source_board.get(key) != config["board"].get(key) for key in board_keys)):
        print("Warning: configured board differs from capture metadata; calibration uses the captured board dimensions.")
        print(f"Captured board: {source_board}; configured board: {config['board']}")
    sensors = metadata.get("sensors")
    if metadata.get("schema_version") != 2 or not isinstance(sensors, list):
        raise ValueError("Capture metadata must use schema_version 2 and a sensor list")
    source_labels = [entry["label"] for entry in sensors]
    configured_labels = [sensor["label"] for sensor in config["sensors"]]
    if source_labels != configured_labels:
        raise ValueError(f"Session sensors {source_labels} do not match configured sensors {configured_labels}. Select the matching config and capture session; IR pairs cannot calibrate Galaxy/color extrinsics.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        epilog="Vcamera diagnostics: inspect-vcamera --help",
        description="通过配置选择传感器内外参或靶标几何标定；数据和结果自动保存在时间戳目录。")
    parser.add_argument("command", nargs="?", default="run", choices=("run", "capture", "calibrate", "verify", "detect", "validate-marker"),
                        help="run=采集后标定；capture=只采集；calibrate=使用现有数据；verify=复核已有结果；validate-marker=新拍几何验证组；detect=靶标角点识别")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help=f"标定配置 JSON，默认 {DEFAULT_CONFIG.relative_to(PROJECT_ROOT).as_posix()}")
    parser.add_argument("--session", type=Path,
                        help="calibrate/verify/detect 使用的数据目录；相对路径以工程根目录为基准")
    parser.add_argument("--calibration-dir", type=Path,
                        help="verify 读取内参和外参 YAML 的结果目录")
    parser.add_argument("--camera", choices=("galaxy", "vcamera", "galaxy_pair"), help="Marker 或竖轴采集使用的相机")
    parser.add_argument("--camera-intrinsics", type=Path, help="所选相机的内参 YAML")
    parser.add_argument("--marker-edges", type=Path, help="Marker 几何标定的实测四边长 JSON")
    parser.add_argument("--marker-references", help="同拍导航棒的参考 ID，用逗号分隔，默认全部")
    parser.add_argument("--tracking-geometry", type=Path)
    parser.add_argument("--tracking-imu-mount", type=Path, help="用于启用相机末端预览的 IMU EKF")
    parser.add_argument("--tracking-imu-port", default="auto")
    parser.add_argument("--tracking-imu-mode", choices=("ekf",), help=argparse.SUPPRESS)
    parser.add_argument("--marker-dictionary")
    parser.add_argument("--pivot-geometry", type=Path)
    parser.add_argument("--pivot-imu-mount", type=Path)
    parser.add_argument("--pivot-imu-port", default="auto")
    parser.add_argument("--stereo-galaxy", help="双目 Galaxy 内参 YAML，auto 恢复棋盘格估计")
    parser.add_argument("--stereo-right", help="Galaxy Stereo 右内参 YAML 或 auto")
    parser.add_argument("--tracking-rig", type=Path, help="Galaxy Stereo 内外参目录")
    parser.add_argument("--tracking-intrinsics", type=Path)
    add_target_arguments(parser, PROJECT_ROOT)
    return parser


def main(argv=None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "inspect-vcamera":
        target = argparse.ArgumentParser(add_help=False)
        add_target_arguments(target, PROJECT_ROOT)
        location, inspect_args = target.parse_known_args(arguments[1:])
        if location.ssh:
            from ..remote import run_calibration

            try:
                return run_calibration(location, PROJECT_ROOT, ["inspect-vcamera", *inspect_args],
                                       script="calibrate.py")
            except (ValueError, KeyError, TypeError, OSError, RuntimeError, ImportError) as error:
                print(f"Error: {error}", file=sys.stderr)
                return 1
        from ..sensor_capture.vcamera import inspect_main

        return inspect_main(inspect_args)
    if arguments and arguments[0] == "studio":
        from .studio import main as studio_main

        return studio_main(arguments[1:])
    if arguments and arguments[0] == "pivot":
        from ..marker_calibration.pivot import main as pivot_main

        return pivot_main(arguments[1:])
    parser = build_parser()
    args = parser.parse_args(arguments)
    if args.command in ("calibrate", "verify", "detect") and args.session is None:
        parser.error(f"{args.command} requires --session <capture directory>")
    if args.command in ("verify", "validate-marker") and args.calibration_dir is None:
        parser.error("verify requires --calibration-dir <saved YAML directory>")
    if args.command not in ("verify", "validate-marker") and args.calibration_dir is not None:
        parser.error("--calibration-dir is only used by verify or validate-marker")
    if (args.camera_intrinsics and args.camera not in ("galaxy", "galaxy_pair")) or (args.camera and args.command not in ("run", "capture", "validate-marker")):
        parser.error("--camera-intrinsics applies only to Galaxy capture")
    if args.tracking_imu_mode and not args.tracking_imu_mount:
        parser.error("--tracking-imu-mode ekf requires --tracking-imu-mount")
    if args.ssh:
        try:
            return run_workflow(args, PROJECT_ROOT)
        except (ValueError, KeyError, TypeError, OSError, RuntimeError, ImportError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
    try:
        import cv2
    except ImportError as error:
        print(f"Error: OpenCV is required: {error}", file=sys.stderr)
        return 1
    try:
        config_path = session_path(args.config)
        configured = json.loads(config_path.read_text(encoding="utf-8-sig"))
        if not isinstance(configured, dict):
            raise ValueError("Workflow configuration must be a JSON object")
        configured_mode = configured.get("mode")
        if args.tracking_rig and (args.tracking_intrinsics or args.tracking_imu_mount or not args.tracking_geometry):
            raise ValueError("双目预览需要几何 YAML，不能同时指定单目内参或 IMU。")
        pair_preview = (args.camera == "galaxy_pair" and args.command == "capture"
                        and configured.get("sensor_type") == "galaxy")
        if pair_preview and (args.camera_intrinsics or args.marker_dictionary or args.tracking_intrinsics):
            raise ValueError("双机预览无需单目内参或码字典。")
        if args.camera == "galaxy_pair" and configured_mode != "marker_geometry" and not pair_preview:
            raise ValueError("Galaxy Stereo 采集仅用于 Marker 几何标定。")
        if (args.stereo_galaxy is not None or args.stereo_right is not None) and (configured_mode != "sensor_extrinsics" or args.command not in ("capture", "run", "calibrate")):
            raise ValueError("--stereo-galaxy 仅适用于双目采集和标定。")
        if args.command == "validate-marker" and (configured_mode != "marker_geometry" or args.session):
            raise ValueError("几何验证采集需要 Marker 配置，并独立新建会话。")
        if args.marker_references is not None and configured_mode != "marker_geometry":
            raise ValueError("--marker-references 仅用于 Marker 几何标定。")
        if args.marker_edges and configured_mode != "marker_geometry":
            raise ValueError("--marker-edges requires a marker_geometry configuration")
        if args.marker_dictionary:
            from ..marker_calibration.live_tracking import DIRECT_DICTIONARIES

            if (args.command != "capture" or configured.get("sensor_type") not in ("galaxy", "vcamera")
                    or args.tracking_geometry or args.tracking_intrinsics
                    or args.marker_dictionary not in DIRECT_DICTIONARIES):
                raise ValueError("Select a supported marker dictionary for direct Galaxy or Vcamera preview detection.")
        if (args.pivot_geometry or args.pivot_imu_mount) and configured_mode != "marker_pivot":
            raise ValueError("--pivot-geometry and --pivot-imu-mount require a marker_pivot configuration.")
        if (args.tracking_geometry or args.tracking_intrinsics) and (
            args.command != "capture" or configured.get("sensor_type") not in ("galaxy", "vcamera")
            or not args.tracking_geometry
            or bool(args.tracking_intrinsics or args.tracking_rig) != (configured["sensor_type"] == "galaxy")
        ):
            raise ValueError("Tracking requires a Galaxy or Vcamera preview and a geometry YAML. Galaxy also requires intrinsics.")
        if args.tracking_imu_mount and not args.tracking_geometry:
            raise ValueError("IMU 辅助追踪需要指定含末端偏移的 --tracking-geometry。")
        if args.camera and not pair_preview and configured_mode not in ("marker_geometry", "marker_pivot"):
            raise ValueError("相机切换用于 Marker 几何和竖轴采集。其他标定使用任务配置的传感器组合。")
        if configured_mode == "marker_pivot":
            from ..marker_calibration.pivot import run_configured

            return run_configured(
                args.command, session_path(args.config),
                session_path(args.session) if args.session is not None else None,
                geometry=session_path(args.pivot_geometry) if args.pivot_geometry else None,
                imu_mount=session_path(args.pivot_imu_mount) if args.pivot_imu_mount else None,
                imu_port=args.pivot_imu_port,
                camera_vendor=args.camera, camera_intrinsics=args.camera_intrinsics,
            )
        if configured_mode == "marker_geometry":
            if args.command in ("verify", "validate-marker"):
                from ..marker_calibration.validation import validate_geometry
                return validate_geometry(args)
            from ..marker_calibration.cli import main as marker_main

            marker_args = [args.command, "--config", str(args.config)]
            if args.marker_references is not None:
                marker_args.extend(["--marker-references", args.marker_references])
            if args.session is not None:
                marker_args.extend(["--session", str(args.session)])
            if args.camera:
                marker_args.extend(["--camera", args.camera])
            if args.camera_intrinsics:
                marker_args.extend(["--camera-intrinsics", str(args.camera_intrinsics)])
            if args.marker_edges:
                marker_args.extend(["--marker-edges", str(args.marker_edges)])
            return marker_main(marker_args)
        if args.command not in ("calibrate", "verify", "detect") and args.session is not None:
            raise ValueError("Sensor --session is only used by calibrate or verify")
        if args.command == "detect":
            raise ValueError("detect requires a marker_geometry configuration")
        direct_preview = args.command == "capture" and "sensor_type" in configured
        config = load_preview_config(config_path, configured) if direct_preview else load_config(
            config_path, stereo_galaxy=args.stereo_galaxy, stereo_right=args.stereo_right)
        if args.marker_dictionary:
            from ..marker_calibration.live_tracking import LiveMarkerDetection

            config["live_tracking"] = LiveMarkerDetection(args.marker_dictionary)
        elif args.tracking_rig or pair_preview:
            from ..marker_calibration.stereo_tracking import StereoTracking
            from ..stereo_calibration.rig import StereoRig, pair_profile

            profile = pair_profile()
            config.update(sensors=profile["sensors"], capture=profile["capture"])
            if args.tracking_rig:
                rig = StereoRig.load(session_path(args.tracking_rig))
                rig, config["sensors"] = rig.tracking_preview(config["sensors"])
                config["live_tracking"] = StereoTracking(session_path(args.tracking_geometry), rig)
        elif args.tracking_geometry:
            from ..marker_calibration.live_tracking import LiveTracking

            config["live_tracking"] = LiveTracking(
                session_path(args.tracking_geometry),
                session_path(args.tracking_intrinsics) if args.tracking_intrinsics else None,
                imu_mount=session_path(args.tracking_imu_mount) if args.tracking_imu_mount else None,
            )
            if args.tracking_imu_mount:
                config["tracking_imu"] = (args.tracking_imu_port, 115200, 0)
        if args.command in ("calibrate", "verify"):
            session = session_path(args.session)
            if not session.is_dir():
                raise ValueError(f"Capture session does not exist: {session}")
            if not (session / "capture_metadata.json").is_file():
                raise ValueError(f"No capture_metadata.json in {session}")
        else:
            from ..sensor_intrinsics.checkerboard_session import capture_session

            session = timestamp_directory(PROJECT_ROOT / "data", create=False)
            captured = capture_session(config, session)
            if isinstance(captured, int) and captured != 0:
                return captured
            if args.command == "capture":
                if session.is_dir():
                    print(f"Saved capture session: {session}")
                return 0
            print("CALIBRATION_CHECKERBOARD_PHASE=solve", flush=True)
            print(f"采集结束，开始处理棋盘格会话 {session}", flush=True)
            if not (session / "capture_metadata.json").is_file():
                print("No calibration images saved.")
                return 1
            if config["mode"] == "sensor_extrinsics":
                metadata = json.loads((session / "capture_metadata.json").read_text(encoding="utf-8"))
                if not metadata.get("pairs"):
                    raise ValueError("双目外参标定需要双路成对图像。本次没有保存有效双目配对。")
        _check_session_geometry(session, config)
        options = dict(config["calibration"], max_pair_delta_ms=config["capture"]["max_pair_delta_ms"])
        output = None
        if args.command == "verify":
            from ..stereo_calibration.verification import verify_session

            calibration_dir = session_path(args.calibration_dir)
            print(f"Fixed calibration parameters: {calibration_dir}")
            print(f"Validation images: {session}; K/D/R/T are not refitted.")
            result = verify_session(session, calibration_dir, options, config["mode"])
        else:
            from ..stereo_calibration.pairwise import calibrate_session

            output = timestamp_directory(PROJECT_ROOT / "output")
            print(f"Calibration results: {output}")
            result = calibrate_session(session, output, options, config["mode"])
        passed = bool(result["passed"])
        if isinstance(result, dict):
            for label, sensor in result.get("sensors", {}).items():
                if args.command != "verify":
                    print(f"{label}: valid={sensor.get('valid_image_count', 0)}, training={sensor.get('training_image_count', 0)}, validation={sensor.get('validation_image_count', 0)}, RMS={sensor.get('training_rms_px')} px")
                    rejected = sensor.get("rejected_training_views", [])
                    print(f"{label}: excluded training images={len(rejected)} (validated separately using final parameters)")
                    for view in rejected:
                        print(f"  {view['image']}: RMSE={view['rmse_px_before_removal']:.6f} px, threshold={view['threshold_px']:.6f} px")
                validation = sensor.get("validation", {})
                if not result.get("training_only"):
                    print(f"{label}: validation images={validation.get('count', 0)}, mean RMSE={validation.get('mean_rmse_px')}, max RMSE={validation.get('max_rmse_px')} px")
                if sensor.get("excluded_validation_views"):
                    for view in sensor["excluded_validation_views"]:
                        print(f"{label}: excluded-image validation {view['path']}: RMSE={view.get('view_rms_px')} px, status={view['status']}")
            for pair in result.get("pairs", []):
                title = f"{pair['left_sensor']} -> {pair['right_sensor']}"
                print(f"{title}: baseline={pair.get('baseline_mm')} mm")
                if args.command != "verify":
                    print(f"{title}: stereo RMS={pair.get('stereo_rms_px')} px")
                    for rejected in pair.get("rejected_pairs", []):
                        print(f"  Excluded pair: {rejected['left_image']} / {rejected['right_image']}: {rejected['reason']}")
                validation = pair.get("validation", {})
                if training := pair.get("training_reprojection"):
                    print(f"{title} 训练组跨相机重投影 RMSE 均值 {training['mean_rmse_px']:.6f} px，最大值 {training['max_rmse_px']:.6f} px")
                if not result.get("training_only"):
                    print(f"{title}: validation pairs={validation.get('count', 0)}, mean RMSE={validation.get('mean_rmse_px')}, max RMSE={validation.get('max_rmse_px')} px")
                for view in pair.get("excluded_validation_views", []):
                    print(f"{title}: excluded-pair validation {view['left_image']} / {view['right_image']}: RMSE={view.get('right_reprojection_rmse_px')} px, status={view['status']}")
        if result.get("training_only"):
            print("本次仅检查训练误差，未进行独立验证。")
        print(f"Pixel residual checks: {'PASS' if passed else 'FAIL'}")
        for path in result.get("output_files", []):
            print(f"Saved OpenCV YAML: {path}")
        for path in result.get("report_files", []):
            print(f"Saved calibration quality report: {path}")
        if output is not None and not passed and not any(output.iterdir()):
            output.rmdir()
        print("Results are geometry candidates. Review coverage warnings and independently validate metric accuracy.")
        return 0 if passed else 1
    except (ValueError, KeyError, OSError, RuntimeError, ImportError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
