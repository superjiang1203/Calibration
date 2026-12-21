"""Estimate a fixed ruby sphere center from multi-view marker poses."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares

from .geometry import MARKER_OBSERVATION_LIMIT_PX, filter_view_markers, marker_pose_consensus
from .geometry_covariance import load_corner_covariance
from .marker_io import create_detector, detect, load_camera, marker_edge_lengths
from .optical_corners import session_optics
from .pivot_uncertainty import pose_model, select_fit


MAX_PIVOT_TRAIN_RMS_MM = 0.5
MIN_PIVOT_TRAIN_IMAGES = 12
MIN_PIVOT_VALIDATION_IMAGES = 6


def solve_pivot(rotations, translations, robust_mm):
    # R_i @ offset + t_i = center. Eliminate center to check observability.
    motion = (rotations - rotations.mean(axis=0)).reshape(-1, 3)
    singular = np.linalg.svd(motion, compute_uv=False) / np.sqrt(len(rotations))
    if singular[-1] < 0.10 or singular[0] / singular[-1] > 10:
        raise ValueError(
            f"Poor rotation coverage; normalized singular values: {singular.tolist()}"
        )
    design = np.concatenate(
        (rotations, -np.broadcast_to(np.eye(3), rotations.shape)), axis=2
    )
    design = design.reshape(-1, 6)
    target = -translations.ravel()
    initial = np.linalg.lstsq(design, target, rcond=None)[0]
    fit = least_squares(
        lambda x: design @ x - target,
        initial,
        jac=lambda x: design,
        loss="soft_l1",
        f_scale=robust_mm,
    )
    if not fit.success:
        raise ValueError(f"Pivot fit failed: {fit.message}")
    return fit.x[:3], fit.x[3:], singular


def marker_holdout(observed, geometry, camera, threshold):
    """Check one marker against a pose supported by other marker faces."""
    for held in sorted(observed):
        support = {mid: corners for mid, corners in observed.items() if mid != held}
        solution = marker_pose_consensus(support, geometry, camera)
        if solution is None:
            continue
        pose, support_rms = solution
        points = geometry[held]
        if (any(rms >= threshold for rms in support_rms.values())
                or np.any((points @ pose[:3, :3].T + pose[:3, 3])[:, 2] <= 0)):
            continue
        rvec = cv2.Rodrigues(pose[:3, :3])[0]
        predicted = cv2.projectPoints(
            points, rvec, pose[:3, 3], camera["matrix"], camera["distortion"],
        )[0].reshape(-1, 2)
        error = predicted - observed[held]
        rms = float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
        if np.isfinite(rms):
            yield {"id": held, "support_ids": list(support_rms),
                   "support_marker_rms_px": list(support_rms.values()),
                   "held_rms_px": rms, "corner_residuals_px": error.tolist()}


def capture_poses(paths, geometry, camera, detector, threshold=MARKER_OBSERVATION_LIMIT_PX,
                  diagnostics=None, measurements=None, optics=None, pose_models=None, shared=False):
    accepted, rejected = [], []
    # The support threshold is only for the independent leave-one-marker check.
    # Frame selection always uses the same strict per-ID rule as geometry BA.
    for path in paths:
        if path.suffix.lower() not in (
            ".png",
            ".bmp",
            ".tif",
            ".tiff",
            ".jpg",
            ".jpeg",
        ):
            continue
        if not path.is_file():
            rejected.append({"image": path.name, "reason": "missing capture file"})
            continue
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None:
            rejected.append({"image": path.name, "reason": "unreadable capture file"})
            continue
        if list(image.shape[:2][::-1]) != camera["image_size"]:
            raise ValueError(f"Image size differs from intrinsics: {path}")
        unresolved = []
        corners, duplicates = detect(image, detector, optics, unresolved)
        print(f"{path.name}: IDs={sorted(corners)}", flush=True)
        observed = {mid: corners[mid] for mid in sorted(geometry.keys() & corners.keys())}
        record = {"image": path.name, "detected_ids": sorted(corners),
                  "observed_ids": list(observed), "duplicate_ids_rejected": duplicates,
                  "unresolved_grid_ids": unresolved}
        if len(observed) < 2:
            rejected.append(dict(record, ids=list(observed), reason="fewer than two markers"))
            print("  PnP: fewer than two target markers; rejected.", flush=True)
            continue
        if diagnostics is not None and len(observed) >= 3:
            diagnostics.extend(dict(item, image=path.name) for item in
                               marker_holdout(observed, geometry, camera, threshold))
        retained, solution, exclusions = filter_view_markers(
            observed, geometry, camera, with_inliers=pose_models is not None)
        record.update(ids=sorted(retained), rejected_markers=exclusions)
        if solution is None:
            rejected.append(dict(record, reason="no PnP consensus with two IDs"))
            print(f"  PnP: rejected IDs={sorted(observed.keys() - retained.keys())}; "
                  "fewer than two consistent markers.", flush=True)
            continue
        pose, marker_rms = solution[:2]
        if pose_models is not None:
            try:
                pose_models.append(pose_model(pose[:3, :3], pose[:3, 3], retained, solution[2],
                                              camera, geometry, shared=shared))
            except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
                print(f"{path.name} 无法估计 PnP 协方差。{error}", flush=True)
                pose_models.append(None)
        rms = float(np.sqrt(np.mean(np.square(list(marker_rms.values())))))
        record.update(rms_px=rms, marker_rms_px=marker_rms)
        accepted.append((pose[:3, :3], pose[:3, 3], record))
        print(f"  PnP: kept IDs={record['ids']}; rejected IDs={sorted(observed.keys() - retained.keys())}; "
              f"RMS={rms:.3f} px", flush=True)
        if measurements is not None:
            obj = np.concatenate([geometry[mid] for mid in record["ids"]])
            pix = np.concatenate([retained[mid] for mid in record["ids"]]).astype(np.float64)
            measurements[path.name] = (obj, pix)
    return accepted, rejected


def run_configured(command, config_path, session=None, *, geometry=None, camera_vendor=None, camera_intrinsics=None,
                   imu_mount=None, imu_port="auto"):
    from ..session_storage import timestamp_directory, write_json
    from ..workflow.config import PROJECT_ROOT
    from .marker_session import capture_session
    from .marker_io import load_config, select_capture_camera

    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    resume = session is not None and command in ("run", "capture")
    saved = json.loads((session / "capture_metadata.json").read_text(encoding="utf-8-sig")) if resume else {}
    if geometry is None and saved.get("pivot_geometry"):
        geometry = Path(saved["pivot_geometry"])
    if geometry is None:
        if not config.get("geometry"):
            raise ValueError("Specify the calibrated marker geometry YAML with --pivot-geometry.")
        geometry = (config_path.parent / config["geometry"]).resolve()
    if not geometry.is_file():
        raise ValueError(f"Marker geometry is missing: {geometry}")
    if command in ("run", "capture"):
        capture_config = load_config(config_path.parent / config["capture_config"])
        capture_config["capture_title"] = "竖轴定位 · 相机采集"
        capture_config["_config_path"] = config_path
        document = yaml.safe_load(geometry.read_text(encoding="utf-8-sig"))
        ids = sorted(int(mid) for mid in document["marker_positions"])
        capture_config["marker"] = {
            "dictionary": document["instrument"]["marker_dictionary"],
            "expected_count": len(ids),
            "ids": ids,
        }
        geometry_hash = hashlib.sha256(json.dumps({
            "marker": capture_config["marker"],
            "reference_marker_id": document.get("reference_marker_id"),
            "marker_positions": document["marker_positions"],
        }, sort_keys=True).encode("utf-8")).hexdigest()
        capture_config.update(
            capture_type="marker_pivot",
            pivot_geometry=str(geometry),
            pivot_geometry_sha256=geometry_hash,
            capture_split_minimum={
                "minimum_train_images": MIN_PIVOT_TRAIN_IMAGES,
                "minimum_validation_images": MIN_PIVOT_VALIDATION_IMAGES,
            },
        )
        if "intrinsics" in config:
            capture_config["camera_parameters"] = (
                config_path.parent / config["intrinsics"]
            ).resolve()
        if resume:
            legacy = (saved.get("calibration_type") == "marker_geometry"
                      and "capture_group" not in saved and saved.get("marker") == capture_config["marker"])
            if not legacy and saved.get("calibration_type") != "marker_pivot":
                raise ValueError("请选择竖轴定位的采集会话。")
            if saved.get("calibration_complete"):
                raise ValueError("该竖轴定位会话已完成。继续求解请选择已有会话标定，重新采集请新建会话。")
            if saved.get("pivot_geometry_sha256", geometry_hash) != geometry_hash:
                raise ValueError("所选几何与暂停前的靶标角点不同，请选择原几何文件。")
            if bool(saved.get("pivot_imu_setup")) != bool(imu_mount):
                raise ValueError("请沿用暂停前的纯视觉或 IMU 辅助模式。")
            camera_vendor = camera_vendor or saved["sensors"][0]["sensor_type"]
        select_capture_camera(capture_config, camera_vendor, camera_intrinsics)
        camera_path = capture_config["camera_parameters"]
        capture_config["pivot_capture_options"] = {
            "geometry": str(geometry),
            "camera": capture_config["sensor"]["sensor_type"],
            "camera_intrinsics": str(camera_path) if camera_path else "",
            "pivot_imu_mount": str(imu_mount) if imu_mount else "",
            "imu_port": imu_port,
        }
        if resume:
            camera = load_camera(session / "camera_params.yml")
            if camera_intrinsics is not None:
                requested = load_camera(camera_intrinsics)
                if camera["image_size"] != requested["image_size"] or any(
                    not np.array_equal(camera[key], requested[key]) for key in ("matrix", "distortion")
                ):
                    raise ValueError("所选相机内参与会话内参不同。续拍使用采集时的相机内参。")
            if camera_path is not None:
                capture_config["pivot_capture_options"]["camera_intrinsics"] = str(session / "camera_params.yml")
        else:
            camera = load_camera(camera_path) if camera_path else None
            session = timestamp_directory(PROJECT_ROOT / "data", create=False)
        print("竖轴采集要求相机和固定支点保持原位。T 切换标定组，V 切换验证组，"
              "空格保存，S 暂停，Q 结束采集。", flush=True)
        if imu_mount is not None:
            from ..imu_calibration.alignment import load_mount
            from .pivot_imu import sample_imu

            mount = load_mount(imu_mount, geometry)
            capture_config["pivot_imu_setup"] = {
                "report": str(imu_mount),
                "port": imu_port,
                "marker_from_imu": mount.tolist(),
            }
            if resume and not np.allclose(saved["pivot_imu_setup"]["marker_from_imu"], mount, atol=1e-6, rtol=0):
                raise ValueError("续拍需要使用同一个 IMU 安装旋转矩阵。")
            with sample_imu(imu_port, config.get("imu_baud", 115200), config.get("imu_address", 0)) as capture:
                capture_config["pivot_imu_capture"] = capture
                count = capture_session(capture_config, session, camera, resume=resume)
        else:
            count = capture_session(capture_config, session, camera, resume=resume)
        if not count:
            print("No pivot images saved.", flush=True)
            return 1
        metadata = json.loads((session / "capture_metadata.json").read_text(encoding="utf-8-sig"))
        print(f"Saved {count} images: {session}", flush=True)
        if capture_config.get("_capture_paused"):
            if os.environ.get("CALIBRATION_EMBEDDED") == "1":
                print("CALIBRATION_PIVOT_PHASE=paused", flush=True)
            print(f"已保存采集进度。续拍会话：{session}", flush=True)
            return 0
        if command == "capture":
            return 0
    elif command != "calibrate" or session is None:
        raise ValueError("Pivot supports run, capture, or calibrate --session")
    if os.environ.get("CALIBRATION_EMBEDDED") == "1":
        print("CALIBRATION_PIVOT_PHASE=solve", flush=True)
    # main requires a new directory so a prior result cannot be overwritten.
    output = timestamp_directory(PROJECT_ROOT / "output")
    output.rmdir()
    print(f"Results: {output}", flush=True)
    result = main(
        [
            "--geometry",
            str(geometry),
            "--session",
            str(session),
            "--output",
            str(output),
            "--max-validation-rms-mm",
            str(config["max_validation_rms_mm"]),
            *(["--imu-mount", str(imu_mount)] if imu_mount else []),
        ]
    )
    metadata_path = session / "capture_metadata.json"
    if result == 0 and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
        if metadata.get("calibration_type") == "marker_pivot":
            metadata["calibration_complete"] = json.loads(
                (output / "pivot_calibration_quality.json").read_bytes())["passed"]
            metadata["pivot_result"] = str(output / "double_cube_geometry.yaml")
            write_json(metadata_path, metadata)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("geometry", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("session", "intrinsics", "train", "validate"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--max-validation-rms-mm", type=float, required=True)
    parser.add_argument("--max-reprojection-px", type=float, default=1.0,
                        help="maximum reprojection RMS after IMU-assisted translation refit")
    parser.add_argument("--imu-mount", type=Path)
    args = parser.parse_args(argv)
    for value in (args.max_validation_rms_mm, args.max_reprojection_px):
        if not np.isfinite(value) or value <= 0:
            parser.error("error limits must be finite and positive")
    if args.imu_mount and not args.session:
        parser.error("IMU assistance requires a session with synchronized IMU samples")
    if args.session:
        if args.train or args.validate:
            parser.error("--session cannot be combined with --train or --validate")
        metadata = json.loads(
            (args.session / "capture_metadata.json").read_text(encoding="utf-8-sig")
        )
        image_names = metadata["images"]["marker_camera"]
        paths = [args.session / name for name in image_names]
        if len({p.resolve() for p in paths}) != len(paths):
            parser.error("duplicate capture paths in session")
        if "capture_split" in metadata:
            splits = {row["image"]: row.get("split") for row in metadata["saved_views"]}
            if any(splits.get(name) not in ("train", "test") for name in image_names):
                parser.error("会话中有图像缺少标定或验证分组。")
            paths_train = [path for name, path in zip(image_names, paths) if splits[name] == "train"]
            paths_test = [path for name, path in zip(image_names, paths) if splits[name] == "test"]
            split_method = "explicit_session_split"
        else:
            paths_train, paths_test = paths, []
            split_method = "legacy_all_calibration"
        args.intrinsics = args.intrinsics or args.session / metadata.get(
            "camera_parameters", "camera_params.yml"
        )
    else:
        if not all((args.train, args.validate, args.intrinsics)):
            parser.error("use --session or supply --train, --validate and --intrinsics")
        if args.train.resolve() == args.validate.resolve():
            parser.error("use separately captured training and validation directories")
        paths_train, paths_test = (
            sorted(args.train.iterdir()),
            sorted(args.validate.iterdir()),
        )
        split_method = "separate_capture_directories"
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    observations = {}
    if args.imu_mount:
        from ..imu_calibration.alignment import load_mount
        from .pivot_imu import assist_pose

        mount = load_mount(args.imu_mount, args.geometry)
        if setup := metadata.get("pivot_imu_setup"):
            recorded_mount = np.asarray(setup["marker_from_imu"], dtype=float)
            if recorded_mount.shape != (3, 3) or not np.allclose(recorded_mount, mount, atol=1e-6, rtol=0):
                parser.error("所选 IMU 安装报告与采集时的安装矩阵不一致。")
        for row in metadata.get("saved_views", []):
            if row.get("imu_tilt", {}).get("up") is not None:
                up = np.asarray(row["imu_tilt"]["up"], dtype=float)
                if up.shape == (3,) and np.isfinite(up).all() and np.isclose(np.linalg.norm(up), 1, atol=1e-3):
                    observations[Path(row["image"]).name] = up
        if not observations:
            parser.error("会话没有有效的同期 IMU 样本，请启用 IMU 辅助后重新采集。")
    document = yaml.safe_load(args.geometry.read_text(encoding="utf-8-sig"))
    geometry = {
        int(i): np.asarray(p, np.float64)
        for i, p in document["marker_positions"].items()
    }
    camera = load_camera(args.intrinsics)
    detector = create_detector(document["instrument"]["marker_dictionary"])
    optics = session_optics({"sensor_type": "galaxy"}, document["instrument"]["marker_dictionary"],
                            metadata if args.session else None, geometry=document)
    if optics:
        print(f"ArUco grid fit: {optics['lens']}, F/{optics['f_number']:g}", flush=True)
    holdout = []
    measurements = {} if args.imu_mount else None
    # An IMU-constrained pose has a different Jacobian than optical PnP.
    pose_models = None if args.imu_mount else []
    covariance = None if args.imu_mount else load_corner_covariance(args.geometry, geometry)
    train, train_rejected = capture_poses(
        paths_train, geometry, camera, detector, diagnostics=holdout, measurements=measurements,
        optics=optics, pose_models=pose_models, shared=covariance is not None,
    )
    test, test_rejected = capture_poses(
        paths_test, geometry, camera, detector, diagnostics=holdout, measurements=measurements,
        optics=optics,
    )
    detected_ids = sorted({mid for _, _, row in train + test for mid in row["observed_ids"]}
                          | {mid for row in train_rejected + test_rejected for mid in row.get("observed_ids", [])})
    print(f"Detected target IDs: {detected_ids}", flush=True)
    print(f"Marker PnP (per-ID RMS < {MARKER_OBSERVATION_LIMIT_PX:g} px): "
          f"train {len(train)}/{len(train) + len(train_rejected)}, "
          f"validation {len(test)}/{len(test) + len(test_rejected)} frames retained.", flush=True)
    by_marker = {}
    for mid in geometry:
        values = [row["held_rms_px"] for row in holdout if row["id"] == mid]
        by_marker[mid] = {
            "tested_frames": len(values),
            "over_limit_frames": sum(value >= MARKER_OBSERVATION_LIMIT_PX for value in values),
            "median_rms_px": float(np.median(values)) if values else None,
        }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "camera_intrinsics.yml").write_bytes(args.intrinsics.read_bytes())
    diagnostic_path = args.output / "pivot_geometry_diagnostics.json"
    diagnostic_path.write_text(json.dumps({
        "geometry": str(args.geometry), "session": str(args.session) if args.session else None,
        "threshold_px": MARKER_OBSERVATION_LIMIT_PX, "markers": by_marker, "observations": holdout,
        "train_rejected": train_rejected, "validation_rejected": test_rejected,
        "train_accepted": len(train), "validation_accepted": len(test),
        "train_frames": [row for _, _, row in train], "validation_frames": [row for _, _, row in test],
    }, indent=2), encoding="utf-8")
    print(f"Geometry diagnostics: {diagnostic_path}", flush=True)
    imu_comparison = None
    if args.imu_mount:
        up_estimates = [rotation @ mount @ observations[row["image"]]
                        for rotation, _, row in train if row["image"] in observations]
        if not up_estimates:
            parser.error("训练组没有同时通过 PnP 检查且包含有效同期 IMU 数据的帧。")
        camera_up = np.median(up_estimates, axis=0)
        norm = np.linalg.norm(camera_up)
        if norm < .9:
            parser.error("训练组的相机竖直方向不一致。")
        camera_up /= norm

        def assist(rows, rejected):
            optical, fused = [], []
            for rotation, translation, record in rows:
                name = record["image"]
                try:
                    up = observations.get(name)
                    if up is None:
                        raise ValueError("缺少有效的同期 IMU 样本。")
                    obj, pix = measurements[name]
                    rr, tt, rms, tilt = assist_pose(rotation, translation, up, mount, camera_up,
                                                   obj, pix, camera["matrix"], camera["distortion"],
                                                   args.max_reprojection_px)
                except ValueError as error:
                    rejected.append(dict(record, reason=str(error)))
                    continue
                optical.append((rotation, translation, record))
                fused.append((rr, tt, dict(record, imu_rms_px=rms, imu_visual_tilt_deg=tilt)))
            return optical, fused

        optical_train, train = assist(train, train_rejected)
        optical_test, test = assist(test, test_rejected)
        imu_comparison = {
            "report": str(args.imu_mount),
            "camera_up": camera_up.tolist(),
            "heading_reference": "marker_x_projected_onto_plane_normal_to_camera_up",
        }
        (args.output / "pivot_imu_diagnostics.json").write_text(json.dumps({
            "train_accepted": len(train), "validation_accepted": len(test),
            "train_rejected": train_rejected, "validation_rejected": test_rejected,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    if len(train) < MIN_PIVOT_TRAIN_IMAGES:
        reason = (f"有效帧不足。标定组 {len(train)}/{MIN_PIVOT_TRAIN_IMAGES} 张，"
                  f"验证组 {len(test)}/{MIN_PIVOT_VALIDATION_IMAGES} 张。"
                  "请切换到缺图的组，补采清晰、停稳且能看到至少两个码的图片。")
        from ..session_storage import write_json

        write_json(args.output / "pivot_calibration_quality.json", {
            "passed": False, "failure_reason": "insufficient_valid_poses", "message": reason,
            "session": str(args.session) if args.session else None, "geometry": str(args.geometry),
            "intrinsics": str(args.intrinsics), "validation_split": split_method,
            "marker_pnp_rms_limit_px": MARKER_OBSERVATION_LIMIT_PX,
            "max_train_rms_mm": MAX_PIVOT_TRAIN_RMS_MM,
            "max_validation_rms_mm": args.max_validation_rms_mm,
            "train_accepted": len(train), "validation_accepted": len(test),
        })
        print(f"Error: {reason}", flush=True)
        return 1
    rotations, translations, _ = zip(*train)
    rotations, translations = np.asarray(rotations), np.asarray(translations)
    try:
        offset, center, singular = solve_pivot(rotations, translations, MAX_PIVOT_TRAIN_RMS_MM)
    except ValueError as error:
        parser.error(str(error))
    weighting = None
    if pose_models is not None:
        baseline = np.r_[offset, center]
        if all(model is not None for model in pose_models):
            fit, weighting = select_fit(rotations, translations, pose_models, covariance, baseline,
                                        solve_pivot, MAX_PIVOT_TRAIN_RMS_MM)
            offset, center = fit[:3], fit[3:]
        else:
            weighting = {"method": "baseline", "fallback": "missing_pose_covariance"}
        labels = {"baseline": "原鲁棒解", "frame": "按帧加权", "directional": "按方向加权"}
        source = "PnP + 几何" if covariance is not None else "仅 PnP"
        print(f"纯视觉支点求解（{source}），训练组分段交叉检验", flush=True)
        for key, value in weighting.get("training_cv_rms_mm", {}).items():
            wins = weighting["better_blocks"].get(key)
            comparison = "" if wins is None else f"，{wins}/{weighting['blocks']} 段优于原解"
            print(f"  {labels[key]} {value:.4f} mm{comparison}", flush=True)
        if "fallback" in weighting:
            print("训练分段旋转覆盖不足或无法估计位姿协方差。", flush=True)
        print(f"采用{labels[weighting['method']]}。", flush=True)
    report = {
        "geometry": str(args.geometry),
        "session": str(args.session) if args.session else None,
        "validation_split": split_method,
        "intrinsics": str(args.intrinsics),
        "sphere_center_mm": offset.tolist(),
        "pivot_in_camera_mm": center.tolist(),
        "rotation_singular_values": singular.tolist(),
        "train_rejected": train_rejected,
        "validation_rejected": test_rejected,
        "marker_pnp_rms_limit_px": MARKER_OBSERVATION_LIMIT_PX,
        "max_train_rms_mm": MAX_PIVOT_TRAIN_RMS_MM,
        "max_validation_rms_mm": args.max_validation_rms_mm,
    }
    if weighting is not None:
        report["weighting"] = weighting
    for label, rows in (("train", train), ("validation", test)):
        if not rows:
            report[label] = {"rms_mm": None, "frames": []}
            continue
        errors = np.array([np.linalg.norm(r @ offset + t - center) for r, t, _ in rows])
        if weighting is not None:
            base_error = [r @ baseline[:3] + t - baseline[3:] for r, t, _ in rows]
            weighting[f"baseline_{label}_rms_mm"] = float(np.sqrt(np.mean(np.sum(np.square(base_error), axis=1))))
        report[label] = {
            "rms_mm": float(np.sqrt(np.mean(errors**2))),
            "p95_mm": float(np.quantile(errors, 0.95)),
            "max_mm": float(errors.max()),
            "frames": [
                dict(record, pivot_error_mm=float(e))
                for (_, _, record), e in zip(rows, errors)
            ],
        }
    report["export_allowed"] = report["train"]["rms_mm"] < MAX_PIVOT_TRAIN_RMS_MM
    report["passed"] = (report["export_allowed"] and len(test) >= MIN_PIVOT_VALIDATION_IMAGES
                        and report["validation"]["rms_mm"] < args.max_validation_rms_mm)
    if imu_comparison is not None and test:
        visual_r, visual_t, _ = zip(*optical_train)
        visual_offset, visual_center, _ = solve_pivot(np.asarray(visual_r), np.asarray(visual_t),
                                                     MAX_PIVOT_TRAIN_RMS_MM)
        visual_errors = [np.linalg.norm(r @ visual_offset + t - visual_center) for r, t, _ in optical_test]
        visual_rms = float(np.sqrt(np.mean(np.square(visual_errors))))
        imu_comparison["visual_validation_rms_mm"] = visual_rms
        imu_comparison["assisted_validation_rms_mm"] = report["validation"]["rms_mm"]
        report["imu_comparison"] = imu_comparison
        report["passed"] &= report["validation"]["rms_mm"] <= visual_rms
    (args.output / "pivot_calibration_quality.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    validation_rms = report["validation"]["rms_mm"]
    validation_text = f"{validation_rms:.3f} mm" if validation_rms is not None else "unavailable"
    print(f"Pivot RMS: train {report['train']['rms_mm']:.3f} mm ({len(train)} frames), "
          f"validation {validation_text} ({len(test)} frames), limits: train < {MAX_PIVOT_TRAIN_RMS_MM:g} mm, validation < {args.max_validation_rms_mm:g} mm.", flush=True)
    if weighting is not None and validation_rms is not None:
        print(f"相同验证帧三维 RMS，原算法 {weighting['baseline_validation_rms_mm']:.4f} mm，"
              f"当前方案 {validation_rms:.4f} mm。", flush=True)
    if not report["export_allowed"]:
        print("Training RMS must be below the limit to export tip_offset.", flush=True)
        return 1
    if not report["passed"]:
        print("Exporting fitted tip_offset. Independent validation has not passed.", flush=True)
        if os.environ.get("CALIBRATION_EMBEDDED") == "1":
            print("CALIBRATION_PIVOT_PHASE=paused", flush=True)
    for field in ("marker_length", "marker_lengths", "marker_dimensions_mm", "marker_edge_measurement"):
        document.pop(field, None)
    document.update(
        marker_edge_lengths_mm=marker_edge_lengths(document["marker_positions"]),
        tip_offset=offset.tolist(),
        sphere_center=offset.tolist(),
        tip_offset_source="fixed_sphere_center_multi_pose_pivot",
        tip_validation_passed=report["passed"],
    )
    (args.output / "double_cube_geometry.yaml").write_text(
        yaml.safe_dump(document, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(
        f"Saved geometry: {args.output / 'double_cube_geometry.yaml'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
