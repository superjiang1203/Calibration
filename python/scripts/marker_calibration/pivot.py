"""Estimate a fixed ruby sphere center from multi-view marker poses."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares

from .marker_io import create_detector, detect, load_camera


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


def marker_holdout(ids, geometry, observed, k, d, threshold):
    """Check one marker against a pose supported by other marker faces."""
    for held in ids:
        support = [mid for mid in ids if mid != held]
        obj = np.concatenate([geometry[mid] for mid in support])
        if np.linalg.svd(obj - obj.mean(axis=0), compute_uv=False)[-1] < 1:
            continue
        pix = np.concatenate([observed[mid] for mid in support]).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, pix, k, d, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            continue
        rotation = cv2.Rodrigues(rvec)[0]
        if np.any((np.vstack((obj, geometry[held])) @ rotation.T + tvec.ravel())[:, 2] <= 0):
            continue
        delta = cv2.projectPoints(obj, rvec, tvec, k, d)[0].reshape(-1, 2) - pix
        support_rms = np.sqrt(np.mean(np.sum(delta.reshape(-1, 4, 2)**2, axis=2), axis=1))
        if not np.all(support_rms <= threshold):
            continue
        predicted = cv2.projectPoints(geometry[held], rvec, tvec, k, d)[0].reshape(-1, 2)
        error = predicted - observed[held]
        rms = float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
        if np.isfinite(rms):
            yield {"id": held, "support_ids": support, "support_marker_rms_px": support_rms.tolist(),
                   "held_rms_px": rms, "corner_residuals_px": error.tolist()}


def capture_poses(paths, geometry, camera, detector, threshold, diagnostics=None, measurements=None):
    accepted, rejected = [], []
    k, d = camera["matrix"], camera["distortion"]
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
        if image is None or list(image.shape[:2][::-1]) != camera["image_size"]:
            raise ValueError(
                f"Image unreadable or size differs from intrinsics: {path}"
            )
        observed, _ = detect(image, detector)
        ids = sorted(geometry.keys() & observed.keys())
        if diagnostics is not None and len(ids) >= 3:
            diagnostics.extend(dict(record, image=path.name) for record in
                               marker_holdout(ids, geometry, observed, k, d, threshold))
        if len(ids) < 2:
            rejected.append({"image": path.name, "reason": "fewer than two markers"})
            continue
        obj = np.concatenate([geometry[i] for i in ids])
        pix = np.concatenate([observed[i] for i in ids]).astype(np.float64)
        # A planar subset can produce two nearly equivalent PnP orientations.
        if np.linalg.svd(obj - obj.mean(axis=0), compute_uv=False)[-1] < 1:
            rejected.append(
                {"image": path.name, "reason": "nearly planar corner set", "ids": ids}
            )
            continue
        ok, rvec, tvec = cv2.solvePnP(obj, pix, k, d, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            rejected.append({"image": path.name, "reason": "PnP failed", "ids": ids})
            continue
        rotation = cv2.Rodrigues(rvec)[0]
        error = cv2.projectPoints(obj, rvec, tvec, k, d)[0].reshape(-1, 2) - pix
        rms = float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
        if (
            not np.isfinite(rms)
            or rms > threshold
            or (obj @ rotation.T + tvec.ravel())[:, 2].min() <= 0
        ):
            rejected.append(
                {"image": path.name, "reason": "PnP quality", "ids": ids, "rms_px": rms}
            )
            continue
        accepted.append(
            (rotation, tvec.ravel(), {"image": path.name, "ids": ids, "rms_px": rms})
        )
        if measurements is not None:
            measurements[path.name] = (obj, pix)
    return accepted, rejected


def run_configured(command, config_path, session=None, *, geometry=None, camera_vendor=None, camera_intrinsics=None,
                   imu_mount=None, imu_port="auto"):
    from ..session_storage import timestamp_directory
    from ..workflow.config import PROJECT_ROOT
    from .marker_session import capture_session
    from .marker_io import load_config, select_capture_camera

    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if geometry is None:
        if not config.get("geometry"):
            raise ValueError("Specify the calibrated marker geometry YAML with --pivot-geometry.")
        geometry = (config_path.parent / config["geometry"]).resolve()
    if not geometry.is_file():
        raise ValueError(f"Marker geometry is missing: {geometry}")
    if command in ("run", "capture"):
        if session is not None:
            raise ValueError("Pivot capture starts a new session")
        capture_config = load_config(config_path.parent / config["capture_config"])
        capture_config["capture_title"] = "竖轴定位 · 相机采集"
        document = yaml.safe_load(geometry.read_text(encoding="utf-8-sig"))
        ids = sorted(int(mid) for mid in document["marker_positions"])
        capture_config["marker"] = {
            "dictionary": document["instrument"]["marker_dictionary"],
            "expected_count": len(ids),
            "ids": ids,
        }
        if "intrinsics" in config:
            capture_config["camera_parameters"] = (
                config_path.parent / config["intrinsics"]
            ).resolve()
        select_capture_camera(capture_config, camera_vendor, camera_intrinsics)
        camera_path = capture_config["camera_parameters"]
        camera = load_camera(camera_path) if camera_path else None
        session = timestamp_directory(PROJECT_ROOT / "data", create=False)
        if imu_mount is not None:
            from ..imu_calibration.alignment import load_mount
            from .pivot_imu import sample_imu

            mount = load_mount(imu_mount, geometry)
            capture_config["pivot_imu_setup"] = {
                "report": str(imu_mount),
                "marker_from_imu": mount.tolist(),
            }
            with sample_imu(imu_port, config.get("imu_baud", 115200), config.get("imu_address", 0)) as capture:
                capture_config["pivot_imu_capture"] = capture
                count = capture_session(capture_config, session, camera)
        else:
            count = capture_session(capture_config, session, camera)
        if not count:
            print("No pivot images saved.", flush=True)
            return 1
        if command == "capture":
            return 0
    elif command != "calibrate" or session is None:
        raise ValueError("Pivot supports run, capture, or calibrate --session")
    # main requires a new directory so a prior result cannot be overwritten.
    output = timestamp_directory(PROJECT_ROOT / "output")
    output.rmdir()
    print(f"Results: {output}", flush=True)
    return main(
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("geometry", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("session", "intrinsics", "train", "validate"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--max-validation-rms-mm", type=float, required=True)
    parser.add_argument("--max-reprojection-px", type=float, default=1.0)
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
        paths = [args.session / p for p in metadata["images"]["marker_camera"]]
        if len({p.resolve() for p in paths}) != len(paths):
            parser.error("duplicate capture paths in session")
        split = len(paths) * 3 // 4
        paths_train, paths_test = paths[:split], paths[split:]
        args.intrinsics = args.intrinsics or args.session / metadata.get(
            "camera_parameters", "camera_params.yml"
        )
        split_method = "same_session_chronological_last_quarter_held_out"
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
    holdout = []
    measurements = {} if args.imu_mount else None
    train, train_rejected = capture_poses(
        paths_train, geometry, camera, detector, args.max_reprojection_px, holdout, measurements
    )
    test, test_rejected = capture_poses(
        paths_test, geometry, camera, detector, args.max_reprojection_px, holdout, measurements
    )
    by_marker = {}
    for mid in geometry:
        values = [row["held_rms_px"] for row in holdout if row["id"] == mid]
        by_marker[mid] = {
            "tested_frames": len(values),
            "over_limit_frames": sum(value > args.max_reprojection_px for value in values),
            "median_rms_px": float(np.median(values)) if values else None,
        }
    args.output.mkdir(parents=True, exist_ok=False)
    diagnostic_path = args.output / "pivot_geometry_diagnostics.json"
    diagnostic_path.write_text(json.dumps({
        "geometry": str(args.geometry), "session": str(args.session) if args.session else None,
        "threshold_px": args.max_reprojection_px, "markers": by_marker, "observations": holdout,
        "train_rejected": train_rejected, "validation_rejected": test_rejected,
        "train_accepted": len(train), "validation_accepted": len(test),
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
    if len(train) < 12 or len(test) < 6:
        parser.error(
            f"Need at least 12 training and 6 validation poses after filtering; got {len(train)} and {len(test)}"
        )
    rotations, translations, _ = zip(*train)
    try:
        offset, center, singular = solve_pivot(
            np.asarray(rotations),
            np.asarray(translations),
            args.max_validation_rms_mm,
        )
    except ValueError as error:
        parser.error(str(error))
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
        "max_validation_rms_mm": args.max_validation_rms_mm,
    }
    for label, rows in (("train", train), ("validation", test)):
        errors = np.array([np.linalg.norm(r @ offset + t - center) for r, t, _ in rows])
        report[label] = {
            "rms_mm": float(np.sqrt(np.mean(errors**2))),
            "p95_mm": float(np.quantile(errors, 0.95)),
            "max_mm": float(errors.max()),
            "frames": [
                dict(record, pivot_error_mm=float(e))
                for (_, _, record), e in zip(rows, errors)
            ],
        }
    report["passed"] = report["validation"]["rms_mm"] <= args.max_validation_rms_mm
    if imu_comparison is not None:
        visual_r, visual_t, _ = zip(*optical_train)
        visual_offset, visual_center, _ = solve_pivot(np.asarray(visual_r), np.asarray(visual_t),
                                                     args.max_validation_rms_mm)
        visual_errors = [np.linalg.norm(r @ visual_offset + t - visual_center) for r, t, _ in optical_test]
        visual_rms = float(np.sqrt(np.mean(np.square(visual_errors))))
        imu_comparison["visual_validation_rms_mm"] = visual_rms
        imu_comparison["assisted_validation_rms_mm"] = report["validation"]["rms_mm"]
        report["imu_comparison"] = imu_comparison
        report["passed"] &= report["validation"]["rms_mm"] <= visual_rms
    (args.output / "pivot_calibration_quality.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    if not report["passed"]:
        print(f"Validation failed: {report['validation']['rms_mm']:.3f} mm RMS")
        if imu_comparison is not None:
            print(f"Same-frame visual baseline: {imu_comparison['visual_validation_rms_mm']:.3f} mm RMS")
        return 1
    document.update(
        tip_offset=offset.tolist(),
        sphere_center=offset.tolist(),
        tip_offset_source="fixed_sphere_center_multi_pose_pivot",
    )
    (args.output / "double_cube_geometry.yaml").write_text(
        yaml.safe_dump(document, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(
        f"Saved {args.output / 'double_cube_geometry.yaml'}; validation RMS {report['validation']['rms_mm']:.3f} mm"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
