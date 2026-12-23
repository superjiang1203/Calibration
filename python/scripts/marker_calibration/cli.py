"""Configured ArUco capture, detection and instrument geometry calibration."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ..session_storage import session_path, timestamp_directory, write_json
from ..remote import add_target_arguments, run_workflow
from ..workflow.config import PROJECT_ROOT
from .marker_io import (
    DEFAULT_CONFIG, detect_session, load_camera, load_config, marker_edge_lengths,
    save_geometry, select_capture_camera, validate_capture_targets,
)


def build_parser():
    parser = argparse.ArgumentParser(description='ArUco 单棒或多棒几何标定，支持四边等长或固定实测四边长。')
    parser.add_argument('command', nargs='?', default='run', choices=('run', 'capture', 'detect', 'calibrate'))
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='运行配置 JSON')
    parser.add_argument('--session', type=Path, help='detect/calibrate 读取图像；run/capture 续采现有靶标会话')
    parser.add_argument('--camera', choices=('galaxy', 'vcamera', 'galaxy_pair'))
    parser.add_argument('--camera-intrinsics', type=Path)
    parser.add_argument('--marker-edges', type=Path, help='实测四边长 JSON，单位 mm')
    parser.add_argument('--marker-references', help='同拍导航棒的参考 ID，用逗号分隔，默认全部')
    add_target_arguments(parser, PROJECT_ROOT)
    return parser


def load_measured_edges(path, ids):
    from .planar import MeasuredQuadrilateral

    document = json.loads(path.read_text(encoding='utf-8-sig'))
    edges = document.get('marker_edge_lengths_mm') if isinstance(document, dict) else None
    if not isinstance(edges, dict) or set(edges) != {str(mid) for mid in ids}:
        raise ValueError('实测四边长 JSON 的 ID 必须与靶标配置完全一致。')
    result = {}
    for mid in ids:
        row = edges[str(mid)]
        if (not isinstance(row, dict) or set(row) != {'top', 'right', 'bottom', 'left'}
                or any(type(value) not in (int, float) or not np.isfinite(value) or value <= 0
                       for value in row.values())):
            raise ValueError(f'ID {mid} 必须提供四个正的实测边长 top/right/bottom/left，单位 mm。')
        try:
            MeasuredQuadrilateral(**row)
        except ValueError as error:
            raise ValueError(f'ID {mid}: {error}') from error
        result[mid] = row
    return result


def quality_summary(report, session, dropped, rejected):
    def relative(path):
        path = Path(path)
        return path.relative_to(session).as_posix() if path.is_relative_to(session) else path.as_posix()

    def records(rows):
        return [dict(row, image=relative(row['image'])) for row in rows]

    observations = report['validation_observations']
    errors = defaultdict(list)
    for row in observations:
        errors[relative(row['image'])].extend(row['corner_errors_px'])
    images = [{'image': name, 'rms_px': float(np.sqrt(np.mean(np.square(values))))}
              for name, values in sorted(errors.items())]
    all_errors = [value for values in errors.values() for value in values]
    dropped = dropped + report.get('dropped_frames', [])
    rejected = rejected + report.get('rejected_markers', []) + report.get('validation_skips', [])
    failed = [key for key, value in report['checks'].items() if value is False]
    if any(row.get('split') == 'test' for row in dropped) and 'validation_complete' not in failed:
        failed.append('validation_complete')
    summary = {
        'passed': not failed,
        'failed_checks': failed,
        'rejected_images': records(dropped),
        'rejected_marker_observations': records(rejected),
        'validation': {
            'rms_px': float(np.sqrt(np.mean(np.square(all_errors)))) if all_errors else None,
            'worst_image': max(images, key=lambda row: row['rms_px'], default=None),
            'images': images,
        },
    }
    for key in ("validation", "training"):
        entries = report.get(key + "_observations", [])
        if entries and len(entries[0]["corner_errors_px"]) == 8:
            errors = np.asarray([row["corner_errors_px"] for row in entries]).reshape(-1, 2, 4)
            left, right = np.sqrt(np.mean(errors**2, axis=(0, 2)))
            summary[key + "_eye_rms_px"] = {"left": float(left), "right": float(right)}
    if report.get('supplement_ids'):
        summary['supplement_ids'] = report['supplement_ids']
    return summary


def target_images(session, metadata, targets):
    """Limit re-detection to the sticks accepted in each shared exposure."""
    if not metadata or metadata.get('calibration_type') != 'marker_geometry':
        return None
    owners = {mid: target['marker']['reference_marker_id']
              for target in targets for mid in target['marker']['ids']}
    references = set(owners.values())
    images = defaultdict(set)
    for record in metadata['saved_views']:
        path = (session / record['image']).resolve()
        refs = record.get('target_references')
        if refs is None:
            refs = {owners[mid] for mid in record['ids'] if mid in owners}
        if not refs or not set(refs) <= references:
            raise ValueError(f'采集帧缺少有效的导航棒信息：{record["image"]}')
        for ref in refs:
            images[ref].add(str(path))
    return images


def solve_targets(session, metadata, config, camera, measured, output, views, dropped, rejected):
    from .checkerboard_geometry import fit_board_geometry, prepare_board_views
    from .geometry import MIN_EXPORT_MARKER_IMAGES
    from .geometry_covariance import save_corner_covariance

    batch = config.get('targets')
    accepted = target_images(session, metadata, batch) if batch else None
    board, frames, board_drops = prepare_board_views(views, config['marker'], camera, config['calibration'])
    dropped = dropped + board_drops
    method = 'checkerboard_joint_measured_edges_ba' if measured is not None else 'checkerboard_joint_square_ba'
    minimum = MIN_EXPORT_MARKER_IMAGES
    counts, missing, disconnected = {}, {}, []
    results, summaries = {}, {}
    for target in batch or [config]:
        marker = target['marker']
        ids = sorted(marker['ids'])
        ref = marker['reference_marker_id']
        destination = output / target['output']['filename']
        quality = output / (f'marker_{ref}_calibration_quality.json' if batch else 'marker_calibration_quality.json')
        selected, exclusions, rejected_ids = frames, dropped, rejected
        if batch:
            print(f'正在标定导航棒 {ref}，ID {ids}', flush=True)
            if accepted is not None:
                selected = [view for view in frames if view['image'] in accepted[ref]]
                exclusions = [row for row in dropped if row['image'] in accepted[ref]]
            rejected_ids = [row for row in rejected if row['id'] in ids and
                            (accepted is None or row['image'] in accepted[ref])]
        # fit_board_geometry filters by this target's IDs before triangulation,
        # PnP and BA. Each solve owns its placements and refined board poses.
        try:
            edges = None if measured is None else {mid: measured[mid] for mid in ids}
            geometry, _, _, report = fit_board_geometry(
                selected, ids, marker, board, camera, target['calibration'], edges)
        except (ValueError, RuntimeError, np.linalg.LinAlgError, cv2.error) as error:
            if not batch:
                raise
            print(f'导航棒 {ref} 求解失败：{error}', file=sys.stderr, flush=True)
            summaries[ref] = {'passed': False, 'error': str(error)}
            write_json(quality, summaries[ref])
            continue
        summary = quality_summary(report, session, exclusions, rejected_ids)
        if training := report.get('training_observations'):
            rms = float(np.sqrt(np.mean([row['rmse_px'] ** 2 for row in training])))
            summary['training_rms_px'] = rms
            if eyes := summary.get('training_eye_rms_px'):
                print(f"双目训练，左 RMS {eyes['left']:.4f} px，右 RMS {eyes['right']:.4f} px。", flush=True)
            print(f'顶部 {ref}，几何 BA 训练角点 RMS {rms:.4f} px，'
                  f'{len(training)} 次码观测，{report["training_image_count"]} 张图。', flush=True)
        write_json(quality, summary)
        validation = summary['validation']
        summaries[ref] = {'passed': summary['passed'], 'quality': quality.name,
                          'validation_rms_px': validation['rms_px']}
        print(f'Quality checks: {summary["failed_checks"] or "PASS"}', flush=True)
        if worst := validation['worst_image']:
            print(f'验证总 RMS {validation["rms_px"]:.3f} px；最差图片 {worst["image"]}，RMS {worst["rms_px"]:.3f} px。', flush=True)
        counts.update(report['valid_training_images_per_id'])
        disconnected.extend(report.get('disconnected_ids', []))
        insufficient = {mid: max(1, minimum - counts[mid]) for mid in ids
                        if counts[mid] < minimum or mid in report.get('supplement_ids', {})
                        or (report['export_allowed'] and mid not in geometry)}
        if insufficient:
            missing.update(insufficient)
            print(f'导航棒 {ref} 待补拍（ID 对应张数）：{insufficient}', flush=True)
            continue
        if not report['export_allowed']:
            raise ValueError(f'导航棒 {ref} 未通过导出检查，请查看 {quality.name}')
        if not summary['passed']:
            print(f'几何文件可导出。诊断检查结果见 {quality.name}。', flush=True)
        save_geometry(destination, geometry, ref, target, optimization_method=method,
                      optics=config.get('_applied_optics'))
        if 'corner_covariance_mm2' in report:
            covariance = np.asarray(report['corner_covariance_mm2'])
            save_corner_covariance(destination, geometry, covariance)
            rms = np.sqrt(covariance.diagonal().reshape(-1, 4, 3).sum(axis=2).mean(axis=1))
            print('几何角点局部标准差（三维，mm） ' +
                  '，'.join(f'ID {mid} {value:.4f}' for mid, value in zip(sorted(geometry), rms)), flush=True)
        results[ref] = str(destination)
        summaries[ref]['geometry'] = destination.name
        print(f'Reference ID: {ref}; marker edges (mm): {marker_edge_lengths(geometry)}', flush=True)
        print(f'Saved geometry: {destination}', flush=True)

    complete = len(results) == len(summaries)
    if batch:
        write_json(output / 'marker_calibration_quality.json', {
            'passed': all(row['passed'] for row in summaries.values()), 'targets': summaries,
            'missing_counts': missing,
        })
        print(f'Results: {output}', flush=True)
    if metadata and metadata.get('calibration_type') == 'marker_geometry':
        metadata['calibration_complete'] = complete
        if batch:
            metadata['geometry_results'] = results
        elif complete:
            metadata['geometry_result'] = results[config['marker']['reference_marker_id']]
        else:
            metadata.pop('geometry_result', None)
        if complete:
            metadata.pop('capture_supplement', None)
        elif missing:
            metadata['capture_supplement'] = {
                'minimum': minimum, 'accepted_counts': counts,
                'missing_counts': missing, 'saved_views': len(metadata['saved_views']),
                'disconnected_ids': disconnected, 'open_group_on_resume': True,
            }
            metadata['capture_complete'] = False
        try:
            write_json(session / 'capture_metadata.json', metadata)
        except OSError as error:
            if not complete:
                raise
            print(f'Geometry saved, but could not update capture session status: {error}', file=sys.stderr, flush=True)
    if missing:
        print('CALIBRATION_MARKER_SUPPLEMENT=' + json.dumps({'missing_counts': missing}), flush=True)
        print(f'有效训练图目标为每个 ID 至少 {minimum} 张。请续拍补齐：{missing}。', file=sys.stderr, flush=True)
    return 0 if complete else 1


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ('detect', 'calibrate') and args.session is None:
        parser.error('--session is required for detect/calibrate')
    if (args.camera_intrinsics and args.camera not in ('galaxy', 'galaxy_pair')) or (args.camera and args.command not in ('run', 'capture')):
        parser.error('--camera-intrinsics applies only to Galaxy capture')
    output = None
    try:
        if args.ssh:
            return run_workflow(args, PROJECT_ROOT, marker=True)
        config = load_config(args.config, args.marker_references)
        select_capture_camera(config, args.camera, args.camera_intrinsics)
        marker = config['marker']
        model = marker['geometry_model']
        measured = None
        if args.marker_edges:
            if args.command not in ('run', 'calibrate'):
                raise ValueError('实测四边 BA 用于带棋盘格尺度的 Marker 标定。')
            measured = load_measured_edges(session_path(args.marker_edges), marker['ids'])
        if args.command in ('run', 'capture'):
            from .marker_session import capture_session

            session = session_path(args.session) if args.session is not None else timestamp_directory(PROJECT_ROOT / 'data', create=False)
            camera_path = session / 'camera_params.yml' if args.session is not None else config['camera_parameters']
            camera = load_camera(camera_path) if camera_path and (config['camera_parameters'] is not None or camera_path.is_file()) else None
            if config.get('targets'):
                for target in config['targets']:
                    print(f'参考码 {target["marker"]["reference_marker_id"]}，本棒 ID {target["marker"]["ids"]}', flush=True)
            print(f'共 {marker["expected_count"]} 个码。同一组内保持棋盘与各导航棒的相对位置固定，移动相机拍摄。'
                  '空格采样，P 上一组，N 下一组，S 暂停，Q 结束。', flush=True)
            captured = capture_session(config, session, camera, resume=args.session is not None)
            if not captured:
                print('No Marker images saved.', flush=True)
                return 0 if args.command == 'capture' else 1
            print(f'Saved {captured} images: {session}', flush=True)
            if args.command == 'capture':
                selection = f' --marker-references "{args.marker_references}"' if args.marker_references else ''
                print(f'Calibrate: python python/scripts/calibrate.py calibrate --config "{config["_config_path"]}"'
                      f'{selection} --session "{session}"')
                return 0
        else:
            session = session_path(args.session)
            if not session.is_dir():
                raise ValueError(f'Session does not exist: {session}')
        camera_path = config['camera_parameters']
        metadata_path = session / 'capture_metadata.json'
        metadata = None
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding='utf-8-sig'))
            if metadata.get('calibration_type') == 'marker_validation':
                raise ValueError('验证组不能用于几何标定，请点击「复核验证会话」。')
            if metadata.get('calibration_type') == 'marker_geometry':
                camera_path = session / 'camera_params.yml'
                validate_capture_targets(marker, metadata.get('marker', {}))
                if metadata.get('marker', {}).get('dictionary') != config['marker']['dictionary']:
                    raise ValueError('Configured dictionary differs from the captured marker dictionary')
                if 'capture_group' in metadata and (
                        (args.command == 'run' and config.get('_capture_paused')) or
                        (args.command != 'detect' and not metadata.get('capture_complete'))):
                    if args.command == 'run':
                        if os.environ.get('CALIBRATION_EMBEDDED') == '1':
                            print('CALIBRATION_MARKER_PHASE=paused', flush=True)
                        print(f'Partial capture saved. Resume session: {session}', flush=True)
                        return 0
                    raise ValueError('Grouped capture is incomplete. Resume this session and follow the coverage prompts.')
        if args.command != 'detect' and os.environ.get('CALIBRATION_EMBEDDED') == '1':
            print('CALIBRATION_MARKER_PHASE=solve', flush=True)
        camera = load_camera(camera_path)
        output = timestamp_directory(PROJECT_ROOT / 'output')
        (output / 'camera_intrinsics.yml').write_bytes(camera_path.read_bytes())
        if measured is not None:
            write_json(output / 'measured_marker_edges.json', {'marker_edge_lengths_mm': measured})
        write_json(output / 'marker_workflow.json', {
            'config': str(config['_config_path']), 'session': str(session),
            'camera_parameters': str(camera_path),
            'marker': dict(marker, geometry_model='measured_edges' if measured is not None else model),
            'calibration': config['calibration'],
            'output': ([target['output'] for target in config['targets']] if config.get('targets') else config['output']),
        })
        print(f'Results: {output}', flush=True)
        views, _, dropped, rejected = detect_session(
            session, config, camera, output / 'detections')
        print(f'Detected target IDs: {sorted({mid for view in views for mid in view["corners"]})}', flush=True)
        if args.command == 'detect':
            return 0
        return solve_targets(session, metadata, config, camera, measured, output, views, dropped, rejected)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, ImportError, cv2.error) as error:
        if output is not None:
            write_json(output / 'marker_calibration_error.json', {'passed': False, 'error': str(error)})
        print(f'Error: {error}', file=sys.stderr, flush=True)
        return 1
