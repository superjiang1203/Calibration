"""Configured ArUco capture, detection and instrument geometry calibration."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from ..session_storage import session_path, timestamp_directory, write_json
from ..remote import add_target_arguments, run_workflow
from ..workflow.config import PROJECT_ROOT
from .marker_io import DEFAULT_CONFIG, detect_session, load_camera, load_config, marker_edge_lengths, save_geometry, select_capture_camera


def build_parser():
    parser = argparse.ArgumentParser(description='ArUco 靶标标定：PnP 共视投票、正方形或矩形 BA、YAML 输出')
    parser.add_argument('command', nargs='?', default='run', choices=('run', 'capture', 'detect', 'calibrate'))
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='运行配置 JSON')
    parser.add_argument('--session', type=Path, help='detect/calibrate 读取图像；run/capture 续采现有靶标会话')
    parser.add_argument('--camera', choices=('galaxy', 'vcamera'))
    parser.add_argument('--camera-intrinsics', type=Path)
    parser.add_argument('--marker-edges', type=Path, help='实测四边长 JSON，单位 mm')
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


def rectangle_failure_details(report, options):
    descriptions = {
        'solver_converged': '求解器未收敛',
        'validation_marker_coverage': '留出图未覆盖所有靶标码',
        'positive_depth': '有角点处于相机后方',
        'viewing_diversity': f'有靶标码的视角跨度小于 {options["min_view_angle_deg"]:g}°',
        'dimension_bounds_inactive': '有靶标码的形状参数触及约束边界',
    }
    details = []
    for check, observations, label, key in (
        ('training_reprojection', 'training_observations', '训练码', 'max_observation_rmse_px'),
        ('validation_reprojection', 'validation_observations', '留出码', 'max_validation_rmse_px'),
        ('checkerboard_reprojection', 'checkerboard_observations', '棋盘格内点', 'max_observation_rmse_px'),
    ):
        if report['checks'][check]:
            continue
        records = report[observations]
        worst = max(records, key=lambda observation: observation['rmse_px'])
        limit = options[key]
        count = sum(observation['rmse_px'] > limit for observation in records)
        location = f'第 {worst["group"] + 1} 组 {Path(worst["image"]).name}'
        if 'id' in worst:
            location += f' ID {worst["id"]}'
        details.append(f'{label} RMS 超限 {count}/{len(records)}，最大 {worst["rmse_px"]:.3f} px'
                       f'（上限 {limit:g} px，{location}）')
    details.extend(message for check, message in descriptions.items() if not report['checks'][check])
    return '。'.join(details)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ('detect', 'calibrate') and args.session is None:
        parser.error('--session is required for detect/calibrate')
    if (args.camera_intrinsics and args.camera != 'galaxy') or (args.camera and args.command not in ('run', 'capture')):
        parser.error('--camera-intrinsics applies only to Galaxy capture')
    output = None
    try:
        if args.ssh:
            return run_workflow(args, PROJECT_ROOT, marker=True)
        config = load_config(args.config)
        select_capture_camera(config, args.camera, args.camera_intrinsics)
        marker = config['marker']
        model = marker['geometry_model']
        length = marker.get('reference_marker_length_mm')
        board = marker.get('checkerboard')
        measured = None
        if args.marker_edges:
            if not board or args.command not in ('run', 'calibrate'):
                raise ValueError('实测四边 BA 用于带棋盘格尺度的 Marker 标定。')
            measured = load_measured_edges(session_path(args.marker_edges), marker['ids'])
        if length is None and board is None and args.command in ('run', 'calibrate'):
            raise ValueError('Set marker.reference_marker_length_mm to the measured decoded width of the reference marker before calibration')
        if args.command in ('run', 'capture'):
            from .marker_session import capture_session

            session = session_path(args.session) if args.session is not None else timestamp_directory(PROJECT_ROOT / 'data', create=False)
            camera_path = session / 'camera_params.yml' if args.session is not None else config['camera_parameters']
            camera = load_camera(camera_path) if camera_path and (config['camera_parameters'] is not None or camera_path.is_file()) else None
            if board and marker.get('capture_groups'):
                print(f'候选组顺序：{marker["capture_groups"]}。同一组内保持棋盘与靶标的相对位置固定。'
                      '空格采样，P 上一组，N 下一组，S 暂停，Q 结束。', flush=True)
            print(f'Rotate and tilt the target; cover all {marker["expected_count"]} IDs with overlapping views. SPACE saves; Q/ESC finishes.', flush=True)
            captured = capture_session(config, session, camera, resume=args.session is not None)
            if not captured:
                print('No Marker images saved.', flush=True)
                return 0 if args.command == 'capture' else 1
            print(f'Saved {captured} images: {session}', flush=True)
            if args.command == 'capture':
                print(f'Calibrate: python python/scripts/calibrate_marker.py calibrate --config "{config["_config_path"]}" --session "{session}"')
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
            if metadata.get('calibration_type') == 'marker_geometry':
                camera_path = session / 'camera_params.yml'
                if metadata.get('marker', {}).get('dictionary') != config['marker']['dictionary']:
                    raise ValueError('Configured dictionary differs from the captured marker dictionary')
                if board and 'capture_group' in metadata and (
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
            'calibration': config['calibration'], 'output': config['output'],
        })
        print(f'Results: {output}', flush=True)
        views, ids, detections = detect_session(session, config, camera, output)
        print(f'Detected target IDs: {ids}', flush=True)
        if args.command == 'detect':
            return 0
        if board:
            from .checkerboard_geometry import calibrate_board_geometry

            geometry, _, reference, report = calibrate_board_geometry(
                views, ids, marker, camera, config['calibration'], output, measured)
            method = 'checkerboard_joint_measured_edges_ba' if measured is not None else 'checkerboard_joint_square_ba'
        else:
            from .geometry import calibrate

            geometry, _, reference, report = calibrate(
                views, ids, marker['reference_marker_id'], length, camera, config['calibration'], model=model)
            method = f'pnp_voting_independent_{model}_ba'
        report['scale_source'] = config['marker']['length_source']
        report['image_count'] = len(detections['images'])
        report.pop('marker_lengths_mm', None)
        report.pop('marker_dimensions_mm', None)
        edges = marker_edge_lengths(geometry)
        report['marker_edge_lengths_mm'] = edges
        write_json(output / 'marker_calibration_quality.json', report)
        print(f'Reference ID: {reference}; marker edges (mm): {edges}', flush=True)
        print(f'Quality checks: {report["checks"]}', flush=True)
        if board:
            minimum = report['minimum_export_training_images_per_id']
            accepted_counts = report['valid_training_images_per_id']
            insufficient = dict(report.get('supplement_ids', {}))
            insufficient.update({mid: count for mid, count in accepted_counts.items() if count < minimum})
            if report['export_allowed']:
                insufficient.update({mid: accepted_counts.get(mid, 0) for mid in ids if mid not in geometry})
            if insufficient:
                missing = {mid: max(1, minimum - count) for mid, count in insufficient.items()}
                if metadata and metadata.get('calibration_type') == 'marker_geometry':
                    metadata['capture_supplement'] = {
                        'minimum': minimum, 'accepted_counts': accepted_counts,
                        'missing_counts': missing, 'saved_views': len(metadata['saved_views']),
                        'disconnected_ids': report.get('disconnected_ids', []),
                        'open_group_on_resume': True,
                    }
                    metadata['calibration_complete'] = False
                    metadata['capture_complete'] = False
                    write_json(metadata_path, metadata)
                print('CALIBRATION_MARKER_SUPPLEMENT=' + json.dumps({'missing_counts': missing}), flush=True)
                print(f'有效训练图目标为每个 ID 至少 {minimum} 张。请续拍补齐：{missing}。', file=sys.stderr, flush=True)
                return 1
            if not report['passed']:
                print('几何文件可导出。诊断检查结果见 marker_calibration_quality.json。', flush=True)
                if report.get('validation_observations'):
                    print(rectangle_failure_details(report, config['calibration']), flush=True)
        elif not report['passed']:
            print('Calibration checks failed; quality report saved. No geometry YAML written.', file=sys.stderr)
            return 1
        destination = output / config['output']['filename']
        save_geometry(destination, geometry, reference, config,
                      optimization_method=method,
                      reference_marker_length_fixed=board is None and model == 'square')
        if metadata and metadata.get('calibration_type') == 'marker_geometry':
            metadata['calibration_complete'] = True
            metadata.pop('capture_supplement', None)
            metadata['geometry_result'] = str(destination)
            try:
                write_json(metadata_path, metadata)
            except OSError as error:
                print(f'Geometry saved, but could not update capture session status: {error}', file=sys.stderr, flush=True)
        print(f'Saved geometry: {destination}', flush=True)
        return 0
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, ImportError, cv2.error) as error:
        if output is not None:
            write_json(output / 'marker_calibration_error.json', {'passed': False, 'error': str(error)})
        print(f'Error: {error}', file=sys.stderr, flush=True)
        return 1
