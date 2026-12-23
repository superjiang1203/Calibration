"""Configured image detection, fixed camera parameters and server-compatible YAML."""

from __future__ import annotations

import json
import uuid
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from ..session_storage import write_image, write_json
from ..sensor_intrinsics.detection import prepare_gray8
from ..workflow.config import PROJECT_ROOT, marker_profiles, validate_sensor_profile
from .optical_corners import optical_sigma, refine_grid, session_optics

DEFAULT_CONFIG = PROJECT_ROOT / 'configs' / 'markers' / 'double_cube_82_90.json'
DEFAULT_OPTIONS = {
    'min_views': 15, 'min_group_views': 10, 'min_groups': 5, 'min_marker_views': 5, 'min_pair_views': 3,
    'max_board_pnp_rmse_px': 0.5, 'max_observation_rmse_px': 2.0,
    'max_validation_rmse_px': 3.0, 'max_outlier_fraction': 0.2,
    'min_view_angle_deg': 10.0, 'max_nfev': 500,
}


def _upgrade_capture_plan(target):
    """Recognize both earlier six-group plans without changing captured poses."""
    if target.get('reference_marker_id') not in (54, 32, 23, 14) or len(target.get('ids', [])) != 9:
        return target
    t, a, b, c, d, e, f, g, h = target['ids']
    if target.get('capture_groups') not in (
            [[t, a, b, g], [a, b, g], [b, g, h], [t, c, e], [c, d, e], [d, e, f]],
            [[t, a, b, e], [a, b, e], [b, e, f], [t, c, g], [c, d, g], [d, g, h]]):
        return target
    return dict(target, capture_groups=[[t], [t, a, e], [a, e, b], [b, f, c], [c, g, d], [d, h, a]])


def validate_capture_targets(marker, captured_marker):
    """Never mix target membership, reference frames or plans across batch sessions."""
    if marker.get('targets') or captured_marker.get('targets'):
        upgraded = [_upgrade_capture_plan(t) for t in captured_marker.get('targets', [])]
        if upgraded and upgraded == marker.get('targets') and upgraded != captured_marker['targets']:
            captured_marker.update(targets=upgraded, capture_groups=marker['capture_groups'])
        for key in ('targets', 'checkerboard', 'dictionary'):
            if marker.get(key) != captured_marker.get(key):
                raise ValueError('本次选中的导航棒、分组或棋盘与采集会话不一致，请恢复原配置和勾选范围。')
    elif captured_marker.get('ids') and set(marker['ids']) != set(captured_marker['ids']):
        raise ValueError('当前导航棒 ID 与采集会话不一致。')


def _load_batch(path, references):
    profiles = marker_profiles(path.parent)
    try:
        selected = [int(value) for value in references.split(',')]
    except ValueError as error:
        raise ValueError('请使用逗号分隔的导航棒参考 ID。') from error
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= profiles.keys():
        raise ValueError(f'所选参考 ID 不可重复，且必须属于 {sorted(profiles)}。')
    targets = [load_config(profiles[ref]['path']) for ref in sorted(selected, reverse=True)]
    chosen = ','.join(str(cfg['marker']['reference_marker_id']) for cfg in targets)
    first = targets[0]
    if len(targets) == 1:
        return dict(first, _config_path=path, _marker_references=chosen)

    # All rods share one physical camera. Use an available calibration copy.
    first = dict(first)
    for cfg in targets:
        source = cfg['camera_parameters']
        if source and source.is_file():
            first['camera_parameters'] = source
            break
    markers = [cfg['marker'] for cfg in targets]
    for cfg in targets:
        if any(cfg[key] != first[key] for key in ('sensor_config', 'calibration')):
            raise ValueError('同拍需要一致的相机和标定选项。')
        if not cfg['marker'].get('capture_groups') or any(
                cfg['marker'][key] != first['marker'][key] for key in ('dictionary', 'checkerboard')):
            raise ValueError('同拍需要每支棒都有分组计划，并使用相同的码字典和棋盘。')
    ids = [mid for marker in markers for mid in marker['ids']]
    overlapping = sorted(mid for mid, count in Counter(ids).items() if count > 1)
    if overlapping:
        raise ValueError(f'同拍的导航棒不能共用 Marker ID：{overlapping}。')
    if len({cfg['output']['filename'].casefold() for cfg in targets}) != len(targets):
        raise ValueError('同拍的导航棒必须分别指定不同的输出文件名。')
    plans = [dict(ids=m['ids'], reference_marker_id=m['reference_marker_id'],
                  capture_groups=m['capture_groups']) for m in markers]
    groups = [[mid for pool in group for mid in pool] for group in zip(*(m['capture_groups'] for m in markers))]
    combined = dict(first['marker'], ids=ids, expected_count=len(ids), capture_groups=groups, targets=plans)
    return dict(first, _config_path=path, _marker_references=chosen, marker=combined, targets=targets, output={})


def load_config(path, references=None):
    path = Path(path)
    path = (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
    if references is not None:
        return _load_batch(path, references)
    config = json.loads(path.read_text(encoding='utf-8-sig'))
    allowed = {'schema_version', 'mode', 'sensor_config', 'camera_parameters', 'marker', 'calibration', 'output'}
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError('Unknown marker workflow keys')
    if config.get('schema_version') != 2 or config.get('mode') != 'marker_geometry':
        raise ValueError('Expected schema_version 2 and mode marker_geometry')
    def resolve_config_path(key):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f'{key} must be a path string')
        value = Path(config[key])
        return (value if value.is_absolute() else path.parent / value).resolve()

    profile_path = config['sensor_config'] = resolve_config_path('sensor_config')
    config['sensor'] = validate_sensor_profile(json.loads(profile_path.read_text(encoding='utf-8-sig')), profile_path, 'marker_camera')
    config['camera_parameters'] = (
        None if config['sensor']['sensor_type'] == 'vcamera' else resolve_config_path('camera_parameters')
    )
    marker = config['marker']
    if set(marker) - {'dictionary', 'expected_count', 'ids', 'reference_marker_id', 'length_source', 'geometry_model', 'checkerboard', 'capture_groups', 'capture_layers', 'capture_side_ring'}:
        raise ValueError('Unknown marker settings')
    if marker.setdefault('geometry_model', 'square') != 'square':
        raise ValueError('Use the default square model or supply measured edges through the calibration workflow')
    board = marker.get('checkerboard')
    if not isinstance(board, dict) or set(board) != {'pattern_cols', 'pattern_rows', 'square_size_mm'}:
        raise ValueError('Marker geometry calibration requires a checkerboard with pattern_cols, pattern_rows and square_size_mm')
    if any(type(board[key]) is not int or board[key] < 3 for key in ('pattern_cols', 'pattern_rows')):
        raise ValueError('Checkerboard pattern must have at least 3 x 3 inner corners')
    spacing = board['square_size_mm']
    if type(spacing) not in (int, float) or not np.isfinite(spacing) or spacing <= 0:
        raise ValueError('Checkerboard square_size_mm must be positive and finite')
    marker['length_source'] = f'checkerboard_{spacing:g}_mm'
    count = marker.get('expected_count')
    if type(count) is not int or count < 1:
        raise ValueError('marker.expected_count must be a positive integer')
    dictionary = getattr(cv2.aruco, marker['dictionary'], None)
    if dictionary is None:
        raise ValueError('Unsupported ArUco dictionary')
    dictionary_size = len(cv2.aruco.getPredefinedDictionary(dictionary).bytesList)
    ids = marker.get('ids')
    if count > dictionary_size:
        raise ValueError('marker.expected_count exceeds dictionary size')
    if (not isinstance(ids, list) or len(ids) != count or
            any(type(mid) is not int or not 0 <= mid < dictionary_size for mid in ids) or
            len(set(ids)) != count):
        raise ValueError(f'marker.ids must contain {count} unique dictionary IDs')
    reference = marker.get('reference_marker_id')
    if type(reference) is not int or reference not in ids:
        raise ValueError('Invalid reference_marker_id')
    options = config.get('calibration', {})
    if not isinstance(options, dict) or set(options) - (set(DEFAULT_OPTIONS) | {'validation_stride'}):
        raise ValueError('Unknown marker calibration options')
    options = dict(DEFAULT_OPTIONS, **{key: value for key, value in options.items() if key != 'validation_stride'})
    for key, value in options.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be positive and finite')
    for key in ('min_views', 'min_group_views', 'min_groups', 'min_marker_views', 'min_pair_views', 'max_nfev'):
        if type(options[key]) is not int:
            raise ValueError(f'{key} must be an integer')
    if options['min_views'] < 3 or options['min_marker_views'] < 3 or options['min_pair_views'] < 2:
        raise ValueError('Insufficient coverage settings')
    if options['min_group_views'] < 4:
        raise ValueError('min_group_views must be at least 4')
    groups = marker.get('capture_groups')
    layers = marker.get('capture_layers')
    if layers is not None:
        if (groups is not None or options['min_groups'] != 5
                or not isinstance(layers, list) or len(layers) != 2
                or any(not isinstance(layer, list) or len(layer) != 4
                       or any(type(mid) is not int for mid in layer) for layer in layers)
                or len(set(layers[0] + layers[1])) != 8
                or set(layers[0] + layers[1]) != set(ids) - {reference}):
            raise ValueError('marker.capture_layers requires two ordered rings of four side IDs and a separate top ID')
    ring = marker.get('capture_side_ring')
    if ring is not None and (layers is None or not isinstance(ring, list) or len(ring) != 8
                             or any(type(mid) is not int for mid in ring)
                             or ring[::2] != layers[0] or set(ring[1::2]) != set(layers[1])):
        raise ValueError('marker.capture_side_ring must alternate upper and lower IDs in physical order, starting at the first upper ID')
    if groups is not None:
        if (not isinstance(groups, list) or len(groups) != options['min_groups']
                or any(not isinstance(group, list) or (len(group) < 2 and not (index == 0 and group == [reference]))
                       or any(type(mid) is not int or mid not in ids for mid in group)
                       or len(set(group)) != len(group) for index, group in enumerate(groups))):
            raise ValueError('Invalid marker.capture_groups')
        if reference not in groups[0] or set().union(*map(set, groups)) != set(ids):
            raise ValueError('Capture plan needs the reference in group 1 and full ID coverage')
    if options['max_outlier_fraction'] >= 0.5:
        raise ValueError('Invalid outlier fraction')
    output = config['output']
    if set(output) - {'filename', 'instrument', 'tip_offset'}:
        raise ValueError('Unknown output settings')
    name = output['filename']
    if not isinstance(name, str) or Path(name).name != name or Path(name).suffix not in ('.yaml', '.yml'):
        raise ValueError('output.filename must be a YAML filename')
    instrument = output['instrument']
    if not isinstance(instrument, dict) or instrument.get('model') != 'marked_object':
        raise ValueError('Geometry-only calibration requires instrument.model marked_object')
    if instrument.get('marker_dictionary') != marker['dictionary']:
        raise ValueError('Output and detection dictionaries must match')
    tip = np.asarray(output['tip_offset'], np.float64)
    if tip.shape != (3,) or not np.isfinite(tip).all():
        raise ValueError('tip_offset must contain three finite values')
    config['calibration'], config['_config_path'] = options, path
    return config


def select_capture_camera(config, vendor, intrinsics):
    if vendor == "galaxy_pair":
        from ..stereo_calibration.rig import FILES, StereoRig, pair_profile
        if not intrinsics:
            raise ValueError("Galaxy Stereo 几何采集需要指定双目外参结果目录。")
        rig = StereoRig.load(PROJECT_ROOT / intrinsics)
        profile = pair_profile()
        config.update(rig=rig, sensor=profile["sensors"][0], stereo_profile=profile,
                      camera_parameters=rig.folder / FILES[0])
        return
    if vendor is not None:
        name = {"galaxy": "galaxy.json", "vcamera": "vcamera_color.json"}[vendor]
        profile = PROJECT_ROOT / "configs/cameras" / name
        config["sensor"] = validate_sensor_profile(json.loads(profile.read_text(encoding="utf-8-sig")), profile, "marker_camera")
    if config["sensor"]["sensor_type"] == "vcamera":
        config["camera_parameters"] = None
    elif intrinsics is not None:
        config["camera_parameters"] = (PROJECT_ROOT / intrinsics).resolve()
    elif config["camera_parameters"] is None:
        raise ValueError("使用 Galaxy 时需要对应的内参 YAML。")


def load_camera(path):
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise ValueError(f'Cannot open camera parameters: {path}')
    try:
        def matrix(names):
            for name in names:
                node = storage.getNode(name)
                if not node.empty():
                    return np.asarray(node.mat(), np.float64)
            raise ValueError(f'Camera parameters missing one of {names}')
        k = matrix(('camera_matrix', 'intrinsics'))
        d = matrix(('distortion_coefficients', 'dist_coeffs', 'distortion')).reshape(-1)
        sizes = [(storage.getNode(a), storage.getNode(b)) for a, b in
                 [('image_width', 'image_height'), ('width', 'height')]]
        size = next(([int(a.real()), int(b.real())] for a, b in sizes if not a.empty() and not b.empty()), None)
    finally:
        storage.release()
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError('Invalid camera matrix')
    if d.size not in (4, 5, 8, 12, 14) or not np.isfinite(d).all():
        raise ValueError('Invalid distortion coefficients')
    if size is None or min(size) <= 0:
        raise ValueError('Camera YAML must specify calibrated image_width/image_height; image scaling is not inferred')
    return {'matrix': k, 'distortion': d, 'image_size': size}


def create_detector(dictionary, *, preview=False):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = (cv2.aruco.CORNER_REFINE_NONE if preview else cv2.aruco.CORNER_REFINE_CONTOUR)
    params.cornerRefinementWinSize = 2
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 33
    params.adaptiveThreshWinSizeStep = 10
    params.adaptiveThreshConstant = 7
    params.useAruco3Detection = False
    params.minMarkerPerimeterRate = 0.01
    params.maxMarkerPerimeterRate = 2.0
    params.minSideLengthCanonicalImg = 16
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), params)


def detection_gray(image):
    """Adjust thresholding intensity for dim captures without changing pixel geometry."""
    gray = prepare_gray8(image)
    # Equivalent linear percentile for Mono8 without partitioning a frame copy.
    counts = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    rank = .99 * (gray.size - 1)
    lower = int(rank)
    lo, hi = np.searchsorted(counts.cumsum(dtype=np.float64), [lower + 1, int(np.ceil(rank)) + 1])
    high = lo + (rank - lower) * (hi - lo)
    if 0 < high < 160:
        gray = cv2.convertScaleAbs(gray, alpha=min(4.0, 220.0 / high))
    return gray


def preview_gray(image, maximum):
    gray = prepare_gray8(image)
    factor = min(1., maximum / max(gray.shape))
    if factor < 1:
        gray = cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    return detection_gray(gray)


def rescale_corners(points, source, destination):
    scale = np.asarray(destination.shape[1::-1]) / source.shape[1::-1]
    return (points + .5) * scale - .5


def detect(image, detector, optics=None, unresolved=None):
    corners, duplicates = detect_gray(detection_gray(image), detector)
    return refine_marker_corners(prepare_gray8(image), corners, optics, unresolved), duplicates


def refine_marker_corners(gray, corners, optics=None, unresolved=None):
    """Refine decoded outer corners in original-pixel ROIs, without temporal filtering."""
    refined = {}
    sigma = optical_sigma(optics) if optics else None
    height, width = gray.shape
    for mid, points in corners.items():
        points = np.asarray(points, np.float32).reshape(4, 2)
        shortest = float(np.min(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)))
        window = max(2, min(5, int(shortest / 8)))
        padding = window * 2 + 3
        x0, y0 = np.maximum(0, np.floor(points.min(axis=0)).astype(int) - padding)
        x1, y1 = np.minimum([width, height], np.ceil(points.max(axis=0)).astype(int) + padding + 1)
        patch = gray[y0:y1, x0:x1]
        local = points - [x0, y0]
        if (min(patch.shape) <= window * 2 + 4 or np.any(local < window + 1) or
                np.any(local >= np.array([patch.shape[1], patch.shape[0]]) - window - 1)):
            refined[mid] = points.astype(np.float64)
            continue
        # Small spatial denoising only; it never averages different camera frames.
        patch = cv2.GaussianBlur(patch, (3, 3), 0.6)
        candidate = cv2.cornerSubPix(patch, np.ascontiguousarray(local, np.float32).reshape(4, 1, 2),
                                      (window, window), (-1, -1),
                                      (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
        candidate = candidate.reshape(4, 2).astype(np.float64) + [x0, y0]
        valid = (np.isfinite(candidate).all() and
                 np.max(np.linalg.norm(candidate - points, axis=1)) <= window * 1.5 and
                 cv2.isContourConvex(candidate.astype(np.float32)))
        refined[mid] = candidate if valid else points.astype(np.float64)
    if sigma is not None:
        for mid in list(refined):
            fit = refine_grid(gray, mid, refined[mid], sigma)
            if fit is None:
                if unresolved is not None:
                    unresolved.append(mid)
                del refined[mid]
            else:
                refined[mid] = fit
    return refined


def detect_gray(gray, detector):
    """Detect on an already prepared image, sharing normalization with rendering."""
    try:
        corners, ids, _ = detector.detectMarkers(gray)
    except cv2.error as error:
        # OpenCV contour refinement can fail on degenerate contours in noisy frames.
        if 'nContours' not in str(error):
            raise
        parameters = detector.getDetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        retry = cv2.aruco.ArucoDetector(detector.getDictionary(), parameters)
        corners, ids, _ = retry.detectMarkers(gray)
    if ids is None:
        return {}, []
    counts = Counter(int(mid) for mid in ids.ravel())
    duplicates = sorted(mid for mid, count in counts.items() if count > 1)
    return {int(mid): points.reshape(4, 2).astype(np.float64) for mid, points in zip(ids.ravel(), corners)
            if int(mid) not in duplicates}, duplicates


def detect_session(session, config, camera, preview_dir=None):
    session = Path(session)
    metadata_file = session / 'capture_metadata.json'
    group_data = {}
    metadata = None
    capture_split = None
    rig = None
    if metadata_file.is_file():
        metadata = json.loads(metadata_file.read_text(encoding='utf-8-sig'))
        images = metadata.get('images', {})
        if "stereo" in metadata:
            from ..stereo_calibration.rig import StereoRig
            rig = StereoRig.load(session)
            if any(not np.array_equal(camera[key], rig.cameras[0][key]) for key in ("matrix", "distortion", "image_size")):
                raise ValueError("会话左相机内参与双目模型不一致。")
            pairs = {row["image"]: row for row in metadata["saved_views"]}
            names = images["marker_camera"]
            if (len(pairs) != len(metadata["saved_views"]) or len(pairs) != len(names)
                    or set(pairs) != set(names) or len({v["right_image"] for v in pairs.values()}) != len(names)):
                raise ValueError("双目帧对缺失或重复。")
            if preview_dir:
                rig.copy_to(preview_dir.parent)
        capture_split = metadata.get('capture_split')
        if 'capture_group' in metadata or capture_split is not None:
            group_data = {(session / record['image']).resolve():
                          {'group': record.get('group', 0),
                           'split': record['split'] if capture_split is not None else 'train'}
                          for record in metadata['saved_views']}
            if any(entry['split'] not in ('train', 'test') for entry in group_data.values()):
                raise ValueError('Invalid calibration or validation split in capture metadata')
        if not isinstance(images, dict) or len(images) != 1:
            raise ValueError('Select one raw sensor image directory, or a marker capture session')
        paths = [(session / name).resolve() for name in next(iter(images.values()))]
        if any(not path.is_relative_to(session.resolve()) for path in paths):
            raise ValueError('Image path escapes session')
    else:
        paths = sorted(path for path in session.iterdir() if path.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))
    if not paths:
        raise ValueError(f'No images in {session}')
    detector = create_detector(config['marker']['dictionary'])
    validation = config.get('capture_type') == 'marker_validation'
    optics = session_optics(config.get('sensor', {}), config['marker']['dictionary'], metadata,
                            geometry=config['marker'] if validation else None)
    if rig:
        other_sensor = metadata["sensors"][1]
        right_optics = session_optics(other_sensor, config["marker"]["dictionary"],
                                      geometry=config["marker"] if validation else None)
    config['_applied_optics'] = optics
    if optics:
        print(f"ArUco grid fit: {optics['lens']}, F/{optics['f_number']:g}", flush=True)
    views, dropped, rejected = [], [], []
    for path in paths:
        if (group_data or capture_split is not None) and path not in group_data:
            raise ValueError(f'Grouped image is missing its capture metadata: {path}')
        placement = {'group': 0, 'split': 'train', **group_data.get(path, {})}
        info = {'image': str(path), **placement}
        try:
            raw = np.fromfile(path, np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
        except (OSError, cv2.error):
            image = None
        if image is None:
            dropped.append(dict(info, reason='unreadable_image'))
            continue
        size = [image.shape[1], image.shape[0]]
        if size != camera['image_size']:
            raise ValueError(f'Image size {size} != calibrated size {camera["image_size"]}: {path}')
        unresolved = []
        corners, duplicates = detect(image, detector, optics, unresolved)
        rejected.extend(dict(info, id=mid, reason='unresolved_marker_grid') for mid in unresolved
                        if mid in config['marker']['ids'])
        pair = {}
        if rig is not None:
            row = pairs[path.relative_to(session.resolve()).as_posix()]
            other = (session / row["right_image"]).resolve()
            if other == path or not other.is_relative_to(session.resolve()) or not other.is_file():
                raise ValueError(f"无效右图路径 {other}")
            delta = abs(row["right_host_timestamp_us"] - row["frame_host_timestamp_us"]) / 1000
            if not np.isfinite(delta) or delta > metadata["stereo"]["max_pair_delta_ms"]:
                dropped.append(dict(info, reason="host_pair_time_limit"))
                continue
            raw = cv2.imdecode(np.fromfile(other, np.uint8), cv2.IMREAD_UNCHANGED)
            if raw is None:
                dropped.append(dict(info, reason="unreadable_right_image"))
                continue
            rig.check_image(1, raw)
            rc, dup = detect(raw, detector, right_optics)
            for mid in (corners.keys() ^ rc.keys()) | set(dup):
                if mid in config["marker"]["ids"]:
                    rejected.append(dict(info, id=mid, reason="no_unique_stereo_match"))
            corners = {mid: pts for mid, pts in corners.items() if mid in rc}
            pair.update(right_image=str(other), right_corners=rc, rig=rig)
            if preview_dir:
                display = cv2.cvtColor(detection_gray(raw), cv2.COLOR_GRAY2BGR)
                if rc:
                    cv2.aruco.drawDetectedMarkers(display, [p.astype(np.float32).reshape(1, 4, 2) for p in rc.values()],
                                                  np.array(list(rc), np.int32).reshape(-1, 1))
                scale = min(1., 1600 / max(display.shape[:2]))
                write_image(preview_dir / "right" / other.name, cv2.resize(display, None, fx=scale, fy=scale))
        views.append(dict(info, corners=corners, **pair))
        rejected.extend(dict(info, id=mid, reason='duplicate_marker_id') for mid in duplicates)
        if preview_dir is not None:
            preview = cv2.cvtColor(detection_gray(image), cv2.COLOR_GRAY2BGR)
            if corners:
                cv2.aruco.drawDetectedMarkers(preview, [p.astype(np.float32).reshape(1, 4, 2) for p in corners.values()],
                                              np.array(list(corners), np.int32).reshape(-1, 1))
            factor = min(1, 1600 / max(preview.shape[:2]))
            preview = cv2.resize(preview, None, fx=factor, fy=factor)
            write_image(preview_dir / (path.stem + '.png'), preview)
        print(f'{path.name}: IDs={sorted(corners)}', flush=True)
    ids = config['marker']['ids']
    selected = []
    for view in views:
        corners = {mid: points for mid, points in view['corners'].items() if mid in ids}
        if corners:
            selected.append(dict(view, corners=corners))
        else:
            dropped.append({key: view[key] for key in ('image', 'group', 'split')} |
                           {'reason': 'no_detected_target_ids'})
    return selected, sorted(ids), dropped, rejected


class FlowSequence(list):
    pass


class GeometryDumper(yaml.SafeDumper):
    pass


GeometryDumper.add_representer(FlowSequence, lambda dumper, values: dumper.represent_sequence('tag:yaml.org,2002:seq', values, flow_style=True))


def marker_edge_lengths(geometry):
    result = {}
    for mid, corners in sorted(geometry.items()):
        points = np.asarray(corners, dtype=float)
        top, right, bottom, left = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        result[mid] = dict(top=float(top), bottom=float(bottom), left=float(left), right=float(right))
    return result


def save_geometry(path, geometry, reference, config, *,
                  optimization_method, reference_marker_length_fixed=False, optics=None):
    document = {'schema_version': 1, 'instrument': dict(config['output']['instrument']),
                'marker_positions': {mid: [FlowSequence(float(v) for v in point) for point in geometry[mid]] for mid in sorted(geometry)},
                'tip_offset': FlowSequence(config['output']['tip_offset']),
                'marker_edge_lengths_mm': marker_edge_lengths(geometry),
                'reference_marker_id': reference,
                'optimization_method': optimization_method,
                'scale_source': config['marker']['length_source'],
                'reference_marker_length_fixed': bool(reference_marker_length_fixed),
                'tip_offset_source': 'configured_not_calibrated'}
    if optics:
        document['marker_optics'] = dict(optics)
    temporary = path.with_name(f'.{path.stem}.{uuid.uuid4().hex}{path.suffix}')
    try:
        temporary.write_text(yaml.dump(document, Dumper=GeometryDumper, allow_unicode=True, sort_keys=False), encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
def result_path(directory, filename):
    """Read previously generated reports with the old dataset prefix."""
    path = directory / filename
    if path.exists():
        return path
    legacy = directory / filename.replace("marker_", "C_", 1)
    return legacy if legacy.exists() else path
