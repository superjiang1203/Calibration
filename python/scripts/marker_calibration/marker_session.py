"""Capture raw ArUco views with the existing camera adapters and timestamp layout."""

from __future__ import annotations

import json
import shutil
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from itertools import combinations

import cv2
import numpy as np

from ..sensor_capture.sources import open_sources
from ..sensor_capture.preview_frames import PreviewFrames, update_rate
from ..session_storage import sensor_image_directories, utc_now_iso, write_image, write_json
from ..sensor_capture.preview import CaptureView
from .geometry import MIN_EXPORT_MARKER_IMAGES
from .marker_io import create_detector, detect_gray, detection_gray, preview_gray, validate_capture_targets


class StableLabels:
    """Display-only label hysteresis and a short, explicitly marked lost state."""

    def __init__(self, deadband_px=2.0, hold_seconds=0.35):
        self.deadband_px = deadband_px
        self.hold_seconds = hold_seconds
        self.labels = {}

    def update(self, corners, now=None):
        now = time.monotonic() if now is None else now
        for mid in list(self.labels):
            if now - self.labels[mid]['seen'] > self.hold_seconds:
                del self.labels[mid]
        for mid, points in corners.items():
            center = np.asarray(points).mean(axis=0)
            if mid not in self.labels:
                self.labels[mid] = {'position': center.copy(), 'seen': now}
            else:
                record = self.labels[mid]
                delta = center - record['position']
                distance = np.linalg.norm(delta)
                if distance > 40:
                    record['position'] = center.copy()
                elif distance > self.deadband_px:
                    record['position'] += 0.4 * delta
                record['seen'] = now
        return {mid: (tuple(np.rint(record['position']).astype(int)), mid in corners)
                for mid, record in self.labels.items()}


class CaptureGroups:
    """Track qualified markers, overlap and geometric baseline in each placement."""

    def __init__(self, marker, options, metadata, camera):
        from .checkerboard import object_board

        self.ordered_ids = marker['ids']
        self.ids = set(self.ordered_ids)
        self.reference = marker['reference_marker_id']
        layout = metadata.get('marker', marker)
        self.plan = layout.get('capture_groups')
        self.targets = layout.get('targets', [])
        self.target_ids = {target['reference_marker_id']: set(target['ids']) for target in self.targets}
        self.layers = layout.get('capture_layers')
        self.side_ring = layout.get('capture_side_ring')
        self.options = options
        self.metadata = metadata
        if camera is not None:
            self.set_camera(camera)
        spec = marker['checkerboard']
        self.pattern = (spec['pattern_cols'], spec['pattern_rows'])
        self.board = object_board(self.pattern, spec['square_size_mm'])

    @property
    def index(self):
        return self.metadata['capture_group']

    def set_camera(self, camera):
        self.k, self.d = camera['matrix'], camera['distortion']

    def records(self, group, split=None):
        return [record for record in self.metadata['saved_views']
                if record.get('capture_group', record['group']) == group
                and (split is None or record['split'] == split)]

    def placement_records(self):
        placement = self.metadata.get('capture_placement', self.index)
        return [record for record in self.records(self.index, 'train') if record['group'] == placement]

    def select_group(self, index):
        placements = (record['group'] for record in self.metadata['saved_views'])
        self.metadata['capture_placement'] = max(placements, default=-1) + 1
        self.metadata['capture_group'] = index

    @staticmethod
    def _candidate_pools(index, planned):
        # The two end faces of the four-ID opening group cannot form a pair.
        return [planned[:3], planned[1:]] if index == 0 and len(planned) == 4 else [planned]

    def _supplement_for(self, missing, plan, ids):
        disconnected = set(self.metadata.get('capture_supplement', {}).get('disconnected_ids', []))
        def adjacent(target):
            if ids[0] in (54, 32, 23, 14) and len(ids) == 9:
                upper, lower = ids[1:5], ids[5:]
                if target == ids[0]:
                    return upper
                if target in upper:
                    i = upper.index(target)
                    return [lower[i - 1], lower[i], ids[0], upper[(i + 1) % 4], upper[i - 1]]
                i = lower.index(target)
                return [upper[i], upper[(i + 1) % 4], lower[i - 1], lower[(i + 1) % 4]]
            return list(dict.fromkeys(mid for index, group in enumerate(plan)
                                      for pool in self._candidate_pools(index, group) if target in pool
                                      for mid in pool if mid != target))
        # Bridge the boundary of the reference component before requesting isolated faces.
        boundary = [mid for mid in missing if mid in disconnected and set(adjacent(mid)) - disconnected]
        target = max(boundary or missing, key=lambda mid: (missing[mid], -mid))
        neighbors = adjacent(target)
        if target in disconnected:
            neighbors.sort(key=lambda mid: mid in disconnected)
        return {'id': target, 'candidates': [target, *neighbors[:2]],
                'bridge_id': neighbors[0] if boundary else None}

    def supplemental_plan(self, missing):
        if not self.targets:
            if missing:
                return self._supplement_for(missing, self.plan, self.ordered_ids)
            groups = self.plan + [entry['candidates'] for entry in self.metadata.get('capture_extra_groups', [])]
            return {'id': None, 'candidates': groups[self.index][:3]}

        # A single extra placement can cover one deficient face per rod simultaneously.
        targets = []
        for target in self.targets:
            deficits = {mid: missing[mid] for mid in target['ids'] if mid in missing}
            if missing and not deficits:
                continue
            entry = (self._supplement_for(deficits, target['capture_groups'], target['ids']) if deficits
                     else {'id': None, 'candidates': target['ids']})
            targets.append(dict(entry, reference_marker_id=target['reference_marker_id']))
        return {'id': None, 'targets': targets, 'candidates': [mid for t in targets for mid in t['candidates']]}

    def _target_status(self, extras, missing, minimum):
        if self.index < len(self.plan):
            active = [{'reference_marker_id': t['reference_marker_id'], 'id': None,
                       'candidates': t['capture_groups'][self.index]} for t in self.targets]
        else:
            active = extras[self.index - len(self.plan)]['targets']
        frame_counts = Counter((r.get('capture_group', r['group']), ref)
                               for r in self.metadata['saved_views'] if r['split'] == 'train'
                               for ref in r['target_references'])
        ready_groups = sum(all(frame_counts[i, ref] >= self.options['min_group_views'] for ref in self.target_ids)
                           for i in range(len(self.plan)))
        progress = []
        for entry in active:
            ref, planned = entry['reference_marker_id'], entry['candidates']
            if entry['id'] is not None:
                pairs = [[entry['id'], mid] for mid in planned if mid != entry['id']]
            else:
                pairs = self._candidate_pools(self.index, planned)
            count = frame_counts[self.index, ref]
            bridge = entry.get('bridge_id')
            required = minimum
            if bridge is not None:
                observations = Counter(mid for r in self.placement_records() for mid in r['ids'])
                count = min(observations[entry['id']], observations[bridge])
                required = 3
            progress.append({
                'reference_marker_id': ref, 'images': count, 'minimum_images': required, 'ready': count >= required,
                'bridge_id': bridge,
                'planned_ids': planned, 'pair_candidates': pairs, 'supplemental_id': entry['id'],
                'missing_counts': {mid: n for mid, n in missing.items() if mid in self.target_ids[ref]},
            })
        return progress, ready_groups

    def planned_status(self):
        saved = self.metadata['saved_views']
        supplement = self.metadata.get('capture_supplement', {})
        minimum_per_id = supplement.get('minimum', MIN_EXPORT_MARKER_IMAGES)
        accepted = {int(mid): count for mid, count in supplement.get('accepted_counts', {}).items()}
        counts = Counter(accepted)
        counts.update(mid for record in saved[supplement.get('saved_views', 0):]
                      if record['split'] == 'train' for mid in record['ids'])
        counts = {mid: counts[mid] for mid in sorted(self.ids)}
        required = {int(mid): accepted.get(int(mid), 0) + missing
                    for mid, missing in supplement.get('missing_counts', {}).items()}
        deficits = {mid: max(minimum_per_id, required.get(mid, 0)) - count
                    for mid, count in counts.items()}
        missing = {mid: count for mid, count in deficits.items() if count > 0}
        extras = self.metadata.get('capture_extra_groups', [])
        groups = self.plan + [entry['candidates'] for entry in extras]
        minimum = self.options['min_group_views'] if self.index < len(self.plan) else 1
        planned = groups[self.index]
        group_images = len(self.records(self.index, 'train'))
        if self.targets:
            progress, ready_groups = self._target_status(extras, missing, minimum)
            pairs = [pool for t in progress for pool in t['pair_candidates']]
            optional = self.index >= len(self.plan) and all(t['supplemental_id'] is None for t in progress)
            ready = bool(group_images) if optional else all(t['ready'] for t in progress)
            total_train = min(sum(r['split'] == 'train' and ref in r['target_references'] for r in saved)
                              for ref in self.target_ids)
        else:
            pairs = self._candidate_pools(self.index, planned)
            ready = group_images >= minimum
            ready_groups = sum(len(self.records(i, 'train')) >= self.options['min_group_views']
                               for i in range(len(self.plan)))
            total_train = sum(record['split'] == 'train' for record in saved)
        next_plan = groups[self.index + 1] if self.index + 1 < len(groups) else []
        extra = self.supplemental_plan(missing) if not next_plan and ready else None
        return {
            **({'targets': progress} if self.targets else {}),
            'group': self.index + 1, 'images': group_images, 'minimum_images': minimum,
            'minimum_groups': len(self.plan), 'ready_groups': ready_groups, 'total_groups': len(groups),
            'ready': ready, 'can_previous': self.index > 0,
            'can_advance': ready and bool(next_plan or extra),
            'complete': ready_groups == len(self.plan) and not missing and total_train >= self.options['min_views']
                        and (not self.targets or all(t['ready'] for t in progress if t['bridge_id'] is not None)),
            'missing': list(missing), 'missing_counts': missing, 'counts': counts,
            'planned_ids': planned, 'pair_candidates': pairs, 'min_required_ids': 1,
            'pending_ids': [mid for mid in planned if mid in missing], 'bridge': [], 'previous': [],
            'next_ids': next_plan or (extra['candidates'] if extra else []), 'next_supplement': extra,
            'supplemental_id': extras[self.index - len(self.plan)]['id'] if self.index >= len(self.plan) else None,
        }

    def coverage(self, group, records=None):
        records = self.records(group) if records is None else records
        coverage = {}
        for mid in sorted(self.ids):
            train = [r['rays'][str(mid)] for r in records if r['split'] == 'train' and str(mid) in r['rays']]
            test = sum(mid in r['ids'] for r in records if r['split'] == 'test')
            angle = 0.0
            if len(train) >= 2:
                rays = np.asarray(train)
                angle = float(np.rad2deg(np.arccos(np.clip((rays @ rays.T).min(), -1, 1))))
            if train or test:
                coverage[mid] = (len(train), test, angle)
        return coverage

    def qualified(self, group):
        return {mid for mid, (train, _, angle) in self.coverage(group).items()
                if train >= self.options['min_marker_views']
                and angle >= self.options['min_view_angle_deg']}

    def side_plan(self, handoff):
        if self.side_ring:
            ring = self.side_ring
            sector = ring.index(handoff)
            forward = ring[:sector + 1][::-1]
            backward = [handoff, *ring[sector + 1:], ring[0]]
            route = min((forward, backward), key=len)
            sides = [[ring[index - 1], ring[index], ring[index + 1]] for index in range(0, 8, 2)]
            sides[0] = list(dict.fromkeys([*route, *sides[0]]))
            return [[self.reference, handoff], *sides]
        upper, lower = self.layers
        sector = upper.index(handoff) if handoff in upper else lower.index(handoff)
        route = [upper[index] for index in range(sector + 1)] if sector <= 2 else [upper[0], upper[3]]
        transition = list(dict.fromkeys([handoff, *reversed(route)]))
        if len(transition) == 1:
            transition.append(lower[0])
        side_groups = [[upper[index - 1], upper[index], lower[index]] for index in range(1, 4)]
        if lower[0] not in transition:
            side_groups[0].insert(1, lower[0])
        return [[self.reference, handoff], transition, *side_groups]

    def select_handoff(self):
        upper, lower = self.layers
        qualified = self.qualified(0)
        if self.reference not in qualified:
            return None
        if self.side_ring:
            ring = self.side_ring
            order = sorted(ring, key=lambda mid: min(ring.index(mid), len(ring) - ring.index(mid)))
        else:
            order = [mid for index in (0, 1, 3, 2) for mid in (upper[index], lower[index])]
        records = self.records(0)
        return next((mid for mid in order if mid in qualified and
                     self.connected_in_group(records, [self.reference, mid])), None)

    def connected_in_group(self, records, planned):
        pairs = Counter(
            (first, second)
            for record in records if record['split'] == 'train'
            for first, second in combinations(sorted(set(planned) & set(record['ids'])), 2)
        )
        connected = {planned[0]}
        while True:
            expanded = connected | {mid for pair, count in pairs.items()
                                    if count >= self.options['min_pair_views'] and connected.intersection(pair)
                                    for mid in pair}
            if expanded == connected:
                return connected == set(planned)
            connected = expanded

    def status(self):
        if self.plan:
            return self.planned_status()
        qualified = self.qualified(self.index)
        previous = set().union(*(self.qualified(i) for i in range(self.index)))
        records = self.records(self.index, 'train')
        missing = sorted(self.ids - previous - qualified)
        train_total = sum(r['split'] == 'train' for r in self.metadata['saved_views'])
        bridge = qualified & previous
        minimum = self.options['min_group_views']
        ready = len(records) >= minimum and len(qualified) >= 2 and (
            bool(bridge) if self.index else self.reference in qualified
        )
        plan = self.plan
        handoff = self.metadata.get('capture_handoff_id')
        if self.layers and self.index == 0:
            handoff = self.select_handoff()
        if self.layers and handoff is not None:
            plan = self.side_plan(handoff)
        planned = plan[self.index] if plan and self.index < len(plan) else []
        next_plan = plan[self.index + 1] if plan and self.index + 1 < len(plan) else []
        if self.layers and not planned and self.index == 0:
            planned = [self.reference]
        linked = True
        if planned:
            bridge = set(planned).intersection(plan[self.index - 1]) if self.index else set()
            ready = len(records) >= minimum and set(planned) <= qualified
            if self.layers:
                linked = handoff is not None and self.connected_in_group(records, planned)
                ready = ready and linked
        ready_groups = self.index + int(ready)
        return {
            'group': self.index + 1, 'images': len(records), 'minimum_images': minimum, 'ready': ready,
            'ready_groups': ready_groups, 'minimum_groups': self.options['min_groups'],
            'complete': (ready or self.index > 0 and not records) and not missing
                        and ready_groups >= self.options['min_groups']
                        and train_total >= self.options['min_views'],
            'missing': missing, 'qualified': sorted(qualified), 'bridge': sorted(bridge),
            'previous': sorted(previous),
            'planned_ids': planned, 'pending_ids': [mid for mid in planned if mid not in qualified],
            'next_ids': next_plan, 'can_advance': ready and (not (self.layers or self.plan) or bool(next_plan)),
            'can_previous': False,
            'layered': bool(self.layers), 'handoff_id': handoff, 'co_visibility_ready': linked,
            'aim_id': self.layers[0][self.index - 1] if self.layers and 0 < self.index <= 4 else None,
        }

    def board_pose(self, image, records, stereo=None):
        from .checkerboard import board_halfturn, checked_board_pnp, detect_full_board

        pixels = detect_full_board(image, self.pattern)
        if pixels is None:
            cols, rows = self.pattern
            raise ValueError(f'棋盘格未完整识别，需要 {cols}×{rows} 共 {cols * rows} 个内角点。'
                             '请让棋盘格完整入镜并避免遮挡或反光。')
        pose, _, quality = checked_board_pnp(self.board, pixels, self.k, self.d, self.options)
        if pose is None:
            raise ValueError(quality["reason"])
        if stereo is not None:
            from .checkerboard import stereo_board_pose
            pose, _, _ = stereo_board_pose(self.board, self.pattern, pixels, pose, *stereo, self.options)
        if records:
            previous = np.asarray(records[-1]['board_rotation'])
            flipped = pose @ board_halfturn(self.board)
            if np.trace(previous.T @ flipped[:3, :3]) > np.trace(previous.T @ pose[:3, :3]):
                pose = flipped
        return pose

    def measure(self, image, corners, stereo=None):
        split = self.metadata['capture_split']
        records = self.placement_records() if split == 'train' else []
        pose = self.board_pose(image, records, stereo)
        visible = {mid: corners[mid] for mid in sorted(self.ids & corners.keys())}
        status = self.status()
        references = []
        if self.targets:
            # Never combine one face on one rod with one face on another rod.
            if split == 'test':
                references = [ref for ref, ids in self.target_ids.items() if len(ids & visible.keys()) >= 2]
            else:
                references = [ref for ref, ids in self.target_ids.items() if ids & visible.keys()]
            if not references:
                if split == 'test':
                    raise ValueError('验证图中至少有一支导航棒需要同时看到两个码。')
                raise ValueError('请让所选导航棒至少有一个码清晰可见。')
            allowed = set().union(*(self.target_ids[ref] for ref in references))
            visible = {mid: corners[mid] for mid in visible if mid in allowed}
        if split == 'test':
            if len(visible) < 2:
                raise ValueError('验证图片至少需要两个靶标码。')
            return {'group': self.metadata.get('capture_placement', self.index),
                    'capture_group': self.index, 'ids': list(visible),
                    **({'target_references': references} if self.targets else {}),
                    'ids_source': 'full_resolution', 'split': split}
        if self.plan:
            if not visible:
                raise ValueError('请让导航棒至少有一个码清晰可见。')
        else:
            if status['planned_ids'] and not (self.layers and self.index == 0):
                visible = {mid: points for mid, points in visible.items() if mid in status['planned_ids']}
            if len(visible) < 2:
                raise ValueError('至少需要两个靶标码。')
            if not status['planned_ids'] and not status['ready'] and self.index and not set(status['previous']).intersection(visible):
                raise ValueError('请保留上一组的重叠码。')
        if not self.plan and not self.index and self.reference not in visible:
            raise ValueError(f'Show top ID {self.reference} together with a side marker in group 1')
        centers = np.array([points.mean(axis=0) for points in visible.values()])
        xy = cv2.undistortPoints(centers.reshape(-1, 1, 2), self.k, self.d).reshape(-1, 2)
        rays = np.c_[xy, np.ones(len(xy))] @ pose[:3, :3]
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        measured = {str(mid): ray.tolist() for mid, ray in zip(visible, rays)}
        position = -pose[:3, :3].T @ pose[:3, 3]
        corner_pixels = np.concatenate(list(visible.values()))
        normalized = cv2.undistortPoints(corner_pixels.reshape(-1, 1, 2), self.k, self.d).reshape(-1, 2)
        world_rays = (np.c_[normalized, np.ones(len(normalized))] @ pose[:3, :3]).reshape(-1, 4, 3)
        corner_rays = dict(zip(measured, world_rays))
        if self.targets:
            rejected = []
            for ref in references.copy():
                previous = [r for r in records if ref in r['target_references']]
                rays = {str(mid): measured[str(mid)] for mid in self.target_ids[ref] & visible.keys()}
                try:
                    self._check_motion(previous, position, rays, corner_rays)
                except ValueError as error:
                    rejected.append(f'参考码 {ref}：{error}')
                    references.remove(ref)
                    for mid in self.target_ids[ref] & visible.keys():
                        del visible[mid], measured[str(mid)], corner_rays[str(mid)]
            if not references:
                raise ValueError('；'.join(rejected))
        else:
            self._check_motion(records, position, measured, corner_rays)
        return {
            'group': self.metadata.get('capture_placement', self.index), 'capture_group': self.index,
            'ids': list(visible), 'ids_source': 'full_resolution',
            **({'target_references': references} if self.targets else {}),
            'split': split,
            'rays': measured, 'board_rotation': pose[:3, :3].tolist(),
            'camera_position': position.tolist(),
            'corner_rays': {mid: rays.tolist() for mid, rays in corner_rays.items()},
        }

    def _check_motion(self, records, position, measured, corner_rays):
        epipolar_errors = []
        for record in records:
            overlap = measured.keys() & record['rays'].keys()
            baseline = position - np.asarray(record['camera_position'])
            if np.linalg.norm(baseline) < 1.0:
                raise ValueError('Move the camera to a different position, including sideways or up/down')
            if overlap and all(np.dot(measured[mid], record['rays'][mid]) > np.cos(np.deg2rad(1))
                               for mid in overlap):
                raise ValueError('View is too close to a saved view. Move the camera sideways or change height')
            for mid in overlap:
                normals = np.cross(baseline, record['corner_rays'][mid])
                norms = np.linalg.norm(normals, axis=1)
                valid = norms > 0.05 * np.linalg.norm(baseline)
                distances = np.abs(np.sum(normals[valid] * corner_rays[mid][valid], axis=1)) / norms[valid]
                epipolar_errors.extend(distances * min(self.k[0, 0], self.k[1, 1]))
        if epipolar_errors and np.median(epipolar_errors) > self.options['max_validation_rmse_px']:
            raise ValueError('Target position appears to have changed. Restore it or start a new group when ready')

def live_preview(image, detector, max_dimension=1200, label_state=None):
    """Bound live work to preview pixels; calibration redetects the saved originals."""
    gray = preview_gray(image, max_dimension)
    corners, duplicates = detect_gray(gray, detector)
    preview = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for mid, points in corners.items():
        polygon = np.rint(points * 256).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(preview, [polygon], True, (0, 255, 0), 1, cv2.LINE_AA, 8)
    label_state = StableLabels() if label_state is None else label_state
    for mid, (position, current) in label_state.update(corners).items():
        text = str(mid) if current else f'{mid}?'
        color = (0, 255, 0) if current else (160, 160, 160)
        cv2.putText(preview, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return preview, corners, duplicates


def capture_session(config, session, camera, resume=False):
    with CaptureView() as view:
        return _capture_session(config, session, camera, resume, view)


def _capture_session(config, session, camera, resume, view):
    view.title = config.get('capture_title', 'Marker 几何标定 · 相机采集')
    capture_type = config.get('capture_type', 'marker_geometry')
    pivot = capture_type == 'marker_pivot'
    validation = capture_type == 'marker_validation'
    view.pausable = pivot or bool(config['marker'].get('checkerboard'))
    view.background_save = True
    sensor = dict(config['sensor'], label='marker_camera')
    directories = sensor_image_directories([sensor])
    directory = directories['marker_camera']
    detector = create_detector(config['marker']['dictionary'], preview=True)
    label_state = StableLabels()
    adapters, paths, seen = [], [], Counter()
    use_factory = config["camera_parameters"] is None
    factory = None
    session_camera_path = session / 'camera_params.yml'
    sensor_record = {key: str(value) if hasattr(value, '__fspath__') else value for key, value in sensor.items()}
    metadata = {'schema_version': 2, 'calibration_type': capture_type,
                'created_at_utc': utc_now_iso(),
                'sensors': [dict(sensor_record, image_directory=directory)],
                'images': {'marker_camera': paths}, 'marker': config['marker'],
                'camera_parameters_source': 'Vcamera SDK' if use_factory else str(config['camera_parameters']),
                'camera_parameters': 'camera_params.yml', 'saved_views': [], 'calibration_complete': False,
                'capture_split': 'train'}
    if config.get('_config_path'):
        metadata['capture_config'] = str(config['_config_path'])
    if config.get('_marker_references'):
        metadata['marker_references'] = config['_marker_references']
    if 'pivot_imu_setup' in config:
        metadata['pivot_imu_setup'] = config['pivot_imu_setup']
    rig = config.get("rig")
    if rig:
        from ..sensor_capture.preview_frames import PairedFrames
        from ..stereo_calibration.rig import LABELS
        profile = config["stereo_profile"]
        devices = {s["label"]: [s] for s in profile["sensors"]}
        limit_ms = profile["capture"]["max_pair_delta_ms"]
        view.device_states = dict.fromkeys(devices, "disconnected")
        view.required_frames = 2
        view.camera_slots = [f"Sensor calibration: {key}" for key in LABELS]
        view.pair_ready = False
        directory = "galaxy_left"
        metadata.update(stereo=dict(max_pair_delta_ms=limit_ms, timestamp_basis="host_receive",
                                    source=str(rig.folder)),
                        sensors=[dict(s, image_directory=s["label"]) for s in profile["sensors"]])
        view.log(f"Galaxy Stereo · 基线 {np.linalg.norm(rig.transform[:3, 3]):.2f} mm · 主机收帧差 ≤ {limit_ms:g} ms。请停稳后保存。")
        other_detector = create_detector(config['marker']['dictionary'], preview=True)
        other_labels = StableLabels()
    if resume:
        metadata = json.loads((session / 'capture_metadata.json').read_text(encoding='utf-8-sig'))
        if bool(rig) != ("stereo" in metadata):
            raise ValueError("续拍须使用原会话的单目或双目模式。")
        if rig:
            from ..stereo_calibration.rig import StereoRig
            saved_rig = StereoRig.load(session)
            if (not np.array_equal(saved_rig.transform, rig.transform)
                    or any(not np.array_equal(a[key], b[key]) for a, b in zip(saved_rig.cameras, rig.cameras)
                           for key in ("matrix", "distortion", "image_size"))):
                raise ValueError("双目模型与已保存的数据不一致，请新建会话。")
            if any(not (session / r["right_image"]).is_file() for r in metadata["saved_views"]):
                raise ValueError("续拍会话缺少右图。")
            limit_ms = metadata["stereo"]["max_pair_delta_ms"]
        legacy_pivot = (pivot and metadata.get('calibration_type') == 'marker_geometry'
                        and 'capture_group' not in metadata and metadata.get('marker') == config['marker'])
        if ((metadata.get('calibration_type') != capture_type and not legacy_pivot) or
                metadata.get('marker', {}).get('dictionary') != config['marker']['dictionary'] or
                (pivot and metadata.get('marker') != config['marker']) or
                metadata['sensors'][0].get('image_directory') != directory):
            raise ValueError('Resume session must match the camera image directory and marker dictionary')
        paths = metadata['images']['marker_camera']
        if any(not (session / path).is_file() for path in paths):
            raise ValueError('Resume session has missing original images')
        seen.update(mid for view in metadata['saved_views'] for mid in view['ids'])
        print(f'Capture session: {session}', flush=True)
    else:
        if session.exists() and any(session.iterdir()):
            raise ValueError(f'Capture directory is not empty: {session}; use resume explicitly')
    if 'capture_split' not in metadata:
        # Older sessions labeled validation automatically. The original captures
        # now stay in the calibration group until the operator captures validation.
        metadata['capture_split'] = 'train'
        for record in metadata['saved_views']:
            record['split'] = 'train'
    split_counts = Counter(record['split'] for record in metadata['saved_views'])
    if not pivot:
        metadata['capture_split'] = 'test' if validation else 'train'
        if validation:
            metadata['geometry_files'] = config['geometry_files']
    view.capture_split = None if not pivot else {
        'split': metadata['capture_split'], 'train_images': split_counts['train'],
        'validation_images': split_counts['test'],
        **config.get('capture_split_minimum', {}),
    }
    if pivot:
        metadata['calibration_type'] = capture_type
        for key in ('pivot_geometry', 'pivot_geometry_sha256', 'pivot_capture_options', 'pivot_imu_setup'):
            if key in config:
                metadata[key] = config[key]
        metadata['capture_config'] = str(config['_config_path'])
        metadata['capture_paused'] = False
        metadata['capture_complete'] = False
        if paths:
            view.log(f'已恢复 {len(paths)} 张竖轴定位图片。请保持相机和固定支点的位置。')
    groups = None
    if config['marker'].get('checkerboard'):
        saved_marker = metadata['marker']
        current_marker = config['marker']
        capture_keys = ('dictionary', 'expected_count', 'ids', 'reference_marker_id', 'checkerboard')
        if resume:
            validate_capture_targets(current_marker, saved_marker)
        if resume and any(saved_marker.get(key) != current_marker.get(key) for key in capture_keys):
            raise ValueError('Resume requires the same marker and checkerboard settings')
        if resume and 'capture_group' not in metadata:
            raise ValueError('Resume requires an existing grouped capture with the same marker and checkerboard settings')
        metadata.setdefault('capture_group', 0)
        groups = CaptureGroups(config['marker'], config['calibration'], metadata, camera)
        if (resume and not metadata.get('capture_extra_groups')
                and current_marker.get('capture_groups') and groups.plan != current_marker['capture_groups']):
            groups.plan = current_marker['capture_groups']
            metadata['marker'] = current_marker
            metadata['capture_group'] = min(groups.index, len(groups.plan) - 1)
            groups.select_group(groups.index)
        elif resume and 'capture_layers' in current_marker and not groups.layers and groups.index <= 1:
            groups.layers = current_marker['capture_layers']
            groups.side_ring = current_marker.get('capture_side_ring')
            handoff = groups.select_handoff() if groups.index else None
            if not groups.index or handoff is not None:
                saved_marker.pop('capture_groups', None)
                saved_marker['capture_layers'] = groups.layers
                if groups.side_ring:
                    saved_marker['capture_side_ring'] = groups.side_ring
                groups.plan = None
                if handoff is not None:
                    metadata['capture_handoff_id'] = handoff
            else:
                groups.layers = None
                groups.side_ring = None
        elif (resume and groups.layers == current_marker.get('capture_layers')
              and not groups.side_ring and current_marker.get('capture_side_ring') and groups.index <= 1):
            groups.side_ring = current_marker['capture_side_ring']
            saved_marker['capture_side_ring'] = groups.side_ring
        if resume and not groups.plan:
            short = [i + 1 for i in range(groups.index)
                     if len(groups.records(i, 'train')) < groups.options['min_group_views']]
            if short:
                raise ValueError(f'已结束的组 {short} 未达到每组 {groups.options["min_group_views"]} 张有效图，请新建会话采集。')
        if resume and groups.plan and metadata.get('capture_supplement', {}).pop('open_group_on_resume', False):
            missing = groups.status()['missing_counts']
            if missing:
                extras = metadata.setdefault('capture_extra_groups', [])
                extras.append(groups.supplemental_plan(missing))
                groups.select_group(len(groups.plan) + len(extras) - 1)
        view.group_status = groups.status()
        metadata['capture_complete'] = view.group_status['complete']
        metadata['capture_paused'] = False
        if groups.targets:
            unit = '一对原图' if rig else '一张原图'
            view.log(f'{len(groups.targets)} 支导航棒共用{unit}，各棒独立计数。每支棒任一码可见即可计入，'
                     f'基础组每支棒至少 {groups.options["min_group_views"]} 张。同组内保持各棒与棋盘的相对位置固定。')
        elif groups.plan:
            view.log(f'第 {groups.index + 1} 组。每张标定图至少拍到一个靶标码，每组至少 '
                     f'{view.group_status["minimum_images"]} 张。每组内保持棋盘与靶标相对位置固定。')
        if resume:
            view.log('续拍当前组时请保持停拍时的摆位。切换组会新开一个摆位，再移动靶标。')
    if rig:
        view.host_pair_limit_ms = limit_ms
    frame_number = len(paths)
    title = 'Instrument calibration | SPACE save | Q / ESC finish'

    def apply_capture_split():
        if not pivot:
            return
        split = view.take_capture_split()
        if split is None or split == metadata['capture_split']:
            return
        metadata['capture_split'] = split
        view.capture_split = dict(view.capture_split, split=split)
        view.marker_save_feedback = None
        view.log('已切换到标定组。' if split == 'train' else '已切换到验证组。')

    def change_group(key):
        previous = key in (ord('p'), ord('P'))
        status = view.group_status
        if not status['can_previous' if previous else 'can_advance']:
            view.log('覆盖已满足，可以结束采集。' if status['complete'] else '当前组无法切换，请检查采集进度。')
            return
        if previous:
            groups.select_group(groups.index - 1)
        elif groups.plan:
            if extra := status['next_supplement']:
                metadata.setdefault('capture_extra_groups', []).append(extra)
            groups.select_group(groups.index + 1)
        else:
            if groups.layers and not groups.index:
                metadata['capture_handoff_id'] = status['handoff_id']
            metadata['capture_group'] += 1
        view.group_status = groups.status()
        metadata['capture_complete'] = view.group_status['complete']
        view.marker_save_feedback = None
        view.log(f'已切换到第 {groups.index + 1} 组，候选码 {view.group_status["planned_ids"]}。')

    def open_camera():
        nonlocal camera, factory
        opened = open_sources([sensor])
        try:
            current = opened[0][0].metadata()
            previous = metadata['sensors'][0].get('capture_metadata', {})
            old_serial = previous.get('serial_number') or previous.get('device_serial') or previous.get('device_info', {}).get('sn')
            new_serial = current.get('serial_number') or current.get('device_serial') or current.get('device_info', {}).get('sn')
            if old_serial and new_serial != old_serial:
                raise ValueError('Cannot capture into the same session with a different camera serial number')
            factory = current.get('sdk_intrinsics') or {}
            if use_factory:
                if not factory:
                    raise ValueError('Vcamera SDK 未提供当前采集模式的出厂内参。')
                if camera is None:
                    camera = {'matrix': np.asarray(factory['camera_matrix'], dtype=float),
                              'distortion': np.asarray(factory['distortion_coefficients'], dtype=float).reshape(-1),
                              'image_size': list(factory['image_size'])}
                    metadata['camera_parameters_source'] = factory.get('source', 'Vcamera SDK')
                    if groups:
                        groups.set_camera(camera)
                    view.log(f'已读取 Vcamera SDK 出厂内参：{camera["image_size"]}。')
                else:
                    matrix = np.asarray(factory['camera_matrix'])
                    distortion = np.asarray(factory['distortion_coefficients']).reshape(-1)
                    if (matrix.shape != camera['matrix'].shape or distortion.shape != camera['distortion'].shape
                            or not np.allclose(camera['matrix'], matrix) or not np.allclose(camera['distortion'], distortion)):
                        raise ValueError('Vcamera 当前出厂内参与会话内参不同，请新建采集会话。')
            size = current.get('image_size') or factory.get('image_size')
            if size is not None and list(size) != list(camera['image_size']):
                raise ValueError(f'相机图像尺寸 {size} 与所选内参的尺寸 {camera["image_size"]} 不一致。')
            metadata['sensors'][0]['capture_metadata'] = current
            return opened
        except Exception:
            for adapter, _ in reversed(opened):
                adapter.close()
            raise

    reader = pending = None
    writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='marker-save')
    save_detector = create_detector(config['marker']['dictionary'], preview=True)
    arrivals = deque()

    def prepare_shot(image, preview_ids, duplicates, received, stamp, imu_sample, save_started, pair):
        allowed = config['marker']['ids']
        # Pivot needs only an ID count. Geometry still needs original-pixel rays,
        # and small or ambiguous codes require an independent full-frame decode.
        visible = sorted(mid for mid in preview_ids if allowed is None or mid in allowed)
        reuse = pivot and not groups and not duplicates and len(visible) >= 2
        if not reuse:
            full_corners, _ = detect_gray(detection_gray(image), save_detector)
            visible = sorted(mid for mid in full_corners if allowed is None or mid in allowed)
        if rig:
            right_raw, right_stamp = pair
            other, _ = detect_gray(detection_gray(right_raw), save_detector)
            full_corners = {mid: px for mid, px in full_corners.items() if mid in other}
        decoded = time.monotonic()
        if groups:
            record = groups.measure(image, full_corners, (right_raw, rig) if rig else None)
        elif validation:
            rods = {ref: sorted(set(ids) & full_corners.keys())
                    for ref, ids in config['validation_ids'].items()}
            accepted = [ref for ref, ids in rods.items() if len(ids) >= 2]
            if not accepted:
                raise ValueError('请让同一支导航棒至少两个码清晰可见。')
            record = {'ids': sorted(mid for ref in accepted for mid in rods[ref]),
                      'target_references': accepted, 'ids_source': 'full_resolution'}
        else:
            if pivot and len(visible) < 2 and imu_sample is None:
                raise ValueError('原图中至少需要两个靶标码。')
            record = {'ids': visible, 'ids_source': 'preview' if reuse else 'full_resolution'}
        if imu_sample is not None:
            record['imu_tilt'] = imu_sample
        record.update(split=metadata['capture_split'], frame_host_timestamp_us=stamp,
                      elapsed_s=received - started)
        features = metadata['sensors'][0]['capture_metadata'].get('features', {})
        for key in ('exposure_us', 'gain_db'):
            if features.get(key) is not None:
                record[key] = features[key]
        number = frame_number
        relative = f'{directory}/{number:04d}.png'
        while (session / relative).exists() or (rig and (session / f"galaxy_right/{number:04d}.png").exists()):
            number += 1
            relative = f'{directory}/{number:04d}.png'
        if not session_camera_path.is_file():
            session.mkdir(parents=True, exist_ok=True)
            if use_factory:
                from ..sensor_capture.vcamera import write_factory_intrinsics

                write_factory_intrinsics(factory, session_camera_path)
            else:
                shutil.copyfile(config['camera_parameters'], session_camera_path)
        if rig:
            if not paths:
                rig.copy_to(session)
            right_name = f"galaxy_right/{number:04d}.png"
            record.update(right_image=right_name, right_host_timestamp_us=right_stamp,
                          host_delta_ms=abs(right_stamp-stamp) / 1000)
            write_image(session / right_name, right_raw)
        writing = time.monotonic()
        write_image(session / relative, image)
        written = time.monotonic()
        record['image'] = relative
        # Stage a new manifest. Only the main loop publishes committed state.
        updated = dict(metadata, saved_views=[*metadata['saved_views'], record],
                       images={'marker_camera': [*paths, relative]}, calibration_complete=False)
        updated.pop('geometry_result', None)
        updated.pop('geometry_results', None)
        status = None
        if groups:
            candidate = copy(groups)
            candidate.metadata = updated
            status = candidate.status()
            updated['capture_complete'] = status['complete']
        write_json(session / 'capture_metadata.json', updated)
        saved = time.monotonic()
        print(f"PERF save image={relative} ids_source={record['ids_source']} total_ms={(saved-save_started)*1000:.1f} "
              f"decode_ms={(decoded-save_started)*1000:.1f} checks_ms={(writing-decoded)*1000:.1f} "
              f"png_write_ms={(written-writing)*1000:.1f} metadata_ms={(saved-written)*1000:.1f} "
              f"exposure_us={record.get('exposure_us')} gain_db={record.get('gain_db')}", flush=True)
        return updated, status, record, number + 1

    def finish_shot():
        nonlocal pending, paths, frame_number
        if pending is None:
            return
        job, pending = pending, None
        try:
            updated, status, record, frame_number = job.result()
        except (ValueError, OSError, cv2.error) as error:
            message = f'未保存当前帧。{error}'
            view.marker_save_feedback = {'saved': False, 'message': message}
            view.log(message)
            return
        finally:
            view.saving = False
        metadata.update(updated)
        paths = metadata['images']['marker_camera']
        relative = record['image']
        seen.update(record['ids'])
        if groups:
            view.group_status = status
        if rejection := record.get('imu_tilt', {}).get('rejection'):
            view.log(f'IMU sample excluded from assisted fitting: {rejection}')
        split_counts[record['split']] += 1
        if pivot:
            view.capture_split = dict(view.capture_split, train_images=split_counts['train'],
                                      validation_images=split_counts['test'])
        if len(paths) == 1:
            print(f'Capture session: {session}', flush=True)
        if groups or pivot or validation:
            message = f'已保存 {relative}'
            if rig:
                message += f" 和 {record['right_image']}，主机收帧差 {record['host_delta_ms']:.1f} ms"
            if 'target_references' in record:
                message += f'，计入参考码为 {record["target_references"]} 的导航棒。'
            view.marker_save_feedback = {'saved': True, 'message': message}
        view.log(f'Saved {relative}: IDs={record["ids"]}; group={record["split"]}; counts={dict(sorted(seen.items()))}')
        if groups and record['split'] == 'train':
            status = view.group_status
            if status['complete']:
                view.log('Coverage complete. Finish capture to calibrate.')
            elif status['ready']:
                view.log(f'Group ready. Capture more views or start the next group. Missing IDs: {status["missing"]}')

    try:
        for slot in view.camera_slots if rig else [title]:
            view.open_window(slot, 1100, 1000)
        started = time.perf_counter() if rig else time.monotonic()
        last_frame = started
        while True:
            if pending is not None and (pending.done() or view.pause.is_set() or view.finish.is_set()):
                finish_shot()
            if pending is None:
                apply_capture_split()
            if view.pausable and view.pause.is_set():
                metadata['capture_paused'] = True
                config['_capture_paused'] = True
                if paths and view.save_on_pause:
                    write_json(session / 'capture_metadata.json', metadata)
                break
            if view.finish.is_set():
                break
            if reader is not None and pending is None and not view.requests.empty():
                reader.close()
                reader = None
                view.report_rates()
            if reader is None and not (view.prepare_sources(adapters, devices) if rig
                                       else view.prepare(adapters, open_camera)):
                last_frame = time.monotonic()
                if groups and view.web and (key := view.key()) in (ord('n'), ord('p')):
                    change_group(key)
                time.sleep(0.05)
                continue
            pair = None
            if rig:
                if reader is None:
                    for adapter, group in adapters:
                        idx = LABELS.index(group[0]["label"])
                        metadata["sensors"][idx]["capture_metadata"] = adapter.metadata()
                    reader = PairedFrames(adapters, profile["capture"]["timeout_ms"])
                read_started = time.monotonic()
                failed = []
                images, stamps, delta = reader.read(limit_ms, lambda key, error: failed.append((key, error)))
                if failed:
                    reader.close()
                    reader = None
                    key, error = failed[0]
                    view.drop_source(adapters, key, error)
                    continue
                view.host_pair_delta_ms = delta
                view.pair_ready = delta is not None and delta <= limit_ms
                if LABELS[1] in images:
                    raw = images[LABELS[1]]
                    rig.check_image(1, raw)
                    right_preview, _, _ = live_preview(raw, other_detector, label_state=other_labels)
                    msg = "Right | waiting for left" if delta is None else f"Right | host dt {delta:.1f} ms"
                    cv2.putText(right_preview, msg, (12, 30), 0, .7, (0, 255, 0) if view.pair_ready else (0, 80, 255), 2)
                    view.show(view.camera_slots[1], right_preview)
                if LABELS[0] not in images:
                    key = view.key()
                    if key in (27, ord('q'), ord('Q')):
                        break
                    if groups and key in (ord('n'), ord('p')):
                        finish_shot()
                        change_group(key)
                    continue
                image = images[LABELS[0]]
                received = stamps[LABELS[0]] / 1e6
                acquisition_fps = reader.fps.get(LABELS[0])
                skipped = 0
                last_frame = time.monotonic()
                if view.pair_ready:
                    pair = images[LABELS[1]], stamps[LABELS[1]]
            elif reader is None:
                # Settings and SDK metadata calls must never race the reader.
                metadata['sensors'][0]['capture_metadata'] = adapters[0][0].metadata()
                reader = PreviewFrames(adapters[0][0], 1000)
                sequence = skipped = 0
                arrivals.clear()
                last_frame = time.monotonic()
            if not rig:
                read_started = time.monotonic()
                frame = reader.take(sequence)
                if frame is None:
                    if time.monotonic() - last_frame > 15:
                        raise RuntimeError('Camera returned no frames for 15 seconds')
                    continue
                current, image, received, acquisition_fps = frame
                skipped += current - sequence - 1
                sequence = current
                last_frame = time.monotonic()
            if [image.shape[1], image.shape[0]] != camera['image_size']:
                raise ValueError('Live image dimensions do not match camera calibration')
            preview, corners, duplicates = live_preview(image, detector, label_state=label_state)
            detected = time.monotonic()
            lines = [f'SPACE: save   Q/ESC: finish   Saved: {len(paths)}']
            if pivot:
                lines.append(f'T: calibration   V: validation   Current: {metadata["capture_split"]}')
            if validation:
                lines.append('Validation: show 2+ IDs on the same rod')
            if not groups or not groups.targets:
                lines += [f'Preview IDs: {sorted(corners)}', f'Observed IDs: {dict(sorted(seen.items()))}']
            if groups:
                status = view.group_status
                lines.append(f'Group {status["group"]}: {status["images"]} saved   Ready groups: '
                             f'{status["ready_groups"]}/{status["minimum_groups"]}')
                if not groups.targets:
                    lines.append(f'Missing overall: {status["missing"]}   Bridge IDs: {status["bridge"]}')
                if groups.targets:
                    # Per-marker counts live in the Studio panel. Keep only a short per-rod hint on the image.
                    for t in status['targets']:
                        ref = t['reference_marker_id']
                        visible = sorted(groups.target_ids[ref] & corners.keys())
                        pools = ' or '.join(str(pool) for pool in t['pair_candidates'])
                        hint = f'suggested {pools}' if metadata['capture_split'] == 'train' else 'any 2 on this rod'
                        lines.append(f'Rod {ref}  {t["images"]}/{t["minimum_images"]} train | {hint} | seen {visible}')
                elif groups.plan:
                    lines.append(f'Suggested IDs: {status["pair_candidates"]}')
                    lines.append(f'Training images still needed: {status["missing_counts"]}')
                    lines.append('P: previous   N: next / supplement   S: pause')
                elif status['planned_ids']:
                    lines.append(f'Planned IDs: {status["planned_ids"]}   Still needed: {status["pending_ids"]}')
                if status['complete']:
                    lines.append('Q/ESC: finish capture')
                if status['can_advance']:
                    next_ids = f' {status["next_ids"]}' if status['next_ids'] and not groups.targets else ''
                    lines.append(f'N: next group{next_ids}, then move target')
                elif not status['planned_ids']:
                    lines.append(f'Show top {groups.reference} + side' if not groups.index else
                                 f'Keep overlap with earlier groups: {status["previous"]}')
                if not view.web and view.marker_save_feedback and not view.marker_save_feedback['saved']:
                    lines.append('Last shot rejected. See terminal for reason.')
                if not groups.targets:
                    for mid, (train, test, angle) in groups.coverage(groups.index).items():
                        lines.append(f'{mid}: train {train}, holdout {test}, spread {angle:.1f} deg')
            if duplicates:
                lines.append(f'Duplicate IDs rejected: {duplicates}')
            for i, line in enumerate(lines):
                cv2.putText(preview, line, (15, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            view.show(view.camera_slots[0] if rig else title, preview)
            processed = time.monotonic()
            view.preview_timing = dict(acquisition_fps=acquisition_fps,
                                       processing_fps=update_rate(arrivals, processed),
                                       tracking_ms=(detected - last_frame) * 1000,
                                       processing_ms=(processed - last_frame) * 1000,
                                       skipped_frames=skipped)
            key = view.key()
            view.record_frame(read_started, last_frame, processed)
            if pending is None:
                apply_capture_split()
            if key in (27, ord('q'), ord('Q')):
                break
            if view.pausable and key in (ord('s'), ord('S')):
                view.pause.set()
                continue
            if groups and key in (ord('n'), ord('N'), ord('p'), ord('P')):
                finish_shot()
                change_group(key)
                continue
            if key in (32, ord('c'), ord('C')) and pending is None:
                save_started = time.monotonic()
                if rig and pair is None:
                    view.log("两路未连接或主机收帧差超限，未保存。")
                    continue
                stamp = stamps[LABELS[0]] if rig else int(received * 1e6)
                imu = config.get('pivot_imu_capture')
                sample = imu(stamp) if imu is not None else None
                view.saving = True
                pending = writer.submit(prepare_shot, image.copy(), tuple(corners), tuple(duplicates),
                                        received, stamp, sample, save_started, pair)
    finally:
        try:
            finish_shot()
        finally:
            writer.shutdown(wait=True)
            if reader is not None:
                reader.close()
            for adapter, _ in reversed(adapters):
                adapter.close()
    if paths and pivot and not metadata.get('capture_paused'):
        metadata['capture_complete'] = True
        write_json(session / 'capture_metadata.json', metadata)
    if paths and groups and not groups.status()['complete']:
        view.log(f'Partial session saved. Missing qualified IDs: {groups.status()["missing"]}.')
    return len(paths)
