"""Capture raw ArUco views with the existing camera adapters and timestamp layout."""

from __future__ import annotations

import json
import shutil
import time
from collections import Counter
from itertools import combinations

import cv2
import numpy as np

from ..sensor_capture.sources import open_sources, read_sources
from ..session_storage import sensor_image_directories, utc_now_iso, write_image, write_json
from ..sensor_capture.preview import CaptureView
from ..sensor_intrinsics.detection import prepare_gray8
from .geometry import MIN_EXPORT_MARKER_IMAGES
from .marker_io import (create_detector, detect, detect_gray, detection_gray, refine_marker_corners,
                        validate_capture_targets)
from .optical_corners import session_optics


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
        self.center_cache_key = None
        self.triangulated_corners = {}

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
        self.center_cache_key = None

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

    def board_pose(self, image, records):
        from .checkerboard import board_halfturn, checked_board_pnp, detect_full_board

        pixels = detect_full_board(image, self.pattern)
        if pixels is None:
            cols, rows = self.pattern
            raise ValueError(f'棋盘格未完整识别，需要 {cols}×{rows} 共 {cols * rows} 个内角点。'
                             '请让棋盘格完整入镜并避免遮挡或反光。')
        pose, _, quality = checked_board_pnp(self.board, pixels, self.k, self.d, self.options)
        if pose is None:
            raise ValueError(quality["reason"])
        if records:
            previous = np.asarray(records[-1]['board_rotation'])
            flipped = pose @ board_halfturn(self.board)
            if np.trace(previous.T @ flipped[:3, :3]) > np.trace(previous.T @ pose[:3, :3]):
                pose = flipped
        return pose

    def measure(self, image, detector, optics=None):
        split = self.metadata['capture_split']
        records = self.placement_records() if split == 'train' else []
        pose = self.board_pose(image, records)
        corners, _ = detect(image, detector, optics)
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

    def triangulate_markers(self, records):
        key = self.metadata.get('capture_placement', self.index), len(records)
        if key == self.center_cache_key:
            return self.triangulated_corners
        coverage = self.coverage(self.index, records)
        markers = {}
        for mid, (count, _, angle) in coverage.items():
            if count < 3 or angle < self.options['min_view_angle_deg']:
                continue
            observations = [record for record in records if record['split'] == 'train'
                            and str(mid) in record.get('corner_rays', {})]
            if len(observations) < 3:
                continue
            rays = np.asarray([record['corner_rays'][str(mid)] for record in observations])
            cameras = np.asarray([record['camera_position'] for record in observations])
            rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
            perpendicular = np.eye(3) - rays[..., :, None] * rays[..., None, :]
            lhs = perpendicular.sum(axis=0)
            rhs = np.einsum('ncij,nj->ci', perpendicular, cameras)
            try:
                corners = np.linalg.solve(lhs, rhs[..., None])[..., 0]
            except np.linalg.LinAlgError:
                continue
            if np.all(np.sum((corners[None, ...] - cameras[:, None, :]) * rays, axis=-1) > 0):
                markers[mid] = corners
        self.center_cache_key = key
        self.triangulated_corners = markers
        return markers

    def live_distances(self, image, preview, corners):
        from .checkerboard import project

        ids = sorted(self.ids & corners.keys())
        distances = dict.fromkeys(ids)
        records = self.placement_records()
        markers = self.triangulate_markers(records)
        ready = [mid for mid in ids if mid in markers]
        if ready:
            try:
                pose = self.board_pose(image, records)
            except (ValueError, cv2.error):
                return {'status': 'board_unavailable', 'mm': distances}
            position = -pose[:3, :3].T @ pose[:3, 3]
            scale = np.asarray(image.shape[1::-1]) / np.asarray(preview.shape[1::-1])
            for mid in ready:
                points = markers[mid]
                if np.any((points @ pose[:3, :3].T + pose[:3, 3])[:, 2] <= 0):
                    continue
                prediction = project(points, pose, self.k, self.d)
                observed = (corners[mid] + 0.5) * scale - 0.5
                rmse = np.sqrt(np.mean(np.sum((prediction - observed)**2, axis=1)))
                if rmse <= 2 * self.options['max_validation_rmse_px']:
                    distances[mid] = float(np.linalg.norm(points.mean(axis=0) - position))
        return {'status': 'ok' if any(v is not None for v in distances.values()) else 'unavailable',
                'mm': distances}


def live_preview(image, detector, max_dimension=1200, label_state=None, optics=None):
    """Bound live work to preview pixels; calibration redetects the saved originals."""
    original = prepare_gray8(image)
    gray = original
    scale = min(1.0, max_dimension / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, (max(1, round(gray.shape[1] * scale)),
                                 max(1, round(gray.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    gray = detection_gray(gray)
    corners, duplicates = detect_gray(gray, detector)
    axis_scale = np.array([gray.shape[1] / original.shape[1], gray.shape[0] / original.shape[0]])
    full_corners = {mid: (points + 0.5) / axis_scale - 0.5 for mid, points in corners.items()}
    full_corners = refine_marker_corners(original, full_corners, optics)
    corners = {mid: (points + 0.5) * axis_scale - 0.5 for mid, points in full_corners.items()}
    preview = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for mid, points in corners.items():
        polygon = np.rint(points * 256).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(preview, [polygon], True, (0, 255, 0), 1, cv2.LINE_AA, 8)
        for point in polygon[:, 0]:
            cv2.circle(preview, tuple(int(v) for v in point), 2 * 256, (0, 0, 255), 1, cv2.LINE_AA, 8)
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
    sensor = dict(config['sensor'], label='marker_camera')
    optics = None
    directories = sensor_image_directories([sensor])
    directory = directories['marker_camera']
    detector = create_detector(config['marker']['dictionary'])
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
    if resume:
        metadata = json.loads((session / 'capture_metadata.json').read_text(encoding='utf-8-sig'))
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
            view.log(f'{len(groups.targets)} 支导航棒共用一张原图，各棒独立计数。每支棒任一码可见即可计入，'
                     f'基础组每支棒至少 {groups.options["min_group_views"]} 张。同组内保持各棒与棋盘的相对位置固定。')
        elif groups.plan:
            view.log(f'第 {groups.index + 1} 组。每张标定图至少拍到一个靶标码，每组至少 '
                     f'{view.group_status["minimum_images"]} 张。每组内保持棋盘与靶标相对位置固定。')
        if resume:
            view.log('续拍当前组时请保持停拍时的摆位。切换组会新开一个摆位，再移动靶标。')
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
        view.marker_distances = None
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
        view.marker_distances = None
        view.marker_save_feedback = None
        view.log(f'已切换到第 {groups.index + 1} 组，候选码 {view.group_status["planned_ids"]}。')

    def open_camera():
        nonlocal camera, factory, optics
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
            geometry = {'marker_optics': config.get('pivot_optics')} if pivot else (
                config['marker'] if validation else None)
            optics = session_optics(sensor, config['marker']['dictionary'], metadata, geometry=geometry)
            if optics:
                view.log(f"已启用 ArUco 内外边缘联合定位，{optics['lens']}，F/{optics['f_number']:g}。")
            return opened
        except Exception:
            for adapter, _ in reversed(opened):
                adapter.close()
            raise

    try:
        view.open_window(title, 1100, 1000)
        started = time.monotonic()
        last_frame = started
        next_distance_update = started
        while True:
            apply_capture_split()
            if view.pausable and view.pause.is_set():
                metadata['capture_paused'] = True
                config['_capture_paused'] = True
                if paths and view.save_on_pause:
                    write_json(session / 'capture_metadata.json', metadata)
                break
            if view.finish.is_set():
                break
            if not view.prepare(adapters, open_camera):
                view.marker_distances = None
                next_distance_update = 0
                last_frame = time.monotonic()
                if groups and view.web and (key := view.key()) in (ord('n'), ord('p')):
                    change_group(key)
                time.sleep(0.05)
                continue
            images, timestamps, _ = read_sources(adapters, 1000)
            if 'marker_camera' not in images:
                if time.monotonic() - last_frame > 15:
                    raise RuntimeError('Camera returned no frames for 15 seconds')
                if view.key() in (27, ord('q'), ord('Q')):
                    break
                continue
            last_frame = time.monotonic()
            image = images['marker_camera']
            if [image.shape[1], image.shape[0]] != camera['image_size']:
                raise ValueError('Live image dimensions do not match camera calibration')
            preview, corners, duplicates = live_preview(image, detector, label_state=label_state, optics=optics)
            lines = [f'SPACE: save   Q/ESC: finish   Saved: {len(paths)}']
            if pivot:
                lines.append(f'T: calibration   V: validation   Current: {metadata["capture_split"]}')
            if validation:
                lines.append('Validation: show 2+ IDs on the same rod')
            if not groups or not groups.targets:
                lines += [f'Preview IDs: {sorted(corners)}', f'Observed IDs: {dict(sorted(seen.items()))}']
            if groups:
                status = view.group_status
                if metadata['capture_split'] == 'train' and last_frame >= next_distance_update:
                    view.marker_distances = groups.live_distances(image, preview, corners)
                    next_distance_update = last_frame + 0.5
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
                if not view.web and view.marker_distances and view.marker_distances['mm']:
                    ranges = [f'{mid} ~{mm:.0f}' if mm is not None else f'{mid} --'
                              for mid, mm in view.marker_distances['mm'].items()]
                    lines.append('Marker range (mm): ' + ' / '.join(ranges))
                if not view.web and view.marker_save_feedback and not view.marker_save_feedback['saved']:
                    lines.append('Last shot rejected. See terminal for reason.')
                if not groups.targets:
                    for mid, (train, test, angle) in groups.coverage(groups.index).items():
                        lines.append(f'{mid}: train {train}, holdout {test}, spread {angle:.1f} deg')
            if duplicates:
                lines.append(f'Duplicate IDs rejected: {duplicates}')
            for i, line in enumerate(lines):
                cv2.putText(preview, line, (15, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            view.show(title, preview)
            key = view.key()
            apply_capture_split()
            if key in (27, ord('q'), ord('Q')):
                break
            if view.pausable and key in (ord('s'), ord('S')):
                view.pause.set()
                continue
            if groups and key in (ord('n'), ord('N'), ord('p'), ord('P')):
                change_group(key)
                next_distance_update = 0
                continue
            if key in (32, ord('c'), ord('C')):
                allowed = config['marker']['ids']
                visible = corners if allowed is None else {mid: p for mid, p in corners.items() if mid in allowed}
                if groups:
                    try:
                        record = groups.measure(image, detector, optics)
                    except (ValueError, cv2.error) as error:
                        message = f'未保存当前帧。{error}'
                        view.marker_save_feedback = {'saved': False, 'message': message}
                        view.log(message)
                        continue
                elif validation:
                    full_corners, _ = detect(image, detector, optics)
                    rods = {ref: sorted(set(ids) & full_corners.keys())
                            for ref, ids in config['validation_ids'].items()}
                    accepted = [ref for ref, ids in rods.items() if len(ids) >= 2]
                    if not accepted:
                        message = '未保存。请让同一支导航棒至少两个码清晰可见。'
                        view.marker_save_feedback = {'saved': False, 'message': message}
                        view.log(message)
                        continue
                    record = {'ids': sorted(mid for ref in accepted for mid in rods[ref]),
                              'target_references': accepted, 'ids_source': 'full_resolution'}
                elif pivot:
                    full_corners, _ = detect(image, detector, optics)
                    visible = {mid: full_corners[mid] for mid in sorted(set(allowed) & full_corners.keys())}
                    if len(visible) < 2 and 'pivot_imu_capture' not in config:
                        message = '未保存当前帧。原图中至少需要两个靶标码。'
                        view.marker_save_feedback = {'saved': False, 'message': message}
                        view.log(message)
                        continue
                    record = {'ids': list(visible), 'ids_source': 'full_resolution'}
                else:
                    record = {'ids': sorted(visible), 'ids_source': 'preview'}
                record['split'] = metadata['capture_split']
                imu_capture = config.get('pivot_imu_capture')
                if imu_capture is not None:
                    record['imu_tilt'] = imu_capture(timestamps['marker_camera'])
                    if rejection := record['imu_tilt'].get('rejection'):
                        view.log(f'IMU sample excluded from assisted fitting: {rejection}')
                if not validation and not groups and len(visible) < 2:
                    print('Warning: fewer than two target IDs; saving raw image for offline detection. Show multiple faces for co-visibility.', flush=True)
                relative = f'{directory}/{frame_number:04d}.png'
                while (session / relative).exists():
                    frame_number += 1
                    relative = f'{directory}/{frame_number:04d}.png'
                if not session_camera_path.is_file():
                    session.mkdir(parents=True, exist_ok=True)
                    if use_factory:
                        from ..sensor_capture.vcamera import write_factory_intrinsics

                        write_factory_intrinsics(factory, session_camera_path)
                    else:
                        shutil.copyfile(config['camera_parameters'], session_camera_path)
                write_image(session / relative, image)
                frame_number += 1
                paths.append(relative)
                seen.update(record['ids'])
                current = adapters[0][0].metadata()
                metadata['sensors'][0]['capture_metadata'] = current
                features = current.get('features', {})
                for key in ('exposure_us', 'gain_db'):
                    if features.get(key) is not None:
                        record[key] = features[key]
                metadata['saved_views'].append(dict(record, image=relative, elapsed_s=time.monotonic() - started,
                                                    frame_host_timestamp_us=timestamps['marker_camera']))
                metadata['calibration_complete'] = False
                metadata.pop('geometry_result', None)
                metadata.pop('geometry_results', None)
                if groups:
                    view.group_status = groups.status()
                    metadata['capture_complete'] = view.group_status['complete']
                write_json(session / 'capture_metadata.json', metadata)
                split_counts[record['split']] += 1
                if pivot:
                    view.capture_split = dict(view.capture_split, train_images=split_counts['train'],
                                              validation_images=split_counts['test'])
                if len(paths) == 1:
                    print(f'Capture session: {session}', flush=True)
                if groups or pivot or validation:
                    message = f'已保存 {relative}'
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
    finally:
        for adapter, _ in reversed(adapters):
            adapter.close()
    if paths and pivot and not metadata.get('capture_paused'):
        metadata['capture_complete'] = True
        write_json(session / 'capture_metadata.json', metadata)
    if paths and groups and not groups.status()['complete']:
        view.log(f'Partial session saved. Missing qualified IDs: {groups.status()["missing"]}.')
    return len(paths)
