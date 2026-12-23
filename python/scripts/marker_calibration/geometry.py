"""Shared target pose consensus and held-marker validation."""

from __future__ import annotations

import cv2
import numpy as np


MARKER_OBSERVATION_LIMIT_PX = 0.5
MIN_EXPORT_MARKER_IMAGES = 10


def transform(pose, points):
    return points @ pose[:3, :3].T + pose[:3, 3]


def matrix_pose(rvec, tvec):
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(np.asarray(rvec).reshape(3))[0]
    pose[:3, 3] = np.asarray(tvec).reshape(3)
    return pose


def project(points, pose, camera):
    return cv2.projectPoints(points, cv2.Rodrigues(pose[:3, :3])[0], pose[:3, 3],
                             camera['matrix'], camera['distortion'])[0].reshape(-1, 2)


def connected(views, marker_ids, reference):
    found = {reference}
    while True:
        previous = len(found)
        for view in views:
            ids = set(view['corners']) & set(marker_ids)
            if ids & found:
                found.update(ids)
        if len(found) == previous:
            return found


def marker_pose_consensus(corners, geometry, camera, seed=None, *, with_inliers=False):
    """Fit the pose on PnP inliers, then measure RMS over all four corners per ID."""
    ids = tuple(sorted(corners))
    points = np.concatenate([geometry[mid] for mid in ids]).astype(np.float64)
    pixels = np.concatenate([corners[mid] for mid in ids]).astype(np.float64)
    k, d = camera['matrix'], camera['distortion']
    limit = MARKER_OBSERVATION_LIMIT_PX
    candidates = []
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            points, pixels, k, d, iterationsCount=160, reprojectionError=limit,
            confidence=0.999, flags=cv2.SOLVEPNP_AP3P,
        )
        if ok and inliers is not None:
            candidates.append((matrix_pose(rvec, tvec), inliers.ravel()))
    except cv2.error:
        # A nearly planar view can leave AP3P without a usable hypothesis.
        pass
    if seed is not None:
        distances = np.linalg.norm(project(points, seed, camera) - pixels, axis=1)
        candidates.append((seed, np.flatnonzero(distances < limit)))

    def refine(candidates):
        best = None
        for pose, inliers in candidates:
            if len(inliers) < 4:
                continue
            rvec = cv2.Rodrigues(pose[:3, :3])[0]
            # Match Rodrigues' column layout for both OpenCV in/out arguments.
            tvec = pose[:3, 3:4].copy()
            try:
                rvec, tvec = cv2.solvePnPRefineLM(
                    points[inliers], pixels[inliers], k, d, rvec, tvec,
                )
            except cv2.error:
                continue
            pose = matrix_pose(rvec, tvec)
            camera_points = transform(pose, points)
            distances = np.linalg.norm(project(points, pose, camera) - pixels, axis=1)
            if not np.isfinite(distances).all():
                continue
            rms = np.sqrt(np.mean(distances.reshape(-1, 4) ** 2, axis=1))
            rms[np.any(camera_points[:, 2].reshape(-1, 4) <= 0, axis=1)] = np.inf
            score = (int(np.count_nonzero(rms < limit)), int(np.count_nonzero(distances < limit)),
                     -float(np.mean(np.minimum(rms, limit))))
            if best is None or score > best[0]:
                best = (score, pose, dict(zip(ids, rms.tolist())), inliers)
        return best

    best = refine(candidates)
    if best is None or best[0][0] != len(ids):
        # Use both IPPE solutions for each rectangular face as additional
        # consensus hypotheses. Each is still scored on every available corner.
        planar = []
        for mid in ids:
            try:
                solved, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                    np.asarray(geometry[mid], np.float64), np.asarray(corners[mid], np.float64),
                    k, d, flags=cv2.SOLVEPNP_IPPE,
                )
            except cv2.error:
                continue
            if solved:
                for rvec, tvec in zip(rvecs, tvecs):
                    pose = matrix_pose(rvec, tvec)
                    distances = np.linalg.norm(project(points, pose, camera) - pixels, axis=1)
                    planar.append((pose, np.flatnonzero(distances < limit)))
        alternate = refine(planar)
        if alternate is not None and (best is None or alternate[0] > best[0]):
            best = alternate
    # Before dropping to the two-face minimum, check whether RANSAC's
    # pointwise cutoff biased the pose toward just those two faces. A joint
    # refit must reduce total squared error AND pass all three per-ID gates.
    if best is not None and len(ids) == 3 and best[0][0] == 2:
        joint = refine([(best[1], np.arange(len(points)))])
        if (joint is not None and joint[0][0] == len(ids)
                and sum(e**2 for e in joint[2].values()) < sum(e**2 for e in best[2].values())):
            best = joint
    if best is None:
        return None
    return best[1:] if with_inliers else best[1:3]


def filter_view_markers(corners, geometry, camera, seed=None, *, with_inliers=False):
    """Test each possible single-ID removal and refit before the next decision."""
    retained = dict(corners)
    rejected = []
    solution = None
    while len(retained) >= 2:
        if solution is None:
            solution = marker_pose_consensus(retained, geometry, camera, seed, with_inliers=with_inliers)
        if solution is not None and all(
            rms < MARKER_OBSERVATION_LIMIT_PX for rms in solution[1].values()
        ):
            return retained, solution, rejected
        pose = seed if solution is None else solution[0]
        errors = {} if solution is None else solution[1]
        trials = []
        if len(retained) > 2:
            for mid in retained:
                trial = {key: value for key, value in retained.items() if key != mid}
                fitted = marker_pose_consensus(trial, geometry, camera, pose, with_inliers=with_inliers)
                if fitted is not None:
                    rms = np.asarray(list(fitted[1].values()))
                    valid = rms < MARKER_OBSERVATION_LIMIT_PX
                    score = (int(valid.sum()), -float(np.mean(np.minimum(rms, 5.0))),
                             errors.get(mid, 0.0))
                    trials.append((score, mid, fitted))
        if trials:
            _, mid, next_solution = max(trials, key=lambda result: result[0])
        elif errors:
            mid, next_solution = max(errors, key=errors.get), None
        else:
            break
        error = errors.get(mid)
        rejected.append({'id': mid, 'pnp_rmse_px': error if np.isfinite(error or 0.0) else None})
        del retained[mid]
        solution = next_solution
    return retained, None, rejected


def validate_held_markers(views, geometry, camera):
    """Validate fixed corner geometry with each tested marker excluded from pose fitting."""
    observations, skipped = [], []
    for view in views:
        corners = view['corners']
        info = {'image': view['image'], 'group': view.get('group', 0), 'split': 'test'}
        if len(corners) < 2:
            skipped.append(dict(info, reason='fewer_than_two_detected_ids'))
            continue
        for mid, measured in corners.items():
            measured = np.asarray(measured)
            support = {key: pixels for key, pixels in corners.items() if key != mid}
            if "rig" in view:
                from .stereo_tracking import fit_pose
                # Exclude the held ID from BOTH eyes before estimating the pose.
                fit = fit_pose(view["rig"], geometry, support, view["right_corners"],
                               limit=MARKER_OBSERVATION_LIMIT_PX)
                solution = None if fit is None else fit[:2]
                if solution is not None:
                    support = {key: support[key] for key in solution[1]}
            elif len(support) == 1:
                solution = marker_pose_consensus(support, geometry, camera)
            else:
                support, solution, _ = filter_view_markers(support, geometry, camera)
            if solution is None or any(value >= MARKER_OBSERVATION_LIMIT_PX for value in solution[1].values()):
                skipped.append(dict(info, id=mid, reason='no_consistent_support_pose'))
                continue
            pose, support_rms = solution
            points = geometry[mid]
            predicted = project(points, pose, camera)
            delta = np.linalg.norm(predicted - measured, axis=1)
            positive = np.all(transform(pose, points)[:, 2] > 0)
            if "rig" in view:
                rig = view["rig"]
                other = rig.transform @ pose
                positive &= np.all(transform(other, points)[:, 2] > 0)
                right = project(points, other, rig.cameras[1])
                delta = np.r_[delta, np.linalg.norm(right - view["right_corners"][mid], axis=1)]
            if not np.isfinite(delta).all():
                skipped.append(dict(info, id=mid, reason='nonfinite_projection'))
                continue
            supporting_points = np.concatenate([geometry[key] for key in support])
            planar = np.linalg.matrix_rank(supporting_points - supporting_points.mean(axis=0), tol=1e-3) < 3
            observations.append(dict(info, id=mid, measured=measured.tolist(), predicted=predicted.tolist(),
                                     corner_errors_px=delta.tolist(), rmse_px=float(np.sqrt(np.mean(delta**2))),
                                     positive_depth=bool(positive),
                                     support_ids=sorted(support), support_rmse_px=support_rms,
                                     support_pose_may_be_ambiguous=bool(planar)))
    return observations, skipped
