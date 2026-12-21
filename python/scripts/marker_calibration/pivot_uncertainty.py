"""First-order pose and fixed-tip uncertainty, without changing the calibrated rod."""

from __future__ import annotations

import cv2
import numpy as np

def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def pose_model(rotation, translation, retained, inliers, camera, geometry, *, shared):
    """PnP sensitivity at the actual LM inliers, in right rotation increments and camera mm."""
    ids = sorted(retained)
    points = np.concatenate([geometry[i] for i in ids])[inliers]
    pixels = np.concatenate([retained[i] for i in ids])[inliers]
    pred, jac = cv2.projectPoints(points, cv2.Rodrigues(rotation)[0], translation,
                                  camera["matrix"], camera["distortion"])
    # d(pixel)/d(camera point) including distortion equals the translation block.
    proj = jac[:, 3:6].reshape(-1, 2, 3)
    local = proj @ rotation
    angular = -local @ np.stack([skew(pt) for pt in points])
    J = np.concatenate((angular, proj), axis=2).reshape(-1, 6)
    u, s, vt = np.linalg.svd(J, full_matrices=False)
    if s[-1] <= s[0] * np.finfo(float).eps * max(J.shape):
        raise ValueError("PnP Jacobian is rank deficient")
    inverse = (vt.T / s) @ u.T
    sensitivity = None
    if shared:
        # All frames observe the SAME uncertain geometry. Keep its common column order.
        order = sorted(geometry)
        corner_index = np.concatenate([4 * order.index(i) + np.arange(4) for i in ids])[inliers]
        sensitivity = np.zeros((6, 4 * len(order), 3))
        sensitivity[:, corner_index] = -np.einsum("ijk,jkl->ijl", inverse.reshape(6, -1, 2), local)
        sensitivity = sensitivity.reshape(6, -1)
    rss = np.sum((pred.reshape(-1, 2) - pixels)**2)
    return inverse @ inverse.T, sensitivity, rss, len(J) - 6


def tip_jacobians(rotations, offset):
    identity = np.broadcast_to(np.eye(3), rotations.shape)
    return np.concatenate((-rotations @ skew(offset), identity), axis=2)


def generalized_fit(blocks, design, shared):
    """Solve GLS for [R, -I | -t] with covariance blockdiag(blocks) + shared @ shared.T."""
    white = np.linalg.inv(np.linalg.cholesky(blocks))
    data = (white @ design).reshape(-1, 7)
    if shared is None:
        return np.linalg.lstsq(data[:, :6], data[:, 6], rcond=None)[0]
    # Woodbury elimination of the common geometry error avoids a dense (3*frames)^2 matrix.
    low_rank = (white @ shared).reshape(len(data), -1)
    gram = low_rank.T @ low_rank + np.eye(low_rank.shape[1])
    projected = data - low_rank @ np.linalg.solve(gram, low_rank.T @ data)
    normal = data[:, :6].T @ projected
    return np.linalg.solve(normal[:, :6], normal[:, 6])


def weighted_fit(rotations, translations, models, initial, geometry_covariance=None, *, frame_only=False):
    """Feasible GLS. Only training poses and their inlier residuals enter the weights."""
    unit, maps, rss, dof = zip(*models)
    # Pooled pixel noise prevents a near-zero reprojection residual at few inliers
    # from producing arbitrarily high precision.
    pixel_var = sum(rss) / sum(dof)
    if not np.isfinite(pixel_var) or pixel_var <= np.finfo(float).eps:
        raise ValueError("Insufficient noise information for covariance weighting")
    pose_cov = np.stack(unit) * pixel_var
    common = None
    if geometry_covariance is not None:
        values, vectors = np.linalg.eigh(geometry_covariance)
        active = values > values[-1] * 1e-12
        common = np.stack(maps) @ (vectors[:, active] * np.sqrt(values[active]))
    design = np.concatenate((rotations, -np.broadcast_to(np.eye(3), rotations.shape),
                             -translations[:, :, None]), axis=2)
    x = initial.copy()
    for _ in range(40):
        A = tip_jacobians(rotations, x[:3])
        blocks = A @ pose_cov @ A.transpose(0, 2, 1)
        shared = None if common is None else A @ common
        marginal = blocks if shared is None else blocks + shared @ shared.transpose(0, 2, 1)
        if frame_only:
            # Trace measures expected squared 3D distance. This approximation
            # deliberately discards direction and cross-frame correlations.
            variance = np.trace(marginal, axis1=1, axis2=2) / 3
            blocks = marginal = np.eye(3) * variance[:, None, None]
            shared = None
        residual = design[:, :, :6] @ x - design[:, :, 6]
        z = np.linalg.solve(np.linalg.cholesky(marginal), residual[..., None])
        # Frame-level Huber downweighting beyond the 95% chi-square radius for 3D.
        inflation = np.maximum(1., np.linalg.norm(z, axis=(1, 2)) / 2.79548)
        updated = generalized_fit(blocks * inflation[:, None, None], design, shared)
        if np.linalg.norm(updated - x) < 1e-6:
            return updated
        x = updated
    raise ValueError("Pivot covariance iteration did not converge")


def select_fit(rotations, translations, models, covariance, baseline, solve, limit_mm):
    """Blocked training-only comparison. Final reporting always uses unweighted 3D distances."""
    indices = np.arange(len(rotations))
    losses = {"baseline": [], "frame": [], "directional": []}
    folds = np.array_split(indices, 5)
    for held in folds:
        keep = np.setdiff1d(indices, held)
        r, t = rotations[keep], translations[keep]
        try:
            p, c, _ = solve(r, t, limit_mm)
        except (ValueError, np.linalg.LinAlgError):
            return baseline, {"method": "baseline", "fallback": "insufficient_fold_coverage"}
        start = np.r_[p, c]
        for method in list(losses):
            try:
                x = start if method == "baseline" else weighted_fit(
                    r, t, [models[i] for i in keep], start, covariance, frame_only=method == "frame")
                e = rotations[held] @ x[:3] + translations[held] - x[3:]
                losses[method].extend(np.sum(e**2, axis=1))
            except (ValueError, np.linalg.LinAlgError):
                del losses[method]
    scores = {key: float(np.sqrt(np.mean(v))) for key, v in losses.items()}
    # An outlying pose block can dominate pooled RMS. Require repeatability
    # across a majority of the chronological training blocks as well.
    fold_loss = {name: np.array([np.mean(np.asarray(values)[block]) for block in folds])
                 for name, values in losses.items()}
    wins = {key: int(np.count_nonzero(loss < fold_loss["baseline"]))
            for key, loss in fold_loss.items() if key != "baseline"}
    info = dict(method="baseline", geometry_covariance=covariance is not None,
                training_cv_rms_mm=scores, better_blocks=wins, blocks=len(folds))
    for method in sorted(scores, key=scores.get):
        if method == "baseline":
            break
        if wins[method] <= len(folds) // 2:
            continue
        try:
            x = weighted_fit(rotations, translations, models, baseline, covariance,
                             frame_only=method == "frame")
        except (ValueError, np.linalg.LinAlgError):
            continue
        e = rotations @ x[:3] + translations - x[3:]
        if np.sqrt(np.mean(np.sum(e**2, axis=1))) < limit_mm:
            return x, dict(info, method=method)
    return baseline, info
