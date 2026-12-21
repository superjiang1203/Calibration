"""Local BA uncertainty of decoded corners in the reference marker frame."""

from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu


def estimate_corner_covariance(problem):
    """Frame-clustered sandwich estimate for the final soft-L1 BA.

    Condition on intrinsics, fixed dimensions and the accepted training set.
    Corners in one image can be correlated. Each image contributes one score
    vector, with other images treated as independent. This measures local
    precision, not systematic errors common to the entire session.
    """
    residual, jac = problem.evaluate(problem.x)
    corners = problem.corner_jacobian()
    n = corners.shape[1]  # all geometry parameters precede the nuisance poses
    count = len(problem.frame_sizes)
    if count < 2 or jac.shape[0] <= jac.shape[1]:
        raise ValueError("Insufficient observations for BA uncertainty")

    # For soft-L1, psi(r) = r*w and dpsi/dr = w³. Use the raw BA Jacobian.
    w = 1 / np.sqrt(1 + (residual / problem.soft_l1_scale_px) ** 2)
    h = jac.T @ jac.multiply((w**3)[:, None])
    diagonal = h.diagonal()
    if np.any(diagonal <= 0) or not np.all(np.isfinite(diagonal)):
        raise ValueError("Unobservable BA parameter")
    scale = 1 / np.sqrt(diagonal)  # rotations, lengths and log lengths have different units
    h = h.multiply(scale).multiply(scale[:, None]).tocsc()
    frame_ids = np.repeat(np.arange(count), problem.frame_sizes)
    psi = csr_matrix((residual * w, frame_ids, np.arange(len(residual) + 1)),
                     shape=(len(residual), count))
    scores = (jac.T @ psi).multiply(scale[:, None]).tocsr()

    # Eliminate all placement and board-to-camera poses, retaining correlations
    # between different markers. Never invert the full per-frame normal matrix.
    reduced = h[:n, :n].toarray()
    rhs = scores[:n].toarray()
    if n < h.shape[0]:
        cross = h[n:, :n].toarray()
        elimination = splu(h[n:, n:]).solve(cross)
        reduced -= cross.T @ elimination
        rhs -= (scores[n:].T @ elimination).T
    reduced = (reduced + reduced.T) * 0.5
    if np.linalg.eigvalsh(reduced)[0] <= np.finfo(float).eps * h.shape[0]:
        raise ValueError("Rank-deficient geometry after marginalizing poses")
    influence = (corners * scale[:n]) @ np.linalg.solve(reduced, rhs)
    covariance = (influence @ influence.T) * (count / (count - 1))
    if not np.isfinite(covariance).all() or not np.any(covariance):
        raise ValueError("No finite nonzero BA uncertainty estimate")
    return covariance


def save_corner_covariance(geometry_path, geometry, covariance):
    """Store all cross-marker blocks without changing the geometry YAML schema."""
    ids = sorted(geometry)
    path = Path(geometry_path).with_suffix(".covariance.npz")
    np.savez_compressed(
        path, marker_ids=np.asarray(ids), marker_positions_mm=np.stack([geometry[i] for i in ids]),
        covariance_mm2=np.asarray(covariance, dtype=float),
    )
    return path


def load_corner_covariance(geometry_path, geometry):
    """Return (12N, 12N) mm² in sorted ID / corner / XYZ order, or None for legacy YAML."""
    path = Path(geometry_path).with_suffix(".covariance.npz")
    if not path.is_file():
        return None
    ids = sorted(geometry)
    try:
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["marker_ids"], ids):
                return None
            if not np.array_equal(data["marker_positions_mm"], np.stack([geometry[i] for i in ids])):
                return None
            cov = np.asarray(data["covariance_mm2"], dtype=float)
        if cov.shape != (12 * len(ids),) * 2 or not np.isfinite(cov).all():
            return None
        if not np.allclose(cov, cov.T, rtol=1e-9, atol=1e-12):
            return None
        # The fixed reference and shape constraints imply zero-variance directions.
        eigenvalues = np.linalg.eigvalsh(cov)
        if eigenvalues[-1] <= 0 or eigenvalues[0] < -1e-10 * eigenvalues[-1]:
            return None
        return cov
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile, np.linalg.LinAlgError):
        return None
