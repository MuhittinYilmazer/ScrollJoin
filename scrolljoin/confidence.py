"""Rank measured short-track extensions for private review.

A higher score means higher review priority. This is an ordering statistic.
It is neither a calibrated probability nor a decision to accept a path.
"""
import numpy as np
from scipy.special import expit

from .ribbon import LENGTH, STEP, _dot, _unit

WIDTH = LENGTH // STEP + 1
# Intercept, log reverse error, log tangent scatter, and (raw only) log excess.
# Fit on the two initial batches with python -m scrolljoin.confidence_train.
WEIGHTS = {
    'raw': (-11.373554802, -.689540340, -2.116210833, -2.855878757),
    'corrected': (-8.333891238, -.753356846, -2.984853251),
}


def evidence(field, path, reverse):
    """Return three log features and a mask for unsupported spans.

    Only measured traces and walk outputs enter. Supply an N-vector of maximum
    discrepancies of each unsmoothed walk against a fresh return walk, even
    for proposals that have subsequently been smoothed.
    """
    path = np.asarray(path, dtype=float)
    reverse = np.asarray(reverse, dtype=float)
    if (path.ndim != 3 or path.shape[1:] != (WIDTH, 2) or not np.isfinite(path).all()
            or reverse.shape != (len(path),) or not np.isfinite(reverse).all()
            or (reverse < 0).any()):
        raise ValueError('Expected N x 257 x 2 finite paths and N nonnegative reverse errors')
    # Probe every eight voxels. Absolute sine ignores measurement tangent sign.
    probe = path[:, ::2]
    heading = np.gradient(probe, axis=1)
    if np.any(np.linalg.norm(heading, axis=2) < 1.e-8):
        raise ValueError('Cannot score a collapsed heading')
    normal = _unit(heading)[:, :, ::-1] * [-1., 1.]
    missing = np.ones(probe.shape[:2], dtype=bool)
    mismatch = []
    for tree, tangent in zip(field.trees, field.tangents):
        d, i = tree.query(probe)
        missing &= d > 12.
        mismatch.append(np.abs(_dot(tangent[i], normal)))
    scatter = np.mean(mismatch, axis=0).std(axis=1)
    # Stable straight extrapolation could otherwise obtain an excellent rank.
    unsupported = np.lib.stride_tricks.sliding_window_view(missing, 5, axis=1).all(2).any(1)
    # Short-scale bends can consume the raw length budget before arrival.
    chord = np.linalg.norm(path[:, 8:] - path[:, :-8], axis=2)
    excess = np.quantile(np.maximum(0., 8 * STEP - chord), .90, axis=1)
    x = np.log(np.column_stack((reverse, scatter, excess)) + [.25, .01, .03])
    return x, unsupported


def _predict(x, unsupported, weights):
    priority = expit(weights[0] + x[:, :len(weights)-1] @ weights[1:])
    return np.where(unsupported, 0., priority)


def score(field, path, reverse, *, corrected=False, mode='ribbon'):
    """Score N x 257 x 2 paths, leaving their geometry unchanged.

    For a smooth_walk result, pass corrected=True and the reverse error of
    its raw parent in the same mode. Both corrected modes use the same model.
    Sort descending, resolving ties by original request order.
    """
    if mode not in ('ribbon', 'flow') or (mode == 'flow' and not corrected):
        raise ValueError('Expected raw ribbon, corrected ribbon or corrected flow')
    weights = WEIGHTS['corrected' if corrected else 'raw']
    return _predict(*evidence(field, path, reverse), weights)
