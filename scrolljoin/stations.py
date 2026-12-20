"""Estimate distance at each original vertex of an ordered machine track.

This module stands alone. Only NumPy and SciPy are required. The defaults were
tested on 2-voxel, 8-connected XY tracks. Use a separate array for each track.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def _cumulative(steps):
    return np.r_[0., np.cumsum(steps)]


def vertex_stations(points, *, method='projected'):
    """Return increasing voxel distances in the original vertex order.

    Pass one finite N x 2 or N x 3 polyline with distinct consecutive samples.
    'projected' assigns the tangential residual of each observation back to
    the distance on a smoothed guide. 'guide' omits that adjustment.
    'sliding29' discounts each step in proportion to the chord over 29 edges.
    'raw' computes ordinary Euclidean polyline distance. A nonpositive local
    increment reverts to the original edge length. No vertices are moved.
    """
    if method not in ('projected', 'guide', 'sliding29', 'raw'):
        raise ValueError('Unknown distance method')
    p = np.asarray(points)
    if (p.ndim != 2 or p.shape[1] not in (2, 3) or p.dtype.kind not in 'iuf'
            or not np.isfinite(p).all()):
        raise ValueError('Expected finite N x 2 or N x 3 coordinates')
    if len(p) < 2:
        return np.zeros(len(p), dtype=float)
    p = p.astype(float)
    p -= p[0].copy()
    raw = np.linalg.norm(np.diff(p, axis=0), axis=1)
    if np.any(raw <= 0):
        raise ValueError('Consecutive vertices must be distinct')
    step = raw
    if method == 'sliding29':
        q = np.pad(p, ((14, 14), (0, 0)), mode='reflect', reflect_type='odd')
        d = _cumulative(np.linalg.norm(np.diff(q, axis=0), axis=1))
        chord = np.linalg.norm(q[29:] - q[:-29], axis=1)
        step = raw * (chord / (d[29:] - d[:-29]))
    elif method != 'raw':
        padded = np.pad(p, ((32, 32), (0, 0)), mode='reflect', reflect_type='odd')
        q = gaussian_filter1d(padded, 8, axis=0)[32:-32]
        step = np.linalg.norm(np.diff(q, axis=0), axis=1)
        if method == 'projected':
            tangent = np.gradient(q, axis=0)
            norm = np.linalg.norm(tangent, axis=1, keepdims=True)
            tangent = np.divide(tangent, norm, out=np.zeros_like(tangent), where=norm > 0)
            residual = np.sum((p - q) * tangent, axis=1)
            step += np.diff(residual)
    distance = _cumulative(np.where(step <= 0, raw, step))
    if not np.isfinite(distance).all() or np.any(np.diff(distance) <= 0):
        raise ValueError('Cannot represent increasing distances at this precision')
    return distance
