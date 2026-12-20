"""Order full-length Flow proposals using support and a second walk.

Only trace measurements and proposed paths enter this module. The score
changes review order. A high value does not authorize a join or export.
"""
from dataclasses import dataclass

import numpy as np

from .confidence import score
from .flow import review_walk
from .progress import PADDING, smooth_walk
from .ribbon import LENGTH, STEP


def consensus_priority(learned, weakest, separation):
    """Combine existing priorities with a binary support or agreement check.

    Supply one vector per input. Separation is the maximum Euclidean distance
    at equal progress between the two corrected walks, in voxels. Weakest is
    the minimum eight-step window support of the unsmoothed Flow walk.
    """
    q, s, d = (np.asarray(v, float) for v in (learned, weakest, separation))
    if (q.ndim != 1 or s.shape != q.shape or d.shape != q.shape
            or not np.isfinite([q, s, d]).all() or np.any((q < 0) | (q > 1))
            or np.any(s < 0) or np.any(d < 0)):
        raise ValueError('Expected aligned finite priority, support and distance vectors')
    return q + ((q > 0.) & ((s > .5) | (d <= 6.)))


def max_separation(flow, ribbon):
    """Maximum distance over the entire corrected path, including the ends."""
    a, b = np.asarray(flow, float), np.asarray(ribbon, float)
    if (a.ndim != 3 or a.shape[1:] != (1 + LENGTH // STEP, 2)
            or b.shape != a.shape or not np.isfinite([a, b]).all()):
        raise ValueError('Expected two finite N x 257 x 2 paths')
    return np.linalg.norm(a - b, axis=2).max(axis=1)


@dataclass
class Proposals:
    path: np.ndarray
    reverse: np.ndarray
    weakest: np.ndarray
    learned: np.ndarray
    ribbon: np.ndarray
    separation: np.ndarray
    priority: np.ndarray

    def order(self):
        """Highest priority first, preserving request order on ties."""
        return np.argsort(-self.priority, kind='stable')


def propose(field, tail, tip):
    """Return full-length Flow geometry, diagnostics and ordered-review scores.

    Requires an N x 2 array for each end of the observed seed chord in YX.
    This adds one forward Ribbon walk to existing learned Flow scoring.
    """
    path, reverse, weakest = review_walk(field, tail, tip)
    q = score(field, path, reverse, corrected=True, mode='flow')
    raw, _ = field._walk(np.asarray(tail, float), np.asarray(tip, float),
                         'ribbon', length=LENGTH + PADDING)
    ribbon = smooth_walk(raw)
    separation = max_separation(path, ribbon)
    return Proposals(path, reverse, weakest, q, ribbon, separation,
                     consensus_priority(q, weakest, separation))
