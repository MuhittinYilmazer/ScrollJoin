"""Trace a five-plane sheet using local changes of tilt and heading."""
import numpy as np

from .progress import PADDING, STEP, smooth_walk
from .ribbon import LENGTH


def flow(field, tail, tip, length=LENGTH):
    """Return N x (length / 4 + 1) x 2 YX samples starting at each tip."""
    tail, tip = np.asarray(tail, float), np.asarray(tip, float)
    if (tip.ndim != 2 or tip.shape[1] != 2 or tail.shape != tip.shape
            or not np.isfinite([tail, tip]).all()
            or np.any(np.linalg.norm(tip-tail, axis=1) < 1.e-6)):
        raise ValueError('Expected finite, distinct YX seed points')
    if not isinstance(length, (int, np.integer)) or length <= 0 or length % STEP:
        raise ValueError('Length must be a positive multiple of four voxels')
    path, _ = field._walk(tail, tip, 'flow', length=length+PADDING)
    return smooth_walk(path, length)
