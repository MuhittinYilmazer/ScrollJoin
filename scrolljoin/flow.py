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


def review_walk(field, tail, tip, length=LENGTH):
    """Correct progress but assess reversibility and support on the raw parent.

    Matching the fixed comparison, the extra 64 voxels are only for denoising.
    Diagnostics cover the requested interval before denoising.
    """
    tail, tip = np.asarray(tail, float), np.asarray(tip, float)
    if (tip.ndim != 2 or tip.shape[1] != 2 or tail.shape != tip.shape
            or not len(tip) or not np.isfinite([tail, tip]).all()
            or np.any(np.linalg.norm(tip-tail, axis=1) < 1.e-6)):
        raise ValueError('Expected finite, distinct YX seed points')
    if length not in (256, 512, 1024) or not isinstance(length, (int, np.integer)):
        raise ValueError('Use a review length of 256, 512 or 1024')
    full, support = field._walk(tail, tip, 'flow', length=length+PADDING)
    raw = full[:, :length//STEP+1]
    back = field._walk(2*raw[:, -1]-raw[:, -5], raw[:, -1], 'flow', length=length)[0]
    reverse = np.linalg.norm(raw-back[:, ::-1], axis=2).max(1)
    windows = np.lib.stride_tricks.sliding_window_view(support[:, :length//STEP], 8, axis=1)
    return smooth_walk(full, length), reverse, windows.mean(2).min(1)
