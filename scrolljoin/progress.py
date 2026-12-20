"""Denoise a measured or reconstructed XY curve before measuring its progress."""
from numbers import Integral

import numpy as np
from scipy.ndimage import gaussian_filter1d

STEP = 4
PADDING = 64
SIGMA = 20


def _offsets(length):
    if not isinstance(length, Integral) or length <= 0 or length % STEP:
        raise ValueError('Length must be a positive multiple of four voxels')
    return np.arange(0, length + 1, STEP)


def _resample(path, offsets):
    """Use arc distance on the denoised polyline, never extrapolate its ends."""
    radius = min(4 * SIGMA // STEP + 1, path.shape[1] - 1)
    # Odd reflection extends a straight line exactly and pins the seed.
    padded = np.pad(path, ((0, 0), (radius, radius), (0, 0)),
                    mode='reflect', reflect_type='odd')
    smooth = gaussian_filter1d(padded, SIGMA / STEP, axis=1)[:, radius:-radius]
    smooth[:, 0] = path[:, 0]
    edges = np.linalg.norm(np.diff(smooth, axis=1), axis=2)
    arc = np.column_stack((np.zeros(len(path)), edges.cumsum(axis=1)))
    ok = arc[:, -1] >= offsets[-1]
    out = path[:, :len(offsets)].copy()
    for i in np.flatnonzero(ok):
        use = np.r_[True, edges[i] > 0]
        out[i] = np.column_stack([np.interp(offsets, arc[i, use], c[use])
                                  for c in smooth[i].T])
    return out, ok


def smooth_walk(path, length=1024, *, return_mask=False):
    """Return a batch sampled every four voxels through the requested length.

    Supply N x M x 2 walks at four-voxel spacing with 64 extra voxels per
    walk. Further samples are ignored. If a very tight bend leaves too little
    usable arc after smoothing, retain the original walk for that row. With
    return_mask=True also return a boolean indicating which rows were smoothed.
    """
    offsets = _offsets(length)
    width = len(offsets) + PADDING // STEP
    path = np.asarray(path, dtype=float)
    if (path.ndim != 3 or path.shape[2] != 2 or path.shape[1] < width
            or not np.isfinite(path[:, :width]).all()):
        raise ValueError('Expected finite N x M x 2 walks including 64 voxels of padding')
    out, ok = _resample(path[:, :width], offsets)
    return (out, ok) if return_mask else out


def smooth_track(line, index, sign, length=1024, *, return_mask=False):
    """Denoise a single directed center line, preserving calibrated eligibility.

    Return None for a short line. Use up to 64 extra voxels on the same line.
    When too little smoothed arc remains, return the original calibrated path.
    Set return_mask to also obtain a boolean flag for successful smoothing.
    """
    from scrolljoin.core import arc
    from scrolljoin.raw_track import chord_length

    offsets = _offsets(length)
    line = np.asarray(line)
    if (line.ndim != 2 or line.shape[1] != 2 or not isinstance(index, Integral)
            or not 0 <= index < len(line) or not isinstance(sign, Integral)
            or sign not in (-1, 1) or not np.isfinite(line).all()):
        raise ValueError('Expected a finite M x 2 line, valid index and sign of ±1')
    path = line[index::sign]
    s = arc(path)
    if s[-1] >= length:
        s = chord_length(path, s)
    if s[-1] < length:
        return (None, False) if return_mask else None
    keep = np.r_[True, np.diff(s) > 0]
    grid = np.arange(0, length + PADDING + 1, STEP)
    sampled = np.column_stack([np.interp(grid[grid <= s[-1]], s[keep], c[keep])
                               for c in path.T])
    out, ok = _resample(sampled[None], offsets)
    return (out[0], bool(ok[0])) if return_mask else out[0]
