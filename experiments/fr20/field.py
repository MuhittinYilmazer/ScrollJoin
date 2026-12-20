"""Apply a piecewise trilinear radial edit to fitted spiral ZYX points."""

import numpy as np
import repair
from calibrate import KNOTS, STEP


def apply(points, grids, dr, back=False):
    """Interpolate forward knots first, even in inverse mode."""
    p = np.array(points, dtype=np.float64, copy=True)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Need finite ZYX points")
    a, r = repair.polar(p[:, 1:], dr)
    i, j, u, v = repair.grid_coords(a, r)
    z = ((p[:, 0] - KNOTS[0]) / STEP + 1).clip(0, len(grids) - 1)
    k = np.minimum(np.floor(z).astype(int), len(grids) - 2)
    t = z - k
    ii = (i + 1) % repair.NA

    def value(jj):
        def angular(kk):
            return grids[kk, i, jj] * (1 - u) + grids[kk, ii, jj] * u

        return jj * repair.H + angular(k) * (1 - t) + angular(k + 1) * t

    if back:
        lo = np.zeros_like(j)
        hi = np.full_like(j, repair.NR - 1)
        for _ in range(int(np.ceil(np.log2(repair.NR - 1)))):
            m = (lo + hi) // 2
            left = value(m) <= r
            lo, hi = np.where(left, m, lo), np.where(left, hi, m)
        y0, y1 = value(lo), value(lo + 1)
        r1 = (lo + (r - y0) / (y1 - y0)) * repair.H
    else:
        r1 = (1 - v) * value(j) + v * value(j + 1)
    scale = np.divide(r1, r, out=np.ones_like(r), where=(r > 0) & (r < repair.RK[-1]))
    p[:, 1:] *= scale[:, None]
    return p
