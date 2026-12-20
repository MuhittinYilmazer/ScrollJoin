"""Periodic radial correction for an already fitted spiral.

Use fit_corrections on observations in fitted spiral coordinates. Only the
optional Villa adapter imports torch. All numeric optimization runs on CPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg

NA = 320  # periodic angular cells
NR = 73  # radial knots, including both fixed endpoints
H = 2.0  # winding units between knots
LO, HI = 0.35, 2.5  # permitted slopes of corrected radius
N = NA * NR
RK = H * np.arange(NR)


def limit_slopes(x):
    """Return offsets with fixed endpoints and all radial slopes in [LO, HI].

    Make f - LO*r nondecreasing, then HI*r - f nondecreasing. In the second
    pass each increment is already at most (HI-LO)*H. Clipping, prefix maxima,
    suffix minima and averaging preserve that upper bound.
    """
    f = np.asarray(x).reshape(NA, NR) + RK
    f[:, 0] = RK[0]
    f[:, -1] = RK[-1]

    def monotone(g):
        g = np.clip(g, 0.0, g[:, [-1]])
        return (
            np.maximum.accumulate(g, axis=1)
            + np.minimum.accumulate(g[:, ::-1], axis=1)[:, ::-1]
        ) / 2

    f = LO * RK + monotone(f - LO * RK)
    f = HI * RK - monotone(HI * RK - f)
    return (f - RK).reshape(-1)


def polar(yx, dr):
    """Angle in turns, radius in winding units, coordinates in YX order."""
    if not np.isfinite(dr) or dr <= 0:
        raise ValueError("dr must be a finite positive winding spacing")
    y, x = np.asarray(yx, dtype=np.float64).T
    return np.arctan2(y, x) / (2 * math.pi) % 1.0, np.hypot(y, x) / dr


def grid_coords(a, r):
    s, t = a * NA, (r / H).clip(0.0, NR - 1.0)
    i, j = np.floor(s).astype("i4"), np.minimum(np.floor(t).astype("i4"), NR - 2)
    return i % NA, j, s - i, t - j


def design(a, r):
    """One sparse row of four bilinear interpolation weights per observation."""
    i, j, u, v = grid_coords(a, r)
    p, q = i * NR + j, ((i + 1) % NA) * NR + j
    ind = np.column_stack([p, p + 1, q, q + 1])
    w = np.column_stack([(1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v])
    return sp.csr_matrix(
        (w.ravel(), ind.ravel(), np.arange(len(a) + 1, dtype="i4") * 4),
        shape=(len(a), N),
    )


def penalty():
    idx = np.arange(N, dtype="i4").reshape(NA, NR)
    source = np.r_[idx[:, :-1].ravel(), idx.ravel()]
    target = np.r_[idx[:, 1:].ravel(), np.roll(idx, 1, axis=0).ravel()]
    eye = sp.eye(N, format="csr")
    diff = eye[source] - eye[target]
    prior = 0.05 * eye + 0.30 * (diff.T @ diff)
    mask = np.ones(N)
    mask[idx[:, 0]] = 0.0
    mask[idx[:, -1]] = 0.0
    return prior, sp.diags(mask, format="csr")


@dataclass
class Equations:
    A: sp.csr_matrix
    y: np.ndarray
    w: np.ndarray


def equations(track_yx, lengths, dr, pair_yx=None, targets=None):
    """Build robust least-squares rows. Inputs are already in the fitted frame.

    Track samples are contiguous, with one count per polyline. Each observed
    pair has a signed target winding difference (second minus first).
    """
    track_yx = np.asarray(track_yx)
    lengths = np.asarray(lengths)
    if (
        lengths.ndim != 1
        or lengths.dtype.kind not in "iu"
        or len(lengths) == 0
        or (lengths < 2).any()
        or track_yx.shape != (sum(map(int, lengths)), 2)
    ):
        raise ValueError(
            "Expected Nx2 track points and one integer count >= 2 per track"
        )
    if pair_yx is None and targets is None:
        pair_yx = np.empty((0, 2, 2))
        targets = np.empty(0)
    pair_yx, targets = np.asarray(pair_yx), np.asarray(targets)
    if targets.ndim != 1 or pair_yx.shape != (len(targets), 2, 2):
        raise ValueError("Expected Kx2x2 pair points and K signed differences")
    yx = np.vstack([track_yx, pair_yx.reshape(-1, 2)])
    if not np.isfinite(yx).all() or not np.isfinite(targets).all():
        raise ValueError("Non-finite evidence")
    a, r = polar(yx, dr)
    M = len(track_yx)
    B = design(a[:M], r[:M])

    # Accumulate principal angular increments before taking long differences.
    # Integer offsets across track breaks cancel within each track.
    phase = r[:M] - a[:M] + np.r_[0.0, np.cumsum(np.rint(np.diff(a[:M])))]
    track = np.repeat(np.arange(len(lengths)), lengths.astype(np.int64))
    matrices, rs, weights = [], [], []
    for lag in (2, 8, 32):
        ii = np.flatnonzero(track[lag:] == track[:-lag])
        jj = ii + lag
        matrices.append(B[jj] - B[ii])
        rs.append(phase[ii] - phase[jj])
        weights.append(np.ones(len(ii)))

    # Each ray pair takes the shorter angular route across the periodic seam.
    A = design(a[M:], r[M:])
    matrices.append(A[1::2] - A[::2])
    da = a[M + 1 :: 2] - a[M::2]
    dray = r[M + 1 :: 2] - r[M::2]
    rs.append(targets - (dray - (da - np.rint(da))))
    weights.append(2 * np.ones(len(da)))
    return (
        B,
        r[:M] - a[:M],
        Equations(
            sp.vstack(matrices, format="csr"),
            np.concatenate(rs),
            np.concatenate(weights),
        ),
    )


def normal(A, y, w, delta, x):
    """Normal equations for one Huber iteratively reweighted least-squares step."""
    residual = A @ x - y
    w = w * (delta / np.maximum(np.abs(residual), delta))
    Aw = A.copy()
    Aw.data *= np.repeat(w, np.diff(A.indptr))
    return (A.T @ Aw).tocsr(), A.T @ (w * y)


def solve(B, phase, eq, coupled=True):
    """Yield named displacement grids after the specified optimization stages."""
    prior, mask = penalty()
    boundary = sp.eye(N, format="csr") - mask
    x = np.zeros(N)
    for step in range(1, 7):
        Q, g = prior, np.zeros(N)
        if coupled:
            QQ, gg = normal(eq.A, eq.y, eq.w, 0.20, x)
            Q, g = Q + QQ, g + gg
        if step > 3 or not coupled:
            target = np.rint(phase + B @ x) - phase
            QQ, gg = normal(B, target, 1.0, 0.12, x)
            Q, g = Q + QQ, g + gg
        Q = mask @ Q @ mask + boundary
        g = mask @ g
        new, stat = cg(
            Q, g, x0=x, M=sp.diags(1.0 / Q.diagonal()), rtol=1.0e-6, maxiter=500
        )
        if stat != 0:
            raise RuntimeError(f"CG did not converge at step {step} (status {stat})")
        x = limit_slopes(new)
        if coupled and step == 3:
            yield "differences", x.copy()
        elif step == 6:
            yield "coupled" if coupled else "nearest", x.copy()


@dataclass
class Correction:
    """Invertible, piecewise linear radial correction in fitted coordinates."""

    grid: np.ndarray
    dr: float

    def __post_init__(self):
        self.grid = np.array(self.grid, dtype=np.float64, copy=True).reshape(NA, NR)
        self.f = self.grid + RK
        slopes = np.diff(self.f, axis=1) / H
        if not (
            np.isfinite(self.dr)
            and self.dr > 0
            and slopes.min() >= LO - 1e-10
            and slopes.max() <= HI + 1e-10
            and (self.grid[:, [0, -1]] == 0).all()
        ):
            raise ValueError("Invalid correction")
        self.f.flags.writeable = False
        self.grid.flags.writeable = False

    def remap(self, a, r, back=False):
        """Map radii at fixed angles, in turns and winding units respectively."""
        a, r = np.broadcast_arrays(
            np.asarray(a, dtype=np.float64), np.asarray(r, dtype=np.float64)
        )
        if not np.isfinite(a).all() or not np.isfinite(r).all():
            raise ValueError("Non-finite polar coordinates")
        i, j, u, v = grid_coords(a % 1.0, r)
        ii = (i + 1) % NA

        def lookup(k):
            return self.f[i, k] * (1 - u) + self.f[ii, k] * u

        if back:
            # Find the interval whose interpolated mapped knots bracket r.
            low, high = np.zeros_like(j), np.full_like(j, NR - 1)
            for _ in range(math.ceil(math.log2(NR - 1))):
                mid = (low + high) // 2
                left = lookup(mid) <= r
                low, high = np.where(left, mid, low), np.where(left, high, mid)
            j = low.clip(0, NR - 2)
            y0, y1 = lookup(j), lookup(j + 1)
            value = (j + (r - y0) / (y1 - y0)) * H
        else:
            value = lookup(j) * (1 - v) + lookup(j + 1) * v
        return np.where((r < 0) | (r >= RK[-1]), r, value)

    def apply_zyx(self, points, back=False):
        """Return a new float64 array. Preserve depth and angle."""
        points = np.asarray(points)
        if points.ndim < 1 or points.shape[-1] != 3 or not np.isfinite(points).all():
            raise ValueError("Expected finite ZYX points")
        q = points.reshape(-1, 3).astype("f8")
        a, r = polar(q[:, 1:], self.dr)
        y = self.remap(a, r, back)
        q[:, 1:] *= np.divide(y, r, out=np.ones_like(r), where=r > 0)[:, None]
        return q.reshape(points.shape)


def fit_corrections(track_yx, lengths, dr, pair_yx=None, targets=None, *, coupled=True):
    """Yield (stage name, Correction) for one slab. Use the final stage to deploy."""
    args = equations(track_yx, lengths, dr, pair_yx, targets)
    for name, grid in solve(*args, coupled=coupled):
        yield name, Correction(grid, dr)


class Edited:
    """Frozen Villa model adapter for its CPU evaluation functions, without gradients."""

    def __init__(self, model, correction):
        if not np.isclose(float(model.get_dr_per_winding()), correction.dr):
            raise ValueError("Inconsistent radial spacing")
        self.model = model
        self.correction = correction
        self.transform = model.get_slice_to_spiral_transform()

    def get_dr_per_winding(self):
        return self.model.get_dr_per_winding()

    def get_slice_to_spiral_transform(self):
        return self

    def _apply(self, points, back=False):
        import torch

        if points.device.type != "cpu" or not points.is_floating_point():
            raise ValueError("Expected CPU floating point tensors")
        q = self.correction.apply_zyx(points.detach().numpy(), back)
        return torch.from_numpy(q).to(dtype=points.dtype)

    def __call__(self, points):
        return self._apply(self.transform(points))

    def inv(self, points):
        return self.transform.inv(self._apply(points, True))
