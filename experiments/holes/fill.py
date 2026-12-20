"""Masked XYZ reconstruction plus a CT-based normal displacement probe."""

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import spsolve


def normals(x):
    n = np.cross(*np.gradient(x.astype(float), axis=(0, 1)))
    return n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-10)


def stencil(mask):
    index = np.arange(mask.size).reshape(mask.shape)
    ctr = index[1:-1, 1:-1].ravel()
    hood = ctr[:, None] + np.array([-mask.shape[1], -1, 0, 1, mask.shape[1]])
    mat = sparse.csr_matrix(
        (
            np.tile([-1.0, -1.0, 4.0, -1.0, -1.0], len(ctr)),
            hood.ravel(),
            np.arange(len(ctr) + 1) * 5,
        ),
        shape=(len(ctr), mask.size),
    )
    return mat, ctr


def fill(xyz, mask, harmonic=False):
    xyz = np.array(xyz, dtype=float, copy=True)
    if xyz.shape != mask.shape + (3,) or mask.dtype != bool:
        raise ValueError("Expected XYZ and same-size Boolean mask")
    if mask[:2].any() or mask[-2:].any() or mask[:, :2].any() or mask[:, -2:].any():
        raise ValueError("Need two known rings")
    xyz[mask] = 0.0
    if not np.isfinite(xyz).all():
        raise ValueError("Invalid context")
    if mask.any():
        lap, ctr = stencil(mask)
        u = mask.ravel()
        a = lap[:, u]
        b = -lap @ xyz.reshape(-1, 3)
        if harmonic:
            xyz[mask] = spsolve(a[u[ctr]], b[u[ctr]])
        else:
            xyz[mask] = spsolve((a.T @ a).tocsc(), a.T @ b)
    return xyz.astype("f4")


def sample(ct, origin, xyz):
    coords = np.moveaxis((xyz - origin)[..., ::-1], -1, 0)
    p = ndi.map_coordinates(
        ct, coords, output=np.float64, order=1, mode="constant", cval=np.nan
    )
    if not np.isfinite(p).all():
        raise ValueError("Sample outside CT")
    return p


def refine(base, mask, ct, origin, reg=0.01, iters=3):
    """Solve for a smooth scalar displacement normal to the initial surface."""
    base = base.astype(float)
    n = normals(base)
    ids = np.arange(mask.size).reshape(mask.shape)
    ii = np.r_[ids[:-1].ravel(), ids[:, :-1].ravel()]
    jj = np.r_[ids[1:].ravel(), ids[:, 1:].ravel()]
    u = mask.ravel()
    eye = sparse.eye(mask.size, format="csr")
    D = (eye[jj] - eye[ii])[:, u]
    B = stencil(mask)[0][:, u]
    op = (D.T @ D + 0.7 * (B.T @ B) + reg * sparse.eye(u.sum())).tocsc()
    solve = sparse.linalg.factorized(op)
    h = np.zeros_like(mask, dtype=float)
    for _ in range(iters):
        q = (
            base[:, :, None, :]
            + n[:, :, None, :] * (h[:, :, None] + np.arange(-8, 9))[..., None]
        )
        im = sample(ct, origin, q)

        def smooth(f):
            return ndi.gaussian_filter(f, (1.5, 1.5, 2.5))[:, :, 8]

        dr, dc, dz = np.gradient(ndi.gaussian_filter(im, (0.65, 0.65, 1.0)))
        power = smooth(dz * dz)
        sy, sx = [-smooth(t * dz) / (power + 1.0) for t in (dr, dc)]
        slope = np.r_[
            ((sy[1:] + sy[:-1]) / 2).ravel(), ((sx[:, 1:] + sx[:, :-1]) / 2).ravel()
        ]
        h[mask] = solve(D.T @ (D @ h[mask] + np.clip(slope, -1.0, 1.0)))
    return (base + h[..., None] * n).astype("f4")
