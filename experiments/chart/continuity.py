"""Optional export check for adjacent targets on a connected papyrus chart.

Assumes the absolute azimuth change between adjacent quad centers is less than
half a turn. A uniform whole-sheet mislabel and a hole separating components
cannot be detected. Pass only the returned copy to the splice rasterizer.
"""

from dataclasses import replace

import numpy as np
import torch


def conflict_mask(evaluation):
    """Flag local turn breaks, including the wrap-around at zero angle.

    One patch at a time on CPU. No second forward pass or learned thresholds.
    Missing targets have no vote. Invalid angles on assigned quads are unsafe.
    """
    t = evaluation.target_winding_indices.detach().cpu().numpy()
    phi = evaluation.center_theta.detach().cpu().double().numpy()
    ij = evaluation.quad_ijs.detach().cpu().numpy()
    offsets = evaluation.patch_offsets.tolist()
    shapes = evaluation.quad_shapes.tolist()
    if not (
        len(t) == len(phi) == len(ij) == offsets[-1] and len(shapes) + 1 == len(offsets)
    ):
        raise ValueError("Inconsistent packed atlas")
    flag = np.zeros(len(shapes), dtype=bool)
    for i, shape in enumerate(shapes):
        sl = slice(offsets[i], offsets[i + 1])
        use = t[sl] >= 0
        if not use.any():
            continue
        a = phi[sl][use]
        if not np.isfinite(a).all():
            flag[i] = True
            continue
        u = np.full(shape, np.nan)
        u[tuple(ij[sl][use].T)] = t[sl][use] + a / (2 * np.pi)
        flag[i] = any(np.any(np.abs(np.diff(u, axis=axis)) >= 0.5) for axis in (0, 1))
    return torch.from_numpy(flag)


def guard_splicing(evaluation):
    """Veto conflicting patches in both splice gates, preserving strict metrics."""
    blocked = conflict_mask(evaluation)
    p = evaluation.profiles["splicing"]

    def allow(gate):
        if gate.shape != blocked.shape:
            raise ValueError("Patch count mismatch")
        return gate & ~blocked.to(gate.device)

    gated = replace(
        p,
        satisfied_patches=allow(p.satisfied_patches),
        boundary_satisfied_patches=allow(p.boundary_satisfied_patches),
    )
    return replace(evaluation, profiles={**evaluation.profiles, "splicing": gated})
