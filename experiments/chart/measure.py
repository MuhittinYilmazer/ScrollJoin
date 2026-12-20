"""Rotate the UV array of one physical mesh. Compare frozen methods and scores."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order

import fr20
from obtain import sample
import ordered
import satisfaction_metrics as sm
from tifxyz import Patch, load_tifxyz


def edges(mask):
    ids = np.full(mask.shape, -1)
    ids[mask] = np.arange(mask.sum())
    i = np.r_[ids[:-1].ravel(), ids[:, :-1].ravel()]
    j = np.r_[ids[1:].ravel(), ids[:, 1:].ravel()]
    valid = (i >= 0) & (j >= 0)
    return i[valid], j[valid]


def angular(valid, a, q):
    """Lift each connected component independently. Reject ambiguous loops and ties."""
    i, j = edges(valid)
    g = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(q), len(q)))
    labels, n = ndimage.label(valid)
    comp = labels[valid]
    target = np.full(len(q), -1, dtype=int)
    for c in range(1, n + 1):
        sel = comp == c
        idx = np.flatnonzero(sel)
        order, parent = breadth_first_order(g, idx[0], directed=False)
        assert len(order) == len(idx)
        offset = np.zeros(len(q), dtype=int)
        steps = np.rint(a[parent[order[1:]]] - a[order[1:]]).astype(int)
        for v, d in zip(order[1:], steps):
            offset[v] = offset[parent[v]] + d
        b = sel[i]
        if np.any(np.abs(np.diff((a + offset)[np.stack([i[b], j[b]])], axis=0)) >= 0.5):
            continue
        gauge = np.median(q[sel] - offset[sel])
        if abs(gauge % 1 - 0.5) <= 1.0e-7:
            continue
        target[sel] = offset[sel] + int(np.floor(gauge + 0.5))
    return target, n


class Edit:
    def __init__(self, model, field):
        self.m, self.field = model, field

    def radial(self, p, forward):
        a = (torch.atan2(p[:, 1], p[:, 2]) % (2 * np.pi)).numpy().astype(float) / (
            2 * np.pi
        )
        z = p[:, 0].numpy().astype(float)
        r = np.linalg.norm(p[:, 1:].numpy().astype(float), axis=1)
        q = r / self.m.dr - a
        assert np.all(q > 0)
        if forward:
            q1 = ordered.reassign(self.field, z, a, q)
        else:
            k = np.floor(q)
            q1 = (1 - (q - k)) * ordered.radius(self.field, z, a, k) + (
                q - k
            ) * ordered.radius(self.field, z, a, k + 1)
        y = p.clone()
        y[:, 1:] *= torch.as_tensor((self.m.dr * (q1 + a) / r)[:, None], dtype=p.dtype)
        return y

    def __call__(self, x):
        return self.radial(self.m.transform(x), True)

    def inv(self, p):
        return self.m.transform.inv(self.radial(p, False))


def native(f, dr, patch):
    out = sm.get_patch_satisfied_areas(
        f,
        dr,
        [patch],
        fr20.Z_BEGIN,
        fr20.Z_END,
        metrics_overrides=dict(sm.metrics_config),
    )
    return out[3][0], out[5][0]


def audit(m, patch):
    dr = m.model.get_dr_per_winding()
    all_rows = []
    for rotation in range(4):
        p = torch.rot90(patch.zyxs, rotation, [0, 1]).contiguous()
        now = Patch(p, patch.scale, None, None)
        flags, t = native(m.transform, dr, now)
        lo, hi = fr20.Z_BEGIN, fr20.Z_END
        zv = p[..., 0].unfold(0, 2, 1).unfold(1, 2, 1)
        mask = (
            now.valid_quad_mask & (zv.amax((-2, -1)) >= lo) & (zv.amin((-2, -1)) < hi)
        )
        q = ((p[:-1, :-1] + p[1:, :-1] + p[:-1, 1:] + p[1:, 1:]) / 4)[mask]
        sp = m.transform(q)
        theta, _, r = sm.get_theta_and_radii(sp[:, 1:], dr)
        a = theta / (2 * np.pi)
        w = r / dr
        alt, ncomp = angular(mask.numpy(), a.numpy(), w.numpy())
        rad = (torch.as_tensor(alt).float() + a) * dr
        sn = torch.stack([sp[:, 0], torch.sin(theta) * rad, torch.cos(theta) * rad], 1)
        diff = torch.linalg.norm(m.transform.inv(sn) - q, dim=1)
        radial = (w - torch.as_tensor(alt)).abs()
        hits = (
            (radial <= sm.metrics_config["satisfaction_radius_tolerance"])
            & (diff <= sm.metrics_config["satisfaction_distance_tolerance"])
            & torch.as_tensor(alt >= 0)
        )
        vals = []
        for col in (flags[mask], t[mask], hits, torch.as_tensor(alt), a, w):
            y = torch.zeros(mask.shape, dtype=col.dtype)
            y[mask] = col
            ref_mask = torch.rot90(mask, -rotation, [0, 1])
            vals.append(torch.rot90(y, -rotation, [0, 1])[ref_mask].numpy())
        if not rotation:
            base = vals
            valid = ref_mask.numpy()
            i, j = edges(valid)
            both = (vals[1][i] >= 0) & (vals[1][j] >= 0)
            gaps = vals[4] + vals[1]
            violation = int(((np.abs(gaps[i] - gaps[j]) >= 0.5) & both).sum())
        assert np.array_equal(valid, ref_mask.numpy())
        changes = []
        for h in (0, 2):
            switched = vals[h + 1] - base[h + 1] + np.rint(vals[4] - base[4]) != 0
            changes.append(
                [
                    int(vals[h].sum()),
                    int((vals[h] != base[h]).sum()),
                    int(switched.sum()),
                    int((vals[h + 1] < 0).sum()),
                ]
            )
        all_rows.append(changes)
    return np.array(all_rows), ncomp, violation, base[4], base[5]


@torch.no_grad()
def run(root, cache, seed, part, path):
    m = fr20.load_model(seed, root)
    dr = m.model.get_dr_per_winding()
    with np.load(cache / f"fit{seed}.npz") as d:
        assert float(d["dr"]) == m.dr and d["protocol"] == ordered.PROTOCOL
        edits = [Edit(m, d[key]) for key in ("chain", "joint", "joint_no_m7")]
    for i, name in enumerate(sum(sample(root), [])):
        if i % 2 != part:
            continue
        patch = load_tifxyz(root / "meshes" / name)
        eroded = ndimage.binary_erosion(
            patch.valid_vertex_mask.numpy(), iterations=patch.erosion_cells(1)
        )
        p = patch.zyxs.clone()
        p[~torch.from_numpy(eroded)] = -1.0
        patch = Patch(p, patch.scale, None, None)
        assert torch.all(patch.scale == 0.05)
        rows, n, problem, a, q = audit(m, patch)
        arms = [int(native(f, dr, patch)[0].sum()) for f in edits]
        np.savez(
            path / f"{seed}-{i}.npz",
            rows=rows,
            n=n,
            problem=problem,
            a=a,
            q=q,
            arms=arms,
            area=float(patch.area),
        )
        print(seed, i, len(q), rows[:, 0, 0], problem, arms, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("seed", type=int, choices=[1, 2])
    p.add_argument("part", type=int, choices=[0, 1])
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args.root, args.cache, args.seed, args.part, args.out)
