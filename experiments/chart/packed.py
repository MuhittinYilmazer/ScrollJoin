"""Exercise the pinned native validator and splice rasterizer on held meshes."""

from pathlib import Path
import argparse
import json
import contextlib
import io
from dataclasses import replace

import numpy as np
from scipy import ndimage
import torch

from measure import angular, edges, fr20, load_tifxyz, Patch, sm
from obtain import sample
from spiral_helpers import _build_spliced_overlay, get_spiral_yxs


class Lifted:
    """Experimental target substitution. Keep native layout, masks and residual tests."""

    def __init__(self, native):
        self.packed_layout = native.packed_layout

    def unwrap_targets(self, theta, shifted, dr):
        layout = self.packed_layout()
        offs = layout["patch_offsets"]
        target = np.full(len(theta), -1, dtype=np.int64)
        disconnected = []
        for idx, (start, end) in enumerate(zip(offs[:-1], offs[1:])):
            valid = np.zeros(layout["quad_shapes"][idx], bool)
            s = slice(start, end)
            ij = np.asarray(layout["quad_ijs"])[s]
            valid[tuple(ij.T)] = True
            assert np.array_equal(ij, np.argwhere(valid))
            t, n = angular(valid, theta[s] / (2 * np.pi), shifted[s] / dr)
            target[s] = t
            disconnected.append(n != 1)
        return dict(
            target_raw_shifted=np.where(target >= 0, target * dr, np.nan).astype("f4"),
            target_winding_indices=target,
            disconnected_patches=disconnected,
        )


class Atlas(sm._ListPatchAtlas):
    def satisfaction_atlas(self, *args):
        return Lifted(super().satisfaction_atlas(*args))


def load(root, keys):
    patches = []
    for key in keys:
        p = load_tifxyz(root / "meshes" / key)
        keep = ndimage.binary_erosion(
            p.valid_vertex_mask.numpy(), iterations=p.erosion_cells(1)
        )
        zyx = p.zyxs.clone()
        zyx[~torch.from_numpy(keep)] = -1.0
        patches.append(Patch(zyx, p.scale, None, None))
    return patches


def decision(e):
    profile = e.profiles["splicing"]
    return profile.satisfied_patches | profile.boundary_satisfied_patches


def breaks(e):
    bad = []
    for idx, t in enumerate(e.dense_target_windings()):
        valid = (t >= 0).numpy()
        sl = slice(*e.patch_offsets[idx : idx + 2].tolist())
        ij = e.quad_ijs[sl].numpy()
        u = np.zeros(t.shape, float)
        u[tuple(ij.T)] = e.center_theta[sl].numpy() / (2 * np.pi)
        r = (u + t.numpy())[valid]
        i, j = edges(valid)
        bad.append(bool(np.any(np.abs(r[i] - r[j]) >= 0.5)))
    return torch.tensor(bad)


def evaluate(m, patches, lift):
    atlas = (Atlas if lift else sm._ListPatchAtlas)(patches, torch.device("cpu"))
    e = sm.evaluate_patch_satisfaction_packed(
        m.transform,
        m.model.get_dr_per_winding(),
        patches,
        atlas,
        fr20.Z_BEGIN,
        fr20.Z_END,
        include_splicing=True,
    )
    return atlas, e


def overlay(m, ref, ev, r):
    """Apply rotated decisions on original vertex order, avoiding diagonal changes."""
    atlas, layout = ref
    t = ev.dense_target_windings()
    all_idx = []
    for k, x in enumerate(t):
        s = slice(*layout.patch_offsets[k : k + 2].tolist())
        ij = layout.quad_ijs[s]
        all_idx.append(torch.rot90(x, -r, [0, 1])[ij[:, 0], ij[:, 1]])
    proxy = replace(
        layout, profiles=ev.profiles, target_winding_indices=torch.cat(all_idx)
    )
    dr = m.model.get_dr_per_winding()
    thetas = get_spiral_yxs(63, dr, 20, group_by_winding=True, device=dr.device)
    dims = [len(a) for a in thetas]
    grid = torch.full((len(range(530, 8555, 20)), sum(dims), 3), -1.0)
    _build_spliced_overlay(grid, dims, 530, 20, m.transform, dr, atlas, proxy)
    return grid


def warp(m, patches, axis, side):
    """One-turn corruption. The threshold is one quarter of occupied index extent."""
    coords = []
    masks = []
    for patch in patches:
        grid = torch.where(patch.valid_vertex_mask)[axis]
        u = (grid - grid.min()) / (grid.max() - grid.min())
        sel = (u <= 0.25) if side == 0 else (u >= 0.75)
        mask = patch.valid_vertex_mask.clone()
        mask[mask.clone()] = sel
        masks.append(mask)
        coords.append(patch.zyxs[mask])
    moved = []
    for batch in torch.cat(coords).split(8192):
        sp = m.transform(batch).clone()
        sp[:, 1:] += m.dr * torch.nn.functional.normalize(sp[:, 1:], dim=-1)
        moved.append(m.transform.inv(sp))
    out = []
    for patch, mask, pts in zip(
        patches, masks, torch.cat(moved).split([len(a) for a in coords])
    ):
        v = patch.zyxs.clone()
        v[mask] = pts
        out.append(Patch(v, patch.scale, None, None))
    return out


@torch.inference_mode()
def run(root, seed):
    m = fr20.load_model(seed, root)
    patches = load(root, sum(sample(root), []))
    out = {}
    clean = []
    for lift, key in enumerate(["villa", "angular"]):
        rows = []
        for r in range(4):
            rotated = [
                Patch(torch.rot90(p.zyxs, r, [0, 1]).contiguous(), p.scale, None, None)
                for p in patches
            ]
            atlas, e = evaluate(m, rotated, lift)
            ok = decision(e)
            bad = breaks(e)
            h = torch.cat(
                [torch.rot90(x, -r, [0, 1]).reshape(-1) for x in e.dense_masks()]
            )
            t = torch.cat(
                [
                    torch.rot90(x, -r, [0, 1]).reshape(-1)
                    for x in e.dense_target_windings()
                ]
            )
            if r == 0:
                ref = atlas, e
                flags, targets, passed = h, t, ok
                clean.append(ok)
            grid = overlay(m, ref, e, r)
            if r == 0:
                first = grid
            change = (first[:, :, 0] != -1) ^ (grid[:, :, 0] != -1)
            rows.append(
                dict(
                    rotation=r * 90,
                    eligible=int(ok.sum()),
                    veto_pass=int((ok & ~bad).sum()),
                    changed_eligibility=int((ok ^ passed).sum()),
                    changed_targets=int((t != targets).sum()),
                    strict=int(h.sum()),
                    changed_flags=int((h ^ flags).sum()),
                    written=int((grid[:, :, 0] != -1).sum()),
                    changed_coverage=int(change.sum()),
                    changed_positions=int(((grid - first).norm(dim=2) > 0.01).sum()),
                )
            )
        out[key] = rows
    subset = [p for p, v in zip(patches, clean[0] & clean[1]) if v]
    out["common"] = len(subset)
    out["corruption"] = []
    for axis in (0, 1):
        for side in (0, 1):
            damaged = warp(m, subset, axis, side)
            _, v = evaluate(m, damaged, False)
            _, a = evaluate(m, damaged, True)
            out["corruption"].append(
                dict(
                    axis=axis,
                    side=side,
                    villa=int(decision(v).sum()),
                    veto=int((decision(v) & ~breaks(v)).sum()),
                    angular=int(decision(a).sum()),
                )
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=[1, 2])
    args = p.parse_args()
    with contextlib.redirect_stdout(io.StringIO()):
        data = run(args.root, args.seed)
    print(json.dumps(data, indent=2))
