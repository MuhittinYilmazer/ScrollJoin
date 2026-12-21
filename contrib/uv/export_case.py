"""Test one real FR20 patch as stored. Run before and after rebuilding Villa."""
import argparse
from pathlib import Path

import torch

import fr20
from obtain import content
from packed import decision, load
from replay import describe
from satisfaction_metrics import _ListPatchAtlas, evaluate_patch_satisfaction_packed
from sample_spiral import get_spiral_yxs
from spiral_helpers import _build_spliced_overlay, save_mesh

KEY = "band-seed349917-20261019-223501-435.tifxyz"
DIGEST = "d3227d439d2e6b411ded871d4a83492c94f047fa614f72e0b6f38a756b68b154"


@torch.inference_mode()
def export(root, out, seed, check):
    if content(root, KEY) != DIGEST:
        raise ValueError("Unexpected patch bytes")
    model = fr20.load_model(seed, root)
    meshes = load(root, [KEY])
    atlas = _ListPatchAtlas(meshes, torch.device("cpu"))
    dr = model.model.get_dr_per_winding()
    z0, z1 = 6690, 7170
    ev = evaluate_patch_satisfaction_packed(
        model.transform, dr, meshes, atlas, z0, z1, include_splicing=True)
    summary = describe(ev, 0)
    conflicts = int(summary["bad"][0])
    print(f"PHerc0332 FR20 seed {seed} | {KEY} | original UV")
    print("Passes profile:", bool(decision(ev)[0]), "| inconsistent edges:", conflicts)
    labels, counts = torch.unique(ev.target_winding_indices, return_counts=True)
    print("Target windings and counts:", list(zip(labels.tolist(), counts.tolist())))
    if out is not None:
        cfg = dict(output_step_size=20, model_flow_bounds_z_margin=160,
                   shell_outer_winding_idx=None, fit_volume_level=2)
        save_mesh(model.transform, dr, meshes, [], str(out), cfg, z0, z1,
                  9.6, None, winding_range=(0, 63),
                  patch_satisfaction_evaluation=ev, patch_atlas=atlas,
                  z_direction_is_top_to_bottom=None)
    if check:
        dims = [len(w) for w in get_spiral_yxs(
            63, dr, 20, group_by_winding=True, device=dr.device)]
        # Same output grid as save_mesh, empty to identify patch writes.
        grid = torch.full((40, sum(dims), 3), -1.)
        _build_spliced_overlay(grid, dims, z0 - 160, 20, model.transform, dr, atlas, ev)
        written = int((grid != -1).any(-1).sum())
        print("Grid points written by this patch:", written)
        if conflicts and written:
            raise SystemExit("FAIL: conflicting targets reached the splice rasterizer")
        print("PASS: no conflicting geometry written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seed", type=int, choices=[1, 2], default=1)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    export(args.root, args.out, args.seed, args.check)
