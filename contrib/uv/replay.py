"""Run separately against unmodified and patched Villa. Keep .npz files private."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import fr20
from obtain import extra, sample
from packed import decision, load
from satisfaction_metrics import _ListPatchAtlas, evaluate_patch_satisfaction_packed
from spiral_sampling import load_spiral_sampling
from tifxyz import Patch, load_tifxyz


def reserve(root):
    # Next 24 in filename hash order, excluding all original chart experiments.
    scores = json.loads((root / "scores_s1.json").read_bytes())["held_patches"]["patches"]
    used = sum(sample(root), []) + extra(root)
    return sorted(set(scores) - set(used),
                  key=lambda k: hashlib.sha256(k.encode()).digest())[:24]


def inputs(root, seed, paris, reserve_only):
    if paris:
        import fit

        state = torch.load(root / "runs/10340-1-base.pt", weights_only=True,
                           map_location="cpu")
        model = fit.new_model(state["axis"], fit.configuration(10340))
        model.load_state_dict(state["model"])
        model.eval()
        mesh = load_tifxyz(root / "data/verified_patches/0000_mid_band_final")
        return model, [mesh], (10320, 10360)
    model = fr20.load_model(seed, root).model
    keys = reserve(root) if reserve_only else sum(sample(root), []) + extra(root)
    patches = load(root, keys)
    return model, patches, (fr20.Z_BEGIN, fr20.Z_END)


def describe(e, k):
    """Return scalars and canonicalized arrays for comparison within one sample."""
    arrays = []
    conflict_counts, seams, steepest = [], [], []
    for j, target in enumerate(e.dense_target_windings()):
        sl = slice(*e.patch_offsets[j:j+2].tolist())
        angle = torch.full(target.shape, torch.nan, dtype=torch.float64)
        angle[tuple(e.quad_ijs[sl].T)] = e.center_theta[sl].double() / (2 * np.pi)
        angle[target < 0] = torch.nan
        steps = torch.cat([angle.diff(dim=d).flatten() for d in (0, 1)])
        jumps = torch.cat([target.diff(dim=d).flatten() for d in (0, 1)])
        finite = steps.isfinite()
        steps, jumps = steps[finite], jumps[finite]
        conflict_counts.append(int(((steps + jumps).abs() >= .5).sum()))
        seams.append(int((steps.abs() > .5).sum()))
        steepest.append(float((steps - steps.round()).abs().max()) if len(steps) else 0.)
        arrays.append(torch.rot90(target, -k).reshape(-1))
    masks = [torch.rot90(t, -k).reshape(-1) for t in e.dense_masks()]
    return dict(target=torch.cat(arrays).numpy(), hit=torch.cat(masks).numpy(),
                bad=np.array(conflict_counts), seams=np.array(seams),
                max_step=np.array(steepest), eligible=decision(e).numpy())


@torch.inference_mode()
def run(args):
    assert load_spiral_sampling() is not None
    model, meshes, bounds = inputs(args.root, args.seed, args.paris, args.reserve)
    args.out.mkdir(parents=True, exist_ok=True)
    dr = model.get_dr_per_winding()
    transform = model.get_slice_to_spiral_transform()
    for k in args.turns:
        patches = [Patch(torch.rot90(p.zyxs, k, [0, 1]).contiguous(),
                         p.scale.flip(0) if k % 2 else p.scale, None, None)
                   for p in meshes]
        atlas = _ListPatchAtlas(patches, torch.device("cpu"))
        ev = evaluate_patch_satisfaction_packed(
            transform, dr, patches, atlas, *bounds, include_splicing=True)
        data = describe(ev, k)
        bad, ok = data["bad"], data["eligible"]
        print(k * 90, "deg | conflicting edges", bad.sum(), "| admitted patches",
              ok.sum(), "| admitted with conflicts", np.flatnonzero(ok & (bad > 0)),
              flush=True)
        np.savez_compressed(args.out / f"r{k}.npz", **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=1, choices=[1, 2])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paris", action="store_true")
    mode.add_argument("--reserve", action="store_true")
    parser.add_argument("--turns", type=int, nargs="+", default=[0, 1, 2, 3])
    run(parser.parse_args())
