"""Post-hoc check of villa strict patch satisfaction on the same withheld mesh."""

import argparse
import json
from pathlib import Path

import torch

from score import CENTERS, load_terminal
from satisfaction_metrics import get_patch_satisfied_areas
from tifxyz import load_tifxyz


@torch.no_grad()
def evaluate(model, patch, center):
    lo, hi = center - 20, center + 20
    solved, area, total, masks, boundary, windings = get_patch_satisfied_areas(
        model.get_slice_to_spiral_transform(), model.get_dr_per_winding(), [patch], lo, hi
    )
    z = patch.zyxs[..., 0].unfold(0, 2, 1).unfold(1, 2, 1)
    valid = patch.valid_quad_mask & (z.amax((-2, -1)) >= lo) & (z.amin((-2, -1)) < hi)
    count = int(valid.sum())
    satisfied = int(masks[0].sum())
    if not count or (masks[0] & ~valid).any():
        raise ValueError("Unexpected in-window quads")
    if abs(float(area[0] / total[0]) - satisfied / count) > 1.0e-6:
        raise ValueError("Official area ratio disagrees with the count ratio")
    return {
        "quads": count,
        "quads_with_target": int((valid & (windings[0] != -1)).sum()),
        "satisfied": satisfied,
        "area_fraction": float(area[0] / total[0]),
        "patch_passed": bool(solved[0]),
        "boundary_passed": bool(boundary[0]),
    }


def audit(root, runs, seeds, arms):
    patch = load_tifxyz(root / "verified_patches" / "0000_mid_band_final")
    rows = []
    for center in CENTERS:
        for seed in seeds:
            for arm in arms:
                model, info = load_terminal(
                    runs / f"{center}-{seed}-{arm}.pt", center, seed, arm
                )
                rows.append(
                    dict(
                        center=center,
                        seed=seed,
                        arm=arm,
                        model_sha256=info["model_sha256"],
                        **evaluate(model, patch, center),
                    )
                )
    summary = {}
    for arm in arms:
        data = [r for r in rows if r["arm"] == arm]
        total = sum(r["quads"] for r in data)
        hits = sum(r["satisfied"] for r in data)
        summary[arm] = {
            "quads": total,
            "satisfied": hits,
            "area_fraction": hits / total,
            "satisfied_by_seed": {
                s: sum(r["satisfied"] for r in data if r["seed"] == s) for s in seeds
            },
            "patches_passed": sum(r["patch_passed"] for r in data),
            "boundaries_passed": sum(r["boundary_passed"] for r in data),
        }
    return {
        "status": "Additional post-hoc diagnostic on the same patch and fitted models.",
        "summary": summary,
        "by_fit": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=["base", "joins", "links", "ctrl", "rows"],
        default=["base", "joins", "links", "ctrl"],
    )
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.runs, args.seeds, args.arms)
    print(json.dumps(result["summary"], indent=2))
    args.o.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
