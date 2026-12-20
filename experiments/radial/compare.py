"""Reproduce periodic correction experiments from the private spiral checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from repair import Correction, Edited, Equations, equations, solve


def evidence(root, center, include_pairs):
    """Select ordered machine samples and all usable signed pairs at two lags."""
    from fit import Window, tracks
    from scrolljoin.ribbon import _read

    window = Window(root, center)
    slab = _read(root / f"Paris4-{center}.npz")
    lines = [
        np.column_stack([np.full(len(t), z), t]).astype("f4")
        for z, plane, _ in slab
        for t in plane
    ]
    lines, _ = tracks.filter_tracks_to_outer_shell(lines, window.shell)
    selected = [np.vstack([t[:-1:8], t[-1]]) for t in lines if len(t) >= 2]
    lengths = np.array([len(t) for t in selected])
    observations = np.concatenate(selected)
    pairs, targets = [], []
    rays = window.rays
    for lag in (1, 6) if include_pairs else ():
        available = rays.density_rays
        counts = (rays.length[available] - lag).clamp(min=0)
        ids = torch.repeat_interleave(available, counts)
        first = torch.arange(len(ids)) - torch.repeat_interleave(
            counts.cumsum(0) - counts, counts
        )
        batch = rays._materialize(ids, first, first + lag)
        points, target = batch["points"], batch["target"]
        inside = ((points[..., 0] >= center - 20) & (points[..., 0] < center + 20)).all(
            dim=1
        ) & (target != 0)
        points, target = points[inside], target[inside]
        limit, r, _, ok = window.shell.lookup(points)
        inside = ((r <= limit) & ok).all(dim=1)
        pairs.append(points[inside].numpy())
        targets.append(target[inside].numpy())
    if include_pairs:
        observations = np.vstack([observations, np.concatenate(pairs).reshape(-1, 3)])
    return (
        torch.tensor(observations),
        lengths,
        np.concatenate(targets) if targets else np.empty(0),
    )


def post_maps(model, data, include_pairs):
    points, lengths, targets = data
    start = time.monotonic()
    dr = float(model.get_dr_per_winding())
    transform = model.get_slice_to_spiral_transform()
    yx = np.concatenate([transform(x).numpy()[:, 1:] for x in points.split(65536)])
    n = int(lengths.sum())
    B, phase, eq = equations(yx[:n], lengths, dr, yx[n:].reshape(-1, 2, 2), targets)
    if len(targets):
        use_track = np.arange(eq.A.shape[0] - len(targets))
        track_eq = Equations(eq.A[use_track], eq.y[use_track], eq.w[use_track])
    else:
        track_eq = eq
    prep = time.monotonic() - start
    variants = [("nearest", False, track_eq), ("tracks", True, track_eq)]
    if include_pairs:
        variants.append(("rays", True, eq))
    for name, coupled, system in variants:
        begin = time.monotonic()
        stages = list(solve(B, phase, system, coupled=coupled))
        elapsed = time.monotonic() - begin
        for stage, grid in stages:
            label = name + ("_diff" if stage == "differences" else "")
            yield label, Correction(grid, dr), prep, elapsed


def measure(model, center, patch, curves):
    import quads
    import score

    result = {"quads": quads.evaluate(model, patch, center)}
    for name, lines in curves.items():
        counts, _, _ = score.evaluate(model, lines)
        result[name] = counts
    return result


def summarize(rows):
    summary = {}
    for variant in dict.fromkeys(r["variant"] for r in rows):
        arm = [r for r in rows if r["variant"] == variant]
        summary[variant] = {}
        for metric, key in (
            ("quads", "quads"),
            ("human", "points"),
            ("mesh", "points"),
        ):
            values = [r[metric] for r in arm]
            n = sum(v[key] for v in values)
            hits = sum(v["satisfied"] for v in values)
            record = {"satisfied": hits, "total": n, "fraction": hits / n}
            if metric == "quads":
                for flag in ("patch_passed", "boundary_passed"):
                    record[flag] = sum(v[flag] for v in values)
            else:
                record["mean_abs_deviation"] = (
                    sum(v["mean_abs_deviation"] * v[key] for v in values) / n
                )
            summary[variant][metric] = record
    return summary


@torch.no_grad()
def run(args, patch_name="0000_mid_band_final"):
    if not (args.spiral_dir / "fit.py").is_file():
        raise FileNotFoundError(
            "Set --spiral-dir to the repository's experiments/spiral directory"
        )
    sys.path.insert(0, str(args.spiral_dir.resolve()))
    import quads
    import score
    from assets import VILLA

    surface = args.root / "verified_patches" / patch_name
    patch = quads.load_tifxyz(surface)
    mesh = score.load_patch(surface)
    records = []
    for center in args.centers:
        data = evidence(args.root, center, args.include_pairs)
        curves = {
            "human": score.human_curves(args.root / "same_windings.json", center),
            "mesh": score.mesh_curves(mesh, center),
        }
        for start in args.starts:
            for seed in args.seeds:
                path = args.runs / f"{center}-{seed}-{start}.pt"
                model, info = score.load_terminal(path, center, seed, start)
                meta = {
                    "start": start,
                    "center": center,
                    "seed": seed,
                    "model_sha256": info["model_sha256"],
                    "tracks": len(data[1]),
                    "track_samples": int(data[1].sum()),
                    "available_pairs": len(data[2]),
                }
                before = measure(model, center, patch, curves)
                records.append(dict(**meta, variant="original", **before))
                for name, update, prep, elapsed in post_maps(
                    model, data, args.include_pairs
                ):
                    scores = measure(Edited(model, update), center, patch, curves)
                    records.append(dict(**meta, variant=name, **scores))
                    hits = [scores[k]["satisfied"] for k in ("quads", "human", "mesh")]
                    if not name.endswith("_diff"):
                        print(
                            start,
                            center,
                            seed,
                            name,
                            *hits,
                            f"prep={prep:.2f} solve={elapsed:.2f}",
                            flush=True,
                        )
                    if args.private_grids:
                        args.private_grids.mkdir(parents=True, exist_ok=True)
                        key = f"{start}-{center}-{seed}-{name}.npz"
                        with (args.private_grids / key).open("xb") as f:
                            np.savez(f, dr=update.dr, grid=update.grid)
    result = {"villa": VILLA, "summary": {}, "by_center": {}, "by_fit": records}
    for start in args.starts:
        selected = [r for r in records if r["start"] == start]
        result["summary"][start] = summarize(selected)
        result["by_center"][start] = {
            str(c): summarize([r for r in selected if r["center"] == c])
            for c in args.centers
        }
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--spiral-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "spiral",
    )
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4])
    p.add_argument(
        "--centers", nargs="+", type=int, choices=[10340, 10604], default=[10340, 10604]
    )
    p.add_argument(
        "--starts",
        nargs="+",
        choices=["base", "ctrl", "joins", "links", "rows"],
        default=["base"],
    )
    p.add_argument(
        "--include-pairs",
        action="store_true",
        help="Also run the original neural ray variant",
    )
    p.add_argument(
        "--private-grids",
        type=Path,
        help="Optional private output directory for the learned offsets",
    )
    p.add_argument("-o", "--output", type=Path, required=True)
    opts = p.parse_args()
    if opts.output.exists():
        p.error("Choose a new output filename")
    for values in (opts.centers, opts.seeds, opts.starts):
        if len(set(values)) != len(values):
            p.error("Use unique centers, seeds and starts")
    run(opts)
