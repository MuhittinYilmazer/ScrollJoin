"""Score only terminal states on references excluded from optimization."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from scrolljoin.patches import intersect, load_patch

from fit import CPU, configuration, get_flat, new_model, pcl, read_strips

# fit verifies the pinned villa sources before adding them to sys.path.
import satisfaction_metrics as sm
from spiral_helpers import _segmented_median_per_strip

CENTERS = (10340, 10604)
SEEDS = (1, 2)


def human_curves(path, center):
    records = json.loads(Path(path).read_text())["collections"]
    curves = []
    for item in records.values():
        points = item["points"]
        if len(points) < 2:
            continue
        line = np.asarray(
            [points[i]["p"][::-1] for i in sorted(points, key=int)], dtype=np.float64
        )
        z = line[:, 0]
        if np.ptp(z) >= 0.01 or z.min() < center - 20 or z.max() >= center + 20:
            continue
        if not np.isfinite(line).all() or any(
            p.get("wind_a") is not None for p in points.values()
        ):
            raise ValueError("Unexpected annotation on a same-winding line")
        curves.append(line)
    return curves


def mesh_curves(patch, center):
    curves = []
    for depth in (center - 12, center, center + 12):
        for line in intersect(patch, depth):
            distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=-1))]
            if distance[-1] < 256:
                continue
            s = np.arange(0, distance[-1] + 1.0e-10, 16.0)
            points = np.column_stack(
                [np.full(len(s), depth)] + [np.interp(s, distance, v) for v in line.T]
            )
            curves.append(points)
    return curves


@torch.no_grad()
def evaluate(model, lines):
    transform = model.get_slice_to_spiral_transform()
    dr = model.get_dr_per_winding()
    strips = pcl(lines)
    passed, total, masks = sm.get_unattached_pcl_satisfied_counts(
        transform, dr, strips, get_flat
    )
    ctx, _, _ = sm._build_strip_spiral_context(
        transform, dr, get_flat(strips, CPU), len(strips)
    )
    median = _segmented_median_per_strip(ctx)
    deviation = (ctx["normalised_radii"] - median[ctx["strip_id"]]).abs() / dr
    if not torch.isfinite(deviation).all():
        raise ValueError("Nonfinite validation geometry")
    if sum(map(len, lines)) != int(total.sum()) or int(passed.sum()) != int(
        torch.cat(masks).sum()
    ):
        raise ValueError("Inconsistent point counts")
    return (
        {
            "strips": len(lines),
            "points": int(total.sum()),
            "satisfied": int(passed.sum()),
            "mean_abs_deviation": float(deviation.double().mean()),
            "median_abs_deviation": float(deviation.median()),
        },
        torch.cat(masks).numpy(),
        passed.numpy(),
    )


def model_digest(state):
    """Fingerprint the fitted tensors without redistributing the checkpoint."""
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        a = tensor.cpu().contiguous().numpy()
        h.update(f"{name}:{a.dtype.str}:{a.shape}:".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def load_terminal(path, center, seed, arm):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    info = obj["metadata"]
    if (info["center"], info["seed"], info["arm"], info["steps"]) != (center, seed, arm, 1200):
        raise ValueError("Unexpected checkpoint provenance")
    model = new_model(obj["axis"], configuration(center))
    model.load_state_dict(obj["model"], strict=True)
    info["model_sha256"] = model_digest(obj["model"])
    return model.eval(), info


def compare(lines, model, base):
    counts, mask, per_line = evaluate(model, lines)
    if base is not None:
        base_mask, base_lines = base
        counts.update(
            gained=int((mask & ~base_mask).sum()),
            lost=int((base_mask & ~mask).sum()),
            strips_better=int((per_line > base_lines).sum()),
            strips_worse=int((per_line < base_lines).sum()),
        )
        if counts["satisfied"] - base_mask.sum() != counts["gained"] - counts["lost"]:
            raise AssertionError("Point pairing failed")
    return counts, (mask, per_line)


def audit(directory, root, arms, seeds=SEEDS):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("List each seed exactly once")
    reference = arms[0]
    if reference not in ("base", "rows") or len(set(arms)) != len(arms):
        raise ValueError("List 'base' or 'rows' first and include each arm once")
    patch = load_patch(root / "verified_patches" / "0000_mid_band_final")
    rows = []
    for center in CENTERS:
        human = human_curves(root / "same_windings.json", center)
        mesh = mesh_curves(patch, center)
        if (len(human), sum(map(len, human))) != {10340: (17, 712), 10604: (18, 517)}[center]:
            raise ValueError("Expected the original Paris4 annotation set")
        for seed in seeds:
            base_human = base_mesh = None
            for arm in arms:
                path = directory / f"{center}-{seed}-{arm}.pt"
                model, info = load_terminal(path, center, seed, arm)
                arc_result, match_human = compare(human, model, base_human)
                contour_result, match_mesh = compare(mesh, model, base_mesh)
                if arm == reference:
                    base_human, base_mesh = match_human, match_mesh
                # Exploratory overlap check, separate from the outcomes.
                if arm != "base":
                    label = "altctrl" if arm == "ctrl" else arm
                    points = read_strips(root / f"{label}-{center}.npz")
                    if (
                        len(points) != info["proposed_strips"]
                        or sum(map(len, points)) != info["proposed_points"]
                    ):
                        raise ValueError("Mismatched proposal set")
                    dist = cKDTree(np.vstack(points)).query(np.vstack(human))[0]
                    near = dist <= 64
                    info["human_points_within_64"] = int(near.sum())
                    if arm != reference:
                        old = base_human[0]
                        new = match_human[0]
                        info["human_gains_within_64"] = int((near & ~old & new).sum())
                        info["human_losses_within_64"] = int((near & old & ~new).sum())
                info.pop("seconds", None)
                rows.append(dict(**info, human=arc_result, mesh=contour_result))
                print(
                    center,
                    seed,
                    arm,
                    arc_result["satisfied"],
                    contour_result["satisfied"],
                    flush=True,
                )
    summary = {}
    for arm in arms:
        selected = [r for r in rows if r["arm"] == arm]
        summary[arm] = {}
        for name in ("human", "mesh"):
            parts = [r[name] for r in selected]
            total = {k: sum(p[k] for p in parts) for k in parts[0] if "deviation" not in k}
            total["fraction"] = total["satisfied"] / total["points"]
            total["mean_abs_deviation"] = (
                sum(p["mean_abs_deviation"] * p["points"] for p in parts) / total["points"]
            )
            summary[arm][name] = total
    return {
        "centers": CENTERS,
        "seeds": seeds,
        "model": "ScrollPrize/villa 728f25be9a086c530cfaed82836b3da0036dc1db",
        "status": (
            f"Exploratory continuous row control. Gains and losses relative to {reference}."
            if "rows" in arms
            else (
                "Recorded two-seed protocol."
                if tuple(seeds) == SEEDS
                else "Exploratory repeats, including seeds selected after the initial results."
            )
        )
        + " Same held-out points within each window.",
        "hits_by_seed": {
            str(k): {
                arm: {
                    target: sum(
                        r[target]["satisfied"]
                        for r in rows
                        if r["arm"] == arm and r["seed"] == k
                    )
                    for target in ("human", "mesh")
                }
                for arm in arms
            }
            for k in seeds
        },
        "summary": summary,
        "by_fit": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["base", "joins", "links"],
        choices=["base", "joins", "links", "ctrl", "rows"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("-o", type=Path, required=True)
    a = parser.parse_args()
    result = audit(a.runs, a.root, a.arms, tuple(a.seeds))
    print(json.dumps(result["summary"], indent=2))
    a.o.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
