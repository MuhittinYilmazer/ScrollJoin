"""Score all frozen maps in the predeclared comparison on PHerc0332."""

import json
import sys
from pathlib import Path

import fr20
import fr20_score as score
import numpy as np
import torch
from field import apply
from sample_spiral import get_theta_and_radii


def run(seed, path, root):
    cache = np.load(root / f"fr20_s{seed}_maps.npz")
    fields = np.load(path)
    dr = float(cache["dr"])
    if dr != fields["dr"]:
        raise ValueError("Different model spacing")
    depth = {s: int(np.median(x[:, 0]) // 256) for s, x in fr20.load_lines(root)}
    blocks = sorted(set(depth.values()))
    zyx, labels, fibers = score.load_anchors(root)
    totals, subset = {}, {}
    for arm in ("base", "nearest", "differences", "coupled"):
        g = fields[arm] if arm != "base" else None
        roundtrip = []

        def transform(points, g=g, roundtrip=roundtrip):
            if g is None:
                return points
            q = apply(points, g, dr)
            roundtrip.append(float(abs(apply(q, g, dr, back=True) - points).max()))
            return q.astype("f4")

        rows = []
        for s in fr20.LINE_IDS:
            w = fr20.winding_from_spiral(transform(cache["line_" + s]), dr)
            rows.append(score.line_counts(s, w))
        lines = score.line_summary(rows)
        subset[arm] = np.array(
            [
                score.line_summary([r for r in rows if depth[r["seq"]] != b])[
                    "f025_cens"
                ]
                for b in blocks
            ]
        )
        p = transform(cache["anchors"])
        phi, _, radius = get_theta_and_radii(torch.from_numpy(p[:, 1:]), dr)
        counts = score.anchor_counts(
            phi.numpy(), (radius / dr).numpy(), zyx, labels, fibers
        )
        off = np.array([counts[k]["off"] for k in sorted(counts)])
        if arm == "base":
            original = off
        totals[arm] = {
            "lines": lines,
            "anchors": score.anchor_summary(counts),
            "max_abs_xyz_roundtrip": max(roundtrip, default=0.0),
            "fibers_more_errors": int((off > original).sum()),
            "fibers_fewer_errors": int((off < original).sum()),
        }
        if totals[arm]["max_abs_xyz_roundtrip"] > 1e-8:
            raise ArithmeticError("Round trip")
    candidate = totals["coupled"]
    initial = totals["base"]
    gate = {}
    for ref in ("base", "nearest"):
        gate[ref + "_gain"] = (
            candidate["lines"]["f025_cens"] - totals[ref]["lines"]["f025_cens"] >= 0.005
        )
        gate[ref + "_stable"] = bool((subset["coupled"] > subset[ref]).all())
    gate["f05"] = candidate["lines"]["f05_cens"] >= initial["lines"]["f05_cens"]
    gate["jumps"] = candidate["lines"]["jumps"] <= initial["lines"]["jumps"]
    gate["fibers"] = (
        candidate["anchors"]["equal_fiber_off_rate"]
        <= initial["anchors"]["equal_fiber_off_rate"]
    )
    return {
        "seed": seed,
        "tests": gate,
        "passed": all(gate.values()),
        "results": totals,
        "knots": len(fields["counts"]),
        "fit_tracks_samples": fields["counts"].sum(0).tolist(),
        "n_blocks": len(blocks),
        "worst_block_deletion_gain": {
            k: float((subset["coupled"] - subset[k]).min()) for k in ("base", "nearest")
        },
    }


if __name__ == "__main__":
    stats = [run(i + 1, Path(sys.argv[i + 1]), fr20.DEFAULT_DIR) for i in range(2)]
    print(json.dumps(stats, indent=2))
