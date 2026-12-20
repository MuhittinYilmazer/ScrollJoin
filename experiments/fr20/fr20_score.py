"""Recompute PHerc0332 FR20 human-line and held-anchor scores on CPU.

Independent implementation of the all-height section, with the
published sampling step and the team's two denominators. A transformed
line has no absolute winding reference. The held anchor test does.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import fr20
import numpy as np
import torch


def line_counts(seq, winding):
    w = np.asarray(winding)
    if w.ndim != 1 or len(w) < 200 or not np.isfinite(w).all():
        raise ValueError(f"Invalid full-height line {seq}")
    miss = np.abs(w - np.median(w))
    valid = miss <= 3
    discontinuities = (np.abs(np.diff(w)) > 0.5) & valid[:-1] & valid[1:]
    return {
        "seq": seq,
        "points": len(w),
        "inside": len(w),
        "outside": 0,
        "scored": int(valid.sum()),
        "off_model": int((~valid).sum()),
        "n025": int((miss < 0.25).sum()),
        "n05": int((miss < 0.5).sum()),
        "jumps": int(discontinuities.sum()),
    }


def line_summary(rows):
    r = {
        key: sum(item[key] for item in rows)
        for key in ("points", "scored", "off_model", "n025", "n05", "jumps")
    }
    return {
        **r,
        "lines": len(rows),
        "f025": r["n025"] / r["scored"],
        "f05": r["n05"] / r["scored"],
        "f025_cens": r["n025"] / r["points"],
        "f05_cens": r["n05"] / r["points"],
        "jumps_per_1k": 1000 * r["jumps"] / r["scored"],
    }


def load_anchors(data_dir):
    data = json.loads((Path(data_dir) / "anchors_held_records.json").read_bytes())
    coords = np.array([r["p"][::-1] for r in data], np.float64)
    labels = np.array([r["w_cont"] for r in data], np.float64)
    fibers = np.array([r["source_fiber"] for r in data])
    return coords, labels, fibers


def anchor_counts(phi, winding, zyx, labels, fibers):
    """Held-fiber rule. Applying an angular offset twice would move the labels."""
    phi = np.asarray(phi, dtype=np.float64)
    winding = np.asarray(winding, dtype=np.float64)
    goal = labels - phi / (2 * np.pi)
    nearest = np.round(goal)
    invalid = ~np.isfinite(goal) | ~np.isfinite(winding)
    ambiguous = (~invalid) & (np.abs(goal - nearest) > 0.4)
    wrong = invalid | ambiguous | (np.abs(nearest - winding) >= 0.5)
    inside = (zyx[:, 0] >= fr20.Z_BEGIN) & (zyx[:, 0] < fr20.Z_END)
    counts = {}
    for f in np.unique(fibers):
        sel = fibers == f
        use = sel & inside
        counts[str(f)] = {
            "records": int(sel.sum()),
            "evaluated": int(use.sum()),
            "outside_z": int((sel & ~inside).sum()),
            "off": int(wrong[use].sum()),
            "rejected": int(ambiguous[use].sum()),
            "nonfinite": int(invalid[use].sum()),
        }
    return counts


def anchor_summary(counts):
    valid = [v for v in counts.values() if v["evaluated"]]
    totals = {
        k: sum(v[k] for v in counts.values())
        for k in ("evaluated", "off", "rejected", "outside_z", "nonfinite")
    }
    return {
        **totals,
        "n_fibers": len(valid),
        "pooled_off_rate": totals["off"] / totals["evaluated"],
        "equal_fiber_off_rate": float(
            np.mean([v["off"] / v["evaluated"] for v in valid])
        ),
    }


def score(seed, data_dir, map_cache=None):
    from sample_spiral import get_theta_and_radii

    model = fr20.load_model(seed, data_dir)
    reference = json.loads((Path(data_dir) / f"scores_s{seed}.json").read_bytes())
    ref_lines = reference["slice"]["windows"]["all"]
    rows, coords = [], {}
    for seq in fr20.LINE_IDS:
        zyx = fr20.load_line(seq, data_dir)
        if not ((fr20.Z_BEGIN + 2 <= zyx[:, 0]) & (zyx[:, 0] < fr20.Z_END - 2)).all():
            raise ValueError(f"Line outside the full fit {seq}")
        sp = model.forward(zyx)
        rows.append(line_counts(seq, fr20.winding_from_spiral(sp, model.dr)))
        if map_cache:
            coords[f"line_{seq}"] = sp
    zyx, labels, fibers = load_anchors(data_dir)
    anchors = model.forward(zyx)
    phi, _, radius = get_theta_and_radii(torch.from_numpy(anchors[:, 1:]), model.dr)
    counts = anchor_counts(
        phi.numpy(), (radius / model.dr).numpy(), zyx, labels, fibers
    )
    if map_cache:
        map_cache.mkdir(exist_ok=True, parents=True)
        np.savez(
            map_cache / f"fr20_s{seed}_maps.npz", dr=model.dr, anchors=anchors, **coords
        )
    ref_fibers = reference["anchors_held"]["fibers"]
    if list(fr20.LINE_IDS) != [v["seq"] for v in ref_lines["per_line"]] or set(
        counts
    ) != set(ref_fibers):
        raise ValueError("Unexpected list of reference lines or held fibers")

    def compare(observed, expected):
        return {k: observed[k] - v for k, v in expected.items() if v != observed[k]}

    mismatches = {
        r["seq"]: compare(r, ref)
        for r, ref in zip(rows, ref_lines["per_line"])
        if r != ref
    }
    held_diffs = [
        compare(counts[k], ref_fibers[k])
        for k in sorted(counts)
        if counts[k] != ref_fibers[k]
    ]
    return {
        "seed": seed,
        "dr": model.dr,
        "lines": line_summary(rows),
        "anchors": anchor_summary(counts),
        "line_count_differences": mismatches,
        "fiber_count_differences": held_diffs,
        "reference_lines": line_summary(ref_lines["per_line"]),
        "reference_anchors": anchor_summary(ref_fibers),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=fr20.DEFAULT_DIR)
    parser.add_argument("--seed", type=int, choices=[1, 2])
    parser.add_argument("--map-cache", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = []
    for seed in [args.seed] if args.seed else [1, 2]:
        result = score(seed, args.data_dir, args.map_cache)
        print(json.dumps(result, indent=2), flush=True)
        results.append(result)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    if any(
        r["line_count_differences"] or r["fiber_count_differences"] for r in results
    ):
        raise SystemExit("Per-line or per-fiber differences found. See details above.")


if __name__ == "__main__":
    main()
