"""Compare the optional compiled flow with exact cached villa coordinates."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import fr20
import fr20_fast
import fr20_score as score
import numpy as np


def summary(values):
    x = np.concatenate(values)
    return {
        key: float(a)
        for key, a in zip(
            ("median", "p99", "maximum"), np.quantile(x, [0.5, 0.99, 1.0])
        )
    }


def compare(seed, data_dir, cache_dir):
    cache = np.load(Path(cache_dir) / f"fr20_s{seed}_maps.npz", allow_pickle=False)
    lines = fr20.load_lines(data_dir)
    line_scores, distance, offsets = [], [], []
    fast = fr20_fast.load_model(seed, data_dir)
    if fast.dr != float(cache["dr"]):
        raise ValueError("Mismatch between selected model and baseline")
    for seq, zyx in lines:
        reference = cache[f"line_{seq}"]
        sp = fast.forward(zyx)
        distance.append(np.linalg.norm(sp - reference, axis=1))
        w = fr20.winding_from_spiral(sp, fast.dr)
        offsets.append(np.abs(w - fr20.winding_from_spiral(reference, fast.dr)))
        line_scores.append(score.line_counts(seq, w))
    zyx, labels, fibers = score.load_anchors(data_dir)
    a = fast.forward(zyx)
    import torch
    from sample_spiral import get_theta_and_radii

    theta, _, shifted = get_theta_and_radii(torch.from_numpy(a[:, 1:]), fast.dr)
    by_fiber = score.anchor_counts(
        theta.numpy(), (shifted / fast.dr).numpy(), zyx, labels, fibers
    )
    # Verify inverse independently on the same subsample from each line.
    points = np.concatenate([cache[f"line_{seq}"][::64] for seq, _ in lines])
    projected = fast.inverse(points)
    del fast
    gc.collect()
    ref = fr20.load_model(seed, data_dir)
    inverse_error = np.linalg.norm(ref.inverse(points) - projected, axis=1)
    return {
        "seed": seed,
        "line_spiral_error_voxels": summary(distance),
        "line_winding_error": summary(offsets),
        "line_scores": score.line_summary(line_scores),
        "inverse_count": len(points),
        "inverse_scan_error_voxels": summary([inverse_error]),
        "anchor_scores": score.anchor_summary(by_fiber),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=fr20.DEFAULT_DIR)
    parser.add_argument("--map-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = [compare(i, args.data_dir, args.map_cache) for i in (1, 2)]
    report = json.dumps(results, indent=2)
    print(report)
    if args.output:
        args.output.write_text(report + "\n")


if __name__ == "__main__":
    main()
