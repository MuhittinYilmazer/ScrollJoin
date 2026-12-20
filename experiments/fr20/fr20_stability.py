"""Pair official FR20 discontinuities at the same sampled line intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import fr20
import numpy as np


def jump_edges(w):
    scored = np.abs(w - np.median(w)) <= 3
    return (np.abs(np.diff(w)) > 0.5) & scored[:-1] & scored[1:]


def compare_pair(data_dir, map_cache):
    cache = [
        np.load(map_cache / f"fr20_s{s}_maps.npz", allow_pickle=False) for s in [1, 2]
    ]
    series = []
    lengths = []
    for seq, zyx in fr20.load_lines(data_dir):
        flags = [
            jump_edges(fr20.winding_from_spiral(m[f"line_{seq}"], float(m["dr"])))
            for m in cache
        ]
        series.append(np.stack(flags))
        lengths.append(np.linalg.norm(np.diff(zyx, axis=0), axis=1))
    a, b = np.concatenate(series, axis=1)
    steps = np.concatenate(lengths)

    def interval(mask):
        d = steps[mask]
        return {
            "count": len(d),
            "min": float(np.min(d)),
            "median": float(np.median(d)),
            "max": float(np.max(d)),
        }

    return {
        "line_count": len(series),
        "sample_intervals": len(steps),
        "seed_1_jumps": int(a.sum()),
        "seed_2_jumps": int(b.sum()),
        "jump_in_both": int((a & b).sum()),
        "jump_in_either": int((a | b).sum()),
        "sample_step_L2_voxels_all": interval(slice(None)),
        "sample_step_L2_voxels_jump_in_either": interval(a | b),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=fr20.DEFAULT_DIR)
    parser.add_argument("--map-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(compare_pair(args.data_dir, args.map_cache), indent=2)
    print(report)
    if args.output:
        args.output.write_text(report + "\n")


if __name__ == "__main__":
    main()
