"""Replay the common data draws and count rays passing geometry-only masks."""

import argparse
from pathlib import Path
import json
import torch

from fit import Window
import tracks


def valid_pairs(draw, window):
    p = draw["points"]
    target, radius, _, valid = window.shell.lookup(p)
    lo, hi = window.cfg["z_begin"], window.cfg["z_end"]
    inside = valid & (radius <= target) & (p[..., 0] >= lo) & (p[..., 0] < hi)
    return int((inside.all(dim=1) & (draw["target"] != 0)).sum())


@torch.no_grad()
def audit_inputs(window):
    cfg = window.cfg
    rel = cfg["sample_count_winding_model_relative_pairs"]
    adj = cfg["sample_count_winding_model_density_pairs"]
    delta = cfg["winding_model_relative_pair_delta"]
    result = []
    for seed in (1, 2):
        pair_counts = []
        for step in range(1200):
            torch.manual_seed(seed * 100000 + step)
            # Same draw order as fit.train. The intervening strips use NumPy only.
            tracks._sample_prepared_track_points(
                window.tracks,
                cfg["sample_count_tracks_per_step"],
                cfg["sample_count_track_points_per_step"],
                cfg["track_min_sample_spacing"],
                cfg["track_max_sample_spacing"],
                0,
            )
            a = window.rays.sample_relative(rel, *delta)
            b = window.rays.sample_adjacent(adj)
            pair_counts.append([valid_pairs(a, window), valid_pairs(b, window)])
        result.append(
            {
                "center": window.z,
                "seed": seed,
                "relative_draws": rel * 1200,
                "adjacent_draws": adj * 1200,
                "relative_accepted": sum(r for r, d in pair_counts),
                "adjacent_accepted": sum(d for r, d in pair_counts),
                "steps_without_relative": sum(r == 0 for r, d in pair_counts),
                "steps_without_adjacent": sum(d == 0 for r, d in pair_counts),
                "first_step_accepted": pair_counts[0],
            }
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("center", type=int, choices=[10340, 10604])
    cli.add_argument("--root", type=Path, default=Path("data"))
    cli.add_argument("-o", type=Path, required=True)
    args = cli.parse_args()
    args.o.write_text(json.dumps(audit_inputs(Window(args.root, args.center)), indent=2) + "\n")
