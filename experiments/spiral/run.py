"""Train each arm from the same initialization. Keep all checkpoints private."""

import argparse
import json
import time
from pathlib import Path

import torch

from fit import Window, read_strips, train


def run(center, seed_list, arm_list, root, out):
    out.mkdir(exist_ok=True, parents=True)
    window = Window(root, center)
    for seed in seed_list:
        for arm in arm_list:
            checkpoint = out / f"{center}-{seed}-{arm}.pt"
            if checkpoint.exists():
                print("already trained", checkpoint, flush=True)
                continue
            key = "altctrl" if arm == "ctrl" else arm
            extra = [] if arm == "base" else read_strips(root / f"{key}-{center}.npz")
            if any((x[:, 0] < center - 20).any() or (x[:, 0] >= center + 20).any() for x in extra):
                raise ValueError("Out-of-window proposal")
            print("starting", checkpoint, flush=True)
            start = time.monotonic()
            model = train(window, extra, seed, 1200)
            params = model.state_dict()
            if not all(torch.isfinite(t).all() for t in params.values()):
                raise ValueError("Invalid parameters")
            metadata = {
                "arm": arm,
                "center": center,
                "seed": seed,
                "steps": 1200,
                "proposed_strips": len(extra),
                "proposed_points": sum(map(len, extra)),
                "fibers": len(window.fibers),
                "fiber_points": sum(map(len, window.fibers)),
                "eligible_rays": window.rays.num_z_eligible_rays,
                "train_tracks": int(window.tracks["lengths"].numel()),
                "train_points": int(window.tracks["lengths"].sum()),
                "seconds": round(time.monotonic() - start, 2),
            }
            tmp = checkpoint.with_suffix(".partial")
            torch.save({"model": params, "axis": window.axis, "metadata": metadata}, tmp)
            tmp.rename(checkpoint)
            print("complete", json.dumps(metadata), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("center", type=int, choices=[10340, 10604])
    a.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    a.add_argument(
        "--arms",
        nargs="+",
        choices=["base", "joins", "links", "ctrl", "rows"],
        default=["base", "joins", "links"],
    )
    a.add_argument("--root", default=Path("data"), type=Path)
    a.add_argument("--out", default=Path("runs"), type=Path)
    args = a.parse_args()
    run(args.center, args.seeds, args.arms, args.root, args.out)
