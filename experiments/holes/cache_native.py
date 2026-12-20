"""Prepare the unmodified Ceres control independently of scoring."""

import sys
import time
from pathlib import Path

import numpy as np
import villa


def prepare(p, out):
    truth = np.load(p)["xyz"]
    mask = np.zeros(truth.shape[:2], bool)
    mask[11:44, 11:44] = True
    truth[mask] = -1.0
    cpu = time.process_time()
    t = time.perf_counter()
    pred = villa.run(truth, mask)
    wall = time.perf_counter() - t
    cpu = time.process_time() - cpu
    if villa.run.last_filled_cells != mask.sum():
        raise ValueError("Unfilled")
    np.savez(out / p.name, pred=pred, cpu=cpu, wall=wall)


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:3])
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(root.glob("*.npz"))[int(sys.argv[3]) :: int(sys.argv[4])]:
        prepare(p, out)
