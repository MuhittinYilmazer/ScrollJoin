"""Compute the upstream answers on the original eight PHerc0814 meshes."""

import sys
import time
from pathlib import Path

import numpy as np
import villa
from scrolljoin.patches import load_patch


def bench(folder, dest, j):
    x = load_patch(folder / f"PHerc0814_{j}").xyz
    villa._load_native()
    mask = ~np.isfinite(x).all(-1) | (x[:, :, 0] == -1)
    c, t = time.process_time(), time.perf_counter()
    y = villa.run(x, mask)
    cpu, wall = time.process_time() - c, time.perf_counter() - t
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(
        dest / f"{j}.npz", pred=y, cpu=cpu, wall=wall, n=villa.run.last_filled_cells
    )


if __name__ == "__main__":
    for j in map(int, sys.argv[3:]):
        bench(Path(sys.argv[1]), Path(sys.argv[2]), j)
