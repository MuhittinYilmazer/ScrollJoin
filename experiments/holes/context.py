"""Describe observed horizontal/vertical edge lengths around natural holes."""

import json
import sys
from pathlib import Path

import numpy as np
from natural import valid
from scipy import ndimage
from scrolljoin.patches import load_patch
from shapes import masks


def edges(path):
    p = load_patch(path)
    x = p.xyz.astype(float)
    good = valid(x)
    interior = np.zeros_like(good)
    for ij, m in masks(np.where(good, 0.0, -1.0)):
        interior[ij] |= m
    near = ndimage.binary_dilation(interior, iterations=2)
    lengths, local = [], []
    for d in [0, 1]:
        ok = np.moveaxis(good, d, 0)
        zone = np.moveaxis(near, d, 0)
        known = ok[:-1] & ok[1:]
        l = np.linalg.norm(np.diff(np.moveaxis(x, d, 0), axis=0), axis=-1) * p.scale[0]
        lengths.append(l[known])
        local.append(l[known & (zone[:-1] | zone[1:])])
    return np.concatenate(lengths), np.concatenate(local)


def describe(paths):
    out = {}
    for name, arrays in zip(("known", "local"), zip(*(edges(p) for p in paths))):
        x = np.concatenate(arrays)
        out[name] = {
            "edges": len(x),
            "median": float(np.median(x)),
            "p99": float(np.quantile(x, 0.99)),
            "above_limit": [int((x > cap).sum()) for cap in [1.5, 2.0, 3.0]],
        }
    return out


if __name__ == "__main__":
    more, third = map(Path, sys.argv[1:])
    meshes = sorted(more.glob("PHerc*"))
    if len(meshes) != 23:
        raise ValueError("Use only the 23 meshes in the benchmark")
    print(json.dumps({"more": describe(meshes), "third": describe([third])}, indent=2))
