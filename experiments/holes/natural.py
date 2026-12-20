"""Evaluate costs and geometric defects on observed holes, never their accuracy."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import villa
from fill import fill
from scrolljoin.patches import load_patch


def valid(p):
    return (p[..., 0] != -1) & np.isfinite(p).all(-1)


def diagnostics(pred, mask, step=20.0):
    # Use horizontal and vertical edges and a fixed TL-to-BR diagonal for triangles.
    xyz = pred.astype(float)
    ok = valid(xyz)
    edge_lengths = []
    for k in [0, 1]:
        u = np.moveaxis(ok, k, 0)
        m = np.moveaxis(mask, k, 0)
        take = u[1:] & u[:-1] & (m[1:] | m[:-1])
        edge_lengths.append(
            np.linalg.norm(np.diff(np.moveaxis(xyz, k, 0), axis=0)[take], axis=1)
        )
    ratio = np.concatenate(edge_lengths) / step

    def split(a):
        return a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]

    points, masks, goods = map(split, [xyz, mask, ok])
    sizes = []
    for tri in ((0, 1, 2), (0, 2, 3)):
        use = np.logical_and.reduce([goods[i] for i in tri]) & np.logical_or.reduce(
            [masks[i] for i in tri]
        )
        a, b, c = [points[i][use] for i in tri]
        sizes.append(np.linalg.norm(np.cross(b - a, c - a), axis=1) / step**2)
    area = np.concatenate(sizes)
    return {
        "edges": len(ratio),
        "extreme": int(((ratio < 0.5) | (ratio > 1.5)).sum()),
        "p99_pitch_deviation": float(np.quantile(abs(ratio - 1), 0.99)),
        "triangles": len(area),
        "collapsed": int((area < 0.1).sum()),
    }


def check_grid(p, ref, j, fn):
    x = p.xyz
    assert np.allclose(p.scale, 0.05)
    y = ref["pred"]
    hole = valid(y) & ~valid(x)
    c, t = time.process_time(), time.perf_counter()
    z, n = fn(x)
    cpu, wall = time.process_time() - c, time.perf_counter() - t
    same = bool(
        n == ref["n"] == hole.sum()
        and np.array_equal(valid(y), valid(z))
        and np.array_equal(z[~hole], x[~hole], equal_nan=True)
    )
    a, b = diagnostics(y, hole), diagnostics(z, hole)
    speed = float(ref["cpu"]) / cpu
    return {
        "index": j,
        "filled": n,
        "same_support_and_context": same,
        "villa": a,
        "candidate": b,
        "process_speedup": speed,
        "wall_speedup": float(ref["wall"]) / wall,
        "villa_cpu_s": float(ref["cpu"]),
        "villa_wall_s": float(ref["wall"]),
        "cpu_s": cpu,
        "wall_s": wall,
        "passed": bool(
            same
            and speed > 5
            and b["extreme"] <= a["extreme"]
            and b["collapsed"] <= a["collapsed"]
        ),
    }


def verify(folder):
    errors = []
    for path in sorted(folder.glob("*.npz")):
        x = np.load(path)["xyz"]
        mask = np.zeros(x.shape[:2], bool)
        mask[11:44, 11:44] = True
        x[mask] = -1
        p, n = villa.biharmonic(x)
        assert n == mask.sum()
        errors.append(float(abs(p - fill(x, mask)).max()))
    if len(errors) != 20 or max(errors) > 0.001:
        raise ValueError("Check 20 masked crops against the Python reference")
    return max(errors)


if __name__ == "__main__":
    a, b, root, cache = map(Path, sys.argv[1:])
    villa._load_native()
    parity = [verify(a), verify(b)]
    rows = [
        check_grid(
            load_patch(root / f"PHerc0814_{j}"),
            np.load(cache / f"{j}.npz"),
            j,
            villa.biharmonic,
        )
        for j in range(8)
    ]
    print(
        json.dumps(
            {"parity": parity, "passed": all(r["passed"] for r in rows), "scans": rows},
            indent=2,
        )
    )
