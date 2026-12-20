import sys
import time
from pathlib import Path

import numpy as np
import villa
from fill import fill, normals, refine, sample


def metrics(pred, truth, mask, ct, origin):
    delta = (pred.astype(float) - truth)[mask]
    err = np.linalg.norm(delta, axis=-1)
    n = normals(truth)[mask]
    n1 = normals(pred)[mask]

    def layer(x, d):
        return sample(
            ct,
            origin,
            x[mask, None, :]
            + np.array([-2.0, 0.0, 2.0])[None, :, None] * d[:, None, :],
        )

    mae = abs(layer(pred, n1) - layer(truth, n)).mean()
    return [
        np.sqrt((err**2).mean()),
        np.quantile(err, 0.95),
        np.median(abs((delta * n).sum(1))),
        mae,
        (err > 6).sum(),
        ((n1 * n).sum(1) <= 0).sum(),
    ]


def calc(p):
    a = np.load(p)
    xyz, ct, lo = a["xyz"], a["ct"], a["origin"]
    mask = np.zeros(xyz.shape[:2], bool)
    mask[11:44, 11:44] = True
    x = xyz.copy()
    x[mask] = -1.0
    out = []
    for fn in [
        lambda: villa.run(x, mask),
        lambda: fill(x, mask, True),
        lambda: fill(x, mask),
        lambda: refine(fill(x, mask), mask, ct, lo),
    ]:
        t = time.perf_counter()
        pred = fn()
        run = time.perf_counter() - t
        out.append(metrics(pred, xyz, mask, ct, lo) + [run * 1000])
    return np.array(out)


if __name__ == "__main__":
    res = []
    for p in sorted(Path(sys.argv[1]).glob("*.npz")):
        out = calc(p)
        res.append(out)
        print(
            p.stem,
            np.round(out[:, 0], 3),
            np.round(out[:, 3], 2),
            round(out[0, -1], 1),
            flush=True,
        )
    print(
        "median", np.round(np.median(res, 0), 3), "mean", np.round(np.mean(res, 0), 3)
    )
