"""Paired masked-geometry trial. Each crop is counted once within its scan."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import villa
from fill import fill
from probe import metrics

NAMES = [
    "rmse",
    "p95",
    "normal_median",
    "mae",
    "n_gt6",
    "flips",
    "edge_mae",
    "max_error",
    "max_rel_pitch",
    "cpu_ms",
    "wall_ms",
]
ARMS = ["villa", "five", "harmonic", "biharmonic"]


def extra(pred, truth, mask):
    def sizes(x):
        return np.concatenate(
            [
                np.linalg.norm(np.diff(x.astype(float), axis=k), axis=-1)[
                    np.diff(mask, axis=k) | (mask[1:] if k == 0 else mask[:, 1:])
                ]
                for k in (0, 1)
            ]
        )

    a, b = sizes(pred), sizes(truth)
    return [
        abs(a - b).mean(),
        np.max(np.linalg.norm(pred[mask] - truth[mask], axis=-1)),
        np.max(abs(a / np.median(b) - 1)),
    ]


def compare(path, ref):
    a = np.load(path)
    truth, ct, origin = a["xyz"], a["ct"], a["origin"]
    mask = np.zeros(truth.shape[:2], bool)
    mask[11:44, 11:44] = True
    x = truth.copy()
    x[mask] = -1.0
    assert mask.sum() == 1089 and truth.shape == (55, 55, 3)
    control = np.load(ref / path.name)
    rows = {}
    for method in ARMS:
        if method == "villa":
            pred = control["pred"]
            cpu, wall = float(control["cpu"]), float(control["wall"])
        else:
            c, t = time.process_time(), time.perf_counter()
            if method == "five":
                pred = villa.run(x, mask, iterations=5)
                assert villa.run.last_filled_cells == mask.sum()
            else:
                pred = fill(x, mask, method == "harmonic")
            cpu, wall = time.process_time() - c, time.perf_counter() - t
        if not np.array_equal(pred[~mask], truth[~mask]) or not np.isfinite(pred).all():
            raise ValueError("Invalid boundary or interior")
        row = (
            metrics(pred, truth, mask, ct, origin)
            + extra(pred, truth, mask)
            + [cpu * 1e3, wall * 1e3]
        )
        rows[method] = [float(v) for v in row]
    return rows


def summary(rows):
    def reduce(arm):
        v = np.array([r[arm] for r in rows])
        return {
            "median": dict(zip(NAMES, np.median(v, axis=0))),
            "mean": dict(zip(NAMES, v.mean(0))),
            "crops_above6": int((v[:, 4] > 0).sum()),
            "crops_flipped": int((v[:, 5] > 0).sum()),
        }

    result = {arm: reduce(arm) for arm in ARMS}
    cand = result["biharmonic"]
    ref = result["villa"]
    tests = {}

    def col(arm, idx=0):
        return np.array([r[arm][idx] for r in rows])

    y = col("biharmonic")
    for arm in ARMS[:-1]:
        x = col(arm)
        wins = int((y < x).sum())
        worst = max(
            np.median(np.delete(y, j)) / np.median(np.delete(x, j))
            for j in range(len(x))
        )
        result[arm]["candidate_wins"] = wins
        result[arm]["max_leave_one_out_ratio"] = float(worst)
        tests[arm] = bool(
            np.median(y) <= 0.90 * np.median(x) and wins >= 12 and worst < 1
        )
    tests["render"] = bool(cand["median"]["mae"] < ref["median"]["mae"])
    tests["gross"] = cand["crops_above6"] <= ref["crops_above6"]
    tests["orientation"] = cand["crops_flipped"] <= ref["crops_flipped"]
    tests["time"] = bool(cand["median"]["cpu_ms"] * 10 <= ref["median"]["cpu_ms"])
    return {"tests": tests, "passed": all(tests.values()), "stats": result}


if __name__ == "__main__":
    inputs = sorted(Path(sys.argv[1]).glob("*.npz"))
    assert len(inputs) == 20
    villa._load_native()
    rows = [compare(p, Path(sys.argv[2])) for p in inputs]
    print(json.dumps(dict(**summary(rows), columns=NAMES, crops=rows), indent=1))
