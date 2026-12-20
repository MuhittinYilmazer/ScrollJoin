"""Apply the same edge limit after both solves, and test exact parity."""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import villa
from natural import valid
from scrolljoin.patches import load_patch
from scrolljoin.sections import sources
from shapes import masks


def process(x, limit, early, steps=2000):
    c, t = time.process_time(), time.perf_counter()
    missing = ~valid(x)
    if early:
        y, filled, proof = villa.screened(x, limit, steps)
    else:
        y = villa.run(x, missing, iterations=0 if steps == 2000 else steps)
        filled = villa.run.last_filled_cells
        proof = np.empty(0, int)
    flags = []
    bad_edges = 0
    sizes = []
    present = valid(y)
    if not np.array_equal(x[~missing], y[~missing], equal_nan=True):
        raise ValueError("Overwrote observed coordinates")
    for (a, b), m in masks(np.where(missing, -1.0, 0.0)):
        sizes.append(int(m.sum()))
        good = present[a, b][m]
        if not good.any() and early:
            flags.append("skip")
            continue
        if not good.all():
            raise ValueError("Invalid or partial solution")
        area = np.s_[a.start - 1 : a.stop + 1, b.start - 1 : b.stop + 1]
        q = y[area].astype(float)
        u = np.pad(m, 1)
        bad = 0
        for d in (0, 1):
            inside = np.moveaxis(u, d, 0)
            edges = np.diff(np.moveaxis(q, d, 0), axis=0)[inside[1:] | inside[:-1]]
            bad += int((np.linalg.norm(edges, axis=1) > limit).sum())
        bad_edges += bad
        if bad:
            flags.append("reject")
            y[a, b][m] = x[a, b][m]
        else:
            flags.append("keep")
    if filled != sum(n for n, f in zip(sizes, flags) if f != "skip") or len(
        proof
    ) != flags.count("skip"):
        raise ValueError("Inconsistent component count")
    cpu, wall = time.process_time() - c, time.perf_counter() - t
    return (
        y,
        flags,
        {
            "cpu": cpu,
            "wall": wall,
            "solved": filled,
            "forced_edges": int(proof.sum()),
            "bad_edges": bad_edges,
            "retained": sum(n for n, f in zip(sizes, flags) if f == "keep"),
        },
    )


def pair(job, cap=1.5, steps=2000):
    num, name, folder = job
    villa._load_native()
    p = load_patch(folder / name)
    assert np.allclose(p.scale, p.scale[0])
    answers = {}
    for early in [True, False] if num % 2 else [False, True]:
        answers[early] = process(p.xyz, cap / p.scale[0], early, steps)
    y, a, base = answers[False]
    z, b, trial = answers[True]
    accepted = [f == "keep" for f in a] == [f == "keep" for f in b]
    parity = accepted and np.array_equal(y, z, equal_nan=True)
    return {
        "file": name,
        "early_first": bool(num % 2),
        "holes": len(a),
        "fail": a.count("reject"),
        "skip": b.count("skip"),
        "parity": parity,
        "base": base,
        "trial": trial,
    }


def report(rows):
    def speed(a, metric):
        return sum(r["base"][metric] for r in a) / sum(r["trial"][metric] for r in a)

    def deletion(metric):
        return min(speed(rows[:i] + rows[i + 1 :], metric) for i in range(len(rows)))

    cpu, wall = [speed(rows, k) for k in ("cpu", "wall")]
    n, bad, skip = [sum(r[k] for r in rows) for k in ("holes", "fail", "skip")]
    total, kept, overs = [
        sum(r["base"][k] for r in rows) for k in ("solved", "retained", "bad_edges")
    ]
    forced = sum(r["trial"]["forced_edges"] for r in rows)
    recall = skip / bad if bad else None
    parity = all(r["parity"] for r in rows)
    return {
        "files": len(rows),
        "holes": n,
        "failed": bad,
        "pre_skipped": skip,
        "recall": recall,
        "parity": parity,
        "total_vertices": total,
        "kept_vertices": kept,
        "forced_edge_lower_bound": forced,
        "oversize_edges": overs,
        "speed_cpu": cpu,
        "speed_wall": wall,
        "min_delete_cpu": deletion("cpu"),
        "min_delete_wall": deletion("wall"),
        "passed": parity and bool(recall and recall >= 0.75) and min(cpu, wall) >= 1.25,
        "rows": rows,
    }


if __name__ == "__main__":
    names = [
        f"{scan}_{j}"
        for scan in ("PHerc0814", "PHerc0139")
        for j, u in sources(scan)
        if "_copy" not in u
    ]
    if len(names) != 23:
        raise ValueError("Snapshot changed")
    jobs = [(n, s, Path(sys.argv[1])) for n, s in enumerate(names)]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        rows = list(
            pool.map(
                partial(
                    pair,
                    steps=int(sys.argv[4]) if len(sys.argv) > 4 else 2000,
                    cap=float(sys.argv[3]) if len(sys.argv) > 3 else 1.5,
                ),
                jobs,
            )
        )
    print(json.dumps(report(rows), indent=2))
