"""Single-thread CPU performance and numerical check on two FR20 weights."""

import gc
import json
import sqlite3
import sys
import time
from pathlib import Path

import calibrate
import fr20
import fr20_fast
import numpy as np
import torch


def draws(path):
    if fr20.sha256(path) != calibrate.DB_HASH:
        raise ValueError("Need the exact M7 archive")
    with sqlite3.connect(path.resolve().as_uri() + "?immutable=1", uri=True) as db:
        parts = []
        for z in range(2562, 4995, 16):
            parts.append(np.vstack(list(calibrate.sample(db, z))))
            if sum(map(len, parts)) >= 32768:
                return np.concatenate(parts)[:32768].astype("f4")
    raise ValueError("Too few samples")


def timed(call, *args):
    cpu = time.process_time()
    wall = time.perf_counter()
    out = call(*args)
    return out, np.array((time.perf_counter() - wall, time.process_time() - cpu))


def bench(seed, x):
    ref, t = timed(fr20.load_model, seed)
    fast, s = timed(fr20_fast.load_model, seed)
    data = {
        "seed": seed,
        "points": len(x),
        "init_wall_cpu_s": {"villa": t.tolist(), "including_build": s.tolist()},
    }
    for name in ("forward", "inverse"):
        a, b = getattr(ref, name), getattr(fast, name)
        y = a(x)
        b(x)
        times = []
        for i in range(4):
            if i % 2 == 0:
                y, t = timed(a, x)
                p, s = timed(b, x)
            else:
                p, s = timed(b, x)
                y, t = timed(a, x)
            times.append((t, s))
        diff = np.linalg.norm(p.astype(float) - y, axis=1)
        times = np.array(times)
        ratios = times[:, 0] / times[:, 1]
        speed = np.median(ratios, axis=0)
        p99, mx = np.quantile(diff, [0.99, 1])
        data[name] = {
            "pairs_villa_compiled_wall_cpu_s": times.tolist(),
            "median_speedup_wall_cpu": speed.tolist(),
            "p99_voxels": p99,
            "max_voxels": mx,
            "passed": bool(
                (ratios > 1).all() and (speed > 2).all() and mx < 0.02 and p99 < 0.001
            ),
        }
        x = y
    return data


if __name__ == "__main__":
    torch.set_num_threads(1)
    x = draws(Path(sys.argv[1]))
    records = []
    for seed in (1, 2):
        records.append(bench(seed, x))
        gc.collect()
    print(json.dumps(records, indent=2))
