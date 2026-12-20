"""Fit depth-interpolated radial corrections from M7. No evaluation input."""

import argparse
import pickletools
import sqlite3
import time
from pathlib import Path

import fr20
import fr20_fast
import numpy as np
import repair

STEP = 64
KNOTS = np.arange(1408, 4865, STEP)
DB = "tracks/PHerc0332_20251211183505_surface_m7_tta_L2_th0.3.dbm"
DB_HASH = "51b452d21795c31b2eae2fc605c1a062577f25999c25cd72a007be9a28dc1e8f"


def sample(db, z):
    """Read only the typed byte buffers in this digest-pinned M7 archive."""
    (data,) = db.execute(
        "SELECT value FROM Dict WHERE key=?", (f"h:{z}".encode(),)
    ).fetchone()
    for op, v, _ in pickletools.genops(data):
        if op.name != "BYTEARRAY8":
            continue
        a = np.frombuffer(v, "<i4").reshape(-1, 3)
        if len(a) >= 32:
            if not (a[:, 0] == z).all():
                raise ValueError("Expected a horizontal track in ZYX")
            yield np.vstack((a[:-1:8], a[-1:]))


def collect(dbpath, model):
    if fr20.sha256(dbpath) != DB_HASH:
        raise ValueError("Need the exact M7 archive")
    bins = [[] for _ in KNOTS]
    with sqlite3.connect(dbpath.resolve().as_uri() + "?immutable=1", uri=True) as db:
        for n, z in enumerate(range(1282, 4995, 16)):
            tracks = list(sample(db, z))
            if not tracks:
                continue
            pts = model.forward(np.vstack(tracks).astype("f4"))
            parts = np.split(pts, np.cumsum([len(a) for a in tracks[:-1]]))
            for p in parts:
                i = int(np.rint((np.median(p[:, 0]) - KNOTS[0]) / STEP))
                if 0 <= i < len(bins):
                    bins[i].append(p[:, 1:])
            if n % 32 == 0:
                print("input", z, len(pts), flush=True)
    return bins


def fit(bins, dr):
    fields = {
        k: np.zeros((len(KNOTS) + 2, repair.NA, repair.NR))
        for k in ("nearest", "differences", "coupled")
    }
    counts = []
    for i, group in enumerate(bins):
        points, lengths = np.vstack(group), np.array([len(t) for t in group])
        counts.append((len(group), len(points)))
        for mode in (False, True):
            for name, corr in repair.fit_corrections(points, lengths, dr, coupled=mode):
                fields[name][i + 1] = corr.grid
        if i % 8 == 0:
            print("fit", i, counts[-1], flush=True)
    return dict(fields, counts=counts, dr=dr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("database", type=Path)
    ap.add_argument("seed", type=int, choices=(1, 2))
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    t = time.perf_counter()
    m = fr20_fast.load_model(a.seed)
    bins = collect(a.database, m)
    print("mapped in", time.perf_counter() - t, flush=True)
    f = fit(bins, m.dr)
    np.savez(a.output, **f)
    print("total seconds", time.perf_counter() - t)
