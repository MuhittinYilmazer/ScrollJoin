"""Automatically proposed groups only. No use of labels, review records or exports."""

from pathlib import Path

import numpy as np
from assets import CENTERS, verify_slab
from scrolljoin.ribbon import TraceField, _read
from scrolljoin.ribbon_review import queue


def groups(slab, limit=2048):
    field = TraceField(slab)
    cases = queue(slab, field, count=limit, limit=limit, adaptive=True)
    lines = slab[2][1]
    boundaries = np.cumsum([0] + list(map(len, lines)))
    out, controls, stats = [], [], {"screening_limit": limit, "queue": len(cases)}
    for case in cases:
        r, sign = case["row"], case["sign"]
        g = case["groups"][case["preferred"]]
        key = "touches" if g[0]["index"] == 0 else "disconnected"
        stats[key] = stats.get(key, 0) + 1
        p = np.asarray([[a["y"], a["x"]] for a in g])
        ids = field.trees[2].query(p)[1]
        src = np.searchsorted(boundaries[1:], ids, side="right")
        if np.any(np.diff(src)):
            stats["multi"] = stats.get("multi", 0) + 1
        if g[0]["index"] or src[0] != r or not np.any(src != r):
            continue
        line = lines[r][::sign]
        # Preserve a measured incoming chord at roughly the same 32-voxel spacing.
        distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line[::-1], axis=0), axis=1))]
        ix = np.searchsorted(distances, np.arange(32.0, min(257.0, distances[-1] + 1), 32.0))
        ix = ix[ix < len(line)]
        incoming = line[::-1][ix[::-1]]
        if len(incoming) == 0:
            continue
        full = np.concatenate([incoming, p])
        out.append(np.column_stack((np.full(len(full), field.z), full)).astype("f4"))
        controls.append(np.column_stack((np.full(len(p), field.z), p)).astype("f4"))
    stats["anchored"] = len(out)
    return out, controls, stats


def save(slab_path, folder):
    slab = _read(slab_path)
    join, restrict, stats = groups(slab)
    z = slab[2][0]
    print(z, stats, flush=True)
    if not join:
        raise RuntimeError("No groups")
    np.savez_compressed(
        folder / f"joins-{z}.npz",
        lengths=np.array(list(map(len, join))),
        extra=np.array([len(j) - len(g) for j, g in zip(join, restrict)]),
        points=np.concatenate(join),
    )
    from scrolljoin.links import propose

    links = propose(slab, limit=2048, residual=False)
    measured = [np.vstack(link.observed(slab)) for link in links]
    if not measured:
        raise RuntimeError("No witnessed links")
    pts = np.vstack(measured)
    np.savez_compressed(
        folder / f"links-{z}.npz",
        lengths=np.array(list(map(len, measured)), dtype=np.int32),
        points=np.column_stack([np.full(len(pts), z), pts]).astype(np.float32),
    )
    print(z, "witnessed", len(links), flush=True)
    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=Path("data"), type=Path)
    root = parser.parse_args().root
    for center in CENTERS:
        path = root / f"Paris4-{center}.npz"
        verify_slab(path, center)
        save(path, root)
