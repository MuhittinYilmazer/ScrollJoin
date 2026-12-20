"""Count real interior hole sizes on the project's non-T2 public segments."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage
from scrolljoin.native import Reader, sources
from scrolljoin.patches import _read


def masks(x):
    invalid = (x == -1) | ~np.isfinite(x)
    labels, _ = ndimage.label(invalid, np.ones((3, 3), int))
    for i, (a, b) in enumerate(ndimage.find_objects(labels), start=1):
        if a.start == 0 or b.start == 0 or a.stop == x.shape[0] or b.stop == x.shape[1]:
            continue
        yield (a, b), labels[a, b] == i


def catalog(item):
    scan, i, url, root = item
    dest = root / f"{scan}_{i}"
    dest.mkdir(exist_ok=True, parents=True)
    p = dest / "x.tif"
    if not p.exists():
        p.write_bytes(Reader().read(url, "x.tif"))
    x = _read(p)
    shapes = [m for _, m in masks(x)]
    sizes = [int(m.sum()) for m in shapes]
    return {
        "scan": scan,
        "index": i,
        "grid": list(x.shape),
        "count": len(sizes),
        "total": sum(sizes),
        "bins": np.histogram(sizes, bins=[1, 5, 17, 65, 257, 1025, np.inf])[0].tolist(),
        "largest": max(sizes, default=0),
    }


if __name__ == "__main__":
    todo = [
        (scan, i, u, Path(sys.argv[1]))
        for scan in ("PHerc0139", "PHerc0814", "PHerc0211")
        for i, u in sources(scan, single=True)
    ]
    with ThreadPoolExecutor(3) as pool:
        print(json.dumps(list(pool.map(catalog, todo)), indent=2))
