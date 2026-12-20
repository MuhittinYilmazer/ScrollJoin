"""Test whether knowing artificial cut locations, plus geometry, solves the task.

This oracle has information unavailable at natural breaks. Each ranking uses
the same candidate set and per-section, per-axis budget as scrolljoin.budget.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from scrolljoin.benchmark import add, mask
from scrolljoin.budget import rankings, tally
from scrolljoin.core import screen
from scrolljoin.source import unpack_slab


def opposite_edges(plane, axis, seed):
    """Reconstruct the strip mask from its generator. Never inspect hidden mates."""
    offset = 47 if axis == 0 else 109
    stride = 448
    bands = sorted({int(b) for pts in plane[1]
                    for b in np.unique((pts[:, axis] + offset) // stride)})
    rng = np.random.default_rng(seed + 40000)
    widths = {b: 2 * int(rng.integers(6, 25)) for b in bands}

    def crossing(proposal):
        lo, hi = sorted(int(e.point[axis]) + offset for e in (proposal.a, proposal.b))
        return (lo // stride + 1 == hi // stride and lo % stride >= stride - 3
                and widths[hi // stride] <= hi % stride < widths[hi // stride] + 3)
    return crossing


def run(three, axis, drop):
    seed = three[1][0] + axis + 17
    central, labels = mask(three[1], axis, None, drop, seed)
    rows = screen((three[0], central, three[2]))
    crossing = opposite_edges(three[1], axis, seed)
    counts = Counter(x[0] for x in labels.values())

    def report(pool):
        queues = rankings(pool)
        k = len(queues['guarded'])
        ordered = sorted([p for p, _ in pool], key=lambda p: (not crossing(p), p.cost))
        oracle = ordered[:k]
        return dict(guarded=tally(queues['guarded'], labels, counts),
                    mask_geometry=tally(oracle, labels, counts),
                    fallback=sum(not crossing(p) for p in oracle))

    known = [(p, n) for p, n in rows if any((e.row, e.side) in labels for e in (p.a, p.b))]
    return dict(all=report(rows), known_pool=report(known))


def evaluate(path):
    with np.load(path, allow_pickle=False) as data:
        three = unpack_slab(data)[1:4]
    return {f'drop_{d}': add([run(three, axis, d/100) for axis in (0, 1)])
            for d in (0, 30)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('-o', '--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    paths = sorted(args.cache.glob('*.npz'))
    if len({p.stem.rsplit('-', 1)[0] for p in paths}) != 1:
        parser.error('Provide slabs for just one volume')
    seen = set()
    for p in paths:
        with np.load(p, allow_pickle=False) as data:
            z = int(data['z'][2])
        if z in seen:
            parser.error('Duplicate center')
        seen.add(z)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result = dict(centers=len(paths), **add(list(pool.map(evaluate, paths))))
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
