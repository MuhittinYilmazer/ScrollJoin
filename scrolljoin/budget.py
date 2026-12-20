"""Compare equally long review lists on variable-width gaps in extracted tracks."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .benchmark import mask, add
from .core import screen
from .source import unpack_slab


def rankings(rows):
    """Pick complete lists before looking at any endpoint labels."""
    strict = [p for p, near in rows if all(near)]
    k = len(strict)
    def by(key):
        return [p for p, _ in sorted(rows, key=key)[:k]]
    return dict(guarded=strict, geometry=by(lambda r: r[0].cost),
                shortest=by(lambda r: r[0].gap),
                one_then_cost=by(lambda r: (not any(r[1]), r[0].cost)))


def tally(proposals, labels, counts):
    """Keep all slots, including natural breaks whose identity remains unknown."""
    exact = failed = unknown = orphan_used = 0
    for p in proposals:
        a, b = [labels.get((e.row, e.side)) for e in (p.a, p.b)]
        if a is None and b is None:
            unknown += 1
        elif a and b and a[0] == b[0]:
            exact += 1
        else:
            failed += 1
            orphan_used += sum(t is not None and counts[t[0]] == 1 for t in (a, b))
    return dict(slots=len(proposals), exact=exact, failed=failed,
                unknown=unknown, orphan_tips_used=orphan_used)


def experiment(three, axis, drop):
    """Each section, axis and dropout condition has a separate review budget."""
    masked, labels = mask(three[1], axis, None, drop, seed=three[1][0]+axis+17)
    rows = screen((three[0], masked, three[2]))
    # Sorting is stable. All ranking ties retain the original proposal order.
    lists = rankings(rows)
    counts = Counter(identity for identity, _ in labels.values())
    out = dict(groups=1, eligible=len(rows), pairs=sum(n == 2 for n in counts.values()),
               orphan_tips=sum(n == 1 for n in counts.values()))
    for name, selected in lists.items():
        out[name] = tally(selected, labels, counts)
    # Diagnostic only. Give every method the SAME pool known to touch a
    # labeled cut. This removes unknowns but requires an oracle unavailable in use.
    known = [(p, near) for p, near in rows if any(
        (e.row, e.side) in labels for e in (p.a, p.b))]
    out['known_pool'] = {k: tally(v, labels, counts) for k, v in rankings(known).items()}
    return out


def one(path):
    with np.load(path, allow_pickle=False) as data:
        three = unpack_slab(data)[1:4]
    results = {}
    for drop in (0, 30):
        results[f'drop_{drop}'] = add([experiment(three, axis, drop/100) for axis in (0, 1)])
    return three[1][0], results


def aggregate(results):
    if not results or len({z for z, _ in results}) != len(results):
        raise ValueError('Select one volume with distinct center planes')
    total = add([record for z, record in results])
    for condition in total:
        for method in ('geometry', 'shortest', 'one_then_cost'):
            differences = [r[condition]['guarded']['exact'] - r[condition][method]['exact']
                           for _, r in results]
            total[condition][method]['centers_by_guarded_exact'] = dict(
                more=sum(d > 0 for d in differences), same=differences.count(0),
                fewer=sum(d < 0 for d in differences))
    return dict(centers=len(results), **total)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('-o', '--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    paths = sorted(args.cache.glob('*.npz'))
    if len({p.stem.rsplit('-', 1)[0] for p in paths}) != 1:
        parser.error('Supply slabs from a single volume')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for result in pool.map(one, paths):
            rows.append(result)
            print('Centers completed', len(rows), flush=True)
    args.output.write_text(json.dumps(aggregate(rows), indent=2)+'\n', encoding='utf-8')
