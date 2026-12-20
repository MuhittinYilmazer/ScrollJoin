"""Check repeated measured inputs in native reference caches, without scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .compare import sections_at, starts
from .natural import _native_lines, collect
from .ribbon import TraceField, _read


def identities(tail, tip, keys):
    """Counts within a single plane. Close pairs can share individual starts."""
    n = len(tip)
    close_pairs = equal_tips = opposed = aligned = 0
    close = np.zeros(n, bool)
    if n:
        direction = np.asarray(tip, float) - tail
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        for i, j in cKDTree(tip).query_pairs(4.):
            cosine = direction[i] @ direction[j]
            if np.array_equal(tip[i], tip[j]):
                equal_tips += 1
                opposed += int(cosine <= -.9)
                aligned += int(cosine >= .9)
            if keys[i, 0] == keys[j, 0] and cosine >= .9:
                close_pairs += 1
                close[i] = close[j] = True
    chords = np.column_stack((tail, tip))
    return dict(n=n, distinct_ids=len(np.unique(keys, axis=0)),
                distinct_tips=len(np.unique(tip, axis=0)),
                distinct_chords=len(np.unique(chords, axis=0)),
                equal_tip_pairs=equal_tips, opposed_equal_pairs=opposed,
                aligned_equal_pairs=aligned, close_pairs=close_pairs,
                starts_in_close_pairs=int(close.sum()))


def evaluate(folder):
    files = sorted(p for p in Path(folder).glob('*.npz') if not p.name.startswith('lines-'))
    if len({p.stem.rsplit('-', 1)[0] for p in files}) != 1:
        raise ValueError('Supply one nonempty native cache')
    seen, rows = set(), []
    for path in files:
        slab = _read(path)
        field = TraceField(slab)
        depths = {s[0] for s in slab}
        if seen.intersection(depths):
            raise ValueError('Duplicate or overlapping planes')
        seen.update(depths)
        s = collect(slab, native_lines=_native_lines(path, field.z))
        row = dict(ends=identities(s.tail, s.tip, s.endpoint_id))
        sections = [p for p in sections_at(path, (), field.z) if len(p.seeds)]
        if sections:
            _, tail, tip, valid, _, long, ids = starts(field, slab[2][1], sections)
            for key, mask in [('requested', valid), ('short', valid & ~long)]:
                row[key] = identities(tail[mask], tip[mask], ids[mask])
        rows.append(row)
    empty = identities(np.empty((0, 2)), np.empty((0, 2)), np.empty((0, 3)))
    return {kind: {k: sum(row.get(kind, empty)[k] for row in rows) for k in empty}
            for kind in ('ends', 'requested', 'short')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.directory), indent=2))


if __name__ == '__main__':
    main()
