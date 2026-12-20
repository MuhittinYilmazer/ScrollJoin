"""Choose paths with less spatial overlap, then audit covered reference length."""
import argparse
from collections import defaultdict
import json
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import natural
from .confidence import score
from .flow import review_walk
from .ribbon import LENGTH, TraceField, _read, review_gate


def select(paths, priority, count, *, admit=None):
    """Select in descending priority times the fraction of novel samples.

    Supply a single XY section. No identity, review outcome or reference
    geometry enters this ranking. Distances are in native voxels.
    An optional admission callback can skip candidates in a real queue.
    Skipped candidates do not occupy space or count against the limit.
    """
    p = np.asarray(paths, dtype=float)
    q = np.asarray(priority, dtype=float)
    if (q.ndim != 1 or p.shape != (q.size, 257, 2) or not np.isfinite(p).all()
            or not np.isfinite(q).all() or np.any(q < 0)
            or not isinstance(count, Integral) or not 0 <= count <= q.size):
        raise ValueError('Expected finite paths and nonnegative priorities, with a valid count')
    probes = p[:, ::4]
    uncovered = np.ones(probes.shape[:2], bool)
    result = []
    used = np.zeros(len(p), bool)
    while len(result) < count and not used.all():
        gain = q * uncovered.sum(axis=1)
        gain[used] = -1
        i = int(np.argmax(gain))
        used[i] = True
        if admit is not None and not admit(i):
            continue
        result.append(i)
        mask = uncovered & ~used[:, None]
        d = cKDTree(p[i]).query(probes[mask], distance_upper_bound=6.000001)[0]
        uncovered[mask] = d > 6.
    return np.asarray(result, dtype=int)


def separated(tips, order):
    kept, later = [], []
    for i in order:
        close = kept and (np.linalg.norm(tips[kept]-tips[i], axis=1) <= 256).any()
        (later if close else kept).append(i)
    return np.array(kept+later, dtype=int)


def union(intervals):
    """Merge intervals separately on each connected, oriented reference."""
    total = 0.
    for spans in intervals.values():
        end = -np.inf
        for lo, hi in sorted(spans):
            total += max(0., hi-max(end, lo))
            end = max(end, hi)
    return total


def covered(st, correct, ids):
    spans = defaultdict(list)
    for i in ids:
        if correct[i]:
            ref = st.reference_id[i]
            start = st.references[ref].address[st.reference_index[i]]
            spans[ref].append(sorted((start, start+int(st.reference_sign[i])*LENGTH)))
    return dict(hits=int(correct[ids].sum()), length=union(spans))


def section(path, patches):
    slab = _read(path)
    z = slab[2][0]
    lines = () if patches else natural._native_lines(path, z)
    st = natural.collect(slab, patches, lines)
    m = len(st.tip)
    if m:
        field = TraceField(slab)
        _, rev, support = field.grow(st.tail, st.tip)
        k = int(review_gate(rev, support).sum())
        curves, rev, _ = review_walk(field, st.tail, st.tip)
        q = score(field, curves, rev, corrected=True, mode='flow')
        learned = np.argsort(-q, kind='stable')
        orders = dict(learned=learned, discounted=select(curves, q, k),
                      reverse=np.argsort(rev, kind='stable'), spaced=separated(st.tip, learned))
        correct = natural._outcomes(curves, st)['strict']
    else:
        k, correct = 0, np.zeros(0, bool)
        orders = dict.fromkeys(('learned', 'discounted', 'reverse', 'spaced'), np.arange(0))
    result = dict(eligible=m, available=covered(st, correct, np.arange(m)))
    for name, limit in [('full', k), ('early', (k+3)//4)]:
        result[name] = dict(slots=limit,
                            methods={a: covered(st, correct, order[:limit]) for a, order in orders.items()})
    return result


def summarize(rows):
    def aggregate(items):
        return dict(hits=sum(r['hits'] for r in items),
                    length=round(sum(r['length'] for r in items), 3))
    totals = dict(depths=len(rows), eligible=sum(r['eligible'] for r in rows),
                  available=aggregate([r['available'] for r in rows]))
    for key in ('full', 'early'):
        measures = [r[key]['methods'] for r in rows]
        d = np.array([r['discounted']['length']-r['learned']['length'] for r in measures])
        totals[key] = dict(slots=sum(r[key]['slots'] for r in rows),
                           methods={a: aggregate([r[a] for r in measures]) for a in measures[0]},
                           win_tie_loss=[int((np.sign(np.round(d, 6)) == s).sum()) for s in [1, 0, -1]],
                           omit_one_delta=[round(float(v), 3) for v in
                                           (d.sum()-d.max(), d.sum()-d.min())])
    return totals


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--patches', nargs='+', type=Path)
    p.add_argument('--by-depth', action='store_true')
    args = p.parse_args()
    patches = natural.load_patches(args.patches or ())
    files = sorted(f for f in args.folder.glob('*.npz') if not f.name.startswith('lines-'))
    if not files:
        p.error('Missing slabs')
    rows = {path.stem: section(path, patches) for path in files}
    print(json.dumps(rows if args.by_depth else summarize(list(rows.values())),
                     indent=2, allow_nan=False))
