"""Compare an unchanged center track with a ribbon extension at the same observed starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from scrolljoin.benchmark import add
from scrolljoin.core import arc
from scrolljoin.patches import intersect, load_patch
from scrolljoin.ribbon import LENGTH, STEP, TraceField, _Section, _read, review_gate
from scrolljoin.ribbon_checks import _landing
from scrolljoin.seed_stability import observed


OFFSETS = np.arange(0, LENGTH+1, STEP)
METRICS = ('within6', 'within4', 'landed')


def chord_length(path, s):
    """Estimate progress in blocks of eight edges without altering the polyline.

    Assign the block its end-to-end length, distributed over the original
    edges in proportion to their lengths. A zero chord with nonzero travel
    retains its original length so a closed loop cannot be silently skipped.
    """
    knots = np.r_[np.arange(0, len(path)-1, 8), len(path)-1]
    span = np.diff(s[knots])
    chord = np.linalg.norm(np.diff(path[knots], axis=0), axis=1)
    length = np.where(chord > 0, np.minimum(chord, span), span)
    return np.interp(s, s[knots], np.r_[0., np.cumsum(length)])


def follow(line, index, sign, calibrated=False):
    """Take one directed subarc, with no bridging, wrapping or extrapolation."""
    if sign not in (-1, 1) or not 0 <= index < len(line):
        raise ValueError('Invalid track position or direction')
    path = line[index::sign]
    s = arc(path)
    if s[-1] < LENGTH:
        return None
    if calibrated:
        s = chord_length(path, s)
        if s[-1] < LENGTH:
            return None
    keep = np.r_[True, np.diff(s) > 0]
    return np.column_stack([np.interp(OFFSETS, s[keep], x[keep]) for x in path.T])


def _raw(field, lines, tip, tail, t, p, valid, calibrated=False):
    # Query the reference position, not the snapped point. The latter may be
    # shared between tracks and change which row owns the initial chord.
    idx = field.trees[2].query(tip)[1]
    sign = np.where(((tip-tail)*field.tangents[2][idx]).sum(axis=1) >= 0, 1, -1)
    edges = np.cumsum([0]+list(map(len, lines)))
    row = np.searchsorted(edges[1:], idx, side='right')
    long = np.zeros(len(tip), bool)
    # Finite padding preserves the reference seed order. The mask excludes it.
    path = np.zeros((len(tip), len(OFFSETS), 2))
    for h in np.flatnonzero(valid):
        line = lines[row[h]]
        i = idx[h]-edges[row[h]]
        j = i-8*sign[h]
        if (not 0 <= j < len(line) or not np.array_equal(line[i], p[h])
                or not np.array_equal(line[j], t[h])):
            raise ValueError('Mismatched observed seed')
        result = follow(line, i, sign[h], calibrated)
        if result is not None:
            path[h] = result
            long[h] = True
    return path, long


def _summary(eligible, enough, accepted, raw, ribbon):
    def counts(mask, outcome):
        return dict(attempts=int(mask.sum()),
                    **{k: int((mask & v).sum()) for k, v in outcome.items()})

    def group(mask):
        available = mask & enough
        gate = mask & accepted
        choices = dict(raw=counts(available, raw), ribbon=counts(mask, ribbon),
                       gate=counts(gate, ribbon), raw_on_gate=counts(available & gate, raw))
        for k in METRICS:
            a, b = raw[k], ribbon[k]
            choices[k] = dict(both=int((available & a & b).sum()),
                              raw_only=int((available & a & ~b).sum()),
                              ribbon_only=int((available & ~a & b).sum()),
                              neither=int((available & ~a & ~b).sum()))
        return choices

    long, short = eligible & enough, eligible & ~enough
    return dict(seeds=len(eligible), eligible=int(eligible.sum()),
                long=int(long.sum()), short=int(short.sum()),
                overall=group(eligible), enough=group(long), too_short=group(short))


def compare(slab, patches):
    sections = [_Section(intersect(p, slab[2][0])) for p in patches]
    sections = [s for s in sections if len(s.seeds)]
    if not sections:
        return {}
    target = np.vstack([s.tree.data[s.seeds[:, None]+OFFSETS] for s in sections])
    tip = target[:, 0]
    tail = np.vstack([s.tree.data[s.seeds-16] for s in sections])
    cuts = np.cumsum([len(s.seeds) for s in sections])[:-1]
    field, lines = TraceField(slab), slab[2][1]
    t, p, valid = observed(field, lines, tip, tail)
    pred, reverse, weak = field.grow(t, p, mode='ribbon')
    gate = review_gate(reverse, weak)

    def score(path):
        parts = np.split(path, cuts)
        measured = np.vstack([s.measure(q, field.trees[2]) for s, q in zip(sections, parts)])
        hit = measured[:, 0]
        return dict(within6=hit, within4=measured[:, 1], landed=hit & _landing(path, target)[1])

    ribbon = score(pred)
    reports = {}
    for name, calibrated in [('arc', False), ('calibrated', True)]:
        raw, long = _raw(field, lines, tip, tail, t, p, valid, calibrated)
        reports[name] = _summary(valid, long, gate, score(raw), ribbon)
    return reports


_PATCHES = []


def _init(directories):
    _PATCHES[:] = [load_patch(d) for d in directories]


def _process(path):
    return compare(_read(path), _PATCHES)


def evaluate(folders, directories, workers=1):
    batches = [sorted(d.glob('*.npz')) for d in folders]
    if not batches or not all(batches) or not directories or workers < 1:
        raise ValueError('Supply nonempty caches, patches and a positive worker count')
    files = sum(batches, [])
    if len({p.stem.rsplit('-', 1)[0] for p in files}) != 1:
        raise ValueError('Use one volume')
    seen = set()
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            z = data['z'].astype(int)
        if len(z) != 5 or not np.all(np.diff(z) == 8) or seen.intersection(z):
            raise ValueError('Use non-overlapping slabs with eight-voxel spacing')
        seen.update(z)
    rows, report = [], {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(sorted(directories),)) as pool:
        for i, batch in enumerate(batches):
            group = [row for row in pool.map(_process, batch) if row]
            rows.extend(group)
            report[f'batch_{i+1}'] = add(group)
    report['all'] = add(rows)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('caches', type=Path, nargs='+')
    parser.add_argument('--patches', type=Path, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.caches, args.patches, args.workers)
    with args.output.open('x', encoding='utf-8') as out:
        out.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
