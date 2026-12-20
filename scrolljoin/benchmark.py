"""Aggregate-only evaluation. No coordinates, track keys or review decisions in reports."""
from pathlib import Path
import json

import numpy as np

from .core import audit, screen
from .source import unpack_slab


def summarize(rows):
    """Score the frozen queue against observed outer sections, with equal-size controls."""
    strict = [r for r in rows if all(r[1])]
    k = len(strict)
    methods = {
        'eligible': rows,
        'shortest': sorted(rows, key=lambda r: r[0].gap)[:k],
        'geometry': sorted(rows, key=lambda r: r[0].cost)[:k],
        'one_or_more': [r for r in rows if any(r[1])],
        'both': strict,
    }
    out = {}
    for label, subset in methods.items():
        out[label] = dict(n=len(subset), outer_one=sum(any(r[2]) for r in subset),
                          outer_both=sum(all(r[2]) for r in subset))
    return out


def mask(plane, axis, width, drop, seed):
    """Erase periodic parallel strips across the whole section.

    A reference is the particular hidden run along a trace. Natural tips, repeated
    crossings and runs that enter and leave on the same side never supply positives.
    Drop a reproducible fraction of right-hand pieces as a missing-mate challenge.
    """
    depth, lines, keys = plane
    stride = 448
    offset = 47 if axis == 0 else 109
    rng = np.random.default_rng(seed)
    parts, markers, bands, discard = [], {}, {}, set()
    for row, points in enumerate(lines):
        v = points[:, axis] + offset
        hidden = (v % stride) < width
        changes = np.diff(np.r_[False, ~hidden, False].astype(np.int8))
        prev = None
        for i, j in zip(np.where(changes == 1)[0], np.where(changes == -1)[0]):
            index = len(parts)
            parts.append(points[i:j])
            if prev is not None:
                u = prev - 1
                # Only exact opposite boundaries of one strip are labelable.
                lo, hi = sorted((int(v[i]), int(v[u])))
                if (stride-3 <= lo % stride and width <= hi % stride < width+3
                        and hi//stride == lo//stride+1):
                    band = int(max(v[i], v[u]) // stride)
                    if np.all(v[prev:i] // stride == band):
                        for tip, sample in [((index-1, 1), u), ((index, 0), i)]:
                            markers[tip] = (row, int(prev))
                            high = v[sample] > band * stride
                            bands[tip] = (band, bool(high))
                            if high and rng.random() < drop:
                                discard.add(tip[0])
            prev = j
    keep = {i: k for k, i in enumerate(j for j in range(len(parts)) if j not in discard)}
    visible = [parts[i] for i in keep]
    mapping = {(keep[i], side): (identity, bands[i, side])
               for (i, side), identity in markers.items() if i in keep}
    return (depth, visible, np.arange(len(visible))), mapping


def recovery(three, axis, width, drop=0., seed=17):
    from collections import Counter
    masked, labels = mask(three[1], axis, width, drop, seed)
    counts = Counter(identity for identity, _ in labels.values())
    totals = dict(pairs=sum(c == 2 for c in counts.values()),
                  orphans=sum(c == 1 for c in counts.values()))
    for label in ('eligible', 'one_or_more', 'both'):
        totals[label] = dict(n=0, exact=0, orphan_tips_used=0, unscored=0)
    for p, near in screen((three[0], masked, three[2])):
        a, b = [labels.get((e.row, e.side)) for e in (p.a, p.b)]
        paired = a and b and a[1][0] == b[1][0] and a[1][1] != b[1][1]
        for label, ok in [('eligible', True), ('one_or_more', any(near)), ('both', all(near))]:
            if ok:
                group = totals[label]
                group['orphan_tips_used'] += sum(tip is not None and counts[tip[0]] == 1
                                                 for tip in (a, b))
                if paired:
                    group['n'] += 1
                    group['exact'] += int(a[0] == b[0])
                elif a or b:
                    group['unscored'] += 1
    return totals


def add(rows):
    if not rows:
        return {}
    return {key: (add([r[key] for r in rows]) if isinstance(rows[0][key], dict)
                  else int(sum(r[key] for r in rows))) for key in rows[0]}


def evaluate(paths, stress=False):
    report = {}
    for file in paths:
        with np.load(file, allow_pickle=False) as data:
            slab = unpack_slab(data)
        volume = Path(file).stem.rsplit('-', 1)[0]
        stats = dict(sections=5, tracks=sum(len(s[1]) for s in slab),
                     samples=sum(len(p) for s in slab for p in s[1]),
                     natural=summarize(audit(slab)))
        if stress:
            for width in (18, 36):
                for percent in (0, 30):
                    stats[f'mask_{width}_drop_{percent}'] = add([
                        recovery(slab[1:4], axis, width, percent/100,
                                 seed=slab[2][0]+axis+17)
                        for axis in (0, 1)])
        report.setdefault(volume, []).append(stats)
        print(volume, 'groups completed', len(report[volume]), flush=True)
    report = {name: add(rows) for name, rows in report.items()}
    return {'per_scroll': report, 'total': add(list(report.values()))}


def run(folder, target, stress):
    paths = sorted(Path(folder).glob('*.npz'))
    if not paths:
        raise ValueError('No slabs in cache')
    result = evaluate(paths, stress)
    Path(target).write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result
