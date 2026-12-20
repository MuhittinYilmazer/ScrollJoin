"""Regenerate private cross-section examples and audit groups beyond trace ends."""
from collections import Counter
from pathlib import Path
import argparse
import json

import numpy as np

from .core import arc
from .patches import load_patch, intersect
from .raw_track import OFFSETS, _raw, chord_length
from .ribbon import TraceField, STEP, _Section, _read, review_gate
from .ribbon_checks import _landing
from .ribbon_review import continuation_group, proposal, sample_groups, view, write_html
from .seed_stability import observed

ORDER = ('added', 'false', 'rejected', 'preserved')


def group_test(groups, end, section, seed, path):
    """One measured group per start, selected without reference to the mesh."""
    selected = continuation_group(groups, end)
    if selected is None:
        return Counter()
    g = groups[selected]
    ids = np.array([r['index'] for r in g])
    points = np.array([[r['y'], r['x']] for r in g])

    def good(pos, idx):
        d, j = section.tree.query(pos)
        drift = section.address[j] - section.address[seed + STEP*idx]
        return int((d <= 6).all() and (np.abs(drift) <= 32).all())

    ok = good(points, ids)
    prefix = path[:ids[-1]+1]
    crosses = int(ids[0]*STEP < end)
    return Counter(groups=1, points_agree=ok,
                   points_and_prefix=ok*good(prefix, np.arange(len(prefix))),
                   spans_end=crosses, spans_end_and_agrees=crosses*ok)


def scan(file, patches, pool):
    slab = _read(file)
    lines, field = slab[2][1], TraceField(slab)
    sections = [_Section(intersect(p, field.z)) for p in patches]
    sections = [s for s in sections if len(s.seeds)]
    refs = [(s, i) for s in sections for i in s.seeds]
    if not refs:
        return Counter()
    target = np.stack([s.tree.data[i+OFFSETS] for s, i in refs])
    tip = target[:, 0]
    tail = np.stack([s.tree.data[i-16] for s, i in refs])
    t, p, valid = observed(field, lines, tip, tail)
    path, rev, support = field.grow(t, p)
    gate = review_gate(rev, support)
    raw, long = _raw(field, lines, tip, tail, t, p, valid, calibrated=True)
    split = np.cumsum([len(s.seeds) for s in sections])[:-1]

    def score(x):
        parts = np.split(x, split)
        hit = np.concatenate([s.measure(q, field.trees[2])[:, 0]
                              for s, q in zip(sections, parts)])
        return hit, hit & _landing(x, target)[1]

    arc_ok, strict = score(path)
    _, original_ok = score(raw)
    edges = np.cumsum([0]+list(map(len, lines)))
    loc = field.trees[2].query(tip)[1]
    rows = np.searchsorted(edges[1:], loc, side='right')
    signs = np.where(((tip-tail)*field.tangents[2][loc]).sum(axis=1) >= 0, 1, -1)
    total = Counter(seeds=len(refs), eligible=int(valid.sum()))
    for j in np.flatnonzero(valid):
        row, idx, sign = int(rows[j]), int(loc[j]-edges[rows[j]]), int(signs[j])
        sec, seed = refs[j]
        if not long[j] and gate[j]:
            total['filtered_short'] += 1
            line = lines[row][idx::sign]
            end = chord_length(line, arc(line))[-1] if len(line) > 1 else 0.
            total.update(group_test(sample_groups(field, path[j]), end, sec, seed, path[j]))
        if long[j]:
            kind = 'preserved' if original_ok[j] and not strict[j] else None
        elif not arc_ok[j]:
            kind = 'false' if gate[j] else 'rejected'
        else:
            kind = 'added' if gate[j] and strict[j] else None
        if kind:
            pool[kind].setdefault(field.z, (file, row, idx, sign, target[j].copy()))
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--patches', type=Path, nargs='+', required=True)
    parser.add_argument('--counts', type=Path, required=True)
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    if args.counts.exists() or args.output.exists() or args.output == args.counts:
        parser.error('Choose two fresh output paths')
    patches = [load_patch(p) for p in sorted(args.patches)]
    pool, total = {kind: {} for kind in ORDER}, Counter()
    paths = sorted(args.folder.glob('*.npz'), key=lambda p: int(p.stem.rsplit('-',1)[1]))
    if len({p.stem.rsplit('-',1)[0] for p in paths}) != 1:
        parser.error('Use one volume')
    seen = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as pack:
            if seen.intersection(pack['z']):
                parser.error('Use disjoint slabs')
            seen.update(pack['z'])
        total.update(scan(path, patches, pool))
    cases, used = [], set()
    for kind, available in pool.items():
        if not available:
            continue
        z = min(set(available)-used or set(available))
        used.add(z)
        file, row, index, sign, target = available[z]
        slab = _read(file)
        case = proposal(slab, row, index, sign)
        cases.append(dict(view(slab, case, target), category=kind))
    write_html(args.output, cases, 'comparison')
    with args.counts.open('x', encoding='utf8') as out:
        out.write(json.dumps(total, indent=2, sort_keys=True)+'\n')


if __name__ == '__main__':
    main()
