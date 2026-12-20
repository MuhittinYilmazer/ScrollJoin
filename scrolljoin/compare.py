"""Paired, fixed-count comparisons of observed starts on complete XY sections."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .benchmark import add
from .contour_graph import FragmentGraph
from .confidence import score
from .patches import intersect, load_patch
from .progress import PADDING, smooth_track, smooth_walk
from .raw_track import OFFSETS, _raw
from .ribbon import LENGTH, TraceField, _read, _Section, review_gate
from .ribbon_checks import _landing
from .seed_stability import observed


def sections_at(path, patches, z):
    if patches:
        return [_Section(intersect(p, z)) for p in patches]
    # Isolate each source mesh and retain its competing turns in the search index.
    groups = defaultdict(list)
    with np.load(path.with_name(f'lines-{z}.npz'), allow_pickle=False) as curves:
        for name in curves.files:
            groups[name.split('_')[0]].append(curves[name])
    return [_Section(lines) for lines in groups.values()]


def starts(field, lines, sections):
    target = np.vstack([s.tree.data[s.seeds[:, None]+OFFSETS] for s in sections])
    tail = np.vstack([s.tree.data[s.seeds-16] for s in sections])
    tip = target[:, 0]
    t, p, valid = observed(field, lines, tip, tail)
    raw, long = _raw(field, lines, tip, tail, t, p, valid, calibrated=True)
    selected = field.trees[2].query(tip)[1]
    rows = np.cumsum([0]+list(map(len, lines)))
    row = np.searchsorted(rows[1:], selected, side='right')
    sign = np.where(((tip-tail)*field.tangents[2][selected]).sum(axis=1) >= 0, 1, -1)
    ids = np.column_stack([row, selected-rows[row], sign])
    return target, t, p, valid, raw, long, ids


def outcomes(sections, field, target, path):
    split = np.cumsum([len(s.seeds) for s in sections])[:-1]
    chunks = np.split(path, split)
    check = np.vstack([s.measure(q, field.trees[2]) for s, q in zip(sections, chunks)])
    arc6 = check[:, 0]
    return np.column_stack([arc6 & _landing(path, target)[1], arc6, check[:, 1]])


def select(mask, quality, k):
    """Keep the same number of eligible starts per depth, with stable tie handling."""
    ids = np.flatnonzero(mask)
    if k < 0 or k > len(ids) or not np.isfinite(quality[ids]).all():
        raise ValueError('Invalid review count or score')
    chosen = ids[np.argsort(-quality[ids], kind='stable')[:k]]
    return np.isin(np.arange(len(mask)), chosen)


def counts(marks, mask):
    n = marks[mask].sum(axis=0)
    return dict(n=int(mask.sum()), strict=int(n[0]), arc6=int(n[1]), arc4=int(n[2]))


def _compare(slab, sections):
    sections = [sec for sec in sections if len(sec.seeds)]
    if not sections:
        return {}
    field, lines = TraceField(slab), slab[2][1]
    target, tail, tip, valid, raw, long, ids = starts(field, lines, sections)
    short = valid & ~long
    report = dict(seeds=len(tip), eligible=int(valid.sum()), short=int(short.sum()))
    marks = {}

    def record(key, path, mask):
        marks[key] = outcomes(sections, field, target, path)
        report[key] = counts(marks[key], mask)

    record('track', raw, long)
    long_smooth = raw.copy()
    for j in np.flatnonzero(long):
        r, index, sign = ids[j]
        long_smooth[j] = smooth_track(lines[r], index, sign)
    record('track_smooth', long_smooth, long)

    for mode in ('center','flat'):
        full, _ = field._walk(tail, tip, mode, length=LENGTH+PADDING)
        record(mode+'_smooth', smooth_walk(full), short)

    for mode in ('ribbon','flow'):
        full, support = field._walk(tail, tip, mode, length=LENGTH+PADDING)
        old = full[:, :len(OFFSETS)]
        back = field._walk(2*old[:, -1]-old[:, -5], old[:, -1], mode)[0]
        reverse = np.linalg.norm(old-back[:, ::-1], axis=2).max(1)
        weakest = np.lib.stride_tricks.sliding_window_view(
            support[:, :len(OFFSETS)-1], 8, axis=1).mean(2).min(1)
        if mode == 'ribbon':
            slots = review_gate(reverse, weakest) & short
            k = int(slots.sum())
            record('original', old, short)
            report['original_gate'] = counts(marks['original'], slots)
            report['original_reverse'] = counts(marks['original'], select(short, -reverse, k))
        else:
            record('flow_raw', old, short)
        corrected = smooth_walk(full)
        record(mode, corrected, short)
        report[mode+'_long'] = counts(marks[mode], long)
        report[mode+'_same'] = counts(marks[mode], slots)
        report[mode+'_reverse'] = counts(marks[mode], select(short, -reverse, k))
        current = review_gate(reverse, weakest) & short
        report[mode+'_filter'] = counts(marks[mode], current)
        if mode == 'flow':
            report['flow_double'] = counts(marks[mode], select(short, -reverse, min(2*k, int(short.sum()))))
        priority = score(field, corrected, reverse, corrected=True, mode=mode)
        report[mode+'_learned'] = counts(marks[mode], select(short, priority, k))
        if mode == 'ribbon':
            raw_score = score(field, old, reverse)
            report['original_learned'] = counts(marks['original'], select(short, raw_score, k))

    graph, complete, cost = FragmentGraph(lines).grow(tail, tip)
    usable = complete & short
    record('graph', graph, usable)
    budget = min(k, int(usable.sum()))
    report['graph_ranked'] = counts(marks['graph'], select(usable, -cost, budget))
    for baseline in ('graph', 'ribbon'):
        available = usable if baseline == 'graph' else short
        a, b = marks[baseline][:, 0], marks['flow'][:, 0]
        report['flow_vs_'+baseline] = dict(gained=int((available & b & ~a).sum()),
                                            lost=int((available & a & ~b).sum()),
                                            shared=int((available & a & b).sum()))
    for mask, suffix in [(short, 'all'), (slots, 'same')]:
        original = marks['original'][:, 0]
        for mode in ('ribbon','flow'):
            new = marks[mode][:, 0]
            report[mode+'_pairs_'+suffix] = dict(
                gained=int((mask & new & ~original).sum()),
                lost=int((mask & original & ~new).sum()))
    return report


def compare(folder, patch_dirs=()):
    files = sorted(p for p in Path(folder).glob('*.npz') if not p.name.startswith('lines-'))
    if len({p.stem.rsplit('-', 1)[0] for p in files}) != 1:
        raise ValueError('Select slabs from one scan')
    patches = [load_patch(p) for p in sorted(patch_dirs)]
    by_z, seen = {}, set()
    for path in files:
        slab = _read(path)
        depths = {row[0] for row in slab}
        if seen & depths:
            raise ValueError('Overlapping depth groups')
        seen.update(depths)
        z = slab[2][0]
        by_z[str(z)] = _compare(slab, sections_at(path, patches, z))
    return dict(total=add([s for s in by_z.values() if s]), by_depth=by_z)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--patches', type=Path, nargs='+', default=[])
    parser.add_argument('-o','--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    report = compare(args.directory, args.patches)
    with args.output.open('x',encoding='utf8') as f:
        f.write(json.dumps(report, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
