"""Post hoc checks of endpoint accuracy and coverage for the frozen ribbon walk."""
import argparse
import json
from pathlib import Path

import numpy as np

from .patches import intersect, load_patch
from .ribbon import LENGTH, MODES, STEP, TraceField, _read, _Section, review_gate


def _landing(path, target):
    """Require the exact target endpoint and reference-to-prediction coverage."""
    distance = np.full(target.shape[:2], np.inf)
    width = target.shape[1]
    for shift in range(-32//STEP, 32//STEP+1):
        dest = slice(max(0, shift), min(width, width+shift))
        src = slice(max(0, -shift), min(width, width-shift))
        d = np.linalg.norm(path[:, src]-target[:, dest], axis=2)
        distance[:, dest] = np.minimum(distance[:, dest], d)
    end = np.linalg.norm(path[:, -1]-target[:, -1], axis=1) <= 6.
    return end, end & (distance.max(1) <= 6.)


def _bracketed(distance):
    """At least one visible point anywhere on each side of an interruption."""
    gap = np.lib.stride_tricks.sliding_window_view(distance > 6., 5, axis=1).all(2)
    visible = distance <= 4.
    left = np.logical_or.accumulate(visible, axis=1)
    right = np.logical_or.accumulate(visible[:, ::-1], axis=1)[:, ::-1]
    return (gap & left[:, :-4] & right[:, 4:]).any(1)


def _check(slab, patches):
    sections = [_Section(intersect(p, slab[2][0])) for p in patches]
    sections = [s for s in sections if len(s.seeds)]
    if not sections:
        return {}
    tip = np.vstack([s.tree.data[s.seeds] for s in sections])
    tail = np.vstack([s.tree.data[s.seeds-16] for s in sections])
    field = TraceField(slab)
    offsets = np.arange(0, LENGTH+1, STEP)
    target = np.vstack([s.tree.data[s.seeds[:, None]+offsets] for s in sections])
    bounded = _bracketed(field.trees[2].query(target)[0])
    results = dict(seeds=len(tip), bracketed=int(bounded.sum()))
    hits = {}
    for mode in MODES:
        pred, rev, support = field.grow(tail, tip, mode)
        gate = review_gate(rev, support)
        parts = np.split(pred, np.cumsum([len(s.seeds) for s in sections])[:-1])
        scored = np.vstack([s.measure(p, field.trees[2]) for s, p in zip(sections, parts)])
        hit = hits[mode] = scored[:, 0]
        end, landed = _landing(pred, target)
        for name, mask in [('hit', hit), ('far_end', hit & ~end), ('landed', hit & landed),
                           ('gate_landed', hit & landed & gate), ('bracketed_hit', hit & bounded),
                           ('gate_bracketed', gate & bounded),
                           ('gate_bracketed_hit', gate & bounded & hit)]:
            results[mode+'_'+name] = int(mask.sum())
    for mode in ('center', 'flat'):
        results[mode+'_only_vs_ribbon'] = int((hits[mode] & ~hits['ribbon']).sum())
        results['ribbon_only_vs_'+mode] = int((~hits[mode] & hits['ribbon']).sum())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--patches', nargs='+', type=Path, required=True)
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.directory.glob('*.npz'))
    if len({p.stem.rsplit('-', 1)[0] for p in paths}) != 1 or args.output.exists():
        parser.error('Supply slabs of one volume and choose a new output path')
    patches = [load_patch(d) for d in sorted(args.patches)]
    by_center, total = {}, {}
    for path in paths:
        slab = _read(path)
        z = str(slab[2][0])
        if z in by_center:
            raise ValueError('Duplicate center')
        row = by_center[z] = _check(slab, patches)
        for name, value in row.items():
            total[name] = total.get(name, 0)+value
    with args.output.open('x', encoding='utf-8') as out:
        out.write(json.dumps(dict(total=total, by_center=by_center), indent=2)+'\n')


if __name__ == '__main__':
    main()
