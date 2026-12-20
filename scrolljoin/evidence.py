"""Recreate five deliberately contrasting Paris 4 examples locally."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .compare import outcomes, select, sections_at, starts
from .flow import review_walk
from .paris import PROSPECTIVE
from .patches import load_patch
from .ribbon import TraceField, _read, review_gate
from .ribbon_review import proposal, view, write_html


LABELS = ('branch', 'progress', 'regression', 'miss', 'both')


def labels(a, b, old_slots, fixed, errors):
    """Return overlapping illustration masks. These categories never set a score."""
    return {
        'branch': ~a[:, 1] & b[:, 0] & fixed & (errors[0] > 16),
        'progress': ~a[:, 0] & a[:, 1] & b[:, 0] & old_slots & (errors[0] > 7),
        'regression': a[:, 0] & ~b[:, 0] & fixed,
        'miss': ~a[:, 0] & ~b[:, 0] & fixed & (errors[1] > 14),
        'both': a[:, 0] & b[:, 0] & fixed,
    }


def collect(directory, patches):
    pool = defaultdict(list)
    for path in sorted(directory.glob('Paris4-*.npz')):
        slab = _read(path)
        z = slab[2][0]
        if z not in PROSPECTIVE:
            raise ValueError('Use the prospective sample only')
        sections = [s for s in sections_at(path, patches, z) if len(s.seeds)]
        if not sections:
            continue
        field = TraceField(slab)
        target, tail, tip, valid, _, long, ids = starts(field, slab[2][1], sections)
        old, rev, weak = field.grow(tail, tip)
        new, reverse, _ = review_walk(field, tail, tip)
        short = valid & ~long
        old_slots = short & review_gate(rev, weak)
        fixed = select(short, -reverse, int(old_slots.sum()))
        a, b = (outcomes(sections, field, target, p) for p in (old, new))
        errors = np.linalg.norm(np.stack([old[:, -1], new[:, -1]])-target[:, -1], axis=2)
        for label, mask in labels(a, b, old_slots, fixed, errors).items():
            for i in np.flatnonzero(mask):
                pool[label].append((abs(errors[0, i]-errors[1, i]), path,
                                    tuple(map(int, ids[i])), old[i].copy(), new[i].copy(),
                                    target[i].copy(), errors[:, i].tolist()))
    return pool


def examples(directory, patch_dirs, ct=None):
    files = set(directory.glob('Paris4-*.npz'))
    if files != {directory/f'Paris4-{z}.npz' for z in PROSPECTIVE}:
        raise ValueError('Expected all 31 prospective Paris 4 files')
    pool = collect(directory, [load_patch(p) for p in sorted(patch_dirs)])
    for label in LABELS:
        rows = sorted(pool[label], key=lambda row: row[0])
        if not rows:
            raise ValueError(f'No illustration found for {label}')
        _, path, seed, old, new, target, errors = rows[len(rows)//2]
        slab = _read(path)
        case = proposal(slab, *seed, method='flow')
        if not np.allclose(case['path'], new, rtol=0, atol=1.e-8):
            raise ValueError('The individual path diverged from the scored batch')
        case.update(category=label, before=old.tolist(), errors=errors)
        yield view(slab, case, target, ct=ct)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--patches', nargs='+', type=Path, required=True)
    parser.add_argument('--ct', type=Path, help='Matching local ZYX array level')
    parser.add_argument('-o', '--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    write_html(args.output, list(examples(args.directory, args.patches, args.ct)), 'comparison')


if __name__ == '__main__':
    main()
