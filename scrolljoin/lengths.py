"""Secondary test of progress at three distances from identical observed starts."""
import argparse
import json
from pathlib import Path

import numpy as np

from .patches import intersect, load_patch
from .progress import PADDING, smooth_walk
from .ribbon import STEP, TraceField, _Section, _read
from .ribbon_checks import _landing
from .seed_stability import observed


LENGTHS = (512, 1024, 2048)


def _matched(section):
    """Every other original seed per connected line, if 2,048 voxels fit."""
    if not len(section.seeds):
        return section.seeds
    # Disconnected lines have a gap of 100 in the patch's arc addresses.
    bounds = np.r_[0, np.flatnonzero(np.diff(section.address) > 1) + 1, len(section.address)]
    rows = np.searchsorted(bounds, section.seeds, side='right') - 1
    starts = section.seeds - bounds[rows]
    keep = ((starts - 24) % 2176 == 0) & (section.seeds + max(LENGTHS) < bounds[rows + 1])
    return section.seeds[keep]


def _score(groups, path, target):
    """Apply the original nearest-arc, endpoint and two-way coverage checks."""
    hits = []
    first = 0
    for section, seeds in groups:
        stop = first + len(seeds)
        distance, idx = section.tree.query(path[first:stop])
        expected = section.address[seeds, None] + STEP * np.arange(path.shape[1])
        drift = np.abs(section.address[idx] - expected)
        hits.append((distance.max(axis=1) <= 6) & (drift.max(axis=1) <= 32))
        first = stop
    hit = np.concatenate(hits)
    strict = hit & _landing(path, target)[1]
    # Project endpoint error on the final 16-voxel mesh chord. Negative = lag.
    chord = target[:, -1] - target[:, -1 - 16 // STEP]
    size = np.linalg.norm(chord, axis=1)
    error = np.sum((path[:, -1] - target[:, -1]) * chord, axis=1)
    along = np.divide(error, size, out=np.full_like(size, np.nan), where=size > 1e-9)
    return hit, strict, along


def _compare(slab, patches):
    sections = [_Section(intersect(p, slab[2][0])) for p in patches]
    groups = [(s, _matched(s)) for s in sections if len(s.seeds)]
    requested = sum(len(idx) for _, idx in groups)
    if not requested:
        return 0, {}
    field = TraceField(slab)
    tip = np.vstack([s.tree.data[idx] for s, idx in groups])
    tail = np.vstack([s.tree.data[idx - 16] for s, idx in groups])
    t, p, valid = observed(field, slab[2][1], tip, tail)
    if not valid.any():
        return requested, {}
    masks = np.split(valid, np.cumsum([len(idx) for _, idx in groups])[:-1])
    groups = [(s, idx[m]) for (s, idx), m in zip(groups, masks) if m.any()]

    # A causal walk has identical prefixes. Each smoother gets exactly 64
    # extra voxels for its own horizon. No reference positions enter either.
    walk, _ = field._walk(t[valid], p[valid], 'ribbon', length=max(LENGTHS) + PADDING)
    results = {}
    for length in LENGTHS:
        offsets = np.arange(0, length + 1, STEP)
        target = np.vstack([s.tree.data[idx[:, None] + offsets] for s, idx in groups])
        original = walk[:, :len(offsets)]
        padded = walk[:, :len(offsets) + PADDING // STEP]
        smoothed, used = smooth_walk(padded, length=length, return_mask=True)
        a, b, u = _score(groups, original, target)
        c, d, v = _score(groups, smoothed, target)
        results[length] = dict(original_arc=a, original_strict=b, original_along=u,
                               smoothed_arc=c, smoothed_strict=d, smoothed_along=v,
                               used=used)
    return requested, results


def _summarize(records):
    rows = [row for _, row in records if row]
    report = dict(centers=len(records), centers_with_starts=len(rows),
                  requested=sum(n for n, _ in records), eligible=0, lengths={})
    if not rows:
        return report
    for length in LENGTHS:
        data = {k: np.concatenate([row[length][k] for row in rows]) for k in rows[0][length]}
        a, b = data['original_strict'], data['smoothed_strict']
        common = data['original_arc'] & data['smoothed_arc']
        shared = common & np.isfinite(data['original_along']) & np.isfinite(data['smoothed_along'])
        report['eligible'] = len(a)
        result = dict(smoothed_rows=int(data['used'].sum()), original_only=int((a & ~b).sum()),
                      smoothed_only=int((~a & b).sum()), common_arc=int(common.sum()),
                      common_with_heading=int(shared.sum()))
        for key in ('original', 'smoothed'):
            along = data[key + '_along'][shared]
            result[key] = dict(arc6=int(data[key + '_arc'].sum()),
                               strict=int(data[key + '_strict'].sum()),
                               median_signed_error=float(np.median(along)) if len(along) else None)
        report['lengths'][str(length)] = result
    return report


def evaluate(folders, directories):
    """Pool sections across directories of one volume, rejecting overlapping slabs."""
    batches = [sorted(folder.glob('*.npz')) for folder in folders]
    if not directories or not batches or not all(batches):
        raise ValueError('Supply nonempty slab folders and reference patches')
    files = sum(batches, [])
    if len({p.stem.rsplit('-', 1)[0] for p in files}) != 1:
        raise ValueError('Use one volume')
    patches = [load_patch(d) for d in sorted(directories)]
    seen, records = set(), []
    for path in files:
        slab = _read(path)
        z = [s[0] for s in slab]
        if len(z) != 5 or not np.all(np.diff(z) == 8) or seen.intersection(z):
            raise ValueError('Use non-overlapping slabs with eight-voxel spacing')
        seen.update(z)
        records.append(_compare(slab, patches))
    return _summarize(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('caches', nargs='+', type=Path)
    parser.add_argument('--patches', nargs='+', type=Path, required=True)
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    report = evaluate(args.caches, args.patches)
    with args.output.open('x', encoding='utf-8') as out:
        out.write(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
