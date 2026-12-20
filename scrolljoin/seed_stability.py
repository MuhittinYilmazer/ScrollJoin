"""Replace an exact mesh chord with an observed same-track chord at the same start."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from scrolljoin import ribbon
from scrolljoin.benchmark import add
from scrolljoin.patches import load_patch, intersect
from scrolljoin.source import unpack_slab


def observed(field, lines, tip, tail):
    """Use the reference for the requested position and the direction sign only."""
    tree = field.trees[2]
    d, i = tree.query(tip)
    sizes = np.array(list(map(len, lines)))
    stops = np.cumsum(sizes)
    rows = np.searchsorted(stops, i, side='right')
    forward = ((tip-tail)*field.tangents[2][i]).sum(axis=1) >= 0
    j = i - 8*np.where(forward, 1, -1)
    valid = (d <= 6) & (j >= stops[rows]-sizes[rows]) & (j < stops[rows])
    p = tree.data[i]
    t = tree.data[np.where(valid, j, i)]
    valid &= np.linalg.norm(p-t, axis=1) > 0
    # Invalid pairs use finite padding to preserve section alignment and are excluded.
    return np.where(valid[:, None], t, tail), np.where(valid[:, None], p, tip), valid


def compare(slab, patches):
    sections = [ribbon._Section(intersect(p, slab[2][0])) for p in patches]
    sections = [sec for sec in sections if len(sec.seeds)]
    if not sections:
        return {}
    tip = np.vstack([sec.tree.data[sec.seeds] for sec in sections])
    tail = np.vstack([sec.tree.data[sec.seeds-16] for sec in sections])
    field = ribbon.TraceField(slab)
    t, p, valid = observed(field, slab[2][1], tip, tail)
    cuts = np.cumsum([len(sec.seeds) for sec in sections])[:-1]

    def metrics(path):
        parts = np.split(path, cuts)
        return np.vstack([sec.measure(pp, field.trees[2]) for sec, pp in zip(sections, parts)])

    out = {'seeds': len(tip), 'eligible': int(valid.sum())}
    ranks = {}
    for mode in ribbon.MODES:
        path, reverse, weak = field.grow(np.vstack([tail, t]), np.vstack([tip, p]), mode)
        exact, measured = [metrics(g) for g in np.split(path, 2)]
        original_ok, measured_ok = np.split(ribbon.review_gate(reverse, weak), 2)
        out['exact_'+mode] = ribbon._counts(exact, valid)
        out['exact_'+mode+'_gate'] = ribbon._counts(exact, valid & original_ok)
        out['observed_'+mode] = ribbon._counts(measured, valid)
        out['observed_'+mode+'_gate'] = ribbon._counts(measured, valid & measured_ok)
        a, b = exact[:, 0], measured[:, 0]
        out['paired_'+mode] = dict(both=int((valid & a & b).sum()),
                                   exact_only=int((valid & a & ~b).sum()),
                                   observed_only=int((valid & ~a & b).sum()),
                                   neither=int((valid & ~a & ~b).sum()))
        if mode == 'ribbon':
            out['sanity'] = ribbon._counts(exact, slice(None))
        ranks[mode] = (measured, np.split(reverse, 2)[1])
    k = out['observed_ribbon_gate']['seeds']
    idx = np.flatnonzero(valid)
    for mode, (measured, errors) in ranks.items():
        chosen = idx[np.argsort(errors[idx], kind='stable')[:k]]
        out['observed_'+mode+'_rank'] = ribbon._counts(measured, chosen)
    return out


_PATCHES = []


def _init(directories):
    _PATCHES[:] = [load_patch(d) for d in directories]


def _process(path):
    with np.load(path, allow_pickle=False) as pack:
        slab = unpack_slab(pack)
    return compare(slab, _PATCHES)


def evaluate(folders, directories, workers=1):
    if not folders or not directories or workers < 1:
        raise ValueError('Supply slabs, reference patches and a positive worker count')
    batches = [sorted(d.glob('*.npz')) for d in folders]
    files = sum(batches, [])
    if not all(batches) or len({p.stem.rsplit('-', 1)[0] for p in files}) != 1:
        raise ValueError('Use nonempty directories and one volume')
    seen = set()
    for path in files:
        with np.load(path, allow_pickle=False) as pack:
            z = pack['z'].astype(int)
        if len(z) != 5 or not np.all(np.diff(z) == 8) or seen.intersection(z):
            raise ValueError('Use non-overlapping slabs with eight-voxel spacing')
        seen.update(z)
    rows = []
    report = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(sorted(directories),)) as pool:
        for i, batch in enumerate(batches):
            group = [result for result in pool.map(_process, batch) if result]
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
