"""Exploratory checks after the witnessed-link test. No geometry is written."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import natural
from .link_check import _labels, _selections, _summary
from .links import LinkField
from .ribbon import _read


def assign(pool, chosen):
    """One tip per slot. Preserve the exact histogram of chosen horizons."""
    if not chosen:
        return []
    tips = sorted({x.seed for x in pool})
    slots = sorted(x.length for x in chosen)
    lookup = {(x.seed, x.length): x for x in pool}
    cost = np.full((len(slots), len(tips)), np.inf)
    for i, length in enumerate(slots):
        for j, tip in enumerate(tips):
            if (tip, length) in lookup:
                cost[i, j] = lookup[tip, length].error
    slot, tip = linear_sum_assignment(cost)
    return [lookup[tips[j], slots[i]] for i, j in zip(slot, tip)]


def additional(existing, candidates):
    """Remove duplicate and transitive edges without accessing any labels."""
    parent = {}

    def root(a):
        while a in parent:
            a = parent[a]
        return a

    def connect(link):
        a, b = map(root, link.pair)
        if a == b:
            return False
        parent[max(a, b)] = min(a, b)
        return True

    for link in existing:
        connect(link)
    queue = sorted(candidates, key=lambda x: (x.error, x.seed))
    return [x for x in queue if connect(x)]


def compare(slab, starts):
    field = LinkField(slab)
    adaptive = field.adaptive_lengths(starts.endpoint_id)
    links, _ = field.candidates(starts.endpoint_id)
    residual = [x for x in links if adaptive[x.seed] == 0]
    accepted = [x for x in links if x.length <= adaptive[x.seed]]
    selections = {}
    for name, pool in [('residual', residual), ('all', links)]:
        target = _selections(pool, adaptive)['witnessed_return']
        matched = assign(pool, target)
        selections[name] = {'witnessed_return': target, 'same_lengths': matched}
        if name == 'residual':
            selections[name]['additional_witnessed'] = additional(accepted, target)
            selections[name]['additional_same_lengths'] = additional(accepted, matched)
    picked = {(x.seed, x.length): x for sel in selections.values()
              for group in sel.values() for x in group}
    labels = _labels(slab, starts, list(picked.values()))
    return {name: {key: _summary(sorted(group, key=lambda x: (x.error, x.seed)), labels)
                   for key, group in items.items()} for name, items in selections.items()}


def evaluate(directory, patch_dirs=(), *, native_lines=False):
    files = sorted(p for p in Path(directory).glob('*.npz') if not p.name.startswith('lines-'))
    if (len({p.stem.rsplit('-', 1)[0] for p in files}) != 1
            or not (patch_dirs or native_lines)):
        raise ValueError('Supply slabs for one scan and reference lines')
    patches = natural.load_patches(patch_dirs)
    by_depth, seen = {}, set()
    for path in files:
        slab = _read(path)
        planes = {s[0] for s in slab}
        if seen & planes:
            raise ValueError('Overlapping slabs')
        seen.update(planes)
        z = slab[2][0]
        native = natural._native_lines(path, z) if native_lines else ()
        by_depth[str(z)] = compare(slab, natural.collect(slab, patches, native))
    return dict(centers=len(files), total=natural._add(list(by_depth.values())), by_depth=by_depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--patches', type=Path, nargs='+')
    parser.add_argument('--native-lines', action='store_true')
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    report = evaluate(args.directory, args.patches or (), native_lines=args.native_lines)
    with args.output.open('x', encoding='utf-8') as out:
        out.write(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
