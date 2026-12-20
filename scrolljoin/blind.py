"""Prepare a blinded comparison and tabulate one reviewer's explicit choices.

python -m scrolljoin.blind prepare cache/PHerc0139-*.npz --output blind.html --key private.json
python -m scrolljoin.blind score private.json decisions.json

Only the reviewer HTML is needed while examining the original CT. Keep the key
separate until decisions are saved. Both files contain private scan information.
Review choices record human judgments. Verify winding labels separately.
"""
import argparse
import json
from pathlib import Path
import random

import numpy as np

from .review import queue, write_review
from .source import VOLUMES, unpack_slab


def _select(rows, z):
    """Use the same per-plane budget for both lists. Break rounded cost ties
    by packed row identifier so queue's initial neighbor ordering cannot favor either arm.
    """
    strict = [r['id'] for r in rows if sum('path' in w for w in r['near']) == 2]
    ranked = sorted(rows, key=lambda r: (r['cost'], r['id']))
    geometry = [r['id'] for r in ranked[:len(strict)]]
    selected = set(strict) | set(geometry)
    # Retain center-plane data only. Do not embed neighbor traces or group labels.
    fields = ('id', 'uid', 'z', 'gap', 'half', 'points', 'wings', 'curve', 'background')
    items = [dict({k: r[k] for k in fields}, blind=True, near=[])
             for r in rows if r['id'] in selected]
    return items, dict(z=z, strict=strict, geometry=geometry)


def prepare(paths, output, key, *, seed=1729, grid_step=2):
    """Generate one shuffled, deduplicated union for a single volume."""
    output, key = Path(output), Path(key)
    if output.resolve() == key.resolve() or key.exists() or output.exists():
        raise ValueError('Choose distinct unused paths for the review and key')
    paths = sorted(map(Path, paths))
    names = {p.stem.rsplit('-', 1)[0] for p in paths}
    if len(names) != 1:
        raise ValueError('Select slabs from one volume')
    name = names.pop()
    volume = name + '-' + VOLUMES.get(name, 'local')
    items, groups = [], {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            slab = unpack_slab(data)
        z = slab[2][0]
        if z in groups:
            raise ValueError('Repeated center plane')
        rows = queue(slab[1:4], volume, mode='geometry', grid_step=grid_step)
        batch, groups[z] = _select(rows, z)
        items.extend(batch)
    if not items:
        raise ValueError('No two-neighbor proposals in this selection')
    # Canonicalize before shuffling so reversing the shuffle reveals no arm order.
    items.sort(key=lambda r: r['id'])
    random.Random(seed).shuffle(items)
    fingerprint = write_review(items, volume, output)
    record = dict(queue=fingerprint, seed=seed, grid_step=grid_step, groups=list(groups.values()))
    with key.open('x', encoding='utf-8') as f:
        json.dump(record, f, indent=2)
        f.write('\n')
    return len(items)


def _read(path):
    def unique(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError('Duplicate JSON keys make this review ambiguous')
        return d

    obj = json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise ValueError('Expected a JSON object')
    return obj


def score(key, decisions):
    """One reviewed item can count in both arms. The union counts it once."""
    record, votes = _read(key), _read(decisions)
    fingerprint = record.get('queue')
    if not isinstance(fingerprint, str) or not fingerprint or fingerprint != votes.get('queue'):
        raise ValueError('Decisions do not match this review queue')
    strict, geometry = set(), set()
    groups = record.get('groups')
    if not isinstance(groups, list) or not groups:
        raise ValueError('Invalid comparison key')
    depths = set()
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError('Invalid group')
        z = group.get('z')
        if type(z) is not int or z in depths:
            raise ValueError('Expected a distinct integer center depth for each group')
        depths.add(z)
        a, b = group.get('strict'), group.get('geometry')
        if (not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b)
                or not all(isinstance(k, str) and k for k in a+b)
                or len(set(a)) != len(a) or len(set(b)) != len(b)
                or (strict | geometry).intersection(a+b)):
            raise ValueError('Invalid comparison lists')
        strict.update(a)
        geometry.update(b)
    union = strict | geometry
    choices = votes.get('choices')
    if (not union or not isinstance(choices, dict) or not set(choices) <= union
            or any(v not in ('accept', 'reject', 'hold') for v in choices.values())):
        raise ValueError('Invalid review decisions')

    def counts(ids):
        values = [choices[i] for i in ids if i in choices]
        return dict(total=len(ids), accepted=values.count('accept'), rejected=values.count('reject'),
                    deferred=values.count('hold'), missing=len(ids)-len(values))

    return dict(strict=counts(strict), geometry=counts(geometry),
                overlap=counts(strict & geometry), union=counts(union))


def main():
    parser = argparse.ArgumentParser(description='Compare two review queues without arm labels.')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='Write blinded HTML and a separate private key file')
    p.add_argument('paths', nargs='+', type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--key', required=True, type=Path)
    p.add_argument('--seed', type=int, default=1729)
    p.add_argument('--grid-step', type=int, default=2, choices=(2, 4))
    s = sub.add_parser('score', help='Count saved choices for each arm, overlap and union')
    s.add_argument('key', type=Path)
    s.add_argument('decisions', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            count = prepare(args.paths, args.output, args.key, seed=args.seed, grid_step=args.grid_step)
            print(count, 'distinct proposals. Keep the key separate during review.')
        else:
            print(json.dumps(score(args.key, args.decisions), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
