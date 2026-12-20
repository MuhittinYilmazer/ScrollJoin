"""Stress test with paired local and distant continuations of a verified mesh slice.

This is a forced two-piece test. Neither endpoint sampling nor prevalence is
representative of the natural candidate queue. Distances are in input voxels.
"""
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.spatial import cKDTree

from .benchmark import add
from .core import arc, Plane, candidates
from .patches import load_patch, intersect
from .source import unpack_slab


def trials(line, gap=36, stride=128):
    """At fixed arc-length intervals, hide a run and look for a nearby far-along decoy."""
    if gap % 2 or gap <= 0 or stride <= 0:
        raise ValueError('Use positive stride and positive even gap')
    s = arc(line)
    if s[-1] < 320:
        return
    q = np.arange(0, s[-1], 2.)
    sample = np.stack([np.interp(q, s, x) for x in line.T], axis=1)
    kd = cKDTree(sample)
    length = 24
    for i in range(32, len(q) - gap//2 - 32, stride):
        j = i + gap//2
        left = sample[i-length+1:i+1]
        target = sample[j:j+length]
        tangent = sample[j+3] - sample[j-3]
        tangent /= max(1e-10, np.linalg.norm(tangent))
        choices = []
        for k in kd.query_ball_point(sample[j], 16.):
            # Count separation around either end conservatively even for open paths.
            if min(abs(k-j), len(q)-abs(k-j)) < 128 or not 28 <= k < len(q)-28:
                continue
            d = np.linalg.norm(sample[k]-sample[j])
            if d < 4:
                continue
            v = sample[k+3] - sample[k-3]
            alignment = tangent @ v / max(1e-10, np.linalg.norm(v))
            if abs(alignment) < .90:
                continue
            choices.append((d, k, 1 if alignment > 0 else -1))
        if choices:
            _, k, direction = min(choices)
            decoy = sample[k+direction*np.arange(length)]
            yield left, target, decoy


def bridge_residual(p, near, evidence):
    """Deviation at both tips from the mean of their nearest samples on the two witnesses."""
    tips = np.stack([p.a.point, p.b.point])
    projected = []
    for plane, w in zip(near, evidence):
        lo, hi = sorted((w.start, w.end))
        line = plane.lines[w.row][lo:hi+1]
        distances = np.linalg.norm(line[:, None] - tips, axis=-1)
        projected.append(line[np.argmin(distances, axis=0)])
    return float(np.linalg.norm(np.mean(projected, axis=0) - tips, axis=1).max())


def budget_check(offers, seed):
    """Match the guarded list size within this section. No fill from other sections."""
    rng = np.random.default_rng(seed)
    offers = [offers[i] for i in rng.permutation(len(offers))]
    n = sum(entry['guarded'] for entry in offers)
    out = {'budget': n}
    for metric in ('geometry', 'old_max', 'old_mean', 'midpoint'):
        # Rank by geometry only or, for the other controls, by one summary of v0.1 support.
        ranked = sorted(offers, key=lambda v: v[metric])
        chosen = ranked[:n]
        out[metric] = dict(local=sum(int(row['local']) for row in chosen),
                           distant=sum(int(not row['local']) for row in chosen))
        assert all(np.isfinite(x[metric]) for x in chosen)
    return out


def compare(three, paths):
    """Both tests show only one alternative, using actual machine traces on either side."""
    near = [Plane(plane[1]) for plane in (three[0], three[2])]
    offers = []
    tally = {'paired': 0, 'ambiguous_geometry': 0}
    for kind in ('local', 'distant'):
        tally[kind] = dict(geometry=0, old_both=0, new_both=0, old_either=0, new_either=0,
                           hard_old_both=0, hard_new_both=0)
    for line in paths:
        for a, b, c in trials(line):
            tally['paired'] += 1
            # paired comparisons when BOTH clips pass the same geometry test
            decisions = [candidates([a, other]) for other in (b, c)]
            hard = all(decisions)
            tally['ambiguous_geometry'] += int(hard)
            for kind, proposals in zip(('local', 'distant'), decisions):
                if not proposals:
                    continue
                result = tally[kind]
                result['geometry'] += 1
                entry = dict(local=kind=='local', geometry=float(proposals[0].cost),
                             old_max=np.inf, old_mean=np.inf, midpoint=np.inf, guarded=False)
                for version, old in [('old', True), ('new', False)]:
                    votes = [plane.witness(proposals[0], legacy=old) for plane in near]
                    if all(votes):
                        if old:
                            entry.update(old_max=max(w.error for w in votes),
                                         old_mean=sum(w.error for w in votes)/2,
                                         midpoint=bridge_residual(proposals[0], near, votes))
                        else:
                            entry['guarded'] = True
                    result[version+'_both'] += int(all(votes))
                    result[version+'_either'] += int(any(votes))
                    result['hard_'+version+'_both'] += int(hard and all(votes))
                offers.append(entry)
    tally['equal_slots'] = budget_check(offers, 1000+int(three[1][0]))
    return tally


def run(files, directories):
    patches = [load_patch(d) for d in directories]
    rows = []
    seen = set()
    for file in sorted(files):
        with np.load(file, allow_pickle=False) as data:
            slab = unpack_slab(data)
        z = slab[2][0]
        if z in seen:
            raise ValueError('Duplicate center')
        seen.add(z)
        lines = [line for patch in patches for line in intersect(patch, z)]
        result = compare(slab[1:4], lines)
        rows.append(result)
        print('Centers', len(rows), 'paired challenges', result['paired'], flush=True)
    if not rows or not patches:
        raise ValueError('Select input slabs and verified patches from the same volume')
    return add(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--patches', nargs='+', type=Path, required=True)
    parser.add_argument('-o', '--output', type=Path, default=Path('challenge.json'))
    args = parser.parse_args()
    res = run(list(args.cache.glob('*.npz')), args.patches)
    args.output.write_text(json.dumps(res, indent=2)+'\n')
