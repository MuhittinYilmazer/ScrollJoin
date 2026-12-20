"""Audit artificial-cut labels against observed wings on verified mesh slices.

This deliberately enriched stress test is not an estimate of sheet-jump rates.
No coordinates, track keys or individual decisions are written.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from scrolljoin.benchmark import add
from scrolljoin.core import arc, screen
from scrolljoin.patches import intersect, load_patch
from scrolljoin.reference import Reference
from scrolljoin.source import unpack_slab


LEVELS = ('within_4', 'within_3', 'within_3_other_ge_4', 'within_3_other_ge_6')


@dataclass
class Windows:
    row: np.ndarray
    pos: np.ndarray
    distant: np.ndarray
    grade: np.ndarray


def _wing(points, tip, sign, distance, owner, address):
    """Project nine measured samples to one short arc, allowing one voxel of backtracking."""
    wing = tip[:, None] + sign * np.arange(9)
    pos = address[wing]
    end = pos[:, -1] - pos[:, 0]
    straight = np.linalg.norm(points[wing[:, -1]] - points[tip], axis=1)
    valid = ((owner[wing] == owner[tip, None]).all(axis=1)
             & (np.diff(pos, axis=1) * np.sign(end[:, None]) >= -1.).all(axis=1)
             & (abs(end) >= .75 * straight) & (abs(end) <= 1.35 * straight))
    return np.where(valid, distance[wing].max(axis=1), np.inf), end


def _other(ref, points, address, nearest):
    """Distance to a different path or a pass at least 128 voxels away along this path."""
    out = np.full(len(points), np.inf)
    for start in range(0, len(points), 4096):
        hits = ref.tree.query_ball_point(points[start:start+4096], 7.)
        vertex = np.concatenate(hits).astype(int)
        point = start + np.repeat(np.arange(len(hits)), list(map(len, hits)))
        own = nearest[point]
        other = ((ref.owner[vertex] != ref.owner[own])
                 | (abs(address[vertex] - address[own]) >= 128.))
        i, j = point[other], vertex[other]
        np.minimum.at(out, i, np.linalg.norm(points[i] - ref.tree.data[j], axis=1))
    return out


def windows(lines, ref):
    """Consider every pair of nine-sample wings with 17 unscored samples between."""
    empty = Windows(np.empty(0, int), np.empty(0, int), np.empty(0, bool), np.empty(0, int))
    if not ref.paths or not lines:
        return empty
    starts = np.cumsum([0] + list(map(len, lines)))
    points = np.concatenate(lines)
    arcs = [arc(path) for path in ref.paths]
    address = np.concatenate(arcs)
    lengths = np.array([s[-1] for s in arcs])
    distance, nearest = ref.tree.query(points, distance_upper_bound=4.)
    # An infinite distance disqualifies that wing. Redirect only the sentinel index.
    nearest[np.isinf(distance)] = 0
    owner = ref.owner[nearest]
    pos = address[nearest]
    i = np.flatnonzero(np.isfinite(distance))
    row = np.searchsorted(starts[1:], i, side='right')
    valid = (starts[row]+8 <= i) & (starts[row+1] > i+26)
    i, row = i[valid], row[valid]
    j = i+18
    valid = (owner[i] == owner[j]) & np.isfinite(distance[j])
    i, j, row = i[valid], j[valid], row[valid]
    a, left = _wing(points, i, -1, distance, owner, pos)
    b, right = _wing(points, j, 1, distance, owner, pos)
    worst = np.maximum(a, b)
    delta = pos[j] - pos[i]
    # Count separation around either end conservatively, even for open curves.
    far = np.minimum(abs(delta), lengths[owner[i]]-abs(delta)) >= 256.
    local = ((abs(delta) <= 1.5*np.linalg.norm(points[i]-points[j], axis=1)+4.)
             & (left*delta < 0) & (right*delta > 0))
    keep = (far | local) & np.isfinite(worst)
    if not keep.any():
        return empty
    i, row, worst, far = (v[keep] for v in (i, row, worst, far))
    wings = i[:, None] + np.r_[np.arange(-8, 1), np.arange(18, 27)]
    unique, reverse = np.unique(wings.ravel(), return_inverse=True)
    other = _other(ref, points[unique], address, nearest[unique])
    alt = other[reverse].reshape(-1, 18).min(axis=1)
    grade = ((worst <= 3).astype(int) + ((worst <= 3) & (alt >= 4)).astype(int)
             + ((worst <= 3) & (alt >= 6)).astype(int))
    return Windows(row, i-starts[row], far, grade)


def choose(plane, win, rng):
    """Deliberately prioritize discrepancies, then stricter evidence, then random ties."""
    _, lines, keys = plane
    size = np.array(list(map(len, lines)), dtype=int)[win.row]
    keep = (win.pos >= 19) & (size >= win.pos+38)
    rank = np.lexsort((rng.random(len(keep)), -win.grade, -win.distant.astype(int),
                       keys[win.row]))
    rank = rank[keep[rank]]
    selected = rank[np.unique(win.row[rank], return_index=True)[1]]
    return {win.row[h]: h for h in selected}


def _cut(three, win):
    z, lines, _ = three[1]
    rng = np.random.default_rng(z+7351)
    choices = choose(three[1], win, rng)
    fragments = []
    for row, line in enumerate(lines):
        if row not in choices:
            fragments.append((line, None, None))
            continue
        h = choices[row]
        i = win.pos[h]
        fragments.extend([(line[:i+1], 1, h), (line[i+18:], 0, h)])
    rng.shuffle(fragments)
    tracks = [line for line, _, _ in fragments]
    labels = {(i, side): h for i, (_, side, h) in enumerate(fragments) if side is not None}
    # For each selected interval, record exact, at least one vote, both votes,
    # and whether any cut tip received a wrong mate with both votes.
    stats = {h: np.zeros(4, bool) for h in choices.values()}
    if choices:
        center = (z, tracks, np.arange(len(tracks)))
        for p, votes in screen((three[0], center, three[2])):
            a, b = (labels.get((e.row, e.side)) for e in (p.a, p.b))
            if a == b and a is not None:
                stats[a][:3] = (True, any(votes), all(votes))
            elif a != b and all(votes):
                for h in (a, b):
                    if h is not None:
                        stats[h][3] = True
    return stats


def _counts(win, result):
    report = {}
    for grade, name in enumerate(LEVELS):
        good = win.grade >= grade
        tracks = dict(measurable=len(np.unique(win.row[good])),
                      distant=len(np.unique(win.row[good & win.distant])))
        row = {'tracks': tracks}
        for label, distant in [('local', False), ('distant', True)]:
            selected = [flags for h, flags in result.items()
                        if good[h] and win.distant[h] == distant]
            counts = dict(cuts=len(selected))
            for i, metric in enumerate(('exact', 'one_or_more', 'both', 'wrong_both')):
                counts[metric] = sum(int(flags[i]) for flags in selected)
            row[label] = counts
        report[name] = row
    return report


def _load(path):
    with np.load(path, allow_pickle=False) as data:
        return unpack_slab(data)


_PATCHES = []


def _init(directories):
    _PATCHES[:] = [load_patch(d) for d in directories]


def _process(path):
    slab = _load(path)
    reports = []
    for i, (z, lines, _) in enumerate(slab):
        ref = Reference([p for patch in _PATCHES for p in intersect(patch, z)])
        win = windows(lines, ref)
        result = _cut(slab[i-1:i+2], win) if 0 < i < 4 else {}
        reports.append(_counts(win, result))
    total = add(reports)
    for name in LEVELS:
        total[name]['tracks']['slabs_with_distant'] = int(total[name]['tracks']['distant'] > 0)
        total[name]['distant']['slabs_with_cuts'] = int(total[name]['distant']['cuts'] > 0)
    return total


def evaluate(files, directories, workers=1):
    if not files or not directories or workers < 1:
        raise ValueError('Supply slabs, reference patches and a positive worker count')
    if len({p.stem.rsplit('-', 1)[0] for p in files}) != 1:
        raise ValueError('Use one volume')
    seen = set()
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            z = data['z'].astype(int)
        if len(z) != 5 or not np.all(np.diff(z) == 8) or seen.intersection(z):
            raise ValueError('Use non-overlapping slabs with eight-voxel spacing')
        seen.update(z)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(sorted(directories),)) as pool:
        total = add(list(pool.map(_process, sorted(files))))
    return dict(slabs=len(files), planes=len(seen), cut_planes=3*len(files), total=total)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('caches', type=Path, nargs='+')
    parser.add_argument('--patches', type=Path, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    paths = [p for cache in args.caches for p in cache.glob('*.npz')]
    report = evaluate(paths, args.patches, args.workers)
    with args.output.open('x', encoding='utf-8') as out:
        out.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
