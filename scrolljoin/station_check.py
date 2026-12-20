"""Two tests on supplied XY tracks alone, with optional upstream Villa parity."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

from .compare import sections_at, starts
from .core import arc
from .lengths import _matched, _score
from .patches import load_patch
from .progress import smooth_track
from .raw_track import chord_length
from .ribbon import TraceField, _read
from .stations import vertex_stations


def _station_rules(p):
    rules = {name: vertex_stations(p, method=name)
             for name in ('raw', 'sliding29', 'guide', 'projected')}
    rules['block8'] = chord_length(p, rules['raw'])
    # Conventional corner-count rule for a regular 8-connected digital arc.
    step = np.abs(np.diff(p, axis=0))
    scale = step.max()
    if np.all((step == 0) | (step == scale)):
        diagonal = (step > 0).all(1)
        ds = np.where(diagonal, 1.406, .980)
        turn = diagonal[:-1] != diagonal[1:]
        ds[:-1] -= .0455 * turn
        ds[1:] -= .0455 * turn
        rules['corner_count'] = np.r_[0., np.cumsum(ds * scale)]
    else:
        raise ValueError('The corner-count control requires grid walks')
    # A strong geometric control: project each step along its 8-edge chord.
    delta = np.diff(p, axis=0)
    knots = np.r_[np.arange(0, len(delta), 8), len(delta)]
    axis = np.diff(p[knots], axis=0)
    axis /= np.maximum(1e-12, np.linalg.norm(axis, axis=1, keepdims=True))
    ds = (delta * np.repeat(axis, np.diff(knots), axis=0)).sum(1)
    ds = np.where(ds > 0, ds, np.diff(rules['raw']))
    rules['block8_projected'] = np.r_[0., np.cumsum(ds)]
    return rules


def _project(section, line):
    """Best projection onto the adjacent unit chords of each nearest sample."""
    d, idx = section.tree.query(line)
    start = section.tree.data[idx]
    address = section.address
    station = address[idx].copy()
    for side in (-1, 1):
        neighbor = np.clip(idx + side, 0, len(address)-1)
        adjacent = (address[neighbor] - address[idx]) == side
        chord = section.tree.data[neighbor] - start
        size2 = (chord * chord).sum(1)
        t = np.clip(((line - start) * chord).sum(1) / np.maximum(size2, 1e-12), 0., 1.)
        error = np.linalg.norm(line - start - t[:, None] * chord, axis=1)
        better = adjacent & (error < d)
        station[better] = (address[idx] + side * t)[better]
        d[better] = error[better]
    return d, station


def _anchors(section, seed, line):
    d, s = _project(section, line)
    jumps = np.diff(s, prepend=s[0])
    bad = np.flatnonzero((d > 6) | (jumps < -1) | (jumps > 6))
    if len(bad):
        s = s[:bad[0]]
    if len(s) < 3:
        return None
    s -= section.address[seed]
    k = np.argmin(np.abs(s - 1024))
    if k < 2 or np.linalg.norm(line[k] - section.tree.data[seed + 1024]) > 6:
        return None
    return s[:k+1]


class _Villa:
    """Pass actual arrays to the two upstream methods, without a full DBM."""
    def __init__(self):
        spec = importlib.util.find_spec('grow_track_graph')
        digest = '119b2c4fcc9eb0533a22f1d9c4983ceadd2762cf9fb8a197668104630460f750'
        if spec is None or hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest() != digest:
            raise ValueError('Add the pinned villa/spiral-fitting directory to PYTHONPATH')
        from grow_track_graph import PackedTracks, TrackUV
        self.tracks = PackedTracks.__new__(PackedTracks)
        self.tracks.track_count = 1
        self.track_uv = TrackUV
        self.n, self.worst = 0, 0.

    def check_length(self, p, raw):
        store = self.tracks
        store.offsets = np.array([0, len(p)])
        store.coordinates = np.column_stack([np.zeros(len(p)), p])
        store.cumulative_length.cache_clear()
        np.testing.assert_array_equal(store.cumulative_length(0), raw)

    def check_u(self, s, true, anchors, predicted):
        obj = self.track_uv(0, [(s[j], true[j], 0.) for j in anchors])
        actual = np.array([obj.uv_at(x)[0] for x in s])
        delta = float(np.max(np.abs(predicted - actual)))
        if not delta <= 1e-8:
            raise AssertionError('Disagreement with upstream TrackUV')
        self.n += len(actual)
        self.worst = max(self.worst, delta)


def _interpolate(truth, rules, villa=None):
    """Assign U only at known anchors. Test the remaining original vertices."""
    anchors = np.argmin(abs(truth[:, None] - np.arange(128, 1024, 128)), axis=0)
    bounds = np.array([0, len(truth)-1])
    split = np.unique(np.r_[bounds, anchors])
    result = {}
    for name, s in rules.items():
        s = s[:len(truth)]
        errors = []
        for ids in (bounds, split):
            pred = np.interp(s, s[ids], truth[ids])
            if villa is not None:
                villa.check_u(s, truth, ids, pred)
            errors.append(float(np.max(abs(pred - truth))))
        result[name] = [*errors, float(s[-1] - truth[-1] + truth[0])]
    return result


def _sample(p, s, offsets):
    return np.column_stack([np.interp(offsets, s, col) for col in p.T])


def _paths(p, rules, length):
    """Fix start eligibility across all controls, using block8 if too short."""
    offsets = np.arange(0, length+1, 4)
    s8 = rules['block8']
    base = _sample(p, s8, offsets)
    out = {}
    for key, s in {**rules, 'constant': s8/1.003}.items():
        out[key] = (_sample(p, s, offsets), False) if s[-1] >= length else (base, True)
    grid = np.arange(0, length+65, 4)
    grid = grid[grid <= s8[-1]]
    raw = _sample(p, s8, grid)
    padded = np.pad(raw, ((32, 32), (0, 0)), mode='reflect', reflect_type='odd')
    guide = gaussian_filter1d(padded, 5, axis=0)[32:-32]
    out['positions_only'] = (guide[:len(offsets)], False)
    g = arc(guide)
    out['distance_only'] = ((_sample(p, s8, np.interp(offsets, g, grid)), False)
                            if g[-1] >= length else (base, True))
    sg = savgol_filter(padded, 55, 2, axis=0)[32:-32]
    sg[0], sg[-1] = raw[0], raw[-1]
    u = arc(sg)
    out['sg55'] = (_sample(sg, u, offsets), False) if u[-1] >= length else (base, True)
    smooth, ok = smooth_track(p, 0, 1, length, return_mask=True)
    out['smooth_track'] = (smooth, not ok)
    return out


def _score_paths(section, rows, length):
    seeds = np.array([seed for seed, paths in rows])
    target = section.tree.data[seeds[:, None] + np.arange(0, length+1, 4)]
    result = {}
    for key in rows[0][1]:
        paths, fallback = zip(*(paths[key] for seed, paths in rows))
        paths = np.stack(paths)
        passed, hit, signed = _score([(section, seeds)], paths, target)
        error = np.linalg.norm(paths[:, -1] - target[:, -1], axis=1)
        result[key] = np.column_stack([error, passed, hit, signed, fallback])
    return result


def _analyze(slab, sections, villa):
    sections = [s for s in sections if len(s.seeds)]
    groups = defaultdict(list)
    if not sections:
        return 0, 0, groups
    lines = slab[2][1]
    _, _, _, valid, _, long, ids = starts(TraceField(slab), lines, sections)
    first = 0
    for section in sections:
        matched = set(_matched(section))
        batch = defaultdict(list)
        for j, seed in enumerate(section.seeds, first):
            if not long[j]:
                continue
            row, start, sign = ids[j]
            p = lines[row][start::sign].astype(float)
            rules = _station_rules(p)
            truth = _anchors(section, seed, p)
            if truth is not None:
                if villa is not None:
                    villa.check_length(p, rules['raw'])
                uv = _interpolate(truth, rules, villa)
                groups['interpolation'].append({k: np.array([a]) for k, a in uv.items()})
            paths = _paths(p, rules, 1024)
            batch['all_1024'].append((seed, paths))
            if seed in matched and rules['block8'][-1] >= 2048:
                batch['matched_1024'].append((seed, paths))
                for length in (512, 2048):
                    batch[f'matched_{length}'].append((seed, _paths(p, rules, length)))
        first += len(section.seeds)
        for key, rows in batch.items():
            groups[key].append(_score_paths(section, rows, int(key.split('_')[-1])))
    return len(valid), int(valid.sum()), groups


def _median(x):
    finite = np.asarray(x)[np.isfinite(x)]
    return round(float(np.median(finite)), 6) if len(finite) else None


def _paired(a, b):
    delta = a-b
    return dict(median_difference=round(float(np.median(a)-np.median(b)), 6),
                lower=int((delta < -1e-8).sum()), higher=int((delta > 1e-8).sum()))


def _summary(groups, *, compact=False):
    out = {}
    for key in ('interpolation', 'all_1024', 'matched_512', 'matched_1024', 'matched_2048'):
        rows = groups.get(key, [])
        if not rows:
            out[key] = dict(n=0)
            continue
        arrays = {k: np.vstack([r[k] for r in rows]) for k in rows[0]}
        n = len(arrays['raw'])
        result = dict(n=n)
        out[key] = result
        if key == 'interpolation':
            for name, data in arrays.items():
                if compact and name not in ('raw', 'sliding29', 'projected'):
                    continue
                worst, split, bias = data.T
                result[name] = dict(median_max=_median(worst), split_median_max=_median(split))
                if not compact:
                    result[name].update(p90_max=round(float(np.percentile(worst, 90)), 6),
                                        median_length_bias=_median(bias),
                                        over6=int((worst > 6).sum()))
            if not compact:
                for a, b in [('sliding29', 'raw'), ('projected', 'raw'), ('projected', 'guide'),
                             ('projected', 'sliding29'), ('projected', 'block8_projected')]:
                    result[a+'_minus_'+b] = _paired(arrays[a][:, 0], arrays[b][:, 0])
        else:
            for name, data in arrays.items():
                if compact and name not in ('smooth_track', 'sliding29'):
                    continue
                error, arc6, strict, signed, fallback = data.T
                result[name] = dict(median_endpoint=_median(error), strict=int(strict.sum()))
                if not compact:
                    result[name].update(arc6=int(arc6.sum()), signed=_median(signed),
                                        fallback=int(fallback.sum()))
            a, b = arrays['smooth_track'], arrays['sliding29']
            if not compact:
                pair = _paired(a[:, 0], b[:, 0])
                pair.update(strict_gained=int((a[:, 2] > b[:, 2]).sum()),
                            strict_lost=int((a[:, 2] < b[:, 2]).sum()))
                result['smooth_track_minus_sliding29'] = pair
        if compact and key.startswith('matched_'):
            del out[key]
    return out


def evaluate(folders, patch_dirs=(), *, check_villa=False):
    paths = []
    for folder in folders:
        files = sorted(p for p in Path(folder).glob('*.npz') if not p.name.startswith('lines-'))
        if not files:
            raise ValueError('Empty slab directory')
        paths.extend(files)
    names = {p.stem.rsplit('-', 1)[0] for p in paths}
    if len(names) != 1:
        raise ValueError('Use a single scan')
    patches = [load_patch(p) for p in sorted(patch_dirs)]
    seen, depths = set(), {}
    totals = defaultdict(list)
    villa = _Villa() if check_villa else None
    for path in paths:
        slab = _read(path)
        z = [s[0] for s in slab]
        if seen.intersection(z) or not np.all(np.diff(z) == 8):
            raise ValueError('Require distinct five-plane slabs at eight-voxel spacing')
        seen.update(z)
        sections = sections_at(path, patches, z[2])
        requested, valid, groups = _analyze(slab, sections, villa)
        for key, rows in groups.items():
            totals[key].extend(rows)
        counts = _summary(groups, compact=True)
        depths[str(z[2])] = dict(requested=requested, valid=valid,
                                 interpolation=counts['interpolation'], all_1024=counts['all_1024'])
    result = dict(scan=names.pop(), centers=len(depths),
                  requested=sum(r['requested'] for r in depths.values()),
                  valid=sum(r['valid'] for r in depths.values()), **_summary(totals))
    if villa is not None:
        result['villa_parity'] = dict(uv_queries=villa.n, max_abs_difference=villa.worst)
    result['by_depth'] = depths
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    ref = parser.add_mutually_exclusive_group(required=True)
    ref.add_argument('--patches', type=Path, nargs='+')
    ref.add_argument('--native-lines', action='store_true')
    parser.add_argument('--villa', action='store_true',
                        help='Check the pinned grow_track_graph.py on PYTHONPATH')
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    report = evaluate(args.folders, args.patches or [], check_villa=args.villa)
    with args.output.open('x', encoding='utf8') as out:
        out.write(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
