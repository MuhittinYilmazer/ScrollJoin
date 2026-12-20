"""Exploratory tests at native crossing candidates and shorter anchor intervals."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .compare import sections_at, starts
from .core import arc
from .patches import load_patch
from .ribbon import TraceField, _read
from .station_check import _anchors, _median, _paired, _station_rules, _Villa
from .stations import vertex_stations


def _gaps(stations):
    if not stations:
        return dict(gaps=0)
    x = np.concatenate(stations)
    return dict(gaps=len(x), median=_median(x), over32=int((x > 32).sum()),
                at_least128=int((x >= 128).sum()), over200=int((x > 200).sum()))


def _indices(path, lines, keys, gaps):
    with np.load(path, allow_pickle=False) as store:
        first, offsets, local, positions = (store[k] for k in ('first', 'offsets', 'local', 'positions'))
    result = []
    for line, key in zip(lines, keys):
        j = int(key - first)
        if not 0 <= j < len(offsets)-1:
            raise ValueError('Missing track record')
        part = slice(offsets[j], offsets[j+1])
        idx = local[part]
        s = arc(line)
        if (idx < 0).any() or not np.array_equal(s[idx], positions[part]):
            raise ValueError('Crossings do not match the measured track')
        ids = np.unique(idx)
        result.append(ids)
        if len(ids) > 1:
            delta = np.diff(s[ids])
            gaps['all'].append(delta)
            if s[-1] >= 200:
                gaps['tracks_ge200'].append(delta)
    return result


def _bracket(p, truth, ids, rules, villa):
    # Discard both unbracketed tails. Score only interior non-anchor vertices.
    ids = np.unique(ids)
    if len(ids) < 2:
        return None
    keep = np.zeros(len(truth), bool)
    keep[ids[0]:ids[-1]] = True
    keep[ids] = False
    if not keep.any():
        return None
    results = {}
    names = ['raw', 'sliding29', 'block8_projected', 'projected']
    if 'whole_projected' in rules:
        names.append('whole_projected')
    for name in names:
        s = rules[name][:len(truth)]
        pred = np.interp(s, s[ids], truth[ids])
        if villa is not None:
            cut = slice(ids[0], ids[-1]+1)
            villa.check_u(s[cut], truth[cut], ids-ids[0], pred[cut])
        results[name] = pred[keep] - truth[keep]
    # Independent shortcut: project each point on its own anchor-to-anchor chord.
    a = np.searchsorted(ids, np.flatnonzero(keep))
    lo, hi = ids[a-1], ids[a]
    chord = p[hi] - p[lo]
    norm2 = (chord*chord).sum(1)
    dot = ((p[:len(truth)][keep]-p[lo])*chord).sum(1)
    u = np.divide(dot, norm2, out=np.full_like(dot, .5), where=norm2 > 0).clip(0, 1)
    results['anchor_chord'] = truth[lo] + u*(truth[hi]-truth[lo]) - truth[keep]
    return {k: (np.abs(e).max(), np.sqrt(np.mean(e*e))) for k, e in results.items()}


def _analyze(slab, sections, indices, scores, gaps, source_rows, villa):
    sections = [s for s in sections if len(s.seeds)]
    if not sections:
        return 0
    lines = slab[2][1]
    _, _, _, _, _, long, starts_on_line = starts(TraceField(slab), lines, sections)
    first = windows = 0
    for section in sections:
        for j, seed in enumerate(section.seeds, first):
            if not long[j]:
                continue
            row, start, sign = starts_on_line[j]
            p = lines[row][start::sign].astype(float)
            truth = _anchors(section, seed, p)
            if truth is None:
                continue
            windows += 1
            rules = _station_rules(p)
            source_rows.add((slab[2][0], int(row)))
            full = vertex_stations(lines[row])[start::sign]
            rules['whole_projected'] = sign * (full - full[0])
            idx = (indices[row] - start)*sign
            idx = np.sort(idx[(0 <= idx) & (idx < len(truth))])
            if len(idx) > 1:
                gaps['windows'].append(np.diff(rules['raw'][idx]))
            # Only the native candidates are actual track crossing positions.
            designs = {'native': idx}
            for width in (8, 16, 32, 64, 128):
                targets = np.arange(width, 1024, width)
                split = np.abs(truth[:, None] - targets).argmin(0)
                designs[str(width)] = np.r_[0, split, len(truth)-1]
            for name, ids in designs.items():
                result = _bracket(p, truth, ids, rules, villa)
                if result:
                    scores[name].append(result)
        first += len(section.seeds)
    return windows


def evaluate(folder, crossings, patch_dirs=(), *, check_villa=False):
    files = sorted(p for p in Path(folder).glob('*.npz') if not p.name.startswith('lines-'))
    scans = {p.stem.rsplit('-', 1)[0] for p in files}
    if len(scans) != 1:
        raise ValueError('Use one scan')
    patches = [load_patch(p) for p in sorted(patch_dirs)]
    villa = _Villa() if check_villa else None
    scores, gaps, seen = defaultdict(list), defaultdict(list), set()
    windows = tracks = 0
    source_rows = set()
    for path in files:
        slab = _read(path)
        if seen.intersection(s[0] for s in slab):
            raise ValueError('Overlapping slabs')
        seen.update(s[0] for s in slab)
        z, lines, keys = slab[2]
        tracks += len(keys)
        indices = _indices(Path(crossings)/f'index-{z}.npz', lines, keys, gaps)
        windows += _analyze(slab, sections_at(path, patches, z), indices, scores, gaps, source_rows, villa)
    report = dict(scan=scans.pop(), centers=len(files), tracks=tracks, windows=windows,
                  distinct_window_tracks=len(source_rows),
                  gaps={k: _gaps(v) for k, v in gaps.items()})
    for design, rows in scores.items():
        result = dict(n=len(rows))
        for key in rows[0]:
            worst, rms = np.array([r[key] for r in rows]).T
            result[key] = dict(median_max=_median(worst), median_rms=_median(rms),
                               over1=int((worst > 1).sum()), over6=int((worst > 6).sum()))
        if design == 'native':
            projected = np.array([r['projected'][0] for r in rows])
            for key in ('raw', 'anchor_chord', 'block8_projected'):
                other = np.array([r[key][0] for r in rows])
                result['projected_minus_'+key] = _paired(projected, other)
        report[design] = result
    if villa is not None:
        report['villa_parity'] = dict(uv_queries=villa.n, max_abs_difference=villa.worst)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('crossings', type=Path)
    ref = parser.add_mutually_exclusive_group(required=True)
    ref.add_argument('--patches', type=Path, nargs='+')
    ref.add_argument('--native-lines', action='store_true')
    parser.add_argument('--villa', action='store_true')
    args = parser.parse_args()
    report = evaluate(args.folder, args.crossings, args.patches or [], check_villa=args.villa)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
