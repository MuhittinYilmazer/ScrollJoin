"""Separate geometry, review order and failure type at actual track ends."""
import argparse
import json
from pathlib import Path

import numpy as np

from .consensus import propose
from .natural import OFFSETS, _native_lines, _outcomes, _rank, collect, load_patches
from .ribbon import LENGTH, STEP, TraceField, _read, review_gate


# Match distances to the finer of the two study grids.
NATIVE_UM = 9.362
RANKS = ('reverse', 'learned', 'gate_first', 'gate_reverse', 'support_first',
         'agreement_first', 'consensus')


def _diagnose(path, starts, scale=1.):
    """Measure forward distance, progress drift, endpoint and return coverage.

    At scale < 1, interpolate 257 samples of the same proposal through a
    shorter prefix. Use the original reference line at those exact addresses.
    """
    grid = OFFSETS * scale
    if scale != 1.:
        left = np.floor(grid / STEP).astype(int)
        frac = ((grid - OFFSETS[left]) / STEP)[None, :, None]
        path = path[:, left] * (1. - frac) + path[:, left + 1] * frac

    target = starts.target if scale == 1. else np.empty_like(starts.target)
    distance = np.zeros(len(path))
    drift = np.zeros(len(path))
    for i, p in enumerate(path):
        ref = starts.references[starts.reference_id[i]]
        start = ref.address[starts.reference_index[i]]
        address = start + starts.reference_sign[i] * grid
        d, idx = ref.tree.query(p)
        distance[i] = d.max()
        drift[i] = np.abs(ref.address[idx] - address).max()
        if scale != 1.:
            target[i] = np.column_stack([np.interp(address, ref.address, v)
                                         for v in ref.points.T])

    endpoint = np.linalg.norm(path[:, -1] - target[:, -1], axis=1)
    reverse = np.full(target.shape[:2], np.inf)
    for shift in range(-32 // STEP, 32 // STEP + 1):
        i = slice(max(0, shift), min(len(grid), len(grid) + shift))
        j = slice(max(0, -shift), min(len(grid), len(grid) - shift))
        d = np.linalg.norm(path[:, j] - target[:, i], axis=2)
        reverse[:, i] = np.minimum(reverse[:, i], d)
    # Convert to common units so the same numeric cutoffs apply.
    return np.stack((drift, distance, endpoint, reverse.max(axis=1))) / scale


def _failure(errors, radius=6.):
    """One code per row. A zero indicates a strict match."""
    drift, distance, endpoint, coverage = errors
    return np.select([drift > 32., distance > radius, endpoint > radius,
                      coverage > radius], [1, 2, 3, 4], default=0)


def _rankings(proposals, slots):
    q = proposals.learned
    gate = review_gate(proposals.reverse, proposals.weakest)
    valid = np.ones_like(gate)

    def top(values):
        return _rank(valid, values, slots, higher_first=True)

    def first(mask):
        return top(q + ((q > 0.) & mask))

    # Promote gate passes while preserving increasing reverse order per group.
    order = np.lexsort((proposals.reverse, ~gate))
    first_gate = np.zeros_like(gate)
    first_gate[order[:slots]] = True
    return dict(reverse=top(-proposals.reverse), learned=top(q),
                gate_first=first(gate), gate_reverse=first_gate,
                support_first=first(proposals.weakest > .5),
                agreement_first=first(proposals.separation <= 6.),
                consensus=top(proposals.priority), flow_gate=gate)


def _batch(slab, starts, scale):
    """Predict and select using chords and traces before accessing outcomes."""
    field = TraceField(slab)
    z = field.z
    original, reverse, weakest = field.grow(starts.tail, starts.tip, mode='ribbon')
    same = review_gate(reverse, weakest)
    proposals = propose(field, starts.tail, starts.tip)
    picks = _rankings(proposals, int(same.sum()))
    rows = dict(z=np.full(len(same), z), same=same, **picks, q=proposals.learned,
                support=proposals.weakest, separation=proposals.separation)
    for name, path in (('original', original), ('flow', proposals.path)):
        official = _outcomes(path, starts)['strict']
        errors = _diagnose(path, starts)
        code = _failure(errors)
        if not np.array_equal(code == 0, official):
            raise RuntimeError('Component checks differ from 0.4 strict outcome')
        rows[name] = official
        rows[name + '_fail'] = code
        rows[name + '_end'] = errors[2]
        for radius in (5, 7):
            rows[name + str(radius)] = _failure(errors, radius) == 0
        if scale is not None:
            normalized = errors if scale == 1. else _diagnose(path, starts, scale)
            rows[name + '_physical'] = _failure(normalized) == 0
    rows['corrected_ribbon'] = _outcomes(proposals.ribbon, starts)['strict']
    rows['patch'] = np.array([starts.references[i].patch for i in starts.reference_id])
    rows['tip'] = starts.tip
    rows['tail'] = starts.tail
    rows['ref'] = starts.reference_id
    rows['address'] = np.array([starts.references[i].address[j] for i, j in
                                zip(starts.reference_id, starts.reference_index)])
    rows['direction'] = starts.reference_sign
    return rows


def _count(mask):
    return int(mask.sum())


def _paired(r, mask):
    a, b = r['original'], r['flow']
    return dict(n=_count(mask), original=_count(mask & a), flow=_count(mask & b),
                corrected_ribbon=_count(mask & r['corrected_ribbon']),
                gained=_count(mask & ~a & b), lost=_count(mask & a & ~b))


def _flow_stats(r, mask):
    f = r['flow']
    return dict(n=_count(mask), hits=_count(mask & f),
                original=_count(mask & r['original']),
                weak=_count(mask & (r['support'] <= .5)),
                disagree=_count(mask & (r['separation'] > 6.)),
                both=_count(mask & (r['support'] <= .5) & (r['separation'] > 6.)),
                both_hits=_count(mask & (r['support'] <= .5) & (r['separation'] > 6.) & f),
                end_close_miss=_count(mask & ~f & (r['flow_end'] <= 6.)),
                median_support=round(float(np.median(r['support'][mask])), 4)
                if mask.any() else None)


def _switch(r, source, destination):
    a, b = r[source], r[destination]
    return dict(retained=_flow_stats(r, a & b), dropped=_flow_stats(r, a & ~b),
                added=_flow_stats(r, b & ~a))


def _overlap(r, mask):
    """Count unique observed starts and the union of target intervals.

    Ignore travel direction for the union but never merge different planes
    or different connected reference lines. No interval enters the ranking.
    """
    n = _count(mask)
    if not n:
        return dict(n=0, distinct_tips=0, distinct_chords=0, reference_union=0.)
    tips = np.column_stack((r['z'][mask], r['tip'][mask]))
    chords = np.column_stack((tips, r['tail'][mask]))
    left = r['address'][mask] - LENGTH * (r['direction'][mask] < 0)
    length = 0.
    last = right = None
    for z, ref, start in sorted(zip(r['z'][mask], r['ref'][mask], left)):
        if (z, ref) != last:
            last, right = (z, ref), start
        length += start + LENGTH - max(start, right)
        right = start + LENGTH
    return dict(n=n, distinct_tips=len(np.unique(tips, axis=0)),
                distinct_chords=len(np.unique(chords, axis=0)),
                reference_union=round(float(length), 2))


def _failures(r, model, mask):
    f = r[model + '_fail']
    labels = ('strict', 'drift', 'distance', 'endpoint', 'coverage')
    return {label: _count(mask & (f == k)) for k, label in enumerate(labels)}


def _counts(r, mask, suffix=''):
    a, b = r['original' + suffix], r['flow' + suffix]
    return dict(eligible=_count(mask), slots=_count(mask & r['same']),
                original=_count(mask & a), flow=_count(mask & b),
                original_gate=_count(mask & r['same'] & a),
                **{name: _count(mask & r[name] & b) for name in
                   ('same', 'reverse', 'learned', 'consensus')})


def _depth_comparison(by_depth, before, after):
    delta = np.array([v[after] - v[before] for v in by_depth.values()])
    without = delta.sum() - delta
    return dict(net=int(delta.sum()), wins=_count(delta > 0), ties=_count(delta == 0),
                losses=_count(delta < 0),
                omit_one_range=[int(without.min()), int(without.max())]
                if len(delta) > 1 else None)


def _report(rows, ends, pitch):
    # Keep empty depths, including entirely unmatched caches.
    if rows:
        r = {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}
    else:
        r = {k: np.array([], bool) for k in
             (*RANKS, 'flow_gate', 'z', 'patch', 'same', 'original', 'flow',
              'corrected_ribbon', 'q', 'support', 'separation', 'original_fail',
              'flow_fail', 'flow_end', 'original5', 'original7', 'flow5', 'flow7',
              'original_physical', 'flow_physical')}
    all_ends = np.ones(len(r['z']), bool)
    same = r['same']
    by_depth = {}
    ceiling = 0
    for z in sorted(ends):
        mask = r['z'] == z
        v = _counts(r, mask)
        ceiling += min(v['slots'], v['flow'])
        by_depth[str(z)] = dict(ends=ends[z], **v,
                                swapped=_count(mask & same & ~r['reverse']),
                                dropped_hits=_count(mask & same & ~r['reverse'] & r['flow']),
                                added_hits=_count(mask & ~same & r['reverse'] & r['flow']))
    compare = {}
    for a, b in [('original', 'flow'), ('original_gate', 'same'), ('same', 'reverse'),
                 ('original_gate', 'reverse'), ('learned', 'consensus')]:
        compare[a + '_to_' + b] = _depth_comparison(by_depth, a, b)
    q = r['q']
    confidence = {'zero': q == 0, 'low': (q > 0) & (q < .5),
                  'middle': (q >= .5) & (q < .8), 'high': q >= .8}
    switches = {a + '_to_' + b: _switch(r, a, b)
                for a, b in [('same', 'reverse'), ('same', 'learned'),
                             ('same', 'consensus'), ('learned', 'consensus')]}
    overlap = {k: _overlap(r, v) for k, v in
               [('all', all_ends), ('same', same), ('reverse', r['reverse']),
                ('old_hits', same & r['original']), ('same_hits', same & r['flow']),
                ('reverse_hits', r['reverse'] & r['flow'])]}
    failures = {k: {model: _failures(r, model, mask) for model in ('original', 'flow')}
                for k, mask in [('all', all_ends), ('old_slots', same),
                                ('added_by_reverse', ~same & r['reverse'])]}
    sensitivity = {f'radius_{i}': _counts(r, all_ends, str(i)) for i in (5, 7)}
    if pitch is not None:
        sensitivity['pitch_um'] = pitch
        sensitivity['matched_physical'] = _counts(r, all_ends, '_physical')
    return dict(centers=len(ends), endpoints=sum(ends.values()),
                zero_budget_centers=sum(v['slots'] == 0 for v in by_depth.values()),
                unreviewed_zero_budget=sum(v['eligible'] for v in by_depth.values()
                                           if v['slots'] == 0),
                total=_counts(r, all_ends), paired_all=_paired(r, all_ends),
                paired_old=_paired(r, same), paired_outside=_paired(r, ~same),
                paired_reverse=_paired(r, r['reverse']),
                paired_learned=_paired(r, r['learned']),
                paired_consensus=_paired(r, r['consensus']),
                overlap=overlap,
                fixed_budget={k: _count(r['flow'] & r[k]) for k in RANKS},
                flow_gate=_flow_stats(r, r['flow_gate']), oracle_hits=ceiling,
                switches=switches, failures=failures, changes_by_depth=compare,
                learned_bands={k: _flow_stats(r, v) for k, v in confidence.items()},
                sensitivity=sensitivity,
                by_surface={str(k): _counts(r, r['patch'] == k) for k in np.unique(r['patch'])},
                by_depth=by_depth)


def evaluate(folders, patch_dirs=(), *, native_lines=False, pitch_um=None):
    """Evaluate one scan. Optionally match to the 9.362 µm physical horizon."""
    if not folders or bool(patch_dirs) == bool(native_lines):
        raise ValueError('Choose one reference source: patches or native lines')
    if pitch_um is not None and (not np.isfinite(pitch_um) or pitch_um < NATIVE_UM):
        raise ValueError('Matched physical prefixes need a pitch of at least 9.362 µm')
    scale = NATIVE_UM / pitch_um if pitch_um is not None else None
    batches = [sorted(p for p in Path(folder).glob('*.npz')
                      if not p.name.startswith('lines-')) for folder in folders]
    files = sum(batches, [])
    if not all(batches) or len({p.stem.rsplit('-', 1)[0] for p in files}) != 1:
        raise ValueError('Supply nonempty caches from one scan')
    patches = load_patches(patch_dirs)
    seen, rows, ends = set(), [], {}
    for path in files:
        slab = _read(path)
        depths = [plane[0] for plane in slab]
        if seen.intersection(depths) or not np.all(np.diff(depths) == 8):
            raise ValueError('Expected separate slabs with eight-voxel plane spacing')
        seen.update(depths)
        z = depths[2]
        lines = _native_lines(path, z) if native_lines else ()
        starts = collect(slab, patches, lines)
        ends[z] = starts.coverage['natural_endpoints']
        if len(starts.tip):
            rows.append(_batch(slab, starts, scale))
    return _report(rows, ends, pitch_um)


def summary(report):
    """Compact, reproducible public table. Full reports retain diagnostics."""
    out = {k: report[k] for k in ('centers', 'endpoints', 'total', 'paired_all',
                                  'paired_old', 'paired_reverse', 'fixed_budget')}
    out['depths'] = report['changes_by_depth']['learned_to_consensus']
    for key in ('same_to_reverse', 'learned_to_consensus'):
        swaps = report['switches'][key]
        out[key] = dict(swaps=swaps['added']['n'], dropped=swaps['dropped']['hits'],
                        added=swaps['added']['hits'])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('caches', nargs='+', type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--patches', nargs='+', type=Path, default=[])
    group.add_argument('--native-lines', action='store_true')
    parser.add_argument('--pitch-um', type=float)
    parser.add_argument('--summary', action='store_true', help='Only the public table fields')
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    try:
        report = evaluate(args.caches, args.patches, native_lines=args.native_lines,
                          pitch_um=args.pitch_um)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if args.summary:
        report = summary(report)
    with args.output.open('x', encoding='utf-8') as out:
        out.write(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
