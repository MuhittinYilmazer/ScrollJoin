"""Check sensitivity of the 0.1 review queue on the first four scrolls.

Run python -m scrolljoin.sensitivity cache-a -o sensitivity.json.
Only aggregate evidence leaves memory. An outer match measures agreement
within one surface prediction system. Physical sheet identity is unknown.
"""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .core import audit
from .source import FIRST, unpack_slab


SCALES = {'gap': 5.0, 'cost': 1.0, 'alignment': 0.1, 'facing': 0.1}
SIDES = ('low', 'high')


def collect(cache):
    """Recompute candidate summaries from the original twelve five-plane slabs."""
    files = sorted(Path(cache).glob('*.npz'))
    names = [file.stem.rsplit('-', 1)[0] for file in files]
    if sorted(names) != sorted(list(FIRST)*3):
        raise ValueError('Use a fresh cache containing three groups for each initial scroll.')
    seen = set()
    rows = []
    for i, (name, file) in enumerate(zip(names, files)):
        with np.load(file, allow_pickle=False) as data:
            slab = unpack_slab(data)
        key = (name, slab[2][0])
        if key in seen:
            raise ValueError('Duplicate center for the same scroll.')
        seen.add(key)
        candidates = audit(slab, legacy=True)
        if not candidates:
            raise ValueError('No eligible candidates in a center. Verify the sample.')
        for p, near, outer in candidates:
            direction = (p.b.point - p.a.point) / p.gap
            first, second = p.a.outward, -p.b.outward
            rows.append((name, i, p.gap, p.cost, first @ second,
                         min(direction @ first, direction @ second),
                         *[w.error if w is not None else -1 for w in (*near, *outer)]))
    measurements = [*SCALES, 'near_low', 'near_high', 'outer_low', 'outer_high']
    dtype = [('scroll', 'U24'), ('group', 'i4')] + [(s, 'f8') for s in measurements]
    return np.array(rows, dtype=dtype)


def ranked(ids, scores, k):
    """Rank ties in the stored candidate order, as in the original benchmark."""
    return ids[np.argsort(scores[ids], kind='stable')[:k]]


def match(f, strict, pool, caliper):
    """Find distinct controls on this plane, using geometry only."""
    ds = np.stack([np.abs(f[c][strict, None]-f[c][pool]) / s for c, s in SCALES.items()])
    dist = (ds**2).sum(axis=0)
    if caliper:
        # A prohibited edge costs more than all allowed edges combined.
        forbidden = (ds > 1).any(axis=0)
        dist[forbidden] = (len(strict)+1)*len(SCALES)
    i, j = linear_sum_assignment(dist)
    if caliper:
        keep = ~forbidden[i, j]
        i, j = i[keep], j[keep]
    return strict[i], pool[j]


def closest_near(f):
    errors = np.column_stack([f['near_'+s] for s in SIDES])
    return np.min(np.where(errors < 0, np.inf, errors), axis=1)


def tie_bounds(offsets, k, outcome):
    """Sensitivity only. Never use the outcome to select a ranked proposal."""
    if not k:
        return 0, 0, 0.0, False
    edge = np.sort(offsets)[k-1]
    fixed = offsets < edge
    tied = offsets == edge
    n = int(tied.sum())
    slots = k-int(fixed.sum())
    fixed_hits, tie_hits = int(outcome[fixed].sum()), int(outcome[tied].sum())
    low = fixed_hits + max(0, slots-(n-tie_hits))
    high = fixed_hits + min(slots, tie_hits)
    expectation = fixed_hits + slots*tie_hits/n
    return low, high, expectation, slots < n


def select(f):
    """This function deliberately cannot access outer-plane measurements."""
    ids = np.arange(len(f))
    near = np.column_stack([f['near_'+s] for s in SIDES])
    n = (near >= 0).sum(axis=1)
    strict = ids[n == 2]
    k = len(strict)
    best_offset = closest_near(f)
    lists = dict(strict=strict, shortest=ranked(ids, f['gap'], k),
                 geometry=ranked(ids, f['cost'], k),
                 either_cost=ranked(ids[n > 0], f['cost'], k),
                 either_offset=ranked(ids[n > 0], best_offset, k))
    pairs = {}
    for label, pool in [('not_strict', ids[n < 2]), ('one_only', ids[n == 1])]:
        for caliper in (False, True):
            name = label+('_caliper' if caliper else '')
            pairs[name] = match(f, strict, pool, caliper)
    return lists, pairs


def one_side(screen, side, max_picks=4):
    """Use just one side to choose the list AND its length."""
    f = screen[['cost', 'near_'+side]]
    ids = np.flatnonzero(f['near_'+side] >= 0)
    chosen = ranked(ids, f['cost'], max_picks)
    baseline = ranked(np.arange(len(f)), f['cost'], len(chosen))
    return chosen, baseline


def stats(delta, n):
    """Numerator and denominator refer to matched section-level queue sizes."""
    if np.sum(n) == 0:
        return None
    return round(100*float(np.sum(delta))/float(np.sum(n)), 3)


def compare(rows, baseline):
    votes = {'favored_strict': 0, 'tied': 0, 'favored_comparator': 0}
    per_scroll = defaultdict(lambda: [0, 0])
    for row in rows:
        k = row['slots']
        if k == 0:
            continue
        diff = row['strict'] - row[baseline]
        votes['favored_strict' if diff > 0 else 'favored_comparator' if diff < 0 else 'tied'] += 1
        pair = per_scroll[row['scroll']]
        pair[0] += diff
        pair[1] += k
    if not per_scroll:
        return {}
    d, n = np.array(list(per_scroll.values())).T
    # Exhaustive cluster bootstrap on four scrolls. Descriptive sensitivity only.
    if len(d) > 6:
        raise ValueError('Exhaustive bootstrap is for the small initial cohort only.')
    draws = np.array(list(itertools.product(range(len(d)), repeat=len(d))))
    pp = 100*d[draws].sum(axis=1)/n[draws].sum(axis=1)
    return dict(net_supported=int(d.sum()), gain_pp=stats(d, n), centers=votes,
                leave_one_scroll_out_pp={key: stats(d.sum()-x, n.sum()-y)
                                         for key, (x, y) in per_scroll.items()},
                leave_one_center_out_pp=[stats(d.sum()-r['strict']+r[baseline],
                                               n.sum()-r['slots']) for r in rows],
                resamples=len(pp),
                descriptive_scroll_resample_pp=np.round(
                    np.percentile(pp, [2.5, 50, 97.5]), 3).tolist())


def diagnose(features, draws=10000, seed=20261220):
    if not len(features) or features.ndim != 1:
        raise ValueError('Use a nonempty one-dimensional structured array')
    for c in (*SCALES, 'near_low', 'near_high', 'outer_low', 'outer_high'):
        values = features[c]
        if not np.all(np.isfinite(values)):
            raise ValueError('non-finite values in '+c)
        if c.startswith(('near_', 'outer_')):
            limit = 6 if c.startswith('near_') else 10
            if np.any((values != -1) & ((values < 0) | (values > limit))):
                raise ValueError('unexpected witness offset in '+c)
    rng = np.random.default_rng(seed)
    shuffled_deltas = np.zeros(draws, dtype=int)
    section_results, ranked_totals = [], defaultdict(int)
    matches = defaultdict(list)
    sweep = {str(t): defaultdict(int) for t in range(1, 11)}
    side_counts = defaultdict(lambda: defaultdict(int))
    tie_totals = {r: np.zeros(4) for r in sweep}
    groups = sorted(set(zip(features['scroll'].tolist(), features['group'].tolist())))
    for scroll, group in groups:
        f = features[(features['scroll'] == scroll) & (features['group'] == group)]
        features_only = f[[*SCALES, 'near_low', 'near_high']]
        lists, pairs = select(features_only)
        both = ((f['outer_low'] >= 0) & (f['outer_high'] >= 0)).astype(int)
        row = dict(scroll=scroll, group=group, total=len(f), slots=len(lists['strict']))
        for name, ids in lists.items():
            assert len(ids) == row['slots']
            row[name] = int(both[ids].sum())
            ranked_totals[name] += row[name]
            # Keep the original queues fixed. Only tighten the evaluation
            # criterion on already recorded maximal witness offsets.
            worst = np.maximum(f['outer_low'][ids], f['outer_high'][ids])
            for radius, table in sweep.items():
                table[name] += int(((worst <= int(radius)) & (both[ids] == 1)).sum())
        offsets = closest_near(features_only)
        for radius, buffer in tie_totals.items():
            support = (both == 1) & (np.maximum(f['outer_low'], f['outer_high']) <= int(radius))
            buffer += tie_bounds(offsets, row['slots'], support)
        section_results.append(row)
        # Negative control. Destroy correspondence between candidate and outcome
        # inside each section while preserving the local support prevalence and
        # exact overlap of strict and geometry lists. Do not interpret as a p-value.
        exclusive = len(np.setdiff1d(lists['strict'], lists['geometry']))
        if exclusive:
            first = rng.hypergeometric(both.sum(), len(f)-both.sum(), exclusive, size=draws)
            second = rng.hypergeometric(both.sum()-first, len(f)-both.sum()-exclusive+first,
                                        exclusive)
            shuffled_deltas += first - second
        for name, (a, b) in pairs.items():
            assert len(np.unique(b)) == len(b) and not np.intersect1d(a, b).size
            matches[name].append((f[a], f[b], both[a], both[b]))
        for side, other in [('low', 'high'), ('high', 'low')]:
            chosen, geometry = one_side(features_only, side)
            block = side_counts[side]
            block['slots'] += len(chosen)
            block['overlap'] += len(np.intersect1d(chosen, geometry))
            for label, ids in [('one_side', chosen), ('geometry', geometry)]:
                for direction, column in [('same', side), ('opposite', other)]:
                    block[label+'_'+direction] += int((f['outer_'+column][ids] >= 0).sum())
    matched_results = {}
    for name, blocks in matches.items():
        a, b, x, y = (np.concatenate(z) for z in zip(*blocks))
        matched_results[name] = dict(n=len(a), strict=int(x.sum()), control=int(y.sum()),
            strict_only=int((x > y).sum()), control_only=int((y > x).sum()),
            abs_differences={col: dict(mean=round(float(np.abs(a[col]-b[col]).mean()), 4),
                                      max=round(float(np.abs(a[col]-b[col]).max()), 4))
                             for col in SCALES} if len(a) else {})
    return dict(candidates=len(features), slots=sum(r['slots'] for r in section_results),
                outer_both=ranked_totals, by_center=section_results, geometry_matched=matched_results,
                sensitivity={k: compare(section_results, k) for k in ranked_totals if k != 'strict'},
                one_sided_fixed_limit=side_counts, outer_tolerance_counts=sweep,
                either_offset_ties={r: dict(min=int(lo), max=int(hi), random_mean=round(float(mean), 3),
                                            affected_centers=int(count))
                                    for r, (lo, hi, mean, count) in tie_totals.items()},
                shuffle_strict_minus_geometry=dict(seed=seed, draws=draws,
                    mean=round(float(shuffled_deltas.mean()), 3),
                    descriptive_percentiles=np.percentile(shuffled_deltas, [2.5, 50, 97.5]).tolist()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path, help='Initial four-scroll sample directory')
    parser.add_argument('-o', '--output', type=Path)
    args = parser.parse_args()
    report = diagnose(collect(args.cache))
    text = json.dumps(report, indent=2, allow_nan=False)+'\n'
    if args.output:
        args.output.write_text(text, encoding='utf-8')
    else:
        print(text, end='')
