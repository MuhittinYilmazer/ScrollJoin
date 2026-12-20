"""Offline review of a measured XY track, with Flow extensions for short tracks."""
import argparse
import json
import hashlib
from pathlib import Path
from itertools import groupby

import numpy as np
from scipy.spatial import cKDTree

from .confidence import score
from .core import arc
from .flow import review_walk
from .flanks import Flanks
from .progress import smooth_track
from .raw_track import chord_length, follow
from .ribbon import STEP, TraceField, _read, review_gate
from .ribbon_points import PATH_STRIDE, candidates, collection


def near(slab, field, tail, tip):
    """Locate a measured seed near the tip, using the chord only for orientation."""
    tip, tail = np.asarray(tip, float), np.asarray(tail, float)
    if not np.isfinite([tail, tip]).all() or np.linalg.norm(tip-tail) < 1e-6:
        raise ValueError('Use two distinct finite YX positions on the same track')
    distance, i = field.trees[2].query(tip)
    direction = np.dot(field.tangents[2][i], tip-tail)
    if distance > 6 or abs(direction) < .5*np.linalg.norm(tip-tail):
        raise ValueError('Tip too far from the nearest trace or direction unclear')
    edges = np.cumsum([0]+list(map(len, slab[2][1])))
    row = int(np.searchsorted(edges[1:], i, side='right'))
    return row, int(i-edges[row]), 1 if direction > 0 else -1


def sample_groups(field, path):
    groups = []
    for _, g in groupby(enumerate(candidates(field, path)),
                        lambda pair: pair[1]['index'] - pair[0]*PATH_STRIDE):
        rows = [r for _, r in g]
        if len(rows) >= 2:
            groups.append(rows)
    return groups


def continuation_group(groups, end):
    """Prefer the longest measured group reaching 32 voxels beyond the old end."""
    usable = [k for k, g in enumerate(groups)
              if len(g) >= 4 and STEP*g[-1]['index'] >= end+32]
    return max(usable, key=lambda k: len(groups[k]), default=None)


def proposal(slab, row, index, sign, field=None, *, method="ribbon", length=1024):
    """Start at an actual center-track sample with eight preceding samples."""
    lines = slab[2][1]
    if row < 0 or row >= len(lines) or sign not in (-1, 1):
        raise ValueError('Check row and direction')
    line = lines[row]
    if not (0 <= index < len(line) and 0 <= index-8*sign < len(line)):
        raise ValueError('The start needs eight preceding samples in the chosen direction')
    field = field or TraceField(slab)
    tip, tail = line[index], line[index-8*sign]
    if length != 1024 and (method != 'flow' or len(line[index::sign]) != 1):
        raise ValueError('Shorter proposals require Flow at a natural end')
    if method == 'flow':
        p, rev, support = review_walk(field, [tail], [tip], length)
        raw = smooth_track(line, index, sign, length)
    elif method == 'ribbon':
        p, rev, support = field.grow([tail], [tip])
        raw = follow(line, index, sign, calibrated=True)
    else:
        raise ValueError('Unknown walk')
    return _assemble(slab, field, row, index, sign, method, raw, p[0], rev[0], support[0])


def _assemble(slab, field, row, index, sign, method, raw, prediction, reverse, support):
    line = slab[2][1][row]
    tail = line[index-8*sign]
    use_raw = raw is not None
    path = raw if use_raw else prediction
    groups = sample_groups(field, path)
    forward = line[index::sign]
    end = chord_length(forward, arc(forward))[-1] if len(forward) > 1 else 0.
    preferred = continuation_group(groups, end) if not use_raw else None
    stamp = hashlib.sha256(json.dumps([method, len(path), field.z, row, index, sign, groups],
                                      separators=(',', ':')).encode()).hexdigest()[:16]
    return dict(z=field.z, row=row, index=index, sign=sign, stamp=stamp, length=STEP*(len(path)-1),
                preferred=preferred, source='track' if use_raw else method, method=method,
                passes=bool(review_gate(reverse, support)), reverse=float(reverse),
                support=float(support), groups=groups,
                tail=tail.tolist(), path=path.tolist(), ribbon=prediction.tolist())


def endpoints(lines, limit):
    """Sample without replacement, preserving track order. Each direction must point out of its row."""
    if limit < 1:
        raise ValueError('Limit must be positive')
    seeds = [(r, i, s) for r, line in enumerate(lines) if len(line) >= 9
             for i, s in ((0, -1), (len(line)-1, 1))
             if np.linalg.norm(line[i]-line[i-8*s]) >= 1.e-6]
    # Uniform sampling avoids always picking one direction with an even stride.
    if len(seeds) > limit:
        rng = np.random.default_rng(0)
        seeds = [seeds[j] for j in sorted(rng.choice(len(seeds), limit, replace=False))]
    return seeds


def queue(slab, field, count=6, limit=256, rank='reverse', *, adaptive=False):
    """Batch-screen real endpoints without mesh input. No gaps are exported."""
    if count < 1 or rank not in ('reverse', 'learned', 'coverage'):
        raise ValueError('Choose a positive count and a known ranking')
    lines = slab[2][1]
    seeds = endpoints(lines, limit)
    if not seeds:
        return []
    tail = np.array([lines[r][i-8*s] for r, i, s in seeds])
    tip = np.array([lines[r][i] for r, i, s in seeds])
    # Keep lengths separate. The fitted score only supports a full 1,024 voxels.
    if adaptive and rank != 'reverse':
        raise ValueError('Adaptive mode requires reverse ranking')
    chosen, cases = [], []
    pending = np.arange(len(seeds))
    for length in ((1024, 512, 256) if adaptive else (1024,)):
        if not len(pending):
            break
        path, rev, support = review_walk(field, tail[pending], tip[pending], length)
        eligible = review_gate(rev, support)
        priority = -rev
        if rank in ('learned', 'coverage'):
            priority = score(field, path, rev, corrected=True, mode='flow')
            eligible &= priority > 0
        if rank == 'coverage':
            from .diversity import select
            ids = np.flatnonzero(eligible)

            def admit(i):
                j = ids[i]
                k = pending[j]
                if any(np.linalg.norm(tip[k]-q) < 32 for q in chosen):
                    return False
                case = _assemble(slab, field, *seeds[k], 'flow', None, path[j], rev[j], support[j])
                if case['preferred'] is None:
                    return False
                chosen.append(tip[k])
                cases.append(case)
                return True

            select(path[ids], priority[ids], min(count, len(ids)), admit=admit)
            return cases
        for j in np.argsort(-priority, kind='stable'):
            k = pending[j]
            if not eligible[j] or any(np.linalg.norm(tip[k]-q) < 32 for q in chosen):
                continue
            case = _assemble(slab, field, *seeds[k], 'flow', None, path[j], rev[j], support[j])
            if case['preferred'] is None:
                continue
            chosen.append(tip[k])
            cases.append(case)
            if len(cases) == count:
                return cases
        pending = pending[~eligible]
    return cases


def _clip(lines, path):
    # Clip to a narrow corridor. Split on every excursion to avoid invented joins.
    tree = cKDTree(path)
    lo, hi = path.min(0)-46, path.max(0)+46
    result = []
    for line in lines:
        idx = np.flatnonzero(((line >= lo) & (line <= hi)).all(1))
        if len(idx) < 2:
            continue
        idx = idx[tree.query(line[idx], distance_upper_bound=46.)[0] < 46.]
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1)+1):
            if len(run) > 1:
                part = line[run]
                keep = np.r_[True, (np.diff(part, n=2, axis=0) != 0).any(1), True]
                result.append(part[keep].tolist())
    return result


def group_sources(lines, groups, tree=None):
    """Identify all rows at each exact measured coordinate, including shared tips."""
    if not groups:
        return []
    if tree is None:
        tree = cKDTree(np.concatenate(lines))
    ends = np.cumsum(list(map(len, lines)))
    out = []
    for g in groups:
        hits = tree.query_ball_point([[r['y'], r['x']] for r in g], r=0.)
        out.append([np.unique(np.searchsorted(ends, ids, side='right')).tolist()
                    for ids in hits])
    return out


def view(slab, case, target=None, *, ct=None, tree=None, flanks=None):
    lines = slab[2][1]
    original = lines[case['row']][case['index']::case['sign']][:1025]
    path = np.array(case['path'])
    if flanks is not None:
        y, x = path.min(0) - 64
        bottom, right = path.max(0) + 64
        runs = flanks.paired((x, right, y, bottom), case['z'])
        case = dict(case, flanks=_clip([p[:, ::-1] for p in runs], path))
    if ct is not None:
        from .backdrop import backdrop
        case = dict(case, ct=backdrop(case, ct))
    return dict(case, raw=original.tolist(), target=None if target is None else target.tolist(),
                group_sources=group_sources(lines, case['groups'], tree),
                planes=[_clip(lines, path) for _, lines, _ in slab])


def write_html(file, cases, kind):
    if not cases or kind not in ('demo', 'review', 'comparison'):
        raise ValueError('Choose a non-empty review, comparison or demo')
    data = json.dumps(dict(kind=kind, cases=cases), allow_nan=False,
                      separators=(',', ':')).replace('<', r'\u003c')
    template = Path(__file__).with_name('ribbon_view.html').read_text(encoding='utf8')
    with Path(file).open('x', encoding='utf8') as out:
        out.write(template.replace('__REVIEW_PAYLOAD__', data))


def example():
    """A bent synthetic sheet with an interruption on the central plane."""
    x = np.arange(0, 1201, 2, dtype=float)
    y = 130 + 76*np.sin(x/195)
    sheet = np.column_stack((y, x))
    planes = []
    for i in range(-2, 3):
        line = sheet + [i*1.6, 0]
        others = [line+[k, 0] for k in (-27, 24)]
        lines = ([line[:198], line[230:]] if i == 0 else [line]) + others
        planes.append((160+i*8, lines, np.arange(len(lines))))
    case = view(planes, proposal(planes, 0, 16, 1, method='flow'), sheet[16:507],
                flanks=Flanks(planes))
    case['before'] = np.round(proposal(planes, 0, 16, 1)['path'], 3).tolist()
    # Retain the full-resolution walker. Downsample synthetic display lines only.
    for name in ('raw', 'target'):
        case[name] = np.round(case[name][::3], 2).tolist()
    for name in ('ribbon', 'path'):
        case[name] = np.round(case[name], 3).tolist()
    case['planes'] = [[np.round(line[::3], 2).tolist() for line in lines]
                      for lines in case['planes']]
    return case


def export(slab, case, start, end, checked, stamp):
    """Recompute the requested contiguous samples, excluding rejected hypotheses."""
    if case['source'] != 'track' and not case['passes']:
        raise ValueError('Unsupported extension. Inspect the scan and trace by hand')
    if case['z'] != slab[2][0] or stamp != case['stamp']:
        raise ValueError('Different review or group data. Review this slab again')
    for group in case['groups']:
        if group[0]['index'] == start and group[-1]['index'] == end:
            return collection(group, case['z'], checked=checked, name='ScrollJoin reviewed XY')
    raise ValueError('Choose one complete group shown in the review')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    demo = sub.add_parser('demo')
    review = sub.add_parser('review')
    save = sub.add_parser('export')
    batch = sub.add_parser('queue', help='Find supported continuations at real track ends')
    batch.add_argument('slab', type=Path)
    batch.add_argument('--count', type=int, default=6)
    batch.add_argument('--limit', type=int, default=256, help='Upper bound on endpoints tested')
    batch.add_argument('--adaptive', action='store_true',
                       help='For failed full walks, try 512 and then 256 voxels')
    batch.add_argument('--rank', choices=['reverse', 'learned', 'coverage'], default='reverse')
    for cmd in (review, batch):
        cmd.add_argument('--flanks', action='store_true',
                         help='Overlay inferred paths supported on both neighboring planes')
        cmd.add_argument('--ct', type=Path, help='Matching local ZYX .npy or Zarr array')
    for cmd in (demo, review, save, batch):
        cmd.add_argument('-o', '--output', type=Path, required=True)
    for cmd in (review, save):
        cmd.add_argument('slab', type=Path)
        cmd.add_argument('--length', type=int, choices=[256, 512, 1024], default=1024)
        cmd.add_argument('--method', choices=['flow', 'ribbon'], default='flow')
        cmd.add_argument('--row', type=int, help='Zero-based center track row')
        cmd.add_argument('--index', type=int, help='Zero-based sample on that row')
        cmd.add_argument('--sign', type=int, choices=[-1, 1], default=1)
    review.add_argument('--near', type=float, nargs=4, metavar=('TAIL_Y','TAIL_X','TIP_Y','TIP_X'),
                        help='Use a measured point near the tip and infer direction from the tail')
    save.add_argument('--match', required=True, help='Review code printed with the group')
    save.add_argument('--group', type=int, nargs=2, required=True, metavar=('FIRST', 'LAST'))
    save.add_argument('--checked-ct', action='store_true', required=True,
                      help='I checked the whole selected interval and frame on the source CT')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    if args.command == 'demo':
        write_html(args.output, [example()], 'demo')
        return
    slab = _read(args.slab)
    field = TraceField(slab)
    if args.command == 'queue':
        if args.adaptive and args.rank != 'reverse':
            parser.error('Use --adaptive with --rank reverse')
        cases = queue(slab, field, args.count, args.limit, args.rank, adaptive=args.adaptive)
        if not cases:
            parser.error('No supported groups at sampled tips. Try a larger limit or another slab.')
    elif args.command == 'review' and args.near is not None:
        if args.row is not None or args.index is not None:
            parser.error('Use either --near or --row and --index')
        args.row, args.index, args.sign = near(slab, field, args.near[:2], args.near[2:])
    elif args.row is None or args.index is None:
        parser.error('Specify a row and index')
    if args.command != 'queue':
        case = proposal(slab, args.row, args.index, args.sign, field, method=args.method, length=args.length)
        cases = [case]
    if args.command in ('queue', 'review'):
        if cases[0]['method'] == 'flow':
            tail = [item['tail'] for item in cases]
            tip = [item['path'][0] for item in cases]
            before = field.grow(tail, tip)[0]
            for item, old in zip(cases, before):
                item['before'] = old[:len(item['path'])].tolist()
        flanks = Flanks(slab, field=field) if args.flanks else None
        views = [view(slab, item, ct=args.ct, tree=field.trees[2], flanks=flanks)
                 for item in cases]
        write_html(args.output, views, 'review')
        return
    doc = export(slab, case, *args.group, args.checked_ct, args.match)
    with args.output.open('x', encoding='utf8') as out:
        out.write(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
