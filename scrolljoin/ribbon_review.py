"""Offline review of a measured XY track, with a ribbon fallback for short tracks."""
import argparse
import json
import hashlib
from pathlib import Path
from itertools import groupby

import numpy as np
from scipy.spatial import cKDTree

from .core import arc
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


def proposal(slab, row, index, sign, field=None):
    """Start at an actual center-track sample with eight preceding samples."""
    lines = slab[2][1]
    if row < 0 or row >= len(lines) or sign not in (-1, 1):
        raise ValueError('Check row and direction')
    line = lines[row]
    if not (0 <= index < len(line) and 0 <= index-8*sign < len(line)):
        raise ValueError('The start needs eight preceding samples in the chosen direction')
    field = field or TraceField(slab)
    tip, tail = line[index], line[index-8*sign]
    p, rev, support = field.grow([tail], [tip])
    raw = follow(line, index, sign, calibrated=True)
    use_raw = raw is not None
    path = raw if use_raw else p[0]
    groups = sample_groups(field, path)
    forward = line[index::sign]
    end = chord_length(forward, arc(forward))[-1] if len(forward) > 1 else 0.
    preferred = continuation_group(groups, end) if not use_raw else None
    stamp = hashlib.sha256(json.dumps([field.z, row, index, sign, groups],
                                      separators=(',', ':')).encode()).hexdigest()[:16]
    return dict(z=field.z, row=row, index=index, sign=sign, stamp=stamp,
                preferred=preferred, source='track' if use_raw else 'ribbon',
                passes=bool(review_gate(rev, support)[0]), reverse=float(rev[0]),
                support=float(support[0]), groups=groups,
                tail=tail.tolist(), path=path.tolist(), ribbon=p[0].tolist())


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


def view(slab, case, target=None):
    lines = slab[2][1]
    original = lines[case['row']][case['index']::case['sign']][:1025]
    path = np.array(case['path'])
    return dict(case, raw=original.tolist(), target=None if target is None else target.tolist(),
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
    case = view(planes, proposal(planes, 0, 16, 1), sheet[16:507])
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
    if case['source'] == 'ribbon' and not case['passes']:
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
    for cmd in (demo, review, save):
        cmd.add_argument('-o', '--output', type=Path, required=True)
    for cmd in (review, save):
        cmd.add_argument('slab', type=Path)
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
    if args.command == 'review' and args.near is not None:
        if args.row is not None or args.index is not None:
            parser.error('Use either --near or --row and --index')
        args.row, args.index, args.sign = near(slab, field, args.near[:2], args.near[2:])
    elif args.row is None or args.index is None:
        parser.error('Specify a row and index')
    case = proposal(slab, args.row, args.index, args.sign, field)
    if args.command == 'review':
        write_html(args.output, [view(slab, case)], 'review')
        return
    doc = export(slab, case, *args.group, args.checked_ct, args.match)
    with args.output.open('x', encoding='utf8') as out:
        out.write(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
