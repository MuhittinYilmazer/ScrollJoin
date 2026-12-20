"""Extend a directed XY seed through five observed planes and check reversibility.

The output is a private review hypothesis. Only the evaluation command reads
meshes. All coordinates inside this module are YX in the native voxel frame.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .core import arc
from .patches import intersect, load_patch
from .source import unpack_slab


STEP = 4
LENGTH = 1024
MODES = ('center', 'flat', 'ribbon')


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-12)


def _dot(a, b):
    return np.sum(a*b, axis=-1)


class TraceField:
    """Index measured positions and unsigned local tangents for each plane."""

    def __init__(self, slab):
        if len(slab) != 5 or not np.all(np.diff([s[0] for s in slab]) == 8):
            raise ValueError('Expected five XY planes spaced eight voxels apart')
        self.z = int(slab[2][0])
        self.trees, self.tangents = [], []
        for _, lines, _ in slab:
            if not lines:
                raise ValueError('Empty plane')
            sizes = np.asarray([len(x) for x in lines])
            ends = np.cumsum(sizes)
            points = np.concatenate(lines).astype(float)
            row = np.repeat(np.arange(len(lines)), sizes)
            i = np.arange(len(row))
            # A chord never includes points from an adjacent trace.
            a = np.maximum(i-5, (ends-sizes)[row])
            b = np.minimum(i+5, ends[row]-1)
            self.trees.append(cKDTree(points))
            self.tangents.append(_unit(points[b]-points[a]))

    def _walk(self, tail, tip, mode, *, length=LENGTH):
        use = [2] if mode == 'center' else range(5)
        z = np.asarray(use, float)-2
        prior = np.exp(-.38*z*z)
        # Flow borrows orientation more freely across layers, but only
        # close samples exert appreciable sideways attraction.
        flow = mode == 'flow'
        angle, width, attraction, guidance = ((.6, 1.8, 2., .5) if flow
                                             else (.26, 2.8, 1., .15))
        x = tip
        h = _unit(tip-tail)
        # w is displacement along the normal per eight voxels of depth.
        w = np.zeros(len(x))
        points, evidence = [x], []
        for _ in range(length//STEP):
            n = h[:, ::-1]*[-1., 1.]
            pred = x+h*STEP
            stencil = pred[:, None, :]+(w[:, None]*z)[..., None]*n[:, None, :]
            q, t = [], []
            for j, plane in enumerate(use):
                tree = self.trees[plane]
                idx = tree.query(stencil[:, j])[1]
                q.append(tree.data[idx])
                t.append(self.tangents[plane][idx])
            delta = np.stack(q, axis=1)-stencil
            t = np.stack(t, axis=1)
            cs = _dot(t, h[:, None, :])
            sn = _dot(t, n[:, None, :])*np.where(cs < 0, -1., 1.)
            along = _dot(delta, h[:, None, :])
            offset = _dot(delta, n[:, None, :])-sn*along
            agree = np.exp(-.5*((along/3.)**2+(sn/angle)**2)) * (np.abs(cs) > 1.e-6)
            weight = agree*np.exp(-.5*(offset/width)**2)*prior
            mass = weight.sum(1)
            f = (weight*offset).sum(1)
            if mode == 'ribbon' or flow:
                # Weighted ridge fit offset ~ move + z * change_in_tilt.
                b = weight@z
                c = weight@(z*z)+1.2
                g = (weight*offset)@z
                move = (f-b*g/c)/(mass+attraction-b*b/c)
                w = .98*w+.5*(g-b*move)/c
            else:
                move = f/(mass+1.)
            # A nearby parallel layer can indicate a bend at a larger
            # distance than we allow for positional correction.
            orient = weight+guidance*agree*np.exp(-.5*(offset/12.)**2)*prior
            turn = (orient*sn).sum(1)/(.25+orient.sum(1))
            if flow:
                # A difference in heading between planes predicts the
                # derivative of tilt. Advance by half a step to damp noise.
                shear = ((orient*sn)@z - (orient@z)*turn)/(orient@(z*z)+1.)
                w += .5*STEP*shear
                move += .5*STEP*turn
            h = _unit(h+turn[:, None]*n)
            x = x+STEP*_unit(pred-x+move[:, None]*n)
            points.append(x)
            evidence.append(mass)
        return np.stack(points, axis=1), np.stack(evidence, axis=1)

    def grow(self, tail, tip, mode='ribbon'):
        """Batch of N x 2 tail and tip coordinates. Return paths and review checks."""
        tail, tip = np.asarray(tail, float), np.asarray(tip, float)
        if (mode not in MODES or tip.ndim != 2 or tip.shape[1] != 2 or tail.shape != tip.shape
                or not np.isfinite([tail, tip]).all()
                or np.any(np.linalg.norm(tip-tail, axis=1) < 1.e-6)):
            raise ValueError('Expected a known mode and finite, distinct YX seed points')
        path, support = self._walk(tail, tip, mode)
        # Start over with zero tilt, using the predicted last 16 voxels only.
        back, _ = self._walk(2*path[:, -1]-path[:, -5], path[:, -1], mode)
        reverse = np.linalg.norm(path-back[:, ::-1], axis=2).max(1)
        weakest = np.lib.stride_tricks.sliding_window_view(support, 8, axis=1).mean(2).min(1)
        return path, reverse, weakest


def review_gate(reverse, weakest):
    """Reject unstable extensions and unsupported straight extrapolation."""
    return (reverse <= 2.) & (weakest > .5)


def _read(path):
    with np.load(path, allow_pickle=False) as pack:
        return unpack_slab(pack)


def trace(path, tail, tip):
    field = TraceField(_read(path))
    points, reverse, weakest = field.grow([tail], [tip])
    return dict(kind='unverified XY extension for private review', z=field.z,
                tail_yx=tail, tip_yx=tip, path_yx=points[0].tolist(),
                max_reverse_error=float(reverse[0]), min_window_support=float(weakest[0]),
                passes_review_filter=bool(review_gate(reverse, weakest)[0]))


class _Section:
    """All connected lines from one patch. Each sample has a unique arc address."""

    def __init__(self, lines):
        parts, addresses, seeds = [], [], []
        first = 0
        for line in lines:
            s = arc(line)
            u = np.arange(0., s[-1], 1.)
            if not len(u):
                continue
            parts.append(np.column_stack([np.interp(u, s, coord) for coord in line.T]))
            # Separate even tiny disconnected pieces by more than the arc tolerance.
            addresses.append(u + (addresses[-1][-1]+100 if addresses else 0))
            seeds.extend(first + np.arange(24, len(u)-LENGTH, 1088, dtype=int))
            first += len(u)
        self.seeds = np.asarray(seeds, int)
        if len(seeds):
            self.address = np.concatenate(addresses)
            self.tree = cKDTree(np.vstack(parts))

    def measure(self, path, center):
        # A distance test alone can mistake a nearby winding for the target.
        # Compare every prediction to its nearest mesh point, including
        # competing turns on the same polyline and other connected components.
        d, idx = self.tree.query(path)
        target = self.seeds[:, None]+np.arange(0, LENGTH+1, STEP)
        drift = np.abs(self.address[idx]-self.address[target])
        local = (drift <= 32).all(1)
        close = d.max(1) <= 6
        # Diagnostic only. No center sample within 6 of any of five successive
        # reference positions spanning 16 voxels. Neither trace nor gate sees it.
        absent = center.query(self.tree.data[target])[0] > 6.
        interrupted = np.lib.stride_tricks.sliding_window_view(absent, 5, axis=1).all(2).any(1)
        return np.column_stack([local & close, local & (d.max(1) <= 4),
                                close & ~local, interrupted])


def _counts(measured, mask):
    hit, strict, veto, gap = measured[mask].T
    return dict(seeds=len(hit), within6=int(hit.sum()), within4=int(strict.sum()),
                off_arc_veto=int(veto.sum()), interrupted=int(gap.sum()),
                interrupted_within6=int((gap & hit).sum()))


def _evaluate_slab(slab, patches):
    sections = [_Section(intersect(p, slab[2][0])) for p in patches]
    sections = [sec for sec in sections if len(sec.seeds)]
    if not sections:
        return {}
    # No future reference position or trace ID enters the estimator.
    tip = np.vstack([sec.tree.data[sec.seeds] for sec in sections])
    tail = np.vstack([sec.tree.data[sec.seeds-16] for sec in sections])
    field = TraceField(slab)
    rows = {}
    for mode in MODES:
        path, reverse, weakest = field.grow(tail, tip, mode)
        gate = review_gate(reverse, weakest)
        groups = np.split(path, np.cumsum([len(sec.seeds) for sec in sections])[:-1])
        measured = np.vstack([sec.measure(p, field.trees[2]) for sec, p in zip(sections, groups)])
        rows[mode] = (measured, reverse, gate)
    k = int(rows['ribbon'][2].sum())
    counts = {}
    for mode, (measured, reverse, gate) in rows.items():
        counts[mode] = _counts(measured, slice(None))
        counts[mode+'_gate'] = _counts(measured, gate)
        # Same review count per section, ascending reverse discrepancy only.
        counts[mode+'_rank'] = _counts(measured, np.argsort(reverse, kind='stable')[:k])
    return counts


def evaluate(paths, patch_dirs):
    if not paths or not patch_dirs:
        raise ValueError('Provide slabs and reference patches in the same frame')
    if len({p.stem.rsplit('-', 1)[0] for p in paths}) != 1:
        raise ValueError('Use slabs from one volume')
    patches = [load_patch(d) for d in sorted(patch_dirs)]
    by_center, total = {}, {}
    for path in sorted(paths):
        slab = _read(path)
        z = str(slab[2][0])
        if z in by_center:
            raise ValueError('Duplicate center')
        counts = _evaluate_slab(slab, patches)
        by_center[z] = counts
        for mode, row in counts.items():
            sums = total.setdefault(mode, {})
            for name, value in row.items():
                sums[name] = sums.get(name, 0)+value
    return dict(length=LENGTH, step=STEP, centers=len(paths), total=total, by_center=by_center)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    one = sub.add_parser('trace', help='Write a private proposed continuation')
    one.add_argument('slab', type=Path)
    for name in ('--tail', '--tip'):
        one.add_argument(name, nargs=2, type=float, metavar=('Y', 'X'), required=True)
    check = sub.add_parser('evaluate', help='Compare the three methods on verified sections')
    check.add_argument('directory', type=Path)
    check.add_argument('--patches', nargs='+', type=Path, required=True)
    for cmd in (one, check):
        cmd.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    if args.command == 'trace':
        report = trace(args.slab, args.tail, args.tip)
    else:
        report = evaluate(list(args.directory.glob('*.npz')), args.patches)
    with args.output.open('x', encoding='utf-8') as out:
        out.write(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
