"""Propose connections, preserving both original traces and their source IDs."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


def arc(line):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]


@dataclass
class End:
    row: int
    side: int
    point: np.ndarray
    outward: np.ndarray
    anchor: np.ndarray


@dataclass
class Proposal:
    a: End
    b: End
    gap: float
    cost: float
    curve: np.ndarray

    def samples(self):
        # Observed support on both sides prevents using a short fragment in the gap.
        return np.vstack((self.a.anchor, self.curve, self.b.anchor))


def endpoint(line, row, side):
    tail = line[:24] if side == 0 else line[:-25:-1]
    s = arc(tail)
    stop = np.searchsorted(s, 14.) + 1
    s, p = s[:stop], tail[:stop].astype(float)
    if s[-1] < 12 or np.max(np.diff(s)) > 3:
        return None
    t = (s.mean() - s) @ p
    if np.linalg.norm(t) < 1e-6 or np.linalg.norm(p[0] - p[-1]) < .88 * s[-1]:
        return None
    return End(row, side, p[0], t / np.linalg.norm(t), p[np.searchsorted(s, 10.)])


def proposal(a, b):
    if a.row == b.row:
        return None
    delta = b.point - a.point
    d = np.linalg.norm(delta)
    if d < 6 or d > 60:
        return None
    u = delta / d
    v, w = a.outward, -b.outward
    if min(v @ u, w @ u) < .75 or v @ w < .45:
        return None
    drift = np.linalg.norm(u - .5 * (v + w))
    if drift > .35:
        return None
    cost = d * (.10 + drift) + 4. * (1. - v @ w)
    t = np.linspace(0, 1, int(np.ceil(d/3)) + 1)[:, None]
    curve = (a.point + t*t*(3-2*t)*delta
             + d*t*(1-t)*((1-t)*v - t*w))
    return Proposal(a, b, float(d), float(cost), curve)


def candidates(lines):
    ends = []
    for i, p in enumerate(lines):
        if len(p) < 20 or np.linalg.norm(p[0] - p[-1]) < 8:
            continue
        for side in (0, 1):
            end = endpoint(p, i, side)
            if end is not None:
                ends.append(end)
    if len(ends) < 2:
        return []
    lookup = cKDTree(np.concatenate(lines))
    pairs = cKDTree([e.point for e in ends]).query_pairs(60, output_type='ndarray')
    # Loose vector prefilter. Scalar tests below remain authoritative.
    xy = np.array([e.point for e in ends])
    tangents = np.array([e.outward for e in ends])
    i, j = pairs.T
    delta = xy[j] - xy[i]
    d = np.linalg.norm(delta, axis=1)
    facing = ((delta*tangents[i]).sum(axis=1) >= .749*d) & (
        (delta*tangents[j]).sum(axis=1) <= -.749*d)
    pairs = pairs[(d >= 6) & facing]
    choices = [[] for _ in ends]
    valid = []
    for i, j in sorted(map(tuple, pairs)):
        p = proposal(ends[i], ends[j])
        if p is None:
            continue
        # Veto an observed point within 2 voxels of a sampled interior location.
        m = int(np.ceil(p.gap)) + 1
        path = np.stack([np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(x)), x)
                         for x in p.curve.T], axis=1)
        if lookup.query(path[3:-3])[0].min() < 2:
            continue
        choices[i].append((p.cost, j))
        choices[j].append((p.cost, i))
        valid.append((i, j, p))
    best = {}
    for i, options in enumerate(choices):
        options.sort()
        if options and (len(options) == 1 or options[1][0] > 1.2 * options[0][0] + .5):
            best[i] = options[0][1]
    return [p for i, j, p in valid if best.get(i) == j and best.get(j) == i]


@dataclass
class Support:
    row: int
    error: float
    start: int
    end: int


class Plane:
    """Spatial index of actual samples. No correspondence of row IDs across Z is assumed."""
    def __init__(self, lines):
        self.lines = lines
        sizes = np.array([len(p) for p in lines], int)
        self.starts = np.cumsum(sizes) - sizes
        self.owner = np.repeat(np.arange(len(lines)), sizes)
        self.tree = cKDTree(np.concatenate(lines) if lines else np.empty((0, 2)))

    def witness(self, p, radius=6.):
        q = p.samples()
        ids = self.tree.query_ball_point(q, radius)
        if any(len(x) == 0 for x in ids):
            return None
        owners = [self.owner[x] for x in ids]
        common = set(owners[0]).intersection(*owners[1:])
        out = []
        for row in sorted(common):
            indices = []
            distances = []
            line = self.lines[row]
            for pt, hits, rows in zip(q, ids, owners):
                local = np.asarray(hits)[rows == row] - self.starts[row]
                dist = np.linalg.norm(line[local] - pt, axis=1)
                i = np.argmin(dist)
                indices.append(int(local[i]))
                distances.append(dist[i])
            # Require monotonicity and a short connected subarc, in either orientation.
            steps = np.diff(indices)
            if np.any(steps < 0) and np.any(steps > 0):
                continue
            lo, hi = sorted((indices[0], indices[-1]))
            s = arc(line[lo:hi+1])
            if hi == lo or np.diff(s).max() > 3 or not .7 <= s[-1] / arc(q)[-1] <= 1.35:
                continue
            out.append(Support(int(row), float(max(distances)), indices[0], indices[-1]))
        return min(out, key=lambda w: w.error, default=None)


def screen(three):
    """Input contains the central plane and one neighbor on each side only."""
    left, mid, right = three
    candidates_here = candidates(mid[1])
    near = [Plane(plane[1]) for plane in (left, right)]
    return [(p, tuple(index.witness(p) for index in near)) for p in candidates_here]


def audit(slab):
    rows = screen(slab[1:4])
    outer = [Plane(plane[1]) for plane in (slab[0], slab[4])]
    return [(p, near, tuple(index.witness(p, 10.) for index in outer)) for p, near in rows]
