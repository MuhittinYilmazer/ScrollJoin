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
    wing: np.ndarray | None = None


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

    def corridor(self):
        """The measured wings up to both anchors and the proposed gap path."""
        left = self.a.wing[1:][::-1] if self.a.wing is not None else self.a.anchor
        right = self.b.wing[1:] if self.b.wing is not None else self.b.anchor
        return np.vstack((left, self.curve, right))


def _grid(grid_step):
    if grid_step not in (2, 4):
        raise ValueError('grid_step must be 2 or 4 voxels')
    return int(grid_step)


def endpoint(line, row, side, *, grid_step=2):
    grid_step = _grid(grid_step)
    tail = line[:24] if side == 0 else line[:-25:-1]
    s = arc(tail)
    stop = np.searchsorted(s, 14.) + 1
    s, p = s[:stop], tail[:stop].astype(float)
    if s[-1] < 12 or np.max(np.diff(s)) > 1.5 * grid_step:
        return None
    t = (s.mean() - s) @ p
    if np.linalg.norm(t) < 1e-6 or np.linalg.norm(p[0] - p[-1]) < .88 * s[-1]:
        return None
    anchor = np.searchsorted(s, 10.)
    return End(row, side, p[0], t / np.linalg.norm(t), p[anchor], p[:anchor+1])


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


def _intersect(c, d):
    """Test all pairs of polyline segments, including touches and overlaps."""
    a, b = c[:-1, None], c[1:, None]
    u, v = d[None, :-1], d[None, 1:]

    def orientation(x, y, z):
        s, t = y - x, z - x
        return s[..., 0] * t[..., 1] - s[..., 1] * t[..., 0]

    lo = np.maximum(np.minimum(a, b), np.minimum(u, v))
    hi = np.minimum(np.maximum(a, b), np.maximum(u, v))
    return np.any(np.all(lo <= hi, axis=-1)
                  & (orientation(a, b, u) * orientation(a, b, v) <= 0)
                  & (orientation(u, v, a) * orientation(u, v, b) <= 0))


def _without_conflicts(proposals):
    """Abstain on both sides of any intersection between proposed links."""
    if len(proposals) < 2:
        return proposals
    lower = np.array([p.curve.min(axis=0) for p in proposals])
    upper = np.array([p.curve.max(axis=0) for p in proposals])
    index = cKDTree((lower + upper) / 2)
    i, j = index.query_pairs((upper - lower).max(), p=np.inf, output_type='ndarray').T
    possible = ((lower[i] <= upper[j]) & (lower[j] <= upper[i])).all(axis=1)
    conflicts = set()
    for a, b in zip(i[possible], j[possible]):
        if _intersect(proposals[a].curve, proposals[b].curve):
            conflicts.update((a, b))
    return [p for i, p in enumerate(proposals) if i not in conflicts]


def candidates(lines, *, legacy=False, grid_step=2):
    grid_step = _grid(grid_step)
    ends = []
    for i, p in enumerate(lines):
        if len(p) < 40 // grid_step or np.linalg.norm(p[0] - p[-1]) < 8:
            continue
        for side in (0, 1):
            end = endpoint(p, i, side, grid_step=grid_step)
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
        # Veto an observed point within one grid step of a sampled interior point.
        m = int(np.ceil(p.gap)) + 1
        path = np.stack([np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(x)), x)
                         for x in p.curve.T], axis=1)
        trim = grid_step + 1
        if m <= 2 * trim or lookup.query(path[trim:-trim])[0].min() < grid_step:
            continue
        choices[i].append((p.cost, j))
        choices[j].append((p.cost, i))
        valid.append((i, j, p))
    best = {}
    for i, options in enumerate(choices):
        options.sort()
        if options and (len(options) == 1 or options[1][0] > 1.2 * options[0][0] + .5):
            best[i] = options[0][1]
    mutual = [p for i, j, p in valid if best.get(i) == j and best.get(j) == i]
    return mutual if legacy else _without_conflicts(mutual)


@dataclass
class Support:
    row: int
    error: float
    start: int
    end: int


def _max_vertex_distance(vertices, path):
    """Largest distance from a vertex to its closest segment on a second path."""
    segments = np.diff(path, axis=0)
    delta = vertices[:, None] - path[None, :-1]
    norm2 = np.sum(segments * segments, axis=1)
    fractions = np.sum(delta * segments, axis=-1) / np.where(norm2 > 0, norm2, 1.)
    distance = delta - fractions.clip(0., 1.)[..., None] * segments
    return float(np.sqrt(np.sum(distance * distance, axis=-1).min(axis=1).max()))


class Plane:
    """Spatial index of actual samples. No correspondence of row IDs across Z is assumed."""
    def __init__(self, lines):
        self.lines = lines
        sizes = np.array([len(p) for p in lines], int)
        self.starts = np.cumsum(sizes) - sizes
        self.owner = np.repeat(np.arange(len(lines)), sizes)
        self.tree = cKDTree(np.concatenate(lines) if lines else np.empty((0, 2)))

    def witness(self, p, radius=6., *, legacy=False, grid_step=2):
        """Require a unique plausible trace and bidirectional corridor support.

        Legacy mode reproduces the one-way nearest-sample test and is always
        used on the reserved outer planes for comparisons across versions.
        """
        grid_step = _grid(grid_step)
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
                if not legacy:
                    # Resolve geometric ties consistently when reversing the trace.
                    ties = np.flatnonzero(dist == dist[i])
                    if len(ties) > 1:
                        i = min(ties, key=lambda t: tuple(line[local[t]]))
                        if np.sum(np.all(line[local[ties]] == line[local[i]], axis=1)) > 1:
                            break
                indices.append(int(local[i]))
                distances.append(dist[i])
            if len(indices) != len(q):
                continue
            # Require monotonicity and a short connected subarc, in either orientation.
            steps = np.diff(indices)
            if np.any(steps < 0) and np.any(steps > 0):
                continue
            lo, hi = sorted((indices[0], indices[-1]))
            s = arc(line[lo:hi+1])
            if (hi == lo or np.diff(s).max() > 1.5 * grid_step
                    or not .7 <= s[-1] / arc(q)[-1] <= 1.35):
                continue
            out.append(Support(int(row), float(max(distances)), indices[0], indices[-1]))
        if legacy:
            return min(out, key=lambda w: w.error, default=None)
        if len(out) != 1:
            return None
        witness = out[0]
        # Even an incomplete second trace can explain an observed endpoint better.
        for k in (0, 1, -2, -1):
            own = owners[k] == witness.row
            if not np.all(own):
                d = np.linalg.norm(self.tree.data[ids[k]] - q[k], axis=1)
                if d[~own].min() <= d[own].min():
                    return None
        lo, hi = sorted((witness.start, witness.end))
        subarc = self.lines[witness.row][lo:hi+1]
        corridor = p.corridor()
        witness.error = max(witness.error, _max_vertex_distance(subarc, corridor),
                            _max_vertex_distance(corridor, subarc))
        return witness if witness.error <= radius else None


def screen(three, *, legacy=False, grid_step=2):
    """Input contains the central plane and one neighbor on each side only."""
    left, mid, right = three
    candidates_here = candidates(mid[1], legacy=legacy, grid_step=grid_step)
    near = [Plane(plane[1]) for plane in (left, right)]
    return [(p, tuple(index.witness(p, legacy=legacy, grid_step=grid_step) for index in near))
            for p in candidates_here]


def audit(slab, *, legacy=False, grid_step=2):
    rows = screen(slab[1:4], legacy=legacy, grid_step=grid_step)
    outer = [Plane(plane[1]) for plane in (slab[0], slab[4])]
    return [(p, near, tuple(index.witness(p, 10., legacy=True, grid_step=grid_step) for index in outer))
            for p, near in rows]
