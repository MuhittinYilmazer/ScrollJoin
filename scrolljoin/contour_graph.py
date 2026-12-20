"""A center-plane control that connects whole traces by minimum-cost cubic joins.

The search never sees a reference surface, adjacent depth, or measured target.
It follows the observed row at a seed and can change rows only at a tip.
"""
import heapq

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-12)


def _dot(x, y):
    return np.sum(x*y, axis=-1)


def _sample(seq, length):
    """Smooth quantization noise before measuring arclength. Keep the seed fixed."""
    if len(seq) < 2:
        return None
    # This predictor is for the two-voxel XY lattice in the Paris 4 cache.
    curve = gaussian_filter1d(seq, 9., axis=0, mode='nearest')
    curve[[0, -1]] = seq[[0, -1]]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    if arc[-1] < length:
        return None
    keep = np.r_[True, np.diff(arc) > 0.]
    grid = np.arange(0, length+1, 4)
    return np.column_stack([np.interp(grid, arc[keep], y[keep]) for y in curve.T])


class FragmentGraph:
    """Each row has two oriented ends. Entering end b means leaving end b^1."""

    def __init__(self, lines):
        if not len(lines) or any(len(row) < 2 for row in lines):
            raise ValueError('Expected nonempty tracks, each with at least two samples')
        sizes = np.array(list(map(len, lines)))
        self.stops = sizes.cumsum()
        self.starts = self.stops - sizes
        self.points = np.vstack(lines).astype(float)
        if self.points.shape != (self.stops[-1], 2):
            raise ValueError('Expected XY section traces in YX order')
        self.index = cKDTree(self.points)
        ends = np.column_stack((self.starts, self.stops-1)).ravel()
        step = np.tile([1, -1], len(lines))
        # Estimate tangents a few samples back from noisy fork junctions.
        cap = np.repeat(sizes-1, 2)
        self.trim = np.minimum(3, cap//3)
        inside = ends + self.trim*step
        support = inside + np.minimum(12, cap-self.trim)*step
        self.anchor = self.points[inside]
        self.tangent = _unit(self.anchor-self.points[support])
        self.tips = self.points[ends]
        self.lookup = cKDTree(self.tips)
        self.cache = {}

    def _seed(self, tail, tip):
        # A single measured point may be shared by different branches.
        candidates = []
        for i in self.index.query_ball_point(tip, 1.e-8):
            row = int(np.searchsorted(self.stops, i, side='right'))
            for sign in (-1, 1):
                j = i-8*sign
                if (self.starts[row] <= j < self.stops[row]
                        and np.array_equal(self.points[j], tail)):
                    candidates.append((i, row, sign))
        return candidates[0] if len(candidates) == 1 else None

    def _connections(self, a):
        if a in self.cache:
            return self.cache[a]
        b = np.asarray(self.lookup.query_ball_point(self.tips[a], 112.), int)
        b = b[b//2 != a//2]
        delta = self.anchor[b]-self.anchor[a]
        length = np.linalg.norm(delta, axis=1)
        u = _unit(delta)
        t, s = self.tangent[a], -self.tangent[b]
        facing = (_dot(t, u) > .47) & (_dot(s, u) > .47) & (_dot(t, s) > .1)
        # Penalize missing length, heading change and asymmetry about the chord.
        # An offset of one pixel at a fork should matter less for a short gap.
        gap = np.linalg.norm(self.tips[b]-self.tips[a], axis=1)
        turn = np.linalg.norm(t-s, axis=1)
        drift = np.linalg.norm(.5*(t+s)-u, axis=1)
        tolerance = .13 + 1.3/np.maximum(length, 1.)
        cost = (.3 + gap/20. + (turn/.4)**2/(1.+length/80.)
                + (drift/tolerance)**2/(1.+length/100.))
        result = sorted(zip(cost[facing].tolist(), b[facing].tolist()))[:4]
        self.cache[a] = result
        return result

    def _append(self, seq, a, b):
        # Keep at least the seed even if the first measured row is almost spent.
        seq = seq[:max(1, len(seq)-self.trim[a])]
        row = self.points[self.starts[b//2]:self.stops[b//2]]
        other = (row if b%2 == 0 else row[::-1])[self.trim[b]:]
        delta = other[0]-seq[-1]
        d = np.linalg.norm(delta)
        t = np.linspace(0., 1., max(2, int(np.ceil(d/2.2))+1))[1:-1, None]
        bridge = (seq[-1] + t*t*(3.-2.*t)*delta
                  + d*t*(1.-t)*((1.-t)*self.tangent[a]+t*self.tangent[b]))
        return np.vstack((seq, bridge, other))

    def _search(self, seed, length):
        i, row, sign = seed
        seq = (self.points[i:self.stops[row]] if sign > 0
               else self.points[self.starts[row]:i+1][::-1])
        # Bounded uniform-cost search, with no revisits to the same source row.
        queue = [(0., (2*row+int(sign > 0),), seq)]
        for _ in range(100):
            if not queue:
                break
            cost, route, seq = heapq.heappop(queue)
            path = _sample(seq, length)
            if path is not None:
                return cost, path
            a = route[-1]
            for w, b in self._connections(a):
                if all(q//2 != b//2 for q in route):
                    new = self._append(seq, a, b)
                    heapq.heappush(queue, (cost+w, route+(b^1,), new))
        return np.inf, None

    def grow(self, tail, tip, length=1024):
        """Return paths, completion mask and costs for observed eight-edge chords.

        Incomplete requests get infinite cost and constant finite padding. Always
        apply the mask before evaluating, drawing or exporting a prediction.
        """
        tail, tip = np.asarray(tail, float), np.asarray(tip, float)
        if (tip.ndim != 2 or tip.shape[1] != 2 or tail.shape != tip.shape
                or not np.isfinite([tail, tip]).all() or not isinstance(length, (int, np.integer))
                or length <= 0 or length%4):
            raise ValueError('Expected finite N x 2 seeds and a positive multiple of four')
        path = np.repeat(tip[:, None, :], 1+length//4, axis=1)
        cost = np.full(len(tip), np.inf)
        for h, (t, p) in enumerate(zip(tail, tip)):
            seed = self._seed(t, p)
            if seed is None:
                continue
            cost[h], q = self._search(seed, length)
            if q is not None:
                path[h] = q
        return path, np.isfinite(cost), cost
