"""Propose links between disconnected XY rows using witnessed return walks.

No mesh or annotations enter this module. Positions are native YX coordinates.
All intervals refer to actual row samples, inclusive and in traversal order.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .flow import flow, review_walk
from .ribbon import STEP, TraceField, _dot, _unit, review_gate


LENGTHS = (128, 192, 256, 384, 512)
RETURN_LIMIT = 3.
WITNESS_LIMIT = 6.


def components(lines):
    """Connect rows sharing any exact sampled point, including interior points."""
    points = np.concatenate(lines)
    owner = np.repeat(np.arange(len(lines)), list(map(len, lines)))
    order = np.lexsort(points.T)
    matches = (points[order[1:]] == points[order[:-1]]).all(axis=1)
    a, b = owner[order[:-1][matches]], owner[order[1:][matches]]
    graph = csr_matrix((np.ones(len(a)), (a, b)), shape=(len(lines), len(lines)))
    return connected_components(graph, directed=False)[1]


@dataclass(frozen=True)
class Witness:
    plane: int
    row: int
    first: int
    last: int
    distance: float


@dataclass
class Link:
    """A measured source interval, a measured destination and a proposed path."""
    seed: int
    row: int
    side: int
    recipient: int
    first: int
    last: int
    pair: tuple[int, int]
    length: int
    error: float
    witnesses: tuple[Witness, ...]
    gap: bool
    path: np.ndarray
    back: np.ndarray

    def observed(self, slab):
        """Return both measurements separately, excluding the proposed path."""
        lines = slab[2][1]
        original = lines[self.row]
        source = original[-9:] if self.side else original[:9][::-1]
        sign = 1 if self.last > self.first else -1
        indices = np.arange(self.first, self.last + sign, sign)
        return source.copy(), lines[self.recipient][indices].copy()

    @property
    def passes(self):
        return self.error <= RETURN_LIMIT and bool(self.witnesses)


def _history(lines, endpoints):
    result = []
    for row, side in endpoints:
        if (not 0 <= row < len(lines) or side not in (0, 1)
                or len(lines[row]) < 9):
            raise ValueError('Expected a center row with nine samples and side 0 or 1')
        line = lines[row]
        result.append(line[-9:] if side else line[:9][::-1])
    points = np.array(result, dtype=float)
    if not np.isfinite(points).all() or np.any(np.linalg.norm(
            points[:, -1] - points[:, 0], axis=1) < 1.e-6):
        raise ValueError('Expected finite, distinct incoming chord endpoints')
    return points


def _spanning(field, slab, source, path):
    """Collect single-row support for every prefix, allowing slight backtracking."""
    probe = np.concatenate((source, path[:, 1:]), axis=1)
    support = {}
    for plane in (0, 1, 3, 4):
        sizes = np.array(list(map(len, slab[plane][1])))
        starts = sizes.cumsum()-sizes
        owner = np.repeat(np.arange(len(sizes)), sizes)
        distance, index = field.trees[plane].query(probe)
        rows = owner[index]
        span = np.abs(index-index[:, :1])
        travel = np.abs(np.diff(index, axis=1)).cumsum(axis=1)
        for length in LENGTHS:
            end = 8 + length//STEP
            progress = span[:, end]
            maximum = distance[:, :end+1].max(axis=1)
            ok = ((maximum <= WITNESS_LIMIT)
                  & (rows[:, :end+1] == rows[:, :1]).all(axis=1)
                  & (span[:, 4] >= 2)
                  & (progress >= .27*length)
                  & (progress <= .66*length+12)
                  & (travel[:, end-1] <= progress+4))
            for k in np.flatnonzero(ok):
                row = int(rows[k, 0])
                a, b = index[k, [0, end]] - starts[row]
                support.setdefault((k, length), []).append(
                    Witness(plane, row, int(a), int(b), float(maximum[k])))
    return support


class LinkField:
    """Reuse spatial indices for multiple batches of directed center-row ends."""

    def __init__(self, slab):
        self.slab = slab
        self.lines = slab[2][1]
        self.field = TraceField(slab)
        self.component = components(self.lines)
        sizes = np.array(list(map(len, self.lines)))
        self.starts = sizes.cumsum()-sizes
        self.owner = np.repeat(np.arange(len(sizes)), sizes)

    def adaptive_lengths(self, endpoints):
        """Longest Flow 0.4 gate pass. Zero means the tip failed every gate."""
        result = np.zeros(len(endpoints), dtype=int)
        if len(endpoints):
            source = _history(self.lines, endpoints)
            for length in (1024, 512, 256):
                active = np.flatnonzero(result == 0)
                if not len(active):
                    break
                _, error, weak = review_walk(
                    self.field, source[active, 0], source[active, -1], length)
                result[active[review_gate(error, weak)]] = length
        return result

    def candidates(self, endpoints):
        """Return all supported destinations before applying the two link gates.

        Each input pair is (center row, side), with 0 denoting the first sample
        and 1 the last. The second output counts exclusions by tip and horizon.
        """
        counts = dict(attempts=0, unsupported=0, same_component=0, collapsed=0,
                      candidates=0)
        if not len(endpoints):
            return [], counts
        endpoints = np.asarray(endpoints)
        if endpoints.shape != (len(endpoints), 2) or endpoints.dtype.kind not in 'iu':
            raise ValueError('Expected integer row and side pairs')
        source = _history(self.lines, endpoints)
        path = flow(self.field, source[:, 0], source[:, -1], LENGTHS[-1])
        witness = _spanning(self.field, self.slab, source, path)
        tree = self.field.trees[2]
        distance, index = tree.query(path)
        owner = self.owner[index]
        heading = _unit(np.gradient(path, axis=1))
        alignment = np.abs(_dot(heading, self.field.tangents[2][index]))
        source_group = self.component[endpoints[:, 0]]
        links = []
        for length in LENGTHS:
            last = length//STEP
            window = slice(last-6, last+1)
            receiver = owner[:, last]
            segment = index[:, window]
            delta = segment[:, -1]-segment[:, 0]
            direction = np.sign(delta)
            aligned = ((distance[:, window].max(axis=1) <= 4.)
                       & (alignment[:, window].min(axis=1) >= .8)
                       & (owner[:, window] == receiver[:, None]).all(axis=1)
                       & (np.abs(delta) >= 8) & (np.abs(delta) <= 15)
                       & ((direction[:, None]*np.diff(segment, axis=1)) >= 0).all(axis=1))
            same = self.component[receiver] == source_group
            counts['attempts'] += len(endpoints)
            counts['unsupported'] += int((~aligned).sum())
            counts['same_component'] += int((aligned & same).sum())
            k = np.flatnonzero(aligned & ~same)
            if not len(k):
                continue
            end = tree.data[segment[k, -1]]
            inside = tree.data[segment[k, -1] - 8*direction[k]]
            valid = np.linalg.norm(inside-end, axis=1) >= 1.e-6
            counts['collapsed'] += int((~valid).sum())
            k, end, inside = k[valid], end[valid], inside[valid]
            if not len(k):
                continue
            back = self.field._walk(2*end-inside, end, 'flow', length=length)[0]
            diff = np.linalg.norm(back[:, ::-1]-path[k, :last+1], axis=2)
            missing = distance[k, :last+1] > 6.
            gaps = np.lib.stride_tricks.sliding_window_view(missing, 5, axis=1)
            gaps = gaps.all(axis=2).any(axis=1)
            for j, i in enumerate(k):
                row, side = map(int, endpoints[i])
                dest = int(receiver[i])
                first, stop = segment[i, [0, -1]] - self.starts[dest]
                pair = tuple(sorted((int(source_group[i]), int(self.component[dest]))))
                links.append(Link(int(i), row, side, dest, int(first), int(stop), pair,
                                  length, float(diff[j].max()),
                                  tuple(witness.get((i, length), ())), bool(gaps[j]),
                                  path[i, :last+1].copy(), back[j].copy()))
        counts['candidates'] = len(links)
        return links, counts


def first_per_tip(links):
    """Select one passing horizon per tip. Input order is preserved."""
    selected = {}
    for link in links:
        if link.seed not in selected or link.length < selected[link.seed].length:
            selected[link.seed] = link
    return list(selected.values())


def propose(slab, *, limit=512, residual=True, unique=True):
    """Blind private review list. Sample tips deterministically, without a mesh.

    The default only considers tips that fail all three Flow 0.4 gates.
    Keep the lowest return error for each unordered center component pair.
    These review-specific filters differ from the directed benchmark.
    """
    from .ribbon_review import endpoints

    field = LinkField(slab)
    tips = [(r, int(sign > 0)) for r, _, sign in endpoints(field.lines, limit)]
    if residual:
        tips = [tip for tip, length in zip(tips, field.adaptive_lengths(tips))
                if length == 0]
    candidates, _ = field.candidates(tips)
    offers = first_per_tip(link for link in candidates if link.passes)
    ordered = sorted(offers, key=lambda x: (x.error, x.seed, x.length))
    if not unique:
        return ordered
    result = {}
    for link in ordered:
        result.setdefault(link.pair, link)
    return list(result.values())
