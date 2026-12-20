"""Transfer paired surface traces to an intermediate XY section.

Input polylines in the slab are measured YX samples. Outputs are inferred
XY coordinates, never verified observations or winding labels.
"""
import numpy as np

from .ribbon import TraceField


def inside(p, box):
    x, right, y, bottom = box
    return (p[:, 0] >= x) & (p[:, 0] < right) & (p[:, 1] >= y) & (p[:, 1] < bottom)


def length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def portions(p, mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return [p[i:j] for i, j in edges if j-i >= 15 and length(p[i:j]) >= 40]


class Flanks:
    """Index once per slab. All exposed polylines are XY in the CT frame."""

    def __init__(self, slab, *, field=None):
        self.field = TraceField(slab) if field is None else field
        self.cuts = [np.cumsum(list(map(len, lines))) for _, lines, _ in slab]
        self.slab = slab

    def rows(self, k, box):
        hits = np.flatnonzero(inside(self.field.trees[k].data[:, ::-1], box))
        for row in np.unique(np.searchsorted(self.cuts[k], hits, side='right')):
            yield self.slab[k][1][row][:, ::-1].astype(float)

    def paired(self, box, z, *, guard=True):
        """Interpolate contiguous corresponding runs in a half-open (x0,x1,y0,y1) crop."""
        return [mid for mid, _ in self.matched(box, z, guard=guard)]

    def matched(self, box, z, *, guard=True):
        """Return inferred paths and the same samples on the lower donor, in XY."""
        if len(box) != 4 or not np.isfinite(box).all() or not np.isfinite(z):
            raise ValueError('Invalid crop or depth')
        f = self.field
        lo, center, hi = f.trees[1:4]
        a = (z - f.z + 8) / 16
        if not 0 <= a <= 1:
            raise ValueError('Target outside bracketing planes')
        x, right, y, bottom = box
        nearby = (x-6, right+6, y-6, bottom+6)
        ix = np.flatnonzero(inside(lo.data[:, ::-1], nearby))
        if not len(ix):
            return []
        p = lo.data[ix]
        dist, j = hi.query(p)
        q = hi.data[j]
        ret = np.linalg.norm(lo.data[lo.query(q)[1]]-p, axis=1)
        align = np.abs((f.tangents[1][ix]*f.tangents[3][j]).sum(1))
        xy = ((1-a)*p+a*q)[:, ::-1]
        ok = (dist <= 6) & (ret <= 3) & (align >= .95) & inside(xy, box)
        left = np.searchsorted(self.cuts[1], ix, side='right')
        right = np.searchsorted(self.cuts[3], j, side='right')
        breaks = (np.diff(ix) != 1) | (np.diff(left) != 0) | (np.diff(right) != 0)
        if guard:
            # Prevent a jump to a different branch within one self-near donor.
            breaks |= np.abs(np.diff(j)) > 3
        spans = np.split(np.arange(len(ix)), np.flatnonzero(breaks)+1)
        result = []
        for take in spans:
            if len(take) < 15:
                continue
            edges = np.flatnonzero(np.diff(np.r_[False, ok[take], False])).reshape(-1, 2)
            for i, j in edges:
                ids = take[i:j]
                if len(ids) < 15:
                    continue
                run = xy[ids]
                if length(run) >= 40 and (center.query(run[:, ::-1])[0] > 4).sum() >= 10:
                    result.append((run, p[ids, ::-1]))
        return result
