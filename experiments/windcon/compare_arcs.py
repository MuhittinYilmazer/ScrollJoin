"""Evaluate CT paths and machine tracks in the same Windcon crops.

All paths stay local. The score function alone sees annotation coordinates
after the crop box is determined. Each ROI has its own Windcon run.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from windcon import annotations, evaluate as ev

from scrolljoin.flow import review_walk
from scrolljoin.ribbon import _read, review_gate
from scrolljoin.flanks import Flanks, inside, length, portions
if __package__:
    from .controls import volume
else:
    from controls import volume

PLANE = {12418: 12420, 10604: 10604, 10343: 10340, 14068: 14068,
         7888: 7892, 13000: 12996, 13500: 13500}


def same_length(paths, budget):
    """Exploratory input control. Longest whole paths first, no labels."""
    kept = []
    for p in sorted(paths, key=length, reverse=True):
        size = length(p)
        if size <= budget:
            kept.append(p)
            budget -= size
    return kept


class Crop(Flanks):
    def extensions(self, box):
        ends = [r[-17:] for p in self.rows(2, box) if len(p) >= 17 for r in (p, p[::-1])
                if inside(r[-1:], box)[0] and np.linalg.norm(r[-1]-r[-9]) > 0]
        if not ends:
            return []
        pts = np.array(ends)
        walks, reverse, weak = review_walk(self.field, pts[:, -9, ::-1], pts[:, -1, ::-1], 256)
        out = []
        for i in np.flatnonzero(review_gate(reverse, weak)):
            p = walks[i, :, ::-1]
            extra = np.stack([.5*(p[:-1]+p[1:]), p[1:]], axis=1).reshape(-1, 2)
            run = np.concatenate((ends[i], extra))
            out.extend(portions(run, inside(run, box)))
        return out

    def generate(self, box, z, ct):
        planes = [[r for p in self.rows(k, box) for r in portions(p, inside(p, box))]
                  for k in range(5)]
        raw = planes[2]
        flank = self.paired(box, z, guard=False)
        guarded = self.paired(box, z)
        flow = self.extensions(box)
        return dict(raw=raw, five=sum(planes, []), plus_flanks=raw+flank,
                    plus_flow=raw+flow, windcon=ct, plus_windcon=raw+ct,
                    combined=raw+ct+flank, guarded=raw+guarded, guarded_combined=raw+ct+guarded,
                    limited_ct=raw+same_length(ct, sum(map(length, flank))),
                    limited_side=raw+same_length(planes[1]+planes[3], sum(map(length, flank))))


def score(arc, paths):
    s = ev.ArcScore(arc.name, arc.z, arc.length, crop_paths_px=sum(map(length, paths)))
    spans = []
    for p in paths:
        anchor = ev.claim_anchor(p, arc.xy, 3., 5)
        if anchor is None:
            continue
        r = ev.score_path(p, anchor, arc.xy, 6., 3)
        s.claims += 1
        s.correct += r.correct
        s.wrong += r.wrong
        s.departures += r.departures
        spans.append((r.s_lo, r.s_hi))
    s.covered = ev._union_length(spans)
    return s


def report(arcs, slab_loader, ct_loader):
    stats = defaultdict(lambda: defaultdict(list))
    for i, arc in sorted(enumerate(arcs), key=lambda pair: pair[1].z):
        box = ev.arc_box(arc, 128)
        ct = ct_loader(i, arc.z, box)
        paths = slab_loader(PLANE[arc.z]).generate(box, arc.z, ct)
        split = 'development' if arc.z in (12418, 10604) else 'replication'
        for name, curves in paths.items():
            row = score(arc, curves)
            stats[split][name].append(row)
            stats[str(arc.z)][name].append(row)
    return {k: {name: dict(**ev.summarize_auto(rows),
                           traced_px=sum(r.crop_paths_px for r in rows),
                           total_arc_px=sum(r.arc_length for r in rows))
                for name, rows in group.items()} for k, group in stats.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations', type=Path)
    parser.add_argument('slabs', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    vol = volume()
    arcs = ev.flat_z_arcs(annotations.load_collections(args.annotations))

    @lru_cache(maxsize=1)
    def slab(z):
        return Crop(_read(args.slabs/f'Paris4-{z}.npz'))

    def trace(i, z, box):
        img = ev.read_crop(vol, z, *box, 2)
        field = ev.SliceField(img, ev.TraceParams())
        return [p.xy + [box[0], box[2]] for p in ev.trace_region(field, min_length=40)]

    result = report(arcs, slab, trace)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
