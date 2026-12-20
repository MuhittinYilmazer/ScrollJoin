"""Audit the coverage of the official Paris 4 same-winding arcs.

A nearest-plane comparison is a sensitivity check only. The tracks lie on a
sparse depth grid, while the supplied annotations can have fractional Z.
"""
from collections import defaultdict
import json

import numpy as np

from .benchmark import add
from .compare import _compare
from .paris import BASE, TRACKS
from .ribbon import LENGTH, _Section
from .source import Reader, iter_slabs, unpack_slab


def planar(curves):
    """Keep the supplied point order. Separate the eligible planar traces by Z."""
    groups = defaultdict(list)
    for record in curves.values():
        xyz = np.asarray([p['p'] for p in record['points'].values()], float)
        if len(xyz) < 2 or np.ptp(xyz[:, 2]) >= .01:
            continue
        groups[float(xyz[:, 2].mean())].append(xyz[:, 1::-1])
    return groups


def audit():
    reader = Reader(900)
    curves = json.loads(reader.read(BASE, 'same_windings.json'))['collections']
    groups = planar(curves)
    family = np.frombuffer(reader.read(TRACKS, 'family_codes.i8'), np.int8)
    bounds = np.frombuffer(reader.read(TRACKS, 'z_bounds.i32'), '<i4').reshape(-1, 2)
    offsets = np.frombuffer(reader.read(TRACKS, 'offsets.i64'), '<i8')
    xy = np.unique(bounds[(family == 0) & (np.diff(offsets) >= 8), 0])
    windows = np.lib.stride_tricks.sliding_window_view(xy, 5)
    centers = xy[2:-2][(np.diff(windows, axis=1) == 8).all(axis=1)]
    requests, full, exact = defaultdict(list), 0, 0
    for z, lines in groups.items():
        k = int(centers[np.argmin(abs(centers-z))])
        for line in lines:
            if np.linalg.norm(np.diff(line, axis=0), axis=1).sum() >= LENGTH:
                full += 1
                exact += int(abs(k-z) < .01)
                if abs(k-z) <= 4:
                    requests[k].append(_Section([line]))
    results = []
    if requests:
        for pack in iter_slabs(reader, TRACKS, centers=sorted(requests)):
            slab = unpack_slab(pack)
            results.append(_compare(slab, requests[slab[2][0]]))
    return dict(planar=sum(map(len, groups.values())), full=full, exact=exact,
                nearby=add([row for row in results if row]))


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, allow_nan=False))
