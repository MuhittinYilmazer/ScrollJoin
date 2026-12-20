"""Check overlap in the two real gated queues, without reference information."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from scrolljoin.ribbon import TraceField, _read
from scrolljoin.ribbon_review import queue


def overlap(cases):
    prior = []
    shared = 0
    for case in cases:
        path = np.asarray(case['path'])
        if prior:
            shared += (cKDTree(np.concatenate(prior)).query(path[::4])[0] <= 6).sum()
        prior.append(path)
    return int(shared)


def audit(folder):
    names = ('learned', 'coverage')
    shared = dict.fromkeys(names, 0)
    slots = unequal = wins = losses = depths = 0
    for p in sorted(folder.glob('*.npz')):
        if p.name.startswith('lines-'):
            continue
        slab = _read(p)
        field = TraceField(slab)
        orders = [queue(slab, field, count=12, limit=512, rank=name) for name in names]
        n = min(map(len, orders))
        unequal += len(orders[0]) != len(orders[1])
        slots += n
        counts = [overlap(a[:n]) for a in orders]
        for name, count in zip(names, counts):
            shared[name] += count
        wins += counts[1] < counts[0]
        losses += counts[1] > counts[0]
        depths += 1
    if not depths:
        raise ValueError('No slabs')
    return dict(depths=depths, unequal=unequal, slots=slots, probes=slots*65,
                overlap=shared, win_tie_loss=[wins, depths-wins-losses, losses])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2))
