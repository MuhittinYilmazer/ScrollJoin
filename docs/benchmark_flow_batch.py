"""Time sequential versus batched review_walk calls on one shared field.

Use the command in docs/flow.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scrolljoin.flow import review_walk
from scrolljoin.ribbon import TraceField, _read


N_PATHS = 64
ATOL = 1.e-10


def endpoints(slab, count=N_PATHS):
    """Choose real right-end or left-end seeds from distinct measured tracks."""
    lines = slab[2][1]
    valid = [i for i, line in enumerate(lines)
             if (len(line) >= 9 and np.linalg.norm(line[-1]-line[-9]) > 1.e-6
                 and np.linalg.norm(line[0]-line[8]) > 1.e-6)]
    if len(valid) < count:
        raise ValueError(f'Need {count} non-degenerate measured tracks; found {len(valid)}')
    chosen = np.linspace(0, len(valid)-1, count, dtype=int)
    rows = np.asarray([valid[i] for i in chosen], dtype=int)
    tail, tip = [], []
    for number, row in enumerate(rows):
        line = lines[row]
        if number % 2:
            tail.append(line[8])
            tip.append(line[0])
        else:
            tail.append(line[-9])
            tip.append(line[-1])
    return np.asarray(tail, float), np.asarray(tip, float)


def sequential(field, tails, tips):
    rows = [review_walk(field, tails[i:i+1], tips[i:i+1])
            for i in range(len(tips))]
    return tuple(np.concatenate([row[k] for row in rows], axis=0) for k in range(3))


def max_difference(a, b):
    return [float(np.max(np.abs(x-y))) for x, y in zip(a, b)]


class _LoggedTree:
    def __init__(self, tree):
        self.tree = tree
        self.data = tree.data
        self.indices = []

    def query(self, *args, **kwargs):
        distance, index = self.tree.query(*args, **kwargs)
        self.indices.append(np.asarray(index).copy())
        return distance, index


def query_index_differences(field, tails, tips):
    """Verify that the batch call returns each serial nearest index in order."""
    original = field.trees
    logged = [_LoggedTree(tree) for tree in original]
    field.trees = logged
    try:
        sequential(field, tails, tips)
        serial = [np.stack([np.asarray(index).reshape(-1) for index in tree.indices])
                  .reshape(len(tips), -1) for tree in logged]
        for tree in logged:
            tree.indices.clear()
        review_walk(field, tails, tips)
        batched = [np.stack([np.asarray(index).reshape(-1) for index in tree.indices], axis=0).T
                   for tree in logged]
        return [int(np.count_nonzero(a != b)) for a, b in zip(serial, batched)]
    finally:
        field.trees = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--slab', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')

    start = perf_counter()
    slab = _read(args.slab)
    load_s = perf_counter()-start
    tails, tips = endpoints(slab)
    start = perf_counter()
    field = TraceField(slab)
    field_s = perf_counter()-start
    review_walk(field, tails[:1], tips[:1])  # warm SciPy and NumPy call paths

    seq_times, batch_times = [], []
    seq_output = bat_output = None
    for repeat in range(args.repeats):
        order = (('sequential', 'batched') if repeat % 2 == 0
                 else ('batched', 'sequential'))
        outputs = {}
        for method in order:
            start = perf_counter()
            outputs[method] = (sequential(field, tails, tips) if method == 'sequential'
                               else review_walk(field, tails, tips))
            elapsed = perf_counter()-start
            (seq_times if method == 'sequential' else batch_times).append(elapsed)
        seq_output, bat_output = outputs['sequential'], outputs['batched']

    exact = [bool(np.array_equal(a, b)) for a, b in zip(seq_output, bat_output)]
    equivalent = [bool(np.allclose(a, b, rtol=0, atol=ATOL))
                  for a, b in zip(seq_output, bat_output)]
    seq_median = float(np.median(seq_times))
    bat_median = float(np.median(batch_times))
    query_diffs = query_index_differences(field, tails, tips)
    report = dict(center_z=int(slab[2][0]), paths=len(tips),

                  load_s=load_s, shared_field_build_s=field_s,
                  repeats=args.repeats,
                  sequential_s=seq_times, batched_s=batch_times,
                  median_sequential_s=seq_median, median_batched_s=bat_median,
                  sequential_per_path_s=seq_median/len(tips),
                  batched_per_path_s=bat_median/len(tips),
                  sequential_paths_per_s=len(tips)/seq_median,
                  batched_paths_per_s=len(tips)/bat_median,
                  speedup=seq_median/bat_median,
                  bitwise_equal=dict(path=exact[0], reverse=exact[1], weakest=exact[2]),
                  allclose_atol_1e_10=dict(path=equivalent[0], reverse=equivalent[1],
                                           weakest=equivalent[2]),
                  max_abs_difference=max_difference(seq_output, bat_output),
                  nearest_index_differences_by_plane=query_diffs)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not all(equivalent) or any(query_diffs):
        raise SystemExit('Sequential and batched query results are not equivalent')


if __name__ == '__main__':
    main()
