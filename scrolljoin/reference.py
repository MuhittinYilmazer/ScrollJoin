"""Check a frozen queue against connected slices of separately supplied surface meshes."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .benchmark import add
from .core import arc, screen, _max_vertex_distance
from .patches import load_patch, intersect, densify
from .source import unpack_slab


class Reference:
    """Index each unbranched intersection separately. A patch can wrap several times."""
    def __init__(self, paths):
        self.paths = [densify(p) for p in paths]
        sizes = np.array([len(p) for p in self.paths], int)
        self.start = np.cumsum(sizes) - sizes
        self.owner = np.repeat(np.arange(len(sizes)), sizes)
        points = np.concatenate(self.paths) if self.paths else np.empty((0, 2))
        self.tree = cKDTree(points)

    def measure(self, proposal, shift=(0., 0.), radius=10.):
        """Return endpoint proximity, best local path discrepancy and supporting polyline."""
        tips = np.array([proposal.a.point, proposal.b.point]) + shift
        distances = self.tree.query(tips)[0]
        best, segment = float('inf'), None
        if distances.max() <= radius:
            q = densify(proposal.corridor() + shift)
            a, b = self.tree.query_ball_point(q[[0, -1]], radius)
            common = set(self.owner[a]).intersection(self.owner[b])
            for row in sorted(common):
                # The same surface may pass through the search area repeatedly.
                # Compare only short subarcs between the two measured anchors.
                def nearest(hits, pt):
                    selected = np.asarray(hits, int)[self.owner[hits] == row]
                    return int(selected[np.argmin(np.linalg.norm(self.tree.data[selected]-pt, axis=1))]
                               - self.start[row])
                start, end = nearest(a, q[0]), nearest(b, q[-1])
                lo, hi = sorted((start, end))
                path = self.paths[row][lo:hi+1]
                if hi == lo or not .70 <= arc(path)[-1] / arc(q)[-1] <= 1.35:
                    continue
                aligned = path if start < end else path[::-1]
                # Match the entire measured and interpolated path in both directions.
                err = max(_max_vertex_distance(q, aligned), _max_vertex_distance(aligned, q),
                          np.linalg.norm(q[0]-aligned[0]), np.linalg.norm(q[-1]-aligned[-1]),
                          distances.max())
                if err < best:
                    best, segment = float(err), aligned
        return float(distances.min()), float(distances.max()), best, segment


def rank(rows):
    fixed = [p for p, near in rows if all(near)]
    k = len(fixed)
    def offset(item):
        return min((w.error for w in item[1] if w), default=float('inf'))
    return {
        'all': [p for p, _ in rows],
        'geometry': sorted([p for p, _ in rows], key=lambda p: p.cost)[:k],
        'best_near': [p for p, _ in sorted(rows, key=offset)[:k]],
        'both': fixed,
    }


def score(rows, reference, example=None):
    def evaluate(p):
        a, b, e, trace = reference.measure(p)
        if example is not None:
            example(p, a, b, e, trace)
        return a, b, e

    choices = rank(rows)
    measurements = {id(p): evaluate(p) for p in choices['all']}
    result = {}
    for method, subset in choices.items():
        counts = {'n': len(subset)}
        for tol in (3, 6, 10):
            for k, label in enumerate(('one_tip', 'two_tips', 'path')):
                counts[f'{label}_{tol}'] = sum(measurements[id(p)][k] <= tol for p in subset)
        # A spatial shift breaks local correspondence but can still hit a nearby wrap.
        if method != 'all':
            for dy in (-32, 32):
                counts[f'shift_y_{dy}'] = sum(reference.measure(p, (dy, 0.))[2] <= 6
                                               for p in subset)
        result[method] = counts
    return result


def evaluate(paths, patch_dirs, grid_step=2, observer=None):
    patches = [load_patch(d) for d in patch_dirs]
    if not patches or not paths:
        raise ValueError('Supply at least one mesh and one slab of the same volume')
    if len({p.stem.rsplit('-', 1)[0] for p in paths}) > 1:
        raise ValueError('Use one volume per comparison')
    results, seen = [], set()
    for path in sorted(paths):
        with np.load(path, allow_pickle=False) as data:
            slab = unpack_slab(data)
        z = slab[2][0]
        if z in seen:
            raise ValueError('Duplicate center')
        seen.add(z)
        # Freeze both selections without reading the reference cross-section.
        queues = {name: screen(slab[1:4], legacy=old, grid_step=grid_step)
                  for name, old in [('v01', True), ('v02', False)]}
        ref = Reference([line for patch in patches for line in intersect(patch, z)])
        row = {'centers': 1, 'centers_with_mesh': int(bool(ref.paths))}
        for name, queue in queues.items():
            hook = observer(z, name, queue) if observer is not None else None
            row[name] = score(queue, ref, hook)
        results.append(row)
        print('Checked', len(results), 'centers', flush=True)
    return add(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--patches', nargs='+', type=Path, required=True)
    parser.add_argument('--grid-step', type=int, choices=(2, 4), default=2)
    parser.add_argument('-o', '--output', type=Path, default=Path('reference.json'))
    args = parser.parse_args()
    result = evaluate(list(args.cache.glob('*.npz')), args.patches, args.grid_step)
    args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
