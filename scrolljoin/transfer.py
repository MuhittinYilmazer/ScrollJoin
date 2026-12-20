"""Train on artificial gaps in four M7 volumes, test on a separate Paris 4 volume."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .benchmark import add
from .core import screen
from .paris import PATCHES, PILOT, REPEAT
from .source import FIRST, unpack_slab


def cut(plane, seed, drop):
    """One independent gap per long line, with a possible missing partner.

    Randomize fragment order so source-row adjacency cannot identify a match.
    Keep the same cut locations and missing-side draws for both conditions.
    """
    if not 0 <= drop <= 1:
        raise ValueError('Invalid removal probability')
    z, lines, _ = plane
    rng = np.random.default_rng(seed)
    fragments = []
    pairs = orphans = 0
    for row, line in enumerate(lines):
        if len(line) < 64:
            fragments.append((line, None, None))
            continue
        width = int(rng.integers(4, 25))
        i = int(rng.integers(20, len(line) - width - 19))
        side, lose = int(rng.integers(2)), rng.random() < drop
        if not lose or side != 0:
            fragments.append((line[:i], 1, row))
        if not lose or side != 1:
            fragments.append((line[i+width:], 0, row))
        pairs += int(not lose)
        orphans += int(lose)
    rng.shuffle(fragments)
    labels = {(i, side): row for i, (_, side, row) in enumerate(fragments) if side is not None}
    return (z, [p for p, _, _ in fragments], np.arange(len(fragments))), labels, pairs, orphans


def outcome(p, labels):
    """Return 1 for the original interval, 0 for another mate, -1 for two natural tips."""
    a, b = [labels.get((e.row, e.side)) for e in (p.a, p.b)]
    return -1 if a is None and b is None else int(a == b)


FEATURES = ('drift', 'turn', 'worst_projection_loss', 'one_or_more', 'both',
            'best_closeness', 'second_closeness')


def features(p, near):
    # Invariant to translation, rotation, endpoint exchange and neighbor order.
    u = (p.b.point - p.a.point) / p.gap
    v, w = p.a.outward, -p.b.outward
    errors = sorted(6. - s.error if s else 0. for s in near)
    return (np.linalg.norm(u - .5 * (v + w)), 1. - v @ w,
            1. - min(u @ v, u @ w), float(any(near)), float(all(near)),
            errors[1], errors[0])


@dataclass
class Batch:
    x: np.ndarray
    cost: np.ndarray
    y: np.ndarray
    pairs: int
    orphans: int


def examples(three, seed, drop):
    center, labels, pairs, orphans = cut(three[1], seed, drop)
    rows = screen((three[0], center, three[2]))
    x = np.array([features(p, near) for p, near in rows]).reshape(-1, len(FEATURES))
    cost = np.array([p.cost for p, _ in rows])
    return Batch(x, cost, np.array([outcome(p, labels) for p, _ in rows], int), pairs, orphans)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        slab = unpack_slab(data)
    if not np.all(np.diff([p[0] for p in slab]) == 8):
        raise ValueError('This experiment requires eight-voxel slab spacing')
    return slab[1:4]


def training_batch(path):
    three = load(path)
    return examples(three, three[1][0] + 7351, .30)


def fit(x, y):
    """L2-regularized logistic regression on known outcomes, unit penalty, free intercept."""
    valid = y >= 0
    x, y = x[valid], y[valid]
    if set(y) != {0, 1} or not np.isfinite(x).all():
        raise ValueError('Training requires finite features and both outcome classes')
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1.
    a = np.column_stack(((x - x.mean(axis=0)) / scale, np.ones(len(x))))

    def loss(b):
        logits = a @ b
        penalty = .5 * (b[:-1] @ b[:-1])
        value = np.sum(np.logaddexp(0., logits) - y * logits) + penalty
        grad = a.T @ (expit(logits) - y) + np.r_[b[:-1], 0.]
        return value, grad

    result = minimize(loss, np.zeros(a.shape[1]), jac=True, method='L-BFGS-B',
                      options={'ftol': 1e-12, 'maxiter': 500})
    if not result.success:
        raise RuntimeError(result.message)
    # The intercept and centering constant do not affect rank.
    return result.x[:-1] / scale


def train(batches):
    x = np.vstack([b.x for b in batches])
    y = np.concatenate([b.y for b in batches])
    stats = dict(exact=int(sum(y == 1)), failed=int(sum(y == 0)), omitted=int(sum(y == -1)))
    return {'learned_geometry': fit(x[:, :3], y), 'learned': fit(x, y)}, stats


def choose(x, cost, models):
    """Return equal-length lists without access to labels or hidden locations."""
    k = int(x[:, 4].sum())
    orders = dict(geometry=np.argsort(cost, kind='stable'),
                  one_then_cost=np.lexsort((cost, -x[:, 3])),
                  guarded=np.flatnonzero(x[:, 4]))
    for name, weights in models.items():
        orders[name] = np.lexsort((cost, -(x[:, :len(weights)] @ weights)))
    return {name: ids[:k] for name, ids in orders.items()}


def score(batch, models):
    result = {'pairs': batch.pairs, 'orphans': batch.orphans, 'eligible': len(batch.y)}
    for group, mask in [('all', np.ones(len(batch.y), bool)), ('known_only', batch.y >= 0)]:
        answers = batch.y[mask]
        lists = choose(batch.x[mask], batch.cost[mask], models)
        result[group] = {}
        for name, ids in lists.items():
            y = answers[ids]
            result[group][name] = dict(slots=len(y), exact=int(sum(y == 1)),
                                       failed=int(sum(y == 0)), unknown=int(sum(y < 0)))
    return result


def natural(three, models, directory):
    """Freeze all lists on unmodified tracks before accessing the mesh slices."""
    from .patches import intersect, load_patch
    from .reference import Reference

    rows = screen(three)
    x = np.array([features(p, near) for p, near in rows]).reshape(-1, len(FEATURES))
    costs = np.array([p.cost for p, _ in rows])
    selections = choose(x, costs, models)
    z = three[1][0]
    ref = Reference([line for name in PATCHES for line in intersect(load_patch(directory/name), z)])
    measured = {i: ref.measure(rows[i][0])[:3] for i in set().union(*selections.values())}
    result = {}
    for name, ids in selections.items():
        counts = dict(slots=len(ids))
        for tol in (3, 6, 10):
            for j, event in enumerate(('one_tip', 'two_tips', 'path')):
                counts[f'{event}_{tol}'] = sum(measured[i][j] <= tol for i in ids)
        result[name] = counts
    return result


def evaluate(args):
    path, models, directory = args
    three = load(path)
    result = {f'drop_{d}': score(examples(three, three[1][0] + 7351, d/100), models)
              for d in (0, 30)}
    result['natural'] = natural(three, models, directory)
    return result


def inputs(folder, expected):
    files = sorted(Path(folder).glob('*.npz'))
    found = {}
    for path in files:
        volume, center = path.stem.rsplit('-', 1)
        with np.load(path, allow_pickle=False) as data:
            z = int(data['z'][2])
        if int(center) != z or z in found.setdefault(volume, set()):
            raise ValueError('Incorrect or repeated center')
        found[volume].add(z)
    if found != expected:
        raise ValueError('Unexpected volumes or centers. Use the fixed split.')
    return files


def run(training, pilot, repeat, workers=1):
    expected = {s: {8524, 11124, 13724} for s in FIRST}
    expected['PHerc0826'] = {8348, 10828, 13308}
    train_paths = inputs(training, expected)
    tests = {'pilot': inputs(pilot, {'Paris4': set(PILOT)}),
             'repeat': inputs(repeat, {'Paris4': set(REPEAT)})}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        models, stats = train(list(pool.map(training_batch, train_paths)))
        print('Training finished', stats, flush=True)
        report = {'training': stats}
        for group, paths in tests.items():
            scores = list(pool.map(evaluate, [(p, models, Path(pilot)) for p in paths]))
            report[group] = add(scores)
            for case in ('drop_0', 'drop_30'):
                row = report[group][case]
                for kind in ('all', 'known_only'):
                    diff = [v[case][kind]['learned']['failed'] - v[case][kind]['guarded']['failed']
                            for v in scores]
                    row[kind]['learned_vs_guarded_failures'] = dict(
                        fewer=sum(d < 0 for d in diff), tied=diff.count(0), more=sum(d > 0 for d in diff))
            print('Scored', group, len(paths), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('training', type=Path)
    parser.add_argument('pilot', type=Path)
    parser.add_argument('repeat', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.training, args.pilot, args.repeat, args.workers)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
