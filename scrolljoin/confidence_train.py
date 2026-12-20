"""Fit review ranks on measured short starts, or audit them at fixed depth budgets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .benchmark import add
from .confidence import WIDTH, WEIGHTS, _predict, evidence
from .patches import intersect, load_patch
from .progress import PADDING, smooth_walk
from .raw_track import OFFSETS, _raw
from .ribbon import LENGTH, TraceField, _Section, _read, review_gate
from .ribbon_checks import _landing
from .seed_stability import observed


def fit(x, y):
    """Ridge logistic regression on standardized inputs, unpenalized intercept."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if (x.ndim != 2 or y.shape != (len(x),) or not np.isfinite(x).all()
            or not np.array_equal(np.unique(y), [0., 1.])):
        raise ValueError('Training needs finite features and both binary outcomes')
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1.
    z = (x-mean)/scale

    def loss(w):
        logits = z @ w[1:]+w[0]
        residual = expit(logits)-y
        objective = (np.logaddexp(0., logits)-y*logits).sum() + .5*(w[1:] @ w[1:])
        return objective, np.r_[residual.sum(), z.T @ residual + w[1:]]

    result = minimize(loss, np.zeros(x.shape[1]+1), jac=True, method='L-BFGS-B',
                      options={'gtol': 1.e-8, 'ftol': 1.e-14})
    if not result.success:
        raise RuntimeError(result.message)
    slopes = result.x[1:]/scale
    return np.r_[result.x[0]-mean @ slopes, slopes]


def _walk(field, t, p, mode):
    padded, support = field._walk(t, p, mode, length=LENGTH+PADDING)
    raw = padded[:, :WIDTH]
    back, _ = field._walk(2*raw[:, -1]-raw[:, -5], raw[:, -1], mode)
    reverse = np.linalg.norm(raw-back[:, ::-1], axis=2).max(1)
    windows = np.lib.stride_tricks.sliding_window_view(support[:, :WIDTH-1], 8, axis=1)
    return raw, smooth_walk(padded), reverse, windows.mean(2).min(1)


def sample(slab, patches):
    """Match raw_track.calibrated. Restrict inference to eligible short rows."""
    sections = [_Section(intersect(p, slab[2][0])) for p in patches]
    sections = [s for s in sections if len(s.seeds)]
    if not sections:
        return None
    tip = np.vstack([s.tree.data[s.seeds] for s in sections])
    tail = np.vstack([s.tree.data[s.seeds-16] for s in sections])
    field, lines = TraceField(slab), slab[2][1]
    t, p, valid = observed(field, lines, tip, tail)
    _, enough = _raw(field, lines, tip, tail, t, p, valid, calibrated=True)
    short = valid & ~enough
    if not short.any():
        return None

    inputs = {}
    for mode in ('ribbon', 'flow'):
        raw, smoothed, reverse, weak = _walk(field, t[short], p[short], mode)
        if mode == 'ribbon':
            gate = review_gate(reverse, weak)
            inputs['raw'] = (raw, *evidence(field, raw, reverse))
        inputs[mode] = (smoothed, *evidence(field, smoothed, reverse))

    # Reference continuations become available only for labeling.
    target = np.vstack([s.tree.data[s.seeds[:, None]+OFFSETS] for s in sections])[short]
    cuts = np.cumsum([len(s.seeds) for s in sections])[:-1]
    rows = {}
    for key, (path, x, unsupported) in inputs.items():
        # Preserve original section indices even when only a few rows qualify.
        buf = np.zeros((len(tip), WIDTH, 2))
        buf[short] = path
        metrics = np.vstack([s.measure(q, field.trees[2])
                             for s, q in zip(sections, np.split(buf, cuts))])[short]
        landed = metrics[:, 0] & _landing(path, target)[1]
        rows[key] = (x, np.column_stack((metrics[:, :2], landed)), unsupported)
    return gate, rows


_PATCHES = []


def _init(directories):
    _PATCHES[:] = [load_patch(d) for d in directories]


def _process(path):
    return sample(_read(path), _PATCHES)


def collect(folders, directories, workers):
    paths = [sorted(p.glob('*.npz')) for p in folders]
    if not paths or not all(paths) or not directories or workers < 1:
        raise ValueError('Supply nonempty caches, reference directories and positive workers')
    paths = sum(paths, [])
    if len({p.stem.rsplit('-', 1)[0] for p in paths}) != 1:
        raise ValueError('Use one volume')
    seen = set()
    for p in paths:
        with np.load(p, allow_pickle=False) as pack:
            z = pack['z'].astype(int)
        if z.shape != (5,) or not np.all(np.diff(z) == 8) or seen.intersection(z):
            raise ValueError('Use disjoint five-plane slabs with eight-voxel spacing')
        seen.update(z)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(sorted(directories),)) as pool:
        return [row for row in pool.map(_process, paths) if row is not None]


def train(samples):
    if not samples:
        raise ValueError('No eligible short tracks')
    models = {}
    # Fit on raw ribbon and corrected ribbon only. Flow is a transfer check.
    for name, key, size in [('raw', 'raw', 3), ('corrected', 'ribbon', 2)]:
        x = np.vstack([r[key][0][:, :size] for _, r in samples])
        y = np.concatenate([r[key][1][:, 2] for _, r in samples])
        models[name] = fit(x, y).round(9).tolist()
    return models


def _results(gate, rows, weights):
    budget = int(gate.sum())

    def top(values):
        return np.argsort(-values, kind='stable')[:budget]

    out = dict(short=len(gate), budget=budget)
    for name, (x, y, unsupported) in rows.items():
        w = weights['raw' if name == 'raw' else 'corrected']
        choices = dict(all=slice(None), gate=gate, reverse=top(-x[:, 0]),
                       tangent=top(-x[:, 1]), ranked=top(_predict(x, unsupported, w)))
        out[name] = {}
        for key, idx in choices.items():
            six, four, strict = y[idx].sum(0)
            out[name][key] = dict(within6=int(six), within4=int(four), landed=int(strict))
    return out


def evaluate(samples, weights=WEIGHTS):
    if not samples:
        raise ValueError('No eligible short tracks')
    return add([_results(gate, rows, weights) for gate, rows in samples])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('fit', 'evaluate'))
    parser.add_argument('caches', type=Path, nargs='+')
    parser.add_argument('--patches', type=Path, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    samples = collect(args.caches, args.patches, args.workers)
    if args.action == 'fit':
        weights = train(samples)
        report = dict(weights=weights, in_sample=evaluate(samples, weights))
    else:
        report = evaluate(samples)
    with args.output.open('x', encoding='utf-8') as out:
        out.write(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
