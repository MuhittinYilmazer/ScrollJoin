"""Source-only linear fits, blocked pilot and fixed transfer evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d as blur
from scipy.signal import find_peaks
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score


def centers(y, t):
    """Simulate source row-center marks from training data only."""
    idx = y // 16
    m = blur(np.bincount(idx, weights=t, minlength=460), sigma=7)
    n = blur(np.bincount(idx, minlength=460).astype(float), sigma=7)
    rate = m / np.maximum(n, 70.0)
    p = find_peaks(rate, distance=41, prominence=0.065, height=0.17)[0]
    return 16 * p + 10


def score_groups(g, t, s):
    """AUC for all within-group matched pairs. Ties receive half credit."""
    total = 0
    correct = np.zeros(s.shape[1])
    ids = np.argsort(g, kind="stable")
    groups = np.split(ids, np.flatnonzero(np.diff(g[ids])) + 1)
    for i in groups:
        l = t[i]
        n = int(l.sum())
        m = len(l) - n
        if not n * m:
            continue
        r = rankdata(s[i], axis=0)
        total += n * m
        correct += r[l].sum(0) - n * (n + 1) // 2
    if not total:
        raise ValueError("No matched pairs")
    return correct / total


def train(source, seed):
    """Train fixed covariance-regularized discriminants for the method and controls."""
    rng = np.random.default_rng(seed)
    a = source["f"].astype(float)
    u, v, t = source["x"], source["y"], source["lab"]
    mean, sd = a.mean(0), a.std(0)
    a = np.clip((a - mean) / (sd + 1e-8), -5, 5)
    gram = a.T @ a / len(a) + np.eye(a.shape[1]) * 2.0
    p = centers(v, t)

    def line(p):
        d = np.min(abs(v[:, None] - p), axis=1)
        one = d <= 208
        zero = d >= 368
        return one / one.sum() - zero / zero.sum()

    def click():
        picked = []
        for q in p:
            ids = np.flatnonzero(t & (abs(v - q) < 280))
            j = rng.choice(ids)
            pix = (v - v[j]) ** 2 + (u - u[j]) ** 2 <= 32**2
            picked.append(pix / pix.sum())
        return np.mean(picked, 0) - 1 / len(v)

    lp = line(p)
    noise = np.random.default_rng(3600)
    labels = np.column_stack(
        [lp, t / t.sum() - (~t) / (~t).sum(), line(p + 450), line(p - 450)]
        + [click() for _ in range(64)]
        + [line(p + rng.integers(-490, 491, len(p))) for _ in range(99)]
        + [line(p + noise.normal(0, 100, len(p))) for _ in range(64)]
    )
    coeff = np.linalg.solve(gram, a.T @ labels)
    details = {
        "peak_count": len(p),
        "train_count": len(v),
        "near_ink": float(t[lp > 0].mean()),
        "gap_ink": float(t[lp < 0].mean()),
    }
    return (coeff, mean, sd), details


def predict(weights, features):
    """No x, y, masks or ink labels used by the fitted predictor."""
    coeff, mean, sd = weights
    return np.clip((features.astype(float) - mean) / (sd + 1e-8), -5, 5) @ coeff


def evaluate(weights, target, pilot):
    s = predict(weights, target["f"])
    t, x, y = target["lab"], target["x"], target["y"]
    metrics = {}
    if pilot:
        metrics["row_auc"] = score_groups(y, t, s)
        metrics["row_local_auc"] = score_groups(y * 100 + x // 512, t, s)
    else:
        blocks = (y // 512) * 100 + (x // 512)
        metrics["square_auc"] = score_groups(blocks, t, s)
        metrics["global_auc"] = np.array([roc_auc_score(t, r) for r in s.T])
        for k in range(4):
            use = (y // 1900) != k
            metrics[f"square_auc_omit_band_{k}"] = score_groups(
                blocks[use], t[use], s[use]
            )
    metrics["ap"] = np.array([average_precision_score(t, r) for r in s.T])
    return metrics, {"test_count": len(t), "test_prevalence": float(t.mean())}


def summarize(metrics):
    out = {}
    for key, row in metrics.items():
        r = {
            "line": float(row[0]),
            "supervised": float(row[1]),
            "shift_plus": float(row[2]),
            "shift_minus": float(row[3]),
        }
        for tag, vals in (
            ("click", row[4:68]),
            ("random", row[68:167]),
            ("jitter", row[167:]),
        ):
            r[tag + "_mean"] = float(np.mean(vals))
            r[tag + "_p95"] = float(np.quantile(vals, 0.95))
            r[tag + "_p05"] = float(np.quantile(vals, 0.05))
        out[key] = r
    return out


def load(path, n):
    with np.load(path / str(n) / "features.npz") as d:
        return dict(d)


def split(d, indices):
    return {key: a[indices] for key, a in d.items()}


def pilot(source):
    rows = []
    records = []
    y = source["y"]
    for k in range(4):
        lo, hi = 1840 * k, 1840 * (k + 1)
        tr = (y < lo - 280) | (y >= hi + 280)
        te = (y >= lo) & (y < hi)
        weights, params = train(split(source, tr), 10300 + k)
        metrics, stats = evaluate(weights, split(source, te), True)
        rows.append(metrics)
        records.append({**stats, **params, "metrics": summarize(metrics)})
    means = {key: np.mean([r[key] for r in rows], axis=0) for key in rows[0]}
    return {"folds": records, "fold_mean": summarize(means)}


def transfer(source, path):
    weights, params = train(source, 10304)
    target = load(path, 3)
    metrics, stats = evaluate(weights, target, False)
    report = summarize(metrics)
    p = report["square_auc"]
    return {
        **stats,
        **params,
        "metrics": report,
        "passes": bool(
            p["line"] >= 0.6
            and p["line"] > p["click_mean"]
            and p["line"] > p["random_p95"]
        ),
        "full_label_above_floor": p["supervised"] >= 0.6,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--mode", choices=["pilot", "transfer"], required=True)
    args = parser.parse_args()
    src = load(args.data, 1)
    obj = pilot(src) if args.mode == "pilot" else transfer(src, args.data)
    print(json.dumps(obj, indent=2, allow_nan=False))
