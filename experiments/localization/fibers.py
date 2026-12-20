"""Allocation rules and diagnostics for pre-existing, ordered XYZ traces."""

import numpy as np
from locations import PRIMARY, descending, features
from scipy.spatial import cKDTree


def priority(x, names, group, phase, train, train_wrong):
    """Only geometry, training controls and filename timestamps reach this step."""
    n = len(names)
    count = np.bincount(group, minlength=n)
    values = features(x, *phase, train, train_wrong)
    scores = {k: np.bincount(group, v) / count for k, v in values.items()}
    scores["length"] = count
    scores["spread"] = np.zeros(n)
    q, b = phase[0]
    d = np.empty((n, len(x)))
    for j in range(n):
        m = group == j
        w = (q[m] + b[m]) - np.unwrap(b[m], period=1)
        scores["spread"][j] = np.mean(np.abs(w - np.median(w)) >= 0.5)
        d[j] = cKDTree(x[m]).query(x, workers=1)[0]
    base = {k: descending(v) for k, v in scores.items()}
    dates = [s.split("_")[1] for s in names]
    assert len(set(dates)) == n
    base["timestamp"] = np.argsort(dates, kind="stable")
    # Also generate deletion sensitivities before any error scoring.
    rankings = []
    for drop in [-1, *range(n)]:
        pool = group != drop
        current = {name: order[order != drop] for name, order in base.items()}
        closest = np.linalg.norm(x - x[pool].mean(axis=0), axis=1)
        order = []
        for i in range(n - int(drop >= 0)):
            novelty = np.bincount(group, closest) / count
            novelty[order] = -1
            if drop >= 0:
                novelty[drop] = -1
            j = novelty.argmax()
            order.append(j)
            closest = np.minimum(closest, d[j]) if i else d[j]
        current["diversity"] = np.array(order)
        for v in current.values():
            np.testing.assert_array_equal(
                np.sort(v), np.flatnonzero(np.arange(n) != drop)
            )
        rankings.append(current)
    return count, rankings


def choose(orders, cost, budget):
    orders = np.atleast_2d(orders)
    masks = np.zeros((len(orders), len(cost)), bool)
    balance = np.full(len(orders), budget, int)
    for ids in orders.T:
        take = cost[ids] <= balance
        masks[np.arange(len(masks)), ids] = take
        balance -= take * cost[ids]
    assert (balance >= 0).all()
    return masks


def oracle(cost, budget, pooled):
    """Best two-seed pooled value of a subset of whole items."""
    dp = np.zeros(budget + 1, int)
    for price, gain in zip(cost, pooled):
        if price <= budget:
            dp[price:] = np.maximum(dp[price:], dp[:-price] + gain)
    return int(dp[-1])


def bands(z):
    return np.quantile(z, [0.05, 0.5, 0.95], axis=0).tolist()


def countpair(hits, total):
    return {
        "by_seed": hits.astype(int).tolist(),
        "capture": float(hits.sum() / total.sum()),
    }


def evaluate(count, rankings, off, group, rng):
    hits = np.array([off[group == j].sum(axis=0) for j in range(len(count))])
    pooled, total = hits.sum(axis=1), hits.sum(axis=0)
    equal = pooled / count
    n = len(count)
    perm = rng.random((32768, n)).argsort(axis=1)
    results = {}
    for name, cost in [("sample_budget", count), ("item_budget", np.ones(n, int))]:
        budget = cost.sum() // 2
        masks = choose(perm, cost, budget)
        random = masks @ pooled / pooled.sum()
        out = {
            "budget": int(budget),
            "oracle_pooled_count": oracle(cost, budget, pooled),
            "random_05_50_95": {
                "capture": bands(random),
                "records": bands(masks @ count),
                "equal_fiber_capture": bands(masks @ equal / equal.sum()),
            },
            "policies": {},
        }
        for method, order in rankings[0].items():
            m = choose(order, cost, budget)[0]
            row = countpair(hits[m].sum(axis=0), total)
            row.update(
                {
                    "fibers": int(m.sum()),
                    "records": int(count[m].sum()),
                    "equal_fiber_capture": float(equal[m].sum() / equal.sum()),
                    "random_at_least_as_high": float(np.mean(random >= row["capture"])),
                }
            )
            out["policies"][method] = row
        leave = []
        for j, deleted in enumerate(rankings[1:]):
            budget_j = (cost.sum() - cost[j]) // 2
            packed = choose(list(deleted.values()), cost, budget_j)
            assert not packed[:, j].any()
            leave.append(packed @ pooled / (pooled.sum() - pooled[j]))
        for k, column in zip(rankings[0], np.array(leave).T):
            out["policies"][k]["leave_one_out_range"] = [
                float(column.min()),
                float(column.max()),
            ]
        main = out["policies"][PRIMARY]
        baseline = max(v["capture"] for k, v in out["policies"].items() if k != PRIMARY)
        out["passed"] = bool(
            min(main["by_seed"] / total) >= 0.90
            and main["capture"] > max(np.quantile(random, 0.95), baseline)
        )
        results[name] = out
    return results
