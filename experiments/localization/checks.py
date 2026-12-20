"""Exploratory checks specified in sensitivity.md, after primary scoring."""

import numpy as np
from fibers import countpair, oracle
from locations import PRIMARY, descending, wrap


def exact_bound(cost, hits):
    """Independent exhaustive check, split into 2^11 by 2^11 possible subsets."""
    assert len(cost) == 22
    subset = np.arange(2048)[:, None] >> np.arange(11) & 1
    value = np.column_stack([cost, hits])
    a, b = subset @ value[:11], subset @ value[11:]
    total = hits.sum(axis=0)
    max_pooled = 0
    min90 = min100 = int(cost.sum())
    for block in np.split(a, 16):
        v = (block[:, None, :] + b[None, :, :]).reshape(-1, 3)
        prices = v[:, 0]
        covered = v[:, 1:]
        enough = prices <= cost.sum() // 2
        max_pooled = max(max_pooled, int(covered[enough].sum(axis=1).max(initial=0)))
        min90 = int(prices[(10 * covered >= 9 * total).all(axis=1)].min(initial=min90))
        min100 = int(prices[(covered == total).all(axis=1)].min(initial=min100))
    assert max_pooled == oracle(cost, cost.sum() // 2, hits.sum(axis=1))
    return {
        "max_pooled_half_records": max_pooled,
        "min_records_90pct_each": min90,
        "min_records_all": min100,
    }


def sensitivity(x, group, count, priorities, q2, off, near):
    orders = {
        k: priorities[k]
        for k in [PRIMARY, "margin", "spread", "diversity", "timestamp"]
    }
    orders["margin_s2"] = descending(np.bincount(group, wrap(q2) ** 2) / count)
    length = np.array(
        [
            np.linalg.norm(np.diff(x[group == j], axis=0), axis=1).sum()
            for j in range(len(count))
        ]
    )
    hits = np.array([off[group == j].sum(axis=0) for j in range(len(count))])
    result = {"exhaustive": exact_bound(count, hits)}
    for name, cost in [
        ("records", count),
        ("length", length),
        ("length_plus_setup", length + np.median(length)),
    ]:
        rows = {}
        for method, order in orders.items():
            chosen = np.zeros(len(count), bool)
            budget = cost.sum() / 2
            for j in order:
                if cost[j] <= budget:
                    chosen[j] = True
                    budget -= cost[j]
            sel = chosen[group]
            rows[method] = {
                "cost_fraction": float(cost[chosen].sum() / cost.sum()),
                "records": int(sel.sum()),
                **countpair(off[sel].sum(axis=0), off.sum(axis=0)),
            }
            if name == "records":
                for tag, mask in [("near", near), ("far", ~near)]:
                    rows[method][tag] = {
                        "records": int((sel & mask).sum()),
                        **countpair(off[mask & sel].sum(axis=0), off[mask].sum(axis=0)),
                    }
        result[name] = rows
    return result
