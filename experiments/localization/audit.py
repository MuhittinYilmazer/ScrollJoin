"""Measure error capture without modifying a fit. All exported results are aggregate."""

import argparse
import json
from pathlib import Path

import fibers
import fr20
import fr20_score
import numpy as np
from checks import sensitivity
from locations import (
    LO,
    PRIMARY,
    PROTOCOL,
    SHAPE,
    STEP,
    TRAIN,
    anchor_rule,
    diff,
    phase,
    train_table,
    wrap,
)
from scipy.spatial import cKDTree


def inputs(root):
    manifest = json.loads(
        Path(fr20.__file__).with_name("fr20_provenance.json").read_bytes()
    )
    for name, meta in manifest["files"].items():
        if meta["sha256"] != fr20.sha256(root / name):
            raise ValueError("Incorrect input " + name)
    refs = [json.loads((root / f"scores_s{s}.json").read_bytes()) for s in [1, 2]]
    maps = [np.load(root / f"fr20_s{s}_maps.npz", allow_pickle=False) for s in [1, 2]]
    return refs, maps


def agreement(signed, off, shared):
    d = np.abs(signed)
    both = off.all(axis=1)
    assert np.all(~shared | both)
    out = {
        "records": len(d),
        "wrong": off.sum(axis=0).tolist(),
        "both_wrong": int(both.sum()),
        "both_wrong_same_nonzero_integer": int(shared.sum()),
        "d_50_95_99_max": np.quantile(d, [0.5, 0.95, 0.99, 1]).tolist(),
        "d_at_least_half": int((d >= 0.5).sum()),
        "d_at_least_half_but_circular_below_tenth": int(
            ((d >= 0.5) & (np.abs(wrap(signed)) < 0.1)).sum()
        ),
    }
    for t in (0.05, 0.1):
        low = d < t
        out[f"d_below_{t}"] = {
            "records": int(low.sum()),
            "wrong": off[low].sum(axis=0).tolist(),
            "both_wrong": int((low & both).sum()),
            "same_wrong_integer": int((low & shared).sum()),
        }
    return out


def held(root, maps, refs, train, train_wrong, rng):
    # Form acquisition priorities without passing any held target to the ranker.
    xyz, labels, keys = fr20_score.load_anchors(root)
    assert ((xyz[:, 0] >= fr20.Z_BEGIN) & (xyz[:, 0] < fr20.Z_END)).all()
    names = list(dict.fromkeys(keys))
    group = np.array([names.index(f) for f in keys])
    raw = [phase(m["anchors"], float(m["dr"])) for m in maps]
    count, rankings = fibers.priority(xyz, names, group, raw, train, train_wrong)
    signed = diff(*raw[0], *raw[1])
    np.testing.assert_allclose(
        diff(raw[0][0] + 1, raw[0][1], raw[1][0] + 1, raw[1][1]), signed, atol=1e-12
    )
    np.testing.assert_allclose(
        np.abs(wrap(signed + 1)), np.abs(wrap(signed)), atol=1e-12
    )
    outcomes = []
    shifted = []
    for m, ref in zip(maps, refs):
        assert ref["anchors_train"]["records_sha256"] == TRAIN
        q, b = phase(m["anchors"], float(m["dr"]), clamp=True)
        by_name = fr20_score.anchor_counts(b * (2 * np.pi), q, xyz, labels, keys)
        assert by_name == ref["anchors_held"]["fibers"]
        result = anchor_rule(q, b, labels)
        assert result[0].sum() == ref["anchors_held"]["off"]
        assert result[1].sum() == ref["anchors_held"]["rejected"]
        outcomes.append(result)
        shifted.append(int(anchor_rule(q + 1, b, labels)[0].sum()))
    off, rejected, dev = [np.column_stack(v) for v in zip(*outcomes)]
    err = np.rint(dev)
    shared = (err[:, 0] == err[:, 1]) & (err[:, 0] != 0) & ~rejected.any(axis=1)
    near = cKDTree(train).query(xyz, workers=1)[0] <= 64
    audit = {
        "fibers": len(names),
        "agree": agreement(signed, off, shared),
        "rejected": rejected.sum(axis=0).tolist(),
        "plus_one_turn_wrong": shifted,
        "exposure": {
            k: {"records": int(i.sum()), "wrong": off[i].sum(axis=0).tolist()}
            for k, i in [("nearest_train_le64", near), ("nearest_train_gt64", ~near)]
        },
        "allocation": fibers.evaluate(count, rankings, off, group, rng),
        "exploratory": sensitivity(
            xyz, group, count, rankings[0], raw[1][0], off, near
        ),
    }
    return audit, (xyz, off)


def lines(root, maps, refs):
    loc, rel, jumps, signed = [], [], [], []
    for i, (seq, xyz) in enumerate(fr20.load_lines(root)):
        loc.append(xyz)
        raw, misses, jump = [], [], []
        for m, ref in zip(maps, refs):
            sp = m[f"line_{seq}"]
            w = fr20.winding_from_spiral(sp, float(m["dr"]))
            obs = fr20_score.line_counts(seq, w)
            assert obs == ref["slice"]["windows"]["all"]["per_line"][i]
            res = w - np.median(w)
            valid = np.abs(res) <= 3
            edge = valid[1:] & valid[:-1] & (np.abs(np.diff(w)) > 0.5)
            assert edge.sum() == obs["jumps"]
            misses.append(res)
            jump.append(np.r_[False, edge])
            raw.extend(phase(sp, float(m["dr"])))
        rel.append(np.column_stack(misses))
        jumps.append(np.column_stack(jump))
        signed.append(diff(*raw))
    xyz = np.concatenate(loc)
    residual = np.concatenate(rel)
    signed = np.concatenate(signed)
    half = np.abs(residual) >= 0.5
    quarter = np.abs(residual) >= 0.25
    nearest = np.rint(residual)
    shared = (nearest[:, 0] == nearest[:, 1]) & (nearest[:, 0] != 0)
    audit = {"lines": len(loc), "agree": agreement(signed, half, shared)}
    return audit, {
        "line_half": (xyz, half),
        "line_quarter": (xyz, quarter),
        "line_jumps": (xyz, np.concatenate(jumps)),
    }


def on_grid(x, off, support):
    bins = np.floor((x - LO) / STEP).astype(int)
    flat = np.ravel_multi_index(bins.T, SHAPE)
    hist = np.zeros((np.prod(SHAPE), 3), int)
    np.add.at(hist, flat, np.column_stack([np.ones(len(x), int), off]))
    return hist[support], hist.sum(axis=0)


def grid_evaluation(outcomes, support, orders, rng):
    """Pay also for empty bins and keep off-support misses in the denominator."""
    n = len(support)
    budget = n // 2
    result = {"eligible": n, "budget": budget}
    values = []
    for name, (x, off) in outcomes.items():
        by_bin, total = on_grid(x, off, support)
        available = by_bin.sum(axis=0)
        policies = {}
        for policy, order in orders.items():
            chosen = by_bin[order[:budget]].sum(axis=0)
            policies[policy] = {
                "records": int(chosen[0]),
                **fibers.countpair(chosen[1:], total[1:]),
            }
        result[name] = {
            "observed_eligible_bins": int(np.count_nonzero(by_bin[:, 0])),
            "records": int(total[0]),
            "wrong": total[1:].tolist(),
            "eligible_records": int(available[0]),
            "eligible_wrong": available[1:].tolist(),
            "policies": policies,
        }
        values.append(by_bin[:, 1:].sum(axis=1) / total[1:].sum())
    values = np.column_stack(values)
    random = []
    for _ in range(64):
        ids = np.argpartition(rng.random((64, n)), budget, axis=1)[:, :budget]
        random.append(values[ids].sum(axis=1))
    for name, col in zip(outcomes, np.concatenate(random).T):
        row = result[name]
        row["random_capture_05_50_95"] = fibers.bands(col)
        candidate = row["policies"][PRIMARY]
        best = max(v["capture"] for k, v in row["policies"].items() if k != PRIMARY)
        row["passed"] = bool(
            min(np.divide(candidate["by_seed"], row["wrong"])) >= 0.90
            and candidate["capture"] > max(np.quantile(col, 0.95), best)
        )
    return result


def run(root, lock):
    with np.load(lock, allow_pickle=False) as f:
        support = f["support"]
        train_wrong = f["train_wrong"]
        orders = {k: f[k] for k in f.files if k not in ["support", "train_wrong"]}
    rng = np.random.default_rng(70332)
    refs, maps = inputs(root)
    assert int(train_wrong.sum()) == refs[0]["anchors_train"]["off"]
    train = train_table(root)[0]
    trace, hold = held(root, maps, refs, train, train_wrong, rng)
    line, secondary = lines(root, maps, refs)
    grid = grid_evaluation({"held": hold, **secondary}, support, orders, rng)
    passed = trace["allocation"]["sample_budget"]["passed"] and grid["held"]["passed"]
    return {
        "protocol_sha256": PROTOCOL,
        "grid_lock_sha256": fr20.sha256(lock),
        "training_sha256": TRAIN,
        "validated_all_official_counts": True,
        "passed": passed,
        "held": trace,
        "lines": line,
        "grid": grid,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("lock", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--expect-lock", help="Optional SHA256 of the blind priorities")
    args = ap.parse_args()
    assert fr20.sha256(Path(__file__).with_name("protocol.md")) == PROTOCOL
    if args.expect_lock and args.expect_lock != fr20.sha256(args.lock):
        raise ValueError("Incorrect priority archive")
    report = run(args.data, args.lock)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("All counts checked. Decision criterion passed:", report["passed"])


if __name__ == "__main__":
    main()
