"""Joint discrete surface fit in the unwrapped spiral coordinates of FR20.

Run make, solve and score in distinct processes. Intermediate arrays stay
private. Only the score command emits a publishable aggregate.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

Z0, DZ, NZ = 640, 128, 62
PHASE, TURNS = 48, 65
S, LIMIT = 6, 4
COST_A, COST_Z, COST_R = 17, 14, 16
L = np.arange(-S, S + 1)
D = L / S
START, STOP = PHASE, PHASE * (TURNS + 1)
DIR = Path(__file__).resolve().parent
PROTOCOL = "3a5ce132bca2b53505e7c0b726930a7af438799715fcd25537f1a85ac5ddd027"
TRAIN = "626893fe1cf4833b4decdaa4cd7b46e0d9439450f8f40a93a7c26f95832337f7"
HELD = "b57ca4a8a623c8a069c4a9ef77371ba1ba922cbab8245ff0f19c652d59634915"
TRACKS = "51b452d21795c31b2eae2fc605c1a062577f25999c25cd72a007be9a28dc1e8f"
ARMS = ("base", "chain", "joint", "joint_no_m7")


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected input {path.name}")


def polar(points, dr):
    import torch
    from sample_spiral import get_theta_and_radii

    theta, _, shifted = get_theta_and_radii(torch.from_numpy(points[:, 1:]), dr)
    return (
        points[:, 0].astype(float),
        theta.numpy().astype(float) / (2 * np.pi),
        (shifted / dr).numpy().astype(float),
    )


def histogram(path, model):
    """Read typed byte buffers from the pinned archive without object loading."""
    import pickletools
    import sqlite3
    from scipy.ndimage import gaussian_filter1d

    # Padding extends beyond 4 sigma of the 1.25-bin radial smoothing kernel.
    q0 = -2 * S
    hist = np.zeros((NZ, PHASE, (TURNS + 4) * S + 1), float)
    n_track = n_points = 0
    db = sqlite3.connect(path.resolve().as_uri() + "?immutable=1", uri=True)
    try:
        for level in range(690, 8395, 32):
            (buf,) = db.execute(
                "SELECT value FROM Dict WHERE key=?", (f"h:{level}".encode(),)
            ).fetchone()
            parts = []
            for op, data, _ in pickletools.genops(buf):
                if op.name == "BYTEARRAY8":
                    points = np.frombuffer(data, "<i4").reshape(-1, 3)
                    if len(points) >= 32:
                        assert np.all(points[:, 0] == level)
                        parts.append(points[::12])
            if not parts:
                continue
            pts = np.vstack(parts).astype("f4")
            n_track += len(parts)
            n_points += len(pts)
            z, a, q = polar(model.forward(pts), model.dr)
            zi = np.rint((z - Z0) / DZ).astype(int).clip(0, NZ - 1)
            ai = np.rint(a * PHASE).astype(int)
            v = (q + ai // PHASE) * S - q0
            ai %= PHASE
            j = np.floor(v).astype(int)
            for k, w in ((j, 1 - (v - j)), (j + 1, v - j)):
                sel = (k >= 0) & (k < hist.shape[-1])
                np.add.at(hist, (zi[sel], ai[sel], k[sel]), w[sel])
    finally:
        db.close()
    peaks = gaussian_filter1d(hist, 1.25, mode="constant")
    ix = np.arange(1, TURNS + 1)[:, None] * S + L - q0
    h = peaks[:, :, ix].transpose(0, 2, 1, 3).reshape(NZ, -1, len(L))
    return h / (1 + h.max(-1, keepdims=True)), (n_track, n_points)


def splat(z, u):
    """Bilinear basis for both training and surface lookup, with helical seam."""
    x = np.clip((z - Z0) / DZ, 0, NZ - 1)
    y = u * PHASE - START
    i = np.minimum(np.floor(x).astype(int), NZ - 2)
    j = np.floor(y).astype(int)
    for di, wi in ((0, 1 - (x - i)), (1, x - i)):
        for dj, wj in ((0, 1 - (y - j)), (1, y - j)):
            valid = (j + dj >= 0) & (j + dj < STOP - START)
            yield i + di, np.clip(j + dj, 0, STOP - START - 1), wi * wj * valid


def anchor_unary(path, model):
    import fr20

    data = json.loads(path.read_bytes())
    xyz = np.array([r["p"] for r in data])
    label = np.array([r["w_cont"] for r in data])
    z, a, q = polar(model.forward(xyz[:, ::-1]), model.dr)
    k = np.rint(label - a)
    valid = (
        (np.abs(label - a - k) <= 0.4)
        & (xyz[:, 2] >= fr20.Z_BEGIN)
        & (xyz[:, 2] < fr20.Z_END)
    )
    e = np.abs((q - k)[:, None] - D)
    huber = np.minimum(1.25, np.where(e <= 0.35, e**2 / 0.7, e - 0.175))
    sums = np.zeros((NZ, STOP - START, len(L)))
    mass = np.zeros(sums.shape[:2])
    for i, j, w in splat(z, k + a):
        w *= valid
        np.add.at(mass, (i, j), w)
        np.add.at(sums, (i, j), w[:, None] * huber)
    return sums / np.maximum(1, mass[:, :, None]), int(valid.sum())


def make(seed, root, db, cache):
    import fr20_fast

    path = root / "anchors_train_records.json"
    verify(path, TRAIN)
    verify(db, TRACKS)
    model = fr20_fast.load_model(seed, root)
    a, n = anchor_unary(path, model)
    h, counts = histogram(db, model)
    np.savez(
        cache / f"data{seed}.npz",
        a=a,
        h=h,
        accepted=n,
        counts=counts,
        seed=seed,
        dr=model.dr,
        protocol=PROTOCOL,
    )


def edges(shape, phase):
    z, u = shape
    ix = np.arange(z * u).reshape(z, u)
    for left, right, cost in [
        (ix[:, :-1], ix[:, 1:], COST_A),
        (ix[:-1], ix[1:], COST_Z),
        (ix[:, :-phase], ix[:, phase:], COST_R),
    ]:
        yield left.ravel(), right.ravel(), cost


def energy(x, cost, phase, chain=False):
    """Energy oracle and hard feasibility checks, x in signed sixths."""
    z, u = x.shape
    assert cost.shape == (z, u, len(L))
    assert np.max(np.abs(x)) <= S
    padded = np.pad(x, ((0, 0), (phase, phase)))
    diff = padded[:, phase:] - padded[:, :-phase]
    assert np.max(np.abs(diff)) <= LIMIT
    v = np.take_along_axis(cost, (x + S)[..., None], -1).sum()
    v += COST_R * np.abs(x[:, phase:] - x[:, :-phase]).sum()
    if not chain:
        v += COST_A * np.abs(np.diff(x, axis=1)).sum()
        v += COST_Z * np.abs(np.diff(x, axis=0)).sum()
    return int(v)


def chain_dp(cost, phase):
    """Exact chain optimum with identical unary and between-turn costs."""
    z, u = cost.shape[:2]
    n = z * phase
    layers = cost.reshape(z, u // phase, phase, -1).transpose(1, 0, 2, 3)
    layers = layers.reshape(-1, n, len(L))
    dist = np.abs(L[:, None] - L)
    inf = np.int64(10**12)
    c = np.where(dist <= LIMIT, COST_R * dist, inf)
    end = np.where(np.abs(L) <= LIMIT, 0, inf)
    v = layers[0] + end
    back = []
    for unary in layers[1:]:
        t = v[:, :, None] + c
        v = unary + t.min(axis=1)
        back.append(t.argmin(axis=1).astype(np.int8))
    v += end
    labels = [v.argmin(axis=1)]
    for b in reversed(back):
        labels.append(b[np.arange(n), labels[-1]])
    out = L[np.stack(labels[::-1])].reshape(-1, z, phase)
    out = out.transpose(1, 0, 2).reshape(z, u)
    assert energy(out, cost, phase, chain=True) == v.min(axis=1).sum()
    return out


def cut(cost, phase):
    """Exact integer ordered-label energy with threshold implication arcs."""
    import maxflow

    z, u, levels = cost.shape
    r = levels - 1
    dif = np.diff(cost.astype("i8"), axis=2)
    # A legal all-zero field cuts at most this sum of terminal capacities.
    inf = int(np.abs(dif).sum()) + 1
    assert 0 < inf < 2**31
    g = maxflow.GraphInt(
        z * u * r,
        z * u * (r - 1)
        + ((z - 1) * u + z * (u - 1) + z * (u - phase)) * r
        + 2 * z * (u - phase) * (r - LIMIT),
    )
    ids = g.add_grid_nodes(dif.shape)
    src, sink = np.maximum(0, -dif), np.maximum(0, dif)
    for region in (slice(None, phase), slice(-phase, None)):
        src[:, region, : S - LIMIT] += inf
        sink[:, region, S + LIMIT :] += inf
    g.add_grid_tedges(ids, src, sink)

    def arc(i, j, c, rev=0):
        # Chunk vectorization to keep temporary edge buffers small.
        for p in range(0, i.shape[0], 4096):
            s = slice(p, p + 4096)
            left, right = i[s].ravel(), j[s].ravel()
            g.add_edges(left, right, np.full_like(left, c), np.full_like(right, rev))

    b = ids.reshape(-1, r)
    arc(b[:, 1:], b[:, :-1], inf)
    for left, right, c in edges((z, u), phase):
        arc(b[left], b[right], c, c)
    a, b = ids[:, :-phase], ids[:, phase:]
    arc(a[..., LIMIT:], b[..., :-LIMIT], inf)
    arc(b[..., LIMIT:], a[..., :-LIMIT], inf)
    flow = g.maxflow()
    on = ~g.get_grid_segments(ids)
    assert not np.any(on[..., 1:] & ~on[..., :-1])
    x = on.sum(axis=-1) - S
    offset = int(cost[:, :, 0].sum() + np.minimum(0, dif).sum())
    assert energy(x, cost, phase) == flow + offset
    return x


def selfcheck():
    rng = np.random.default_rng(332)
    for z, u, p in [(1, 3, 1), (2, 2, 1), (1, 4, 2)]:
        a = np.array(list(itertools.product(L, repeat=z * u))).reshape(-1, z, u)
        pad = np.pad(a, ((0, 0), (0, 0), (p, p)))
        a = a[(np.abs(pad[:, :, p:] - pad[:, :, :-p]) <= LIMIT).all(axis=(1, 2))]
        for _ in range(5):
            c = rng.integers(-2000, 2000, size=(z, u, len(L)))
            v = c[np.arange(z)[:, None], np.arange(u), a + S].sum((1, 2))
            v += COST_R * np.abs(a[:, :, p:] - a[:, :, :-p]).sum((1, 2))
            assert energy(chain_dp(c, p), c, p, True) == v.min()
            v += COST_A * np.abs(np.diff(a, axis=2)).sum((1, 2))
            v += COST_Z * np.abs(np.diff(a, axis=1)).sum((1, 2))
            assert energy(cut(c, p), c, p) == v.min()


def solve(seed, cache):
    selfcheck()
    with np.load(cache / f"data{seed}.npz") as d:
        assert d["protocol"] == PROTOCOL and d["seed"] == seed
        a, h = d["a"], d["h"]
        meta = {k: d[k] for k in ("counts", "accepted", "seed", "dr", "protocol")}
    common = 0.5 * D**2 + 6 * a
    costs = np.rint(600 * (common - 0.75 * h)).astype("i8")
    no_m7 = np.rint(600 * common).astype("i8")
    fields = {
        "base": np.zeros(a.shape[:2], dtype=int),
        "chain": chain_dp(costs, PHASE),
        "joint": cut(costs, PHASE),
        "joint_no_m7": cut(no_m7, PHASE),
    }
    en = [energy(f, costs, PHASE) for f in fields.values()]
    assert en[2] == min(en)
    assert energy(fields["joint_no_m7"], no_m7, PHASE) <= energy(
        fields["base"], no_m7, PHASE
    )
    np.savez(cache / f"fit{seed}.npz", **meta, **fields, energy=en)


def radius(field, z, a, k):
    """Sheet k in shifted-radius units of the original fit."""
    return k + sum(w * field[i, j] / S for i, j, w in splat(z, k + a))


def reassign(field, z, a, q):
    """Invert after interpolating sheet radii, with no angular remapping."""
    b = np.floor(q)
    # Each offset lies in [-1, 1], so the bracket moves at most one interval.
    k = b - (radius(field, z, a, b) > q) + (radius(field, z, a, b + 1) <= q)
    lo, hi = radius(field, z, a, k), radius(field, z, a, k + 1)
    assert np.all((hi - lo >= 1 / 3 - 1e-9) & (hi - lo <= 5 / 3 + 1e-9))
    assert np.all((lo <= q + 1e-9) & (q <= hi + 1e-9))
    r = k + (q - lo) / (hi - lo)
    recovered = lo + (r - k) * (hi - lo)
    assert np.max(np.abs(recovered - q)) < 1e-10
    return r


def inverse_dist(model, field, z, a, k, truth):
    r = model.dr * (radius(field, z, a, k) + a)
    t = a * 2 * np.pi
    sp = np.column_stack((z, r * np.sin(t), r * np.cos(t)))
    distances = np.linalg.norm(model.inverse(sp) - truth, axis=1)
    assert np.isfinite(distances).all()
    return {
        "n": len(distances),
        "p50": float(np.median(distances)),
        "p95": float(np.percentile(distances, 95)),
    }


def held_stats(field, model, raw, truth, labels, fibers, index):
    import fr20_score as scorer

    z, a, q = polar(raw, model.dr)
    r = reassign(field, z, a, q).astype("f4").astype(float)
    counts = scorer.anchor_counts(a * (2 * np.pi), r, truth, labels, fibers)
    summary = scorer.anchor_summary(counts)
    target = np.rint(labels - a)
    ok = np.abs(labels - a - target) <= 0.4
    error = r - target
    wrong = (~ok) | (np.abs(error) >= 0.5)
    assert summary["off"] == wrong.sum() and summary["evaluated"] == len(wrong)
    excess = np.rint(error)
    runs = changes = 0
    units = []
    for f in sorted(set(fibers)):
        ii = np.flatnonzero(fibers == f)
        ii = ii[np.argsort(index[ii], kind="stable")]
        offsets = excess[ii]
        changes += int(
            np.count_nonzero((np.diff(offsets) != 0) & ok[ii][:-1] & ok[ii][1:])
        )
        bounds = np.flatnonzero(np.diff(np.r_[False, wrong[ii], False]))
        runs += int((np.diff(bounds.reshape(-1, 2), axis=1) >= 3).sum())
        units.append(int(wrong[ii].sum()))
    summary["runs_at_least_three"] = runs
    summary["adjacent_label_changes"] = changes
    distances = inverse_dist(model, field, z[ok], a[ok], target[ok], truth[ok])
    return summary, distances, np.array(units), wrong


def line_stats(field, model, raw, truth):
    import fr20
    import fr20_score as scorer

    rows, sampled = [], []
    for seq, pts in truth:
        sp = raw["line_" + seq]
        z, a, q = polar(sp, model.dr)
        r = reassign(field, z, a, q)
        w = fr20.winding_from_spiral(sp, model.dr)
        rows.append(scorer.line_counts(seq, (w + (r - q)).astype("f4")))
        sampled.append(np.column_stack((z, a, np.rint(r), pts))[::8])
    targets = np.vstack(sampled)
    distances = inverse_dist(model, field, *targets[:, :3].T, targets[:, 3:])
    return scorer.line_summary(rows), distances


def gates(candidate, other):
    d, r = candidate["held"], other["held"]
    return {
        "pooled_30": 10 * d["off"] <= 7 * r["off"],
        "equal_fiber_30": d["equal_fiber_off_rate"] <= 0.7 * r["equal_fiber_off_rate"],
        "rejections": d["rejected"] <= r["rejected"],
        **{k: candidate["lines"][k] >= other["lines"][k] for k in ("n025", "n05")},
        **{
            axis + "_" + p: candidate[axis][p] <= other[axis][p]
            for axis in ("line_distance", "held_distance")
            for p in ("p50", "p95")
        },
    }


def score(seed, root, cache):
    import fr20
    import fr20_score as scorer

    fit = np.load(cache / f"fit{seed}.npz")
    raw = np.load(root / f"fr20_s{seed}_maps.npz")
    model = fr20.load_model(seed, root)
    assert fit["protocol"] == PROTOCOL and fit["seed"] == seed
    assert model.dr == raw["dr"] == fit["dr"]
    path = root / "anchors_held_records.json"
    verify(path, HELD)
    records = json.loads(path.read_bytes())
    training = json.loads((root / "anchors_train_records.json").read_bytes())
    assert not (
        {r["source_fiber"] for r in records} & {r["source_fiber"] for r in training}
    )
    index = np.array([r["src_index"] for r in records])
    held = scorer.load_anchors(root)
    truth = fr20.load_lines(root)
    results, errors, flags = {}, {}, {}
    for i, name in enumerate(ARMS):
        field = fit[name]
        h, hd, errors[name], flags[name] = held_stats(
            field, model, raw["anchors"], *held, index
        )
        s, sd = line_stats(field, model, raw, truth)
        if name == "base":
            official = json.loads((root / f"scores_s{seed}.json").read_bytes())
            for k in ("off", "evaluated", "rejected", "nonfinite"):
                assert h[k] == official["anchors_held"][k]
            for k in ("points", "n025", "n05", "off_model", "jumps"):
                assert s[k] == sum(
                    row[k] for row in official["slice"]["windows"]["all"]["per_line"]
                )
        if name != "base":
            h.update(
                fibers_fewer=int((errors[name] < errors["base"]).sum()),
                fibers_more=int((errors[name] > errors["base"]).sum()),
                off_fixed=int((flags["base"] & ~flags[name]).sum()),
                off_added=int((~flags["base"] & flags[name]).sum()),
            )
        padded = np.pad(field, ((0, 0), (PHASE, PHASE)))
        gap = 1 + (padded[:, PHASE:] - padded[:, :-PHASE]) / S
        results[name] = {
            "held": h,
            "lines": s,
            "line_distance": sd,
            "held_distance": hd,
            "joint_cost": int(fit["energy"][i]),
            "moved_knots": int(np.count_nonzero(field)),
            "gap_min": float(gap.min()),
            "gap_max": float(gap.max()),
        }
    tests = {k: gates(results["joint"], results[k]) for k in ("base", "chain")}
    return {
        "seed": seed,
        "protocol_sha256": PROTOCOL,
        "train_anchors_accepted": int(fit["accepted"]),
        "m7_tracks_points": fit["counts"].tolist(),
        "knots": int(field.size),
        "threshold_nodes": int(field.size * 2 * S),
        "results": results,
        "tests": tests,
        "passed_trace_screen": all(all(b.values()) for b in tests.values()),
        "verified_3d_events": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("make", "solve", "score", "check"))
    parser.add_argument("--fr20", type=Path, default=Path("FR20"))
    parser.add_argument("--db", type=Path, default=Path("M7.dbm"))
    parser.add_argument("--cache", type=Path, default=Path("private"))
    parser.add_argument("--seed", type=int, choices=(1, 2))
    opt = parser.parse_args()
    verify(DIR / "protocol.md", PROTOCOL)
    if opt.stage == "check":
        selfcheck()
        print("Both solvers passed 15 exhaustive checks.")
    else:
        opt.cache.mkdir(exist_ok=True, parents=True)
        data = []
        for s in [opt.seed] if opt.seed else [1, 2]:
            if opt.stage == "make":
                make(s, opt.fr20, opt.db, opt.cache)
            elif opt.stage == "solve":
                solve(s, opt.cache)
            else:
                data.append(score(s, opt.fr20, opt.cache))
        if data:
            print(json.dumps(data, indent=2, allow_nan=False))
