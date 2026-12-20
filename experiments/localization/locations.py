"""Freeze FR20 priorities over the entire model domain using training inputs only."""

import argparse
import gc
import itertools
import json
from pathlib import Path

import fr20
import numpy as np
import torch
from sample_spiral import get_theta_and_radii
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

PROTOCOL = "5aebaeb44240cfb30b3943edfd17243df1ad27867a2c09830a2bd91d16d44725"
TRAIN = "626893fe1cf4833b4decdaa4cd7b46e0d9439450f8f40a93a7c26f95832337f7"
SHAPE = (48, 25, 25)
LO = np.array([fr20.Z_BEGIN, 0, 0])
HI = np.array([fr20.Z_END, 15761 / 4, 15761 / 4])
STEP = (HI - LO) / SHAPE
PRIMARY = "disagreement"


def train_table(root):
    path = root / "anchors_train_records.json"
    if fr20.sha256(path) != TRAIN:
        raise ValueError("Expected the FR20 training records")
    rows = json.loads(path.read_bytes())
    return (
        np.array([r["p"][::-1] for r in rows]),
        np.array([r["w_cont"] for r in rows]),
    )


def phase(sp, dr, clamp=False):
    # The official section-2 metric rounds the angle in float32 before division.
    phi, radius, shifted = get_theta_and_radii(torch.from_numpy(sp[..., 1:]), dr)
    b = phi.numpy().astype(float) / (2 * np.pi)
    q = (
        (shifted / dr).numpy().astype(float)
        if clamp
        else radius.numpy().astype(float) / dr - b
    )
    if not np.isfinite(q + b).all():
        raise ValueError("Unexpected non-finite winding")
    return q, b


def anchor_rule(q, b, labels):
    goal = labels - b
    nearest = np.rint(goal)
    rejected = np.abs(goal - nearest) > 0.4
    error = q - nearest
    return rejected | (np.abs(error) >= 0.5), rejected, error


def diff(q1, b1, q2, b2):
    # Align across the angle cut while retaining whole-turn discrepancies.
    return (q1 - q2) + np.rint(b1 - b2)


def wrap(x):
    return x - np.rint(x)


def features(points, first, second, train, train_wrong):
    q1, b1 = first
    q2, b2 = second
    signed = diff(q1, b1, q2, b2)
    nearest = diff(np.rint(q1), b1, np.rint(q2), b2)
    d, ids = cKDTree(train).query(points, k=8, workers=1)
    return {
        PRIMARY: signed**2,
        "circular": wrap(signed) ** 2,
        "different_turn": (nearest != 0).astype(float),
        "margin": wrap(q1) ** 2,
        "outer_radius": q1 + b1,
        "train_distance": d[..., 0],
        "train_8nn_off": train_wrong[ids].mean(axis=-1),
    }


def descending(values):
    return np.argsort(-np.asarray(values), kind="stable")


def diverse_bins(x):
    d = cdist(x, x.mean(axis=0, keepdims=True))[:, 0]
    order = []
    for step in range(len(x)):
        j = d.argmax()
        order.append(j)
        new = cdist(x, x[j : j + 1])[:, 0]
        if step == 0:
            d = new
        else:
            np.minimum(d, new, out=d)
        d[j] = -1
    return np.array(order)


def build(root):
    train, labels = train_table(root)
    grid = np.indices(SHAPE).reshape(3, -1).T
    centers = LO + STEP * (grid + 0.5)
    offsets = np.array([(0.0, 0.0, 0.0), *itertools.product((-0.25, 0.25), repeat=3)])
    probes = centers[:, None, :] + STEP * offsets[None, :, :]
    result = []
    for seed in (1, 2):
        model = fr20.load_model(seed, root)
        result.append(phase(model.forward(probes), model.dr))
        if seed == 1:
            a = phase(model.forward(train), model.dr, clamp=True)
            wrong = anchor_rule(*a, labels)[0]
        del model
        gc.collect()
        print("Completed blind probes for seed", seed, flush=True)
    (q1, b1), (q2, b2) = result
    support = np.flatnonzero((q1[:, 0] + b1[:, 0] + q2[:, 0] + b2[:, 0]) / 2 < 63)
    point = features(probes, *result, train, wrong)
    scores = {k: v.mean(axis=1) for k, v in point.items()}
    z = centers[:, 0]
    scores["z_ends"] = -np.minimum(z - LO[0], HI[0] - z)
    scores["curvature"] = np.abs(
        diff(q1[:, 1:], b1[:, 1:], q1[:, :1], b1[:, :1]).mean(axis=1)
    )
    orders = {name: descending(value[support]) for name, value in scores.items()}
    orders["diversity"] = diverse_bins(centers[support])
    for order in orders.values():
        np.testing.assert_array_equal(np.sort(order), np.arange(len(support)))
    return dict(support=support, train_wrong=wrong, **orders)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("lock", type=Path, help="Local .npz priorities. Keep private.")
    args = ap.parse_args()
    assert fr20.sha256(Path(__file__).with_name("protocol.md")) == PROTOCOL
    frozen = build(args.data)
    with args.lock.open("xb") as handle:
        np.savez(handle, **frozen)
    print("Eligible bins", len(frozen["support"]), "SHA256", fr20.sha256(args.lock))


if __name__ == "__main__":
    main()
