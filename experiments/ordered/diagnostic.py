"""Descriptive same-point check added after the primary comparison was read."""

import argparse
import json
from pathlib import Path

import numpy as np

import fr20
import fr20_score
from ordered import ARMS, inverse_dist, polar, reassign


def compare(seed, root, cache):
    truth, labels, _ = fr20_score.load_anchors(root)
    model = fr20.load_model(seed, root)
    raw = np.load(root / f"fr20_s{seed}_maps.npz")
    fit = np.load(cache / f"fit{seed}.npz")
    z, a, q = polar(raw["anchors"], model.dr)
    k = np.rint(labels - a)
    assert np.all(np.abs(labels - a - k) <= 0.4)
    result = {}
    for arm in ARMS:
        f = fit[arm]
        nearest = np.rint(reassign(f, z, a, q))
        result[arm] = {
            "nearest": inverse_dist(model, f, z, a, nearest, truth),
            "labeled": inverse_dist(model, f, z, a, k, truth),
        }
    return {"seed": seed, "held_fiber_geometry": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fr20", type=Path, default=Path("FR20"))
    p.add_argument("--cache", type=Path, default=Path("private"))
    args = p.parse_args()
    rows = [compare(s, args.fr20, args.cache) for s in (1, 2)]
    print(json.dumps(rows, indent=2, allow_nan=False))
