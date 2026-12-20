"""Check the opt-in export guard against the independent dense implementation."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from continuity import conflict_mask, guard_splicing
from obtain import extra, sample
from packed import breaks, decision, evaluate, fr20, load


def smoke():
    def pair(k, phi):
        row = SimpleNamespace(
            target_winding_indices=torch.tensor(k),
            center_theta=torch.tensor(phi),
            quad_ijs=torch.tensor([[0, 0], [0, 1]]),
            quad_shapes=torch.tensor([[1, 2]]),
            patch_offsets=torch.tensor([0, 2]),
        )
        return bool(conflict_mask(row)[0])

    assert not pair([20, 21], [2 * np.pi - 0.01, 0.01])
    assert not pair([21, 20], [0.01, 2 * np.pi - 0.01])
    assert pair([20, 20], [2 * np.pi - 0.01, 0.01])
    assert pair([20, 21], [0.01, 0.01])
    assert not pair([20, -1], [0.01, 0.01])
    assert not pair([21, 21], [0.01, 0.01])
    assert pair([21, 21], [np.nan, 0.01])


@torch.inference_mode()
def check(root, seed):
    keys = sum(sample(root), []) + extra(root)
    m = fr20.load_model(seed, root)
    p = load(root, keys)
    _, e = evaluate(m, p, False)
    blocked = breaks(e)
    old = decision(e).clone()
    g = guard_splicing(e)
    assert torch.equal(blocked, conflict_mask(e))
    assert torch.equal(old, decision(e))
    assert e.profiles["strict"] is g.profiles["strict"]
    assert torch.equal(decision(g), old & ~blocked)
    print(seed, len(p), int(blocked.sum()), int(old.sum()), int(decision(g).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=[1, 2])
    args = parser.parse_args()
    smoke()
    check(args.root, args.seed)
