"""Check the export-only patch against the dense rule on actual packed geometry."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

from packed import breaks, decision, evaluate
from replay import inputs
from spiral_helpers import _continuous_splice_patches


@torch.inference_mode()
def check(root, seed, reserve):
    model, patches, bounds = inputs(root, seed, False, reserve)
    proxy = SimpleNamespace(model=model, transform=model.get_slice_to_spiral_transform())
    _, ev = evaluate(proxy, patches, False)
    eligible = decision(ev)
    before = eligible.clone()
    dense = breaks(ev)
    durations = []
    for _ in range(11):
        t = perf_counter()
        keep = _continuous_splice_patches(ev, eligible, ev.target_winding_indices.cpu())
        durations.append((perf_counter() - t) * 1000)
        assert torch.equal(keep, before & ~dense)
        assert torch.equal(decision(ev), before)
        assert torch.equal(eligible, before)
    return dict(seed=seed, patches=len(patches), quads=len(ev.center_theta),
                admitted=int(before.sum()), retained=int(keep.sum()),
                median_ms=round(sorted(durations)[5], 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    for reserve in (False, True):
        print(json.dumps(check(args.root, args.seed, reserve)), flush=True)
