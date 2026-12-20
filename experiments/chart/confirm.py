"""Second sample. Compare stable indexing and cheap vetoes with angular lifting."""

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from obtain import content, extra
from packed import Patch, breaks, decision, evaluate, fr20, load, overlay


def canonical(p):
    """Pick a unique numerical grid among the four rotations, without evaluating a model."""

    def key(k):
        a = torch.rot90(p.zyxs, k, [0, 1]).numpy()
        return a.shape, a.tobytes()

    return min(range(4), key=key)


def short(p):
    for i in (0, 1):
        ok = p.valid_vertex_mask
        a, b = ok.narrow(i, 0, ok.shape[i] - 1), ok.narrow(i, 1, ok.shape[i] - 1)
        if torch.any(p.zyxs.diff(dim=i).norm(dim=2)[a & b] > 30.0):
            return False
    return True


def turn(p, k):
    return Patch(torch.rot90(p.zyxs, k, [0, 1]).contiguous(), p.scale, None, None)


def intervention(m, patches, axis):
    selected = []
    shifts = []
    coords = []
    for p in patches:
        v = p.valid_vertex_mask
        ids = torch.where(v)[axis]
        t = ids - ids.min()
        w = (t.max() // 4 + 2 - t).clamp(0, 2).float() / 2
        keep = v.clone()
        keep[v] = w > 0
        selected.append(keep)
        shifts.append(w[w > 0])
        coords.append(p.zyxs[keep])
    moved = []
    for batch, w in zip(torch.cat(coords).split(8192), torch.cat(shifts).split(8192)):
        sp = m.transform(batch).clone()
        sp[:, 1:] -= (
            m.dr * w[:, None] * torch.nn.functional.normalize(sp[:, 1:], dim=-1)
        )
        moved.append(m.transform.inv(sp))
    edits = []
    for p, mask, vs in zip(
        patches, selected, torch.cat(moved).split([len(y) for y in coords])
    ):
        x = p.zyxs.clone()
        x[mask] = vs
        edits.append(Patch(x, p.scale, None, None))
    return edits


def gates(m, patches):
    result = {}
    for name, ps in [
        ("villa", patches),
        ("canonical", [turn(p, canonical(p)) for p in patches]),
    ]:
        _, e = evaluate(m, ps, False)
        result[name] = decision(e)
        result[name + "_veto"] = decision(e) & ~breaks(e)
    result["angular"] = decision(evaluate(m, patches, True)[1])
    result["villa_short"] = result["villa"] & torch.tensor([short(p) for p in patches])
    return result


def counts(results):
    return {k: int(v.sum()) for k, v in results.items()}


@torch.inference_mode()
def confirm(root, seed):
    m = fr20.load_model(seed, root)
    patches = load(root, extra(root))
    checks = {}
    for name, lift in (("villa", False), ("angular", True)):
        ref = evaluate(m, patches, lift)
        r = ref[1]
        _, b = evaluate(m, [turn(p, 1) for p in patches], lift)
        grid = overlay(m, ref, r, 0)
        rotated = overlay(m, ref, b, 1)
        a = r.dense_masks()
        h = b.dense_masks()
        flips = [int((x ^ torch.rot90(y, -1, [0, 1])).sum()) for x, y in zip(a, h)]
        checks[name] = dict(
            quads=len(r.target_winding_indices),
            changed_flags=sum(flips),
            affected=sum(x > 0 for x in flips),
            max_change=max(flips),
            changed_eligibility=int((decision(r) ^ decision(b)).sum()),
            written=int((grid[:, :, 0] != -1).sum()),
            changed_source=int(
                ((grid[:, :, 0] != -1) ^ (rotated[:, :, 0] != -1)).sum()
            ),
        )
    keep = gates(m, patches)
    subset = [p for p, v in zip(patches, keep["villa"] & keep["angular"]) if v]
    damaged = [counts(gates(m, intervention(m, subset, axis))) for axis in (0, 1)]
    return dict(
        checks=checks, original=counts(keep), common=len(subset), induced=damaged
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "seed", type=int, choices=[0, 1, 2], help="0 for mesh acquisition only"
    )
    args = p.parse_args()
    if not args.seed:
        for i, name in enumerate(extra(args.root)):
            print(i, content(args.root, name), flush=True)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            data = confirm(args.root, args.seed)
        print(json.dumps(data, indent=2))
