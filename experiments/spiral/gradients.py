"""Exploratory gradient scale checks at fixed common model states, without updates."""

import argparse
from pathlib import Path
import json

import numpy as np
import torch

from fit import Window, StripPool, read_strips, weighted_terms


def vector(model):
    model.flow_field.apply_accumulated_field_grad()
    blocks = [(name, p.grad.detach().flatten().clone()) for name, p in model.named_parameters()]
    vectors = {
        "all": torch.cat([v for _, v in blocks]),
        "flow_and_gap": torch.cat(
            [v for name, v in blocks if name.startswith(("flow_field.", "gap_expander_params."))]
        ),
    }
    if any(not torch.isfinite(v).all() for v in vectors.values()):
        raise ValueError("Non-finite gradient")
    return vectors


def probe(window, model, pools, stage, draw):
    step = 0 if stage == "initial" else 1199
    shared = None
    out = {}
    for group in ("common", "fiber", "joins", "links", "ctrl"):
        # The same point batches in every call. Only the backward target changes.
        torch.manual_seed(830000 + draw)
        np.random.seed(830000 + draw)
        model.zero_grad(set_to_none=True)
        terms, _ = weighted_terms(
            window,
            model,
            pools["fiber"],
            pools.get(group) if group != "fiber" else None,
            step,
            1200,
        )
        if group == "common":
            target = sum(terms.values())
        elif group == "fiber":
            target = terms["fiber"]
        else:
            target = terms["added"]
        target.backward()
        vectors = vector(model)
        if group == "common":
            shared = vectors
            continue
        row = {}
        for key, value in vectors.items():
            base = shared[key]
            row[key + "_norm_ratio"] = float(value.norm() / base.norm())
            row[key + "_cosine"] = float(torch.nn.functional.cosine_similarity(value, base, dim=0))
        out[group] = row
    return out


def measure(root, runs, center):
    window = Window(root, center)
    result = {
        "center": center,
        "draws_per_state": 8,
        "summary": "Medians of 8 common batches. Compare weighted gradients at the same model state.",
    }
    for stage in ("initial", "base_seed_1", "base_seed_2"):
        # Crossing maps cache the last iteration. Each endpoint needs its own map.
        pools = {"fiber": StripPool(window.fibers, window.cfg)}
        for arm in ("joins", "links", "ctrl"):
            key = "altctrl" if arm == "ctrl" else arm
            pools[arm] = StripPool(read_strips(root / f"{key}-{center}.npz"), window.cfg)
        model = window.model()
        if stage != "initial":
            state = torch.load(
                runs / f"{center}-{stage[-1]}-base.pt", map_location="cpu", weights_only=True
            )
            model.load_state_dict(state["model"])
        rows = [probe(window, model, pools, stage, draw) for draw in range(8)]
        result[stage] = {
            group: {key: float(np.median([row[group][key] for row in rows])) for key in metrics}
            for group, metrics in rows[0].items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("center", type=int, choices=[10340, 10604])
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    out = measure(args.root, args.runs, args.center)
    args.o.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
