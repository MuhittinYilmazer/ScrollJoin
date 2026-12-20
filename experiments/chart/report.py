"""Aggregate by physical patch, retaining paired changes and published checks."""

import argparse
import json
from pathlib import Path
import numpy as np

from obtain import N, sample


def group(root, path, keys, start):
    blocks = []
    rank = []
    for i in range(start, start + N):
        pair = []
        for s in [1, 2]:
            with np.load(path / f"{s}-{i}.npz") as d:
                pair.append(dict(d))
        blocks.append(pair)
        d, e = pair
        gap = d["q"] - e["q"] + np.rint(d["a"] - e["a"])
        margin = d["q"] - np.rint(d["q"])
        rank.append((len(gap), np.mean(gap**2), np.mean(margin**2)))
    priorities = {
        k: np.argsort(-v, kind="stable")[: N // 2]
        for k, v in zip(["size", "disagreement", "margin"], np.array(rank).T)
    }
    result = {}
    for j in range(2):
        data = [pair[j] for pair in blocks]
        published = json.loads((root / f"scores_s{j + 1}.json").read_bytes())[
            "held_patches"
        ]["patches"]
        ref = np.array(
            [
                [published[k][t] / 400 for t in ("frozen_area", "satisfied_area")]
                for k in keys
            ]
        )
        rows = np.array([x["rows"] for x in data])
        hits = rows[:, 0, 0, 0]
        size = np.array([len(x["q"]) for x in data])
        miss = size - hits
        edits = np.stack([x["arms"] for x in data])
        summary = dict(
            quads=int(size.sum()),
            frozen_area_mismatches=int((size != ref[:, 0]).sum()),
            published_count_mismatches=int((hits != ref[:, 1]).sum()),
            published_satisfied=int(ref[:, 1].sum()),
            max_count_difference=int(abs(hits - ref[:, 1]).max()),
            disconnected=int(sum(x["n"] > 1 for x in data)),
            patches_with_turn_break=int(sum(x["problem"] > 0 for x in data)),
            edges_with_turn_break=int(sum(x["problem"] for x in data)),
            acquisition={
                k: dict(failed=int(miss[idx].sum()), covered=int(size[idx].sum()))
                for k, idx in priorities.items()
            },
            failed=int(miss.sum()),
        )
        for a, key in enumerate(["villa", "lift"]):
            summary[key] = [
                dict(
                    satisfied=int(r[:, 0].sum()),
                    flipped=int(r[:, 1].sum()),
                    target_changes=int(r[:, 2].sum()),
                    missing=int(r[:, 3].sum()),
                    patches_changed=int((r[:, 1] > 0).sum()),
                    largest_change=int(r[:, 1].max()),
                    after_dropping_largest=float(
                        (r[:, 1].sum() - r[:, 1].max())
                        / (size.sum() - size[r[:, 1].argmax()])
                    ),
                )
                for r in rows[:, :, a].transpose(1, 0, 2)
            ]
        for key, v in zip(["chain", "joint", "joint_no_m7"], edits.T):
            summary[key] = dict(
                satisfied=int(v.sum()),
                won=int((v > hits).sum()),
                lost=int((v < hits).sum()),
                net_minus_largest_gain=int((v - hits).sum() - (v - hits).max()),
            )
        result[str(j + 1)] = summary
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    first, second = sample(args.root)
    print(
        json.dumps(
            dict(
                large=group(args.root, args.path, first, 0),
                other=group(args.root, args.path, second, N),
            ),
            indent=2,
            allow_nan=False,
        )
    )
