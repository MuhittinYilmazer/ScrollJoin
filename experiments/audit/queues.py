"""Apply the review filters on reference-eligible tips after the diversity experiment."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scrolljoin import natural
from scrolljoin.confidence import score
from scrolljoin.diversity import covered, select
from scrolljoin.flow import review_walk
from scrolljoin.ribbon import TraceField, _read, review_gate
from scrolljoin.ribbon_review import continuation_group, sample_groups
from scrolljoin.sections import EXTRA_CENTERS


def sections(scan, folder, meshes):
    patches = natural.load_patches(meshes) if scan == "Paris4" else ()
    if scan == "Paris4" and len(patches) != 6:
        raise ValueError("Expected the six Paris 4 patches")
    for z in EXTRA_CENTERS[scan]:
        path = folder / f"{scan}-{z}.npz"
        slab = _read(path)
        if slab[2][0] != z:
            raise ValueError("Unexpected center depth")
        lines = () if patches else natural._native_lines(path, z)
        yield z, slab, natural.collect(slab, patches, lines)


def filtered_orders(paths, tips, priority, usable, k):
    """Apply spacing only to previously admitted tips in each order."""

    def spaced(i, kept):
        return not kept or np.all(np.linalg.norm(tips[i] - tips[kept], axis=1) >= 32.0)

    ids = np.flatnonzero(usable)
    limit = min(k, len(ids))
    learned = []
    for i in ids[np.argsort(-priority[ids], kind="stable")]:
        if len(learned) == limit:
            break
        if spaced(i, learned):
            learned.append(i)

    picked = []

    def admit(j):
        if not spaced(ids[j], picked):
            return False
        picked.append(ids[j])
        return True

    discounted = select(paths[ids], priority[ids], limit, admit=admit)
    return np.asarray(learned, dtype=int), ids[discounted]


def totals(rows):
    counts = Counter()
    for row in rows:
        counts.update(row)
    return {
        key: round(float(x), 3) if isinstance(x, (float, np.floating)) else int(x)
        for key, x in counts.items()
    }


def audit(scan, folder, meshes):
    depths = []
    for z, slab, starts in sections(scan, folder, meshes):
        n = len(starts.tip)
        eligible = starts.coverage
        row = {"depth": z, "all_tips": eligible["natural_endpoints"], "eligible": n, "budget": 0}
        depths.append(row)
        if not n:
            continue
        field = TraceField(slab)
        _, err, support = field.grow(starts.tail, starts.tip)
        k = row["budget"] = int(review_gate(err, support).sum())
        if not k:
            continue
        paths, err, support = review_walk(field, starts.tail, starts.tip)
        q = score(field, paths, err, corrected=True, mode="flow")
        gate = review_gate(err, support) & (q > 0)
        usable = gate.copy()
        for i in np.flatnonzero(gate):
            groups = sample_groups(field, paths[i])
            usable[i] = continuation_group(groups, 0) is not None
        learned = np.argsort(-q, kind="stable")
        discounted = select(paths, q, k)
        first, second = filtered_orders(paths, starts.tip, q, usable, k)
        strict = natural._outcomes(paths, starts)["strict"]

        for part, cap in [("early", (k + 3) // 4), ("full", k)]:
            common = min(cap, len(first), len(second))
            item = row[part] = {
                "learned_fill": min(len(first), cap),
                "discounted_fill": min(len(second), cap),
            }
            for name, order in [
                ("learned", learned[:cap]),
                ("discounted", discounted[:cap]),
                ("filtered_learned", first[:common]),
                ("filtered_discounted", second[:common]),
            ]:
                item[name] = dict(
                    slots=len(order),
                    passing=int(gate[order].sum()),
                    usable=int(usable[order].sum()),
                    **covered(starts, strict, order),
                )

    report = {
        "depths": len(depths),
        "all_tips": sum(x["all_tips"] for x in depths),
        "eligible": sum(x["eligible"] for x in depths),
        "depths_with_budget": sum(x["budget"] > 0 for x in depths),
    }
    for part in ("early", "full"):
        rows = [x[part] for x in depths if part in x]
        report[part] = {
            k: (totals(x[k] for x in rows) if isinstance(v, dict) else sum(x[k] for x in rows))
            for k, v in rows[0].items()
        }
    return report


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("paris", type=Path)
    parser.add_argument("native", type=Path, help="PHerc0139 slabs and matching native lines")
    parser.add_argument("--patches", nargs="+", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments(__doc__)
    print(
        json.dumps(
            {
                "Paris4": audit("Paris4", args.paris, args.patches),
                "PHerc0139": audit("PHerc0139", args.native, ()),
            },
            indent=2,
            allow_nan=False,
        )
    )
