"""Measure reference availability after producing the actual unguided queues."""

import json
from collections import Counter
from dataclasses import replace

import numpy as np
from experiments.queue_overlap import overlap
from scrolljoin import natural
from scrolljoin.diversity import covered
from scrolljoin.ribbon import TraceField
from scrolljoin.ribbon_review import endpoints, queue

from .queues import arguments, sections, totals


def scorable(cases, lookup, starts):
    ids, paths = [], []
    for case in cases:
        key = (case["row"], int(case["sign"] > 0))
        if key in lookup:
            ids.append(lookup[key])
            paths.append(case["path"])
    if not ids:
        return {"evaluable": 0, "hits": 0, "length": 0.0}
    selected = replace(
        starts,
        **{
            key: getattr(starts, key)[ids]
            for key in (
                "tail",
                "tip",
                "target",
                "reference_id",
                "reference_index",
                "reference_sign",
                "endpoint_id",
            )
        },
    )
    strict = natural._outcomes(np.asarray(paths), selected)["strict"]
    return dict(evaluable=len(ids), **covered(selected, strict, np.arange(len(ids))))


def audit(scan, folder, meshes):
    counts = Counter()
    results = {name: [] for name in ("learned", "coverage")}
    for _, slab, starts in sections(scan, folder, meshes):
        field = TraceField(slab)
        # Neither the endpoint sampler nor the queues receive references.
        seeds = endpoints(slab[2][1], 512)
        proposals = {name: queue(slab, field, count=12, limit=512, rank=name) for name in results}
        lookup = {tuple(key): i for i, key in enumerate(starts.endpoint_id)}
        sampled = sum((r, int(sign > 0)) in lookup for r, _, sign in seeds)
        counts.update(
            depths=1,
            sampled=len(seeds),
            sampled_evaluable=sampled,
            eligible=len(lookup),
            all_tips=starts.coverage["natural_endpoints"],
        )
        for name, cases in proposals.items():
            results[name].append(
                dict(
                    slots=len(cases),
                    overlap_probes=overlap(cases),
                    total_probes=65 * len(cases),
                    **scorable(cases, lookup, starts),
                )
            )
    return dict(**counts, **{name: totals(rows) for name, rows in results.items()})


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
