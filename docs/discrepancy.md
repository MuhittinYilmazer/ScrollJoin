# Can an exact reconnection still disagree with a verified surface?

Yes. We deliberately selected machine traces for which two nearby stretches appeared to lie far apart along a verified surface. On 30 such cuts with the strictest checks, the two-neighbor rule restored the original machine trace five times. All five would count as exact recoveries under a synthetic pairing score.

## How we looked for discrepancies

We took every uninterrupted machine trace on 160 PHercParis4 planes and inspected pairs of nine-sample stretches with 17 samples between them. Only the two observed stretches entered the reference test. We sliced six verified meshes at the same depth, densified each connected path to at most one voxel per step and projected each observed sample onto its nearest reference sample.

Both stretches had to follow the same connected path. Within each stretch, motion along that path could backtrack at most one voxel per step. The endpoint displacement along the reference had to be 75–135% of the measured chord. For a distant match, the two inner tips had to land at least 256 voxels apart along the reference, also counting the route around the ends as a precaution. For a local match, the tips had to face each other along the reference and lie within 1.5 times the observed gap plus four voxels of reference arclength. We omitted intermediate cases.

The strictest check required every observed sample to match within three voxels. Every sampled alternative had to be at least six voxels away. An alternative belongs to another connected path or lies at least 128 voxels away in arclength on this path. Of 8,392 tracks with at least one measurable window at this threshold, 63 had a distant match. They occurred in 15 of 32 five-plane groups. Overlapping windows on a track count once.

## What the reconnection test sees

On the 96 interior planes we selected at most one interval per track, leaving at least 20 samples on each side. We prioritized any distant match first, then the strictest available evidence. NumPy's default generator with seed Z + 7351 broke ties and shuffled the fragments. All selected intervals in each plane were cut simultaneously. Adjacent planes remained intact for that run. Every method had to recover the specified original pair of tips.

| Maximum wing distance | Minimum alternative distance | Local cuts | Local restored by both-neighbor rule | Distant cuts | Distant restored by both-neighbor rule |
| --- | --- | ---: | ---: | ---: | ---: |
| Below 4 | None | 4,635 | 2,221 | 118 | 29 |
| 3 | None | 4,412 | 2,141 | 79 | 17 |
| 3 | 4 | 4,391 | 2,134 | 56 | 12 |
| 3 | 6 | 4,347 | 2,119 | 30 | 5 |

The rows are nested restrictions of one deliberately enriched sample. The two-neighbor rule never selected a different mate for a labeled tip. At the strictest threshold, geometry alone restored 18 of 30 distant intervals. Requiring at least one neighbor restored 12. The check reduced the discrepancy count while also dropping local recoveries.

A disagreement could reflect a machine trace crossing layers, missing reference coverage or registration error. Independent CT review would be needed to resolve individual cases. The enrichment, repeated geometry and sparse mesh coverage preclude estimating a natural sheet-jump rate from these numbers.

## Reproduce

Use the local caches from the [Paris 4 instructions](paris.md#reproduce). Compare the [aggregate report](../results/discrepancy.json).

```bash
python -m scrolljoin.discrepancy paris-pilot paris-repeat --patches paris-pilot/0000_* --workers 2 -o local-discrepancy.json
```
