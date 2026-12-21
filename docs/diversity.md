# Spend the next review on a different part of the sheet

A reviewer may see the same segment twice, even from opposite directions. ScrollJoin can now discount overlap when ordering full 1,024-voxel proposals.

```bash
python -m scrolljoin.ribbon_review queue slab.npz --rank coverage --limit 512 --count 12 --ct scan.zarr/2 -o local.html
```

Follow the [review instructions](review.md). Prefer the usual ranking when a failed review is costly. The new order is intended for exploration. No automatic merging is enabled.

## Registered comparison

[Project protocol](https://github.com/MuhittinYilmazer/ScrollJoin/commit/8f25219688b863665277443ea271a4382d090d7b) · [Scorer](../scrolljoin/diversity.py) · [Totals](../results/diversity.json)

A strict success must follow the assigned branch for the full 1,024 voxels, reach the intended end and cover the target in reverse. Each successful interval earns credit **once per reference line and depth**, regardless of direction or overlap. A failure earns zero. Compare the learned Flow order with the same paths reordered. K is the old gate count at each depth. Early uses the ceiling of K/4 per depth.

| Sample | Slots | Learned hits → coverage order hits | Distinct length in voxels | Change | Depths + / = / − |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paris 4 | 405 | 354 → 286 | 201,054 → 278,905 | +38.7% | 14 / 9 / 2 |
| PHerc0139 | 144 | 99 → 54 | 37,680 → 49,703 | +31.9% | 4 / 11 / 2 |
| Paris 4 early | 107 | 95 → 93 | 67,836 → 95,232 | +40.4% | 9 / 15 / 1 |
| PHerc0139 early | 40 | 31 → 25 | 16,915 → 25,538 | +51.0% | 4 / 12 / 1 |

The extra length survives leaving out any one depth. On PHerc0139 the full order sacrifices 45 successes. Just six depths had a change in length. Twelve depths sample one title segment. The early result on Paris 4 sacrifices only two successes.

Reverse-error ranking gets 204,805 and 36,063 voxels at full count. Spacing tips 256 voxels apart before backfilling gets 196,512 and 32,367. A distant tip can double back. Multiply each learned score by the fraction of probes every 16 voxels farther than six voxels from every earlier proposed path. Even a failed proposal claims space since its outcome is unknown when choosing. This applies [diversity-based reranking](https://doi.org/10.1145/290941.291025) to papyrus paths.

Reference geometry selects the population (3,046 and 703 eligible natural ends) and supplies labels. Rankings receive only machine observations. Neighboring depths and different meshes may represent the same sheet. Distinct interval length cannot establish new papyrus area, text recovered or time saved.

## Real queue check

The queue requires support, a successful return, positive priority in both learned modes, a usable group of measured points and 32 voxels between tips. The study above ranks all evaluable ends without these checks. We also ran the gated queues without reference selection, up to 12 reviews per depth from 512 sampled tips. Overlap probes fell from 883 to 24 of 18,590 on Paris 4 (286 slots) and from 1,468 to 33 of 13,260 on PHerc0139 (204 slots). Slot counts matched at every depth. This checks the quantity optimized by ranking. It cannot estimate correctness.

## Reproduce

```bash
python -m scrolljoin.sections Paris4 local-p --diversity
python -m scrolljoin.sections PHerc0139 local-n --diversity
python -m scrolljoin.diversity local-p --patches local-p/0000_*
python -m scrolljoin.diversity local-n
python experiments/queue_overlap.py local-p
python experiments/queue_overlap.py local-n
```

Add `--by-depth` for the underlying counts. [Differences by depth](../results/diversity_depths.csv) use the units of the table above. Positive favors overlap discount.
