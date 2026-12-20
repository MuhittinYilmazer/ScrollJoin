# How much do the review filters and path boundaries matter?

These **post hoc checks** use the same data as the [ranking study](../../docs/diversity.md) and the [ATLAS tests](../windcon/README.md). We looked at the original scores before choosing these checks. The original comparisons remain available.

## Applying the review filters

[Code](queues.py) · [Counts and lengths](queues.json)

We repeated the original comparison between learned priority and overlap discount on every reference-eligible start. We then applied the viewer's checks before filling each order. A Flow path must pass the return and support gate, have positive learned priority and yield a usable group of observed samples. Each accepted tip must be at least 32 voxels from earlier accepted tips. The strict success check still scores the whole 1,024-voxel proposal, even when its usable group is shorter.

**Both orders still start from an oracle selection.** A mesh must match the incoming trace and provide the full forward reference. This leaves 3,046 of 225,872 machine tips on Paris 4 and 703 of 54,206 on PHerc0139. The real queue samples machine tips without those conditions.

| Scan and budget | Original length gain | Filtered slots | Filtered hits, learned → discount | Distinct length in voxels, learned → discount | Filtered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paris 4 early | 40.4% | 106 | 94 → 91 | 79,492 → 93,184 | 17.2% |
| PHerc0139 early | 51.0% | 39 | 27 → 21 | 13,056 → 17,833 | 36.6% |
| Paris 4 full | 38.7% | 309 | 235 → 231 | 177,691 → 181,316 | 2.0% |
| PHerc0139 full | 31.9% | 75 | 47 → 45 | 25,058 → 25,187 | 0.5% |

The full cap K is the original Ribbon gate count at each depth. The early cap is the ceiling of K/4. Only 19 of 25 Paris 4 depths and seven of 17 PHerc0139 depths have any budget. Each comparison uses the smaller number that the two filtered orders can fill at that depth. On PHerc0139 one order filled 75 full slots and the other 77. Many originally ranked paths fail the viewer checks. For example, of the 144 original PHerc0139 overlap-discount slots, 51 passed the gate with positive priority and 46 also had a usable group before checking tip spacing. The smaller filtered budgets change the comparison. These gains cannot be read as added area or saved time.

## How many actual queue entries can be scored?

[Code](blind_coverage.py) · [Counts and lengths](blind_coverage.json)

Here the viewer samples 512 ends per depth and selects up to 12 proposals without receiving any reference information. We match the resulting entries to evaluable ends by machine row and direction. Only 215 of 12,800 sampled starts on Paris 4 and 178 of 8,704 on PHerc0139 can be evaluated.

| Scan | Ranking | Entries | Evaluable | Strict hits among evaluable | Measurable distinct voxels | Overlap probes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Paris 4 | Learned | 286 | 17 | 16 | 15,688 | 883 / 18,590 |
| Paris 4 | Discount | 286 | 16 | 15 | 15,360 | 24 / 18,590 |
| PHerc0139 | Learned | 204 | 18 | 15 | 10,669 | 1,468 / 13,260 |
| PHerc0139 | Discount | 204 | 13 | 9 | 9,216 | 33 / 13,260 |

The reduction in spatial overlap reproduces. Measurable length falls slightly on Paris 4 and more on PHerc0139. The orders select different subsets with different numbers of evaluable entries. Most entries have unknown outcomes. Neither total useful length nor accuracy can be compared reliably from these small, selected subsets.

## Which ATLAS additions receive a score?

[Code](intersections.py) · [Totals and depth counts](intersections.json)

The baseline is the same center plane in each annotation crop. **Novel** keeps entire runs containing at least ten samples farther than four voxels from center observations. **Clipped** splits the same neighboring traces wherever this distance is four or less. Only contiguous runs with at least 15 samples and length at least 40 pixels survive. Both controls take the longest whole runs that fit the paired output's added length per crop. This caps length while leaving different path counts.

| Scan | Addition | Paths | Claims | Scored / submitted px | Newly covered px | Wrong px | Crops gaining / with error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PHerc0846A | Paired | 2,115 | 43 | 4,338 / 181,928 | 3,217 | 627 | 33 / 12 |
| PHerc0846A | Novel | 656 | 35 | 10,977 / 175,630 | 2,392 | 4,164 | 26 / 28 |
| PHerc0846A | Clipped | 1,014 | 40 | 7,184 / 175,645 | 4,164 | 2,538 | 35 / 25 |
| PHerc0841 | Paired | 462 | 9 | 1,314 / 44,495 | 724 | 78 | 8 / 1 |
| PHerc0841 | Novel | 116 | 1 | 411 / 43,400 | 121 | 284 | 1 / 1 |
| PHerc0841 | Clipped | 189 | 7 | 1,849 / 43,381 | 1,062 | 673 | 7 / 5 |

Clipped covers more than Paired on both scans and accumulates more scored wrong length. On PHerc0841, a single Novel claim accounts for all its new coverage and wrong length. Only 2.4% and 3.0% of added Paired length received a correct or wrong score on PHerc0846A and PHerc0841 respectively. The remainder is unclassified. Counting a path in each crop where it appears can repeat the same physical region. The 545 and 80 intersections are correlated within scans.

## Splitting the same geometry

Windcon requires five consecutive samples near a reference before assigning a claim. A persistent departure then penalizes subsequent in-range travel to the end of that path. A split creates another chance to claim, or leaves a piece entirely unscored.

After selecting each set of additions, we placed boundaries near evenly spaced stations on existing vertices. The initial number of pieces is the rounded ratio of length to target size. We decrease it until each piece meets the minimum sample and length rules. Adjacent pieces share the boundary vertex. Every edge occurs once, so the coordinates and total submitted length stay fixed. Center paths stay intact. We rescore the pieces without repeating selection or the novelty test.

| Added wrong pixels | Original | 128 px target | 96 px | 64 px | 48 px |
| --- | ---: | ---: | ---: | ---: | ---: |
| PHerc0846A Paired | 627 | 500 | 413 | 282 | 251 |
| PHerc0846A Novel | 4,164 | 1,118 | 1,111 | 352 | 283 |
| PHerc0846A Clipped | 2,538 | 1,550 | 1,039 | 415 | 321 |
| PHerc0841 Paired | 78 | 78 | 78 | 21 | 21 |
| PHerc0841 Novel | 284 | 87 | 87 | 31 | 41 |
| PHerc0841 Clipped | 673 | 324 | 138 | 95 | 34 |

Paired retains the lower wrong length at each matched target, but the margin depends strongly on path boundaries. Coverage can also move. For example, on PHerc0846A the Novel gain rises from 2,392 to 2,711 pixels at a 64-pixel target. These scores describe the submitted paths under a particular scoring rule. They cannot establish the false-link rate on unannotated material.

## Reproduce privately

Run from the repository root. Follow the [data terms](https://dl.ash2txt.org/LICENSE.txt) and keep actual data and review files private. Reuse the two folders from the [diversity study](../../docs/diversity.md#reproduce). The first two commands below are only for fresh folders.

```bash
python -m scrolljoin.sections Paris4 local-p --diversity
python -m scrolljoin.sections PHerc0139 local-n --diversity
python -m experiments.audit.queues local-p local-n --patches local-p/0000_* > local-queues.json
python -m experiments.audit.blind_coverage local-p local-n --patches local-p/0000_* > local-blind-coverage.json
```

Use the pinned Windcon checkout, ATLAS shard and two five-plane cache folders from [the transfer instructions](../windcon/README.md#reproduce-both-transfer-tests). The following command constructs the intersections again from the parquet file.

```bash
export PYTHONPATH="/path/to/windcon/src:$PYTHONPATH"
SHARD=/path/to/ATLAS15k-train-00012.parquet
python -m experiments.audit.intersections "$SHARD" local-atlas local-repeat > local-intersections.json
```
