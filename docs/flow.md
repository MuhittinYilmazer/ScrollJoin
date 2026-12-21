# ScrollJoin 0.4 experiments

**Archived local experiment.** The [project protocol](protocol.md) describes the selection rules. Git history supplies no independent registration. The [24-depth study](../results/flow_dev.json) informed development. The 31-depth sample shares its six reference surfaces, so outcomes can be strongly correlated. The new sections use separate XY planes.

## Primary comparison

Among 1,470 reference locations, 1,046 had a usable measured start. Of these, 318 already had a sufficiently long forward line and 728 needed an extension. The old filter on short starts set the budget for each depth. The Flow rank used only the maximum round-trip discrepancy of its own **unsmoothed** walk. Every strict hit had to follow the assigned branch, cover the reference in return and land within six voxels of the target after 1,024 voxels. Sample spacing, drift limits and eligibility are in the [protocol](protocol.md).

| Selection and path, 132 slots each | Strict | Arc within 6 | Arc within 4 |
| --- | ---: | ---: | ---: |
| Original gate, original Ribbon | 57 | 85 | 41 |
| Same starts, corrected Ribbon | 95 | 97 | 80 |
| Same starts, corrected Flow | 97 | 98 | 79 |
| Corrected Ribbon, own reverse error | 94 | 96 | 79 |
| Corrected Flow, own reverse error | 92 | 94 | 74 |
| Corrected Ribbon, learned score | 99 | 100 | 80 |
| Corrected Flow, learned score | 102 | 104 | 80 |

The historical comparison was the first row against the fifth. The strict difference breaks down as **+38 for correcting Ribbon, +2 for changing the corrected walker, −5 for changing selection** in that order. These are sequential count differences. The two corrected walkers have different reverse errors. Each independently selects among all short starts with the original per-depth quota. On that rule Flow loses two to corrected Ribbon. The learned order was secondary.

Under the original gate, 28 of 85 arc matches fail at least one additional requirement. The correction smooths the coordinates and changes the sampled extent as well as progress, so these counts cannot isolate a pure distance effect. Arc agreement is a proximity and branch test against machine-grown reference geometry. Neither a physical layer switch nor readable text is directly observed.

Against the old gate Flow's reverse rank won on 11 depths, tied on 19 and lost on one. Twelve ties had no slots. Four depths supplied 25 of the 35 net extra strict hits. Against corrected Ribbon's reverse rank it won on three, tied on 23 and lost on five. The local graph control gave 77/132. Flow with the old absolute gates scored 113/161 and doubling the cap gave 164/262. The latter budgets differ. [Counts by depth](../results/flow_paris.json) · [Selection code](../scrolljoin/compare.py)

## Geometry at identical starts

| Method | Strict hits | Within 6 on correct arc | Within 4 on correct arc |
| --- | ---: | ---: | ---: |
| Original Ribbon | 111 | 170 | 78 |
| Smoothed center plane | 146 | 151 | 100 |
| Smoothed flat five-plane fit | 167 | 170 | 104 |
| Center-plane contour graph | 172 | 181 | 122 |
| Flow before progress correction | 175 | 218 | 104 |
| Ribbon after correction | 208 | 214 | 153 |
| **Flow after correction** | **258** | **272** | **180** |

We reran the original and corrected walkers over all 31 slabs. Relaxing the address tolerance from 32 to 200 voxels while retaining connected-line identity left the arc counts in the five historical comparison rows unchanged. The median distance to the first failing four-voxel sample was 600 for corrected Ribbon and 712 for corrected Flow over all 728 short starts. These are local geometric diagnostics.

All rows use the same 728 attempts. Our [graph control](../scrolljoin/contour_graph.py) follows complete trace fragments and searches for low-cost cubic joins at endpoints. It completed 665 attempts. Its 63 abstentions count as misses here. Among completed graph attempts, Flow gained 91 hits and lost 22. Flow also succeeded on 17 graph abstentions. The graph is a local control written for this study. We did not benchmark an external global unwrapping system.

At each step [Flow](../scrolljoin/ribbon.py) estimates the lateral displacement per depth of a moving sheet. It uses a narrow distance scale for positional attraction, borrows nearby tangents for orientation, and uses their change with depth to update the sheet tilt. [Progress correction](../scrolljoin/progress.py) takes an extra 64 voxels, smooths with a 20-voxel Gaussian and resamples by arc length. If smoothing leaves too little length, the original walk is retained. All methods use only the machine traces and starting chord for prediction. The reference selects the starting neighborhood and sign. The scan background is for inspection.

Flow versus original won 155 starts and lost eight. Against corrected Ribbon it won 62 and lost 12. On the 318 long starts, the supplied track scored 159 before smoothing and 251 after. Flow scored 256 there. We retain the supplied track with denoising when it is long enough to avoid unnecessary joins. [Full report and per-depth counts](../results/flow_paris.json).

### Does the length error accumulate?

In a [separate experiment](../results/flow_lengths.json), 480 of 677 requested starts had a measured chord and a reference long enough for every horizon. This includes both short and long input tracks. We compared the original Ribbon with itself after progress correction. Signed error is the endpoint difference projected onto the target tangent, only where both paths passed the arc test. A negative value indicates lag.

| Length | Original hits | Corrected hits | Common arc passes | Median signed error before → after |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 276 | 313 | 284 | −2.16 → +0.05 |
| 1,024 | 120 | 217 | 181 | −4.81 → −0.18 |
| 2,048 | 15 | 108 | 96 | −9.95 → +0.08 |

A large relative gain at 2,048 still leaves 372 of 480 starts unsuccessful.

## Transfer to other rolls

We selected published TIFXYZ reconstructions matching the scan and 9.362 µm resolution. The catalog yielded eight directories each for PHerc0139 and PHerc0814, one for PHerc0211 and none for PHerc0826. We used twelve candidate levels between the 5th and 95th percentiles of valid Z per mesh, snapped to XY. The first acquisition tried levels outside the track coverage. Before scoring we restricted candidates to centers with five available planes, then used farthest-first selection with an 80-voxel minimum separation. [Pinned sources and centers](../scrolljoin/native.py) reproduce the acquired samples. Some meshes are explicitly auto-grown. These comparisons measure agreement with a reconstruction of the same scan, with uncertain dependence on the machine tracks.

| Scan | Centers | Short starts | Original → Flow, all | Original gate → reverse rank, same budget |
| --- | ---: | ---: | ---: | ---: |
| [PHerc0139, both mesh versions](../results/flow_139.json) | 14 | 235 | 26 → 61 | 19 → 24 of 38 |
| [PHerc0139, single version](../results/flow_139_single.json) | 14 | 117 | 13 → 32 | 9 → 13 of 20 |
| [PHerc0814](../results/flow_814.json) | 3 | 25 | 2 → 6 | 0 → 0 of 2 |
| [PHerc0211, exploratory](../results/flow_211.json) | 12 | 21 | 2 → 2 | 1 → 1 of 1 |

The eight PHerc0139 directories cover only four segments with two representations each. The second row removes the `-t2` versions while keeping the same centers. We use that subset for all further checks. Never add the first two rows.

## Exploratory checks at actual trace ends

The primary test uses a requested position which may be inside a measured track. [This check](../scrolljoin/natural.py) instead starts at real ends. Before either prediction we find the nearest reference within four voxels, require absolute tangent cosine ≥0.9, a full forward reference and nine incoming measurements on the same nearest line. Progress along the incoming chord can backtrack by at most one voxel between samples. Both checks use two-way coverage and endpoint error. Here the predicted path is scored against the assigned connected reference line, while the primary test also queries competing components of the same mesh.

| Source | Evaluable ends / all ends | All, original → Flow | Same count, original gate → Flow reverse | Learned rank |
| --- | ---: | ---: | ---: | ---: |
| [Paris 4](../results/tips_paris.json) | 3,810 / 302,044 | 535 → 1,235 | 238 → 371 of 465 | 390 |
| [PHerc0139](../results/tips_139.json) | 297 / 30,772 | 86 → 130 | 54 → 53 of 62 | 53 |
| [PHerc0814](../results/tips_814.json) | 17 / 15,864 | 2 → 2 | No slots | — |
| [PHerc0211](../results/tips_211.json) | 41 / 36,168 | 18 → 18 | 9 → 9 of 9 | 9 |

Only 1.26% of Paris 4 endpoints qualify, on 414 reference lines. At the same 465-slot budget the arc-only counts are 326 and 378. The strict improvement includes the change in progress measurement. A reviewer facing arbitrary ends should not expect the same success rate. The [actual queue](review.md) samples without references and adds spacing and measured-group checks. We have not measured the precision of that queue on unlabeled regions.

### When a shorter extension is useful

The optional [adaptive procedure](../scrolljoin/adaptive.py) starts with the same 1,024-eligible ends. It keeps the longest of 1,024, 512 and 256 voxels meeting the original support and return thresholds. The length choice never sees the reference. Strict agreement is evaluated at the selected horizon. These counts precede the queue's additional spacing and group checks.

| Sample | Flow at 1,024, hits / offered | Flow adaptive, hits / offered | Sum of strict lengths, fixed → adaptive | Adaptive 0.3 control, hits / offered |
| --- | ---: | ---: | ---: | ---: |
| [Paris 4](../results/adaptive_paris.json) | 471 / 602 | 1,137 / 1,422 | 482,304 → 735,232 | 780 / 1,172 |
| [PHerc0139](../results/adaptive_139.json) | 62 / 71 | 120 / 146 | 63,488 → 87,808 | 105 / 123 |

All 471 Paris 4 full-length successes are preserved by design. The extra 666 successes are shorter. The sum can count overlapping regions repeatedly. The extra length costs 820 additional proposals. For PHerc0139, the adaptive procedure offers more paths but a lower fraction of them pass.

## Human annotations and external methods

The [Windcon study](https://github.com/praysimanjuntak/windcon) uses human same-winding arcs and evaluates constraint sets in fits. [Lattice Unroll](https://github.com/mrwatts88/lattice-unroll) assigns windings through intersections of horizontal and vertical tracks. Those targets differ from this fixed-distance continuation task. We make no cross-project score comparison.

Our [human arc audit](../scrolljoin/human_arcs.py) found 50 planar arcs in the official same-winding file. Only eight reach 1,024 voxels. None of the eight lie exactly on a usable XY center. Projecting to the nearest plane within four voxels in Z left five usable starts. Both long tracks passed. On the three short ones the original walk scored three and Flow scored two. The test has too little support for an independent conclusion, and three of four depths coincide with pilot depths. Treat it as a warning against claiming external validation.

The [Progress Prize criteria](https://scrollprize.org/prizes#progress-prizes) favor use on real data and comparisons to existing inputs. The next consequential test is a matched spiral fit with the existing fibers and winding inference, with and without reviewed groups. We have not run that fit, measured expert effort or demonstrated better text recovery.

## Reproduce

Use a fresh private directory for each acquisition. Check [the terms](https://dl.ash2txt.org/LICENSE.txt), [installation](../ARCHIVE.md#try-it-locally) and the [protocol](protocol.md). These commands need network access for acquisition. The scoring steps run locally. The upstream assets are mutable.

```bash
python -m scrolljoin.paris paris-pilot
python -m scrolljoin.paris paris-prospective --prospective
python -m scrolljoin.compare paris-prospective --patches paris-pilot/0000_* -o local-main.json
python -m scrolljoin.lengths paris-prospective --patches paris-pilot/0000_* -o local-lengths.json
python -m scrolljoin.natural paris-prospective --patches paris-pilot/0000_* -o local-ends.json
python -m scrolljoin.adaptive paris-prospective --patches paris-pilot/0000_* > local-adaptive.json
python -m scrolljoin.human_arcs
python -m scrolljoin.native PHerc0139 local-139 --single
python -m scrolljoin.compare local-139 -o local-139.json
python -m scrolljoin.natural local-139 --native-lines -o local-139-ends.json
python -m scrolljoin.adaptive local-139 --native-lines > local-139-adaptive.json
```

For the other transfer rows run `scrolljoin.native` with the corresponding scan name and a new directory, omitting `--single`. For the [development table](../results/flow_dev.json) use the same compare command with the 24 [0.3 holdout](ribbon.md) centers. Rebuild the figure with `python docs/flow_chart.py`.

### See five contrasting cases

```bash
python -m scrolljoin.evidence paris-prospective --patches paris-pilot/0000_* -o comparisons.html
```

Optionally add `--ct /path/to/scan.zarr/2` for the [matching local scan](review.md#add-the-center-ct). The output is private. The [selection code](../scrolljoin/evidence.py) picks one case of branch disagreement, a likely distance error, a regression, a joint failure and a joint success. Within each outcome category it takes the middle absolute difference in endpoint errors. Categories were chosen after scoring. Review the full counts before interpreting any example. Compare the overlays and disable all three to inspect the input.

### Throughput

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python docs/benchmark_flow_batch.py --slab paris-prospective/Paris4-15804.npz
```

In the [recorded CPU run](../results/flow_speed.json) one batch of 64 measured starts took a median 0.429 s versus 6.812 s serially, across three alternating runs on one shared field. The largest coordinate difference was 1.82 × 10⁻¹² voxels. All 168,960 nearest indices matched. This measures vectorization of the same Flow implementation and excludes loading, field construction, ranking, HTML and human review. Wall times depend on hardware and concurrent load.
