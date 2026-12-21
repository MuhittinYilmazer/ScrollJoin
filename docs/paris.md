# What the two-neighbor check buys

ScrollJoin 0.2 recovers more deliberately hidden trace intervals than a geometry-only list of the same length. Real breaks have no such answer key. Six reference surfaces covered too few proposals to establish how often the two ends belong to the same winding.

## Changes on the original eight scrolls

The [original geometry test](methods.md) still generates candidates. Version 0.2 discards both proposals when their sampled curves intersect. Each adjacent section must have exactly one qualifying trace. At either tip or either anchor, a competing trace as close as the selected trace vetoes the match. The last check measures distances in both directions between the supporting trace and the proposed path, including the observed ends out to their anchors. The maximum allowed distance is six voxels.

On 24 centers this left 96 of 5,054 eligible proposals. Both reserved outer sections supported **67 of 96**, compared with 45 for geometry and 34 for shortest gap at equal counts per center. The outer test still uses the 0.1 rule at ten voxels. All five planes share a predictor. The [initial four](../results/guarded.json) and [second four](../results/guarded_b.json) gave 28 vs 18 and 39 vs 27 against geometry, respectively. Version 0.1 selected 151 pairs. Comparing the two versions' percentages alone ignores the change in list length.

Every link touching a labeled tip now counts as an attempt, even if the other end has no label. Pooling the 18- and 36-voxel cuts without extra loss, 25,694 of 64,054 hidden intervals were recovered and **12 of 25,706 attempts failed**. Those 12 would have been excluded under the original scoring convention. With fragment removal, 9 of 20,516 surviving tips missing their partner were used.

## Paris 4 sample

We used the [PHercParis4 spiral inputs](https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md), specifically the family-0 XY tracks from `2um_ds2_ps256_surf_v2.dbm.vctracks` and six TIFXYZ surfaces under `verified_patches`. The [sampling code](../scrolljoin/paris.py) lists the centers and surfaces. The first 14 centers include ten chosen for annotation density and four by depth fraction. Another 18 cover separate depths of the same scroll. All 160 sampled planes are distinct, with eight voxels between planes within each group. The following checks use the center and its two closest neighbors, or just the center depth for the shortcut test. The same surfaces recur across sections, so these counts do not represent independent trials.

## Artificial cuts at equal review counts

We hid parallel strips every 448 voxels in the center section, once for each axis. Each band has an even width drawn uniformly from 12 to 48 voxels. A labeled pair records one continuous source trace crossing a strip. The second condition gives the high-side fragment of each crossing a 30% chance of removal. A fragment may participate in multiple crossings. The seed is center Z + axis index + 17, plus 40,000 for widths. Neighboring sections remain intact.

For each center, axis and removal condition, every method gets as many slots as the two-neighbor rule selects. Geometry ranks by cost. The one-neighbor control puts proposals supported on at least one side first, then orders by cost. Shortest gap uses endpoint distance. Ties retain candidate order.

A link is **exact** if it recovers the specific hidden interval. Any other link touching a labeled tip **fails**. Two unlabeled tips give an **unknown** outcome. The unrestricted lists use no labels for selection.

| Fragment removal | Ranking | Slots | Exact | Failed | Unknown |
| --- | --- | ---: | ---: | ---: | ---: |
| None | Shortest gap | 18,656 | 7,112 | 64 | 11,480 |
| None | Geometry | 18,656 | 9,413 | 36 | 9,207 |
| None | One or more first | 18,656 | 14,375 | 37 | 4,244 |
| None | Both required | 18,656 | 17,775 | 22 | 859 |
| 30% rule | Shortest gap | 12,169 | 2,923 | 45 | 9,201 |
| 30% rule | Geometry | 12,169 | 4,652 | 27 | 7,490 |
| 30% rule | One or more first | 12,169 | 8,332 | 49 | 3,788 |
| 30% rule | Both required | 12,169 | 11,342 | 37 | 790 |

The two-neighbor rule recovered 17,775 of 56,961 available pairs without removal and 11,342 of 37,489 with removal. In the latter test it also made **more known mistakes than geometry**. The large difference in unknowns prevents an overall error comparison.

As a separate diagnostic, we gave every method only candidates touching at least one labeled cut, then recalculated the budget within that pool. This requires the answer key. The table counts failures, with the same number of slots per method.

| Sample | Removal | Slots | Shortest gap | Geometry | One or more first | Both required |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [14 centers](../results/budget.json) | None | 7,740 | 141 | 68 | 20 | 7 |
| [18 more](../results/budget_repeat.json) | None | 10,057 | 211 | 96 | 36 | 15 |
| 14 centers | 30% rule | 4,987 | 197 | 81 | 32 | 16 |
| 18 more | 30% rule | 6,392 | 272 | 98 | 47 | 21 |

## Natural breaks and reference coverage

We froze the lists before checking the six surfaces. We sliced each mesh at the center depth and followed connected, unbranched paths within a single patch. A supporting subpath must span both anchors, measure 70–135% of the proposed path length and pass a bidirectional distance check. Coordinates stay in the input voxel frame. The [pilot](../results/paris4.json) and [repeat](../results/paris4_repeat.json) use the same surfaces.

| Ranking | Slots | Within 3 voxels | Within 6 | Within 10 |
| --- | ---: | ---: | ---: | ---: |
| Geometry | 399 | 3 | 4 | 5 |
| Smallest error on either side | 399 | 3 | 5 | 7 |
| Both required | 399 | 6 | 9 | 10 |

Some mesh appeared on 31 of 32 centers. Yet only ten of the 399 two-neighbor proposals had even one tip within six voxels of a reference. Shifting the proposed paths by −32 or +32 voxels in Y still produced three or four matches at six voxels. **Nine matches cannot be interpreted as nine correct links or 390 errors.** Patch coverage, registration, tolerance and nearby windings all affect the result.

## A check where geometry won

On mesh slices we removed a fixed 36-voxel arc and presented the true continuation and a decoy separately. The decoy starts 4–16 voxels from the target, follows a similar tangent and lies at least 128 two-voxel samples away along the path. We pooled the offers passing geometry within each center and matched the two-neighbor list length. Across the [pilot](../results/challenge.json) and [repeat](../results/challenge_repeat.json), geometry selected **one decoy in 993 slots** and the two-neighbor rule selected **nine**.

In a separate paired test, choosing the chord length closest to 36 alone picked the local continuation in **2,835 of 2,860 pairs**. Only 20 centers contributed pairs. The [pilot](../results/shortcut.json) and [repeat](../results/shortcut_repeat.json) expose a shortcut in the generator. A method can do well here by exploiting the fixed gap length. Neither test estimates the frequency of jumps on natural breaks.

## Reproduce

Read the [data terms](https://dl.ash2txt.org/LICENSE.txt) first. Run from the repository root with fresh private directories. The first two data commands make network requests. Check for 14 and 18 slab files respectively and six patch directories in the first folder. Upstream files can change. Keep all inputs, caches and reviews private.

```bash
python -m pip install '.[mesh]'
python -m scrolljoin.paris paris-pilot
python -m scrolljoin.paris paris-repeat --repeat
for sample in paris-pilot paris-repeat
do
  python -m scrolljoin.budget "$sample" -o "$sample/budget.json"
  for check in reference challenge shortcut
  do
    python -m "scrolljoin.$check" "$sample" --patches paris-pilot/0000_* -o "$sample/$check.json"
  done
done
```

Compare `reference.json` with the corresponding `paris4` report. The other names match the report prefixes. The [eight-scroll instructions](../ARCHIVE.md#reproduce-the-eight-scroll-controls) use separate data.
