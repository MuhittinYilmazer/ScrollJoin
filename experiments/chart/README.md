# Do the same quads receive the same winding after a UV rotation?

The answer was **no** on held PHerc0332 graph patches. At 90° the fraction of strict flags changing exceeded the [1% screening threshold](design.md) in all four comparisons. A quarter turn of the UV array keeps the physical quads fixed. We rotate the results back before comparing. A change can reflect target selection, which depends on a central column and on rounding at intermediate row junctions. We make no assumption that the original or rotated decision is the true one.

| Held patches | Seed | Quads | Strict hits at 0° → 90° | Flags changed | Largest contributor | Patches affected |
|---|---:|---:|---:|---:|---:|---:|
| Largest 24 | 1 | 43,195 | 35,462 → 35,268 | 1,220 | 774 | 2 |
| Largest 24 | 2 | 43,195 | 35,726 → 35,128 | 850 | 784 | 2 |
| Other 24 | 1 | 14,411 | 11,914 → 12,090 | 282 | 157 | 4 |
| Other 24 | 2 | 14,411 | 11,431 → 11,982 | 583 | 498 | 3 |

On the large subset the order of the two fits reverses. Removing the largest contributor separately in each cell leaves both samples below 1% on at least one seed. The samples were selected by area and by filename hash from 597 held patches. Baseline area matched the published count on all patches after one cell of vertex erosion. Satisfied counts matched on 95 of 96 patch-seed evaluations, with a one-quad discrepancy in the remainder. [All rotations and controls](summary.json) use the Python evaluator. These graph-grown references share provenance with machine traces. Seeds repeat the same patches.

### An invariant alternative

Represent shifted radius in turns as q and azimuth as a in [0,1). For each four-neighbor edge i → j, set the integer lift difference to round(aᵢ − aⱼ). Check every edge after propagation. If each lifted edge spans strictly less than half a turn, the integer increments are unique and cycles close. Otherwise abstain on that component. Choose the remaining additive integer by rounding the component median of q minus the lift. A global integer change of lift cancels exactly in the target. Disconnected components have separate gauges. No absolute sheet identity follows. This changes both the anchor and the propagation rule. At 90° no target or flag changed on either sample. At 180° one flag changed in one seed. Test orientation stability separately from reconstruction accuracy.

### Does this change a reconstruction?

Yes, at the splice stage in this controlled replay. The [pinned evaluator](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting/cpp/spiral_sampling.cpp#L1048-L1132) rounds a radial difference at one shared column to join successive rows. A row can acquire an integer offset even where the azimuth does not cross zero. Along a row, the code instead follows the angular crossings. Exchanging the two axes can therefore change target assignments. The [rasterizer](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting/spiral_helpers.py#L1056-L1167) uses these targets and the looser splice profile.

We ran the compiled CPU sampler and the original splice rasterizer. Only the selected patches were present. Decisions were returned to the original vertex order, so diagonal choice, triangles, model and the output grid stayed fixed. Grid differences below count a patch replacing a fit point or the reverse, using an initially blank grid to identify the source. No full-scroll export, distance to the true sheet or human readability was tested.

| UV turn of 90° | Native strict flags changed | Splice decisions changed | Grid sources changed | Angular alternative in the same order |
|---|---:|---:|---:|---:|
| [48 patches, seed 1](packed-1.json) | 1,501 | 3 | 2,998 | 1 / 0 / 0 |
| [48 patches, seed 2](packed-2.json) | 1,433 | 1 | 1,450 | 0 / 0 / 0 |
| [24 additional patches, seed 1](confirm-1.json) | 948 | 4 | 1,553 | 0 / 0 / 0 |
| [24 additional patches, seed 2](confirm-2.json) | 724 | 3 | 1,496 | 0 / 0 / 0 |

The [additional sample](confirm.md) used the next 24 patches by hash, disjoint IDs from the first 48. It repeats the same two checkpoints and may share physical regions. Compiled and Python strict counts can differ slightly at thresholds. A fixed canonical ordering also guarantees stable indexing by construction. Stability alone cannot show which version is correct.

**Counterexample without scans.** Run [reproducer.py](reproducer.py) with the pinned Villa modules on the Python path. The clean chart passes in every orientation. After shifting its last rows by a turn, both the Python and compiled code still accept 1,280/1,280 quads with 40 inconsistent neighboring targets in one orientation. They accept 1,000/1,280 and reject the patch after rotation. All grid edges are shorter than 1.5 times the nominal pitch.

**What the simpler rule buys.** The [original stress test](packed.md) artificially moved an outer quarter of a mesh one turn. Of 140 / 148 perturbations the native splice accepted 46 / 39. Checking adjacent absolute angles reduced this to 2 / 2, tying the angular lift. The extra sample used the opposite displacement with a transition. Of 34 / 32 perturbations, native accepted 8 / 7, canonical ordering 8 / 6, a geometric length veto 7 / 5, and either a turn veto or angular lift 0 / 0. These are repeated injections on originally accepted patches, **not natural switch counts**. The veto also blocked one original patch per seed on the extra sample. Its physical correctness is unknown. The lift accepts additional original patches and changes the definition of a target. Do not substitute it in benchmark reports.

[continuity.py](continuity.py) exposes a diagnostic for a packed Villa evaluation. Use `conflict_mask(evaluation)` to list suspect patches. For an opt-in conservative experiment pass `guard_splicing(evaluation)` only to the splice rasterizer. It preserves the original evaluation and strict metrics, and can leave holes. On one packed batch of 72 original patches (72,826 centers), it found seven / six conflicts, reducing eligible counts from 52 / 53 to 51 / 52. It only checks assigned neighbors. It cannot find a common one-turn offset, bridge disconnected charts or establish correct absolute winding.

### Other checks on these same surfaces

In the original orientation the [joint cut](../ordered/) improved strict counts from 47,376 to 50,975 and from 47,157 to 51,022 out of 57,606. The simpler chain gave 51,481 and 51,018. The cut had already lost on held winding errors and line continuity. Increased area agreement here cannot reverse that failure.

Ranking 12 of 24 existing patches by the [single-fit margin](../localization/) captured 86.9% / 86.9% of failed quads on the largest group and 83.4% / 85.8% elsewhere. Ranking by disagreement captured 71.6% / 69.9% and 51.9% / 58.8%. Largest-first captured 54.4% / 53.4% and 78.5% / 79.7%. Uniform random expectation is 50%. The margin directly relates to the strict test's radial threshold, and these locations are known. This does not establish independent physical mistakes or time saved.

### Replay

Use the [FR20 data and environment](../fr20/FR20.md), also installing Pillow 13.0.0, kornia 0.8.2, trimesh 5.2.5 and tqdm 4.70.2 as in the [spiral setup](../spiral/). Use the [ordered fit](../ordered/) to obtain both cached fields. Set FR20, VILLA, CACHE and EXP to absolute paths for the data, pinned Villa spiral-fitting sources, fitted field directory and ScrollJoin experiments directory. Run in a private working directory.

```sh
export PYTHONPATH="$EXP/fr20:$EXP/ordered:$VILLA"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 FIT_SPIRAL_DEVICE=cpu
python "$EXP/chart/obtain.py" "$FR20" > mesh-check.txt
cmp mesh-check.txt "$EXP/chart/mesh-hashes.txt"
for s in 1 2; do
  for part in 0 1; do
    python "$EXP/chart/measure.py" "$FR20" "$CACHE" "$s" "$part" rotations
  done
done
python "$EXP/chart/report.py" "$FR20" rotations > results.json
cmp results.json "$EXP/chart/summary.json"
python "$EXP/chart/reproducer.py"
python -m pip install nanobind==2.9.2
sh "$EXP/chart/build_native.sh"
export PYTHONPATH="$PWD:$PYTHONPATH"
python "$EXP/chart/reproducer.py"
python "$EXP/chart/confirm.py" "$FR20" 0 > extra.txt
cmp extra.txt "$EXP/chart/extra-hashes.txt"
for s in 1 2; do
  python "$EXP/chart/packed.py" "$FR20" "$s" > "packed-$s.json"
  python "$EXP/chart/confirm.py" "$FR20" "$s" > "confirm-$s.json"
  python "$EXP/chart/check_guard.py" "$FR20" "$s"
done
```
