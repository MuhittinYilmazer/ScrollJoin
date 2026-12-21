# Can one connected patch splice onto inconsistent turns?

**Yes, even in the original UV order.** In a CPU replay of PHerc0332 FR20, one patch passed Villa’s splice profile with 17 adjacent target pairs separated by at least half a turn. The export wrote 320 grid points on winding 58 and 21 on winding 59. The [export guard](splice-guard.patch) left the fitted coordinates in place. We recommend reporting this case before proposing a default policy.

[Terminal capture](evidence.png) · [Three-cell reproducer](minimal.py) · [Issue and PR drafts](DRAFTS.md) · [Aggregate results](results.json)

## What fails

[Villa’s scorer](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting/satisfaction_metrics.py#L380-L394) anchors the target at a central column. [Native code](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting/cpp/spiral_sampling.cpp#L1019-L1134) uses angular crossings along a row and rounds a difference of radius residuals at an overlap column between rows. That difference can exceed half a pitch without a seam crossing. A single turn jump can propagate through many cells. [Export and live preview](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting/spiral_helpers.py#L1056-L1167) can then send two sides of the same edge to distant locations. Splicing accepts either the patch or boundary gate and rasterizes all assigned, in-range quads.

Let a be azimuth in turns, in [0,1), and k the assigned integer. If a connected patch represents one continuous sheet away from the axis, and each adjacent lifted phase step is strictly below half a turn, the only valid step is kⱼ − kᵢ = round(aᵢ − aⱼ). It must sum to zero around each cycle. These differences are invariant under relabeling vertices while preserving adjacency, masks, coordinates and constraints. They determine k up to a constant. Absolute targets also require the same anchor and rounding convention. A different center column, a separate component or a threshold tie can break that second condition. Rotation can change triangulation as well. We compare aligned quad decisions and use **no rotation** for the file export.

[Export orientation](https://github.com/ScrollPrize/villa/pull/1899) is intentional. [Input grids](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting/object_store_inputs.py#L1049-L1112) retain stored indices. The defensible defect is a locally inconsistent snap reaching the writer. General UV invariance is not a documented guarantee. No exact duplicate surfaced in our public issue and PR searches. [#1621](https://github.com/ScrollPrize/villa/issues/1621) covers whole-patch offsets, which this guard cannot detect. [#1855](https://github.com/ScrollPrize/villa/issues/1855) and [#1864](https://github.com/ScrollPrize/villa/pull/1864) concern attachment constraints.

## Evidence and costs

We used 72 [previously studied patches](../../experiments/chart/) plus the next 24 held IDs by filename SHA-256. The sets have 72,826 and 15,915 quad centers. They can overlap in space. Both published fits reuse the same evidence. These are machine-grown surfaces with no independent labels for physical switches.

| Original input order | Conflicting edges | Patches affected | Passing profile → retained for export |
|---|---:|---:|---:|
| First 72, seed 1 | 250 | 7 | 52 → 51 |
| First 72, seed 2 | 340 | 6 | 53 → 52 |
| Additional 24, seed 1 | 39 | 1 | 17 → 17 |
| Additional 24, seed 2 | 28 | 1 | 18 → 17 |
| Paris 4, one mid-band patch at Z 10340 | 123 | 1 | 0 → 0 |

[Real export](export.json) uses one selected failure, `band-seed349917-20261019-223501-435.tifxyz`, FR20 seed 1, one-cell erosion, L2 Z [6690,7170), margin 160, step 20, windings [0,63). Of 329 quads, 299 target 58, 29 target 59 and one has no assigned target. Both builds retain the same scores. Comparing saved x/y/z TIFFs for all 63 turns, 341 spliced positions changed, zero plain positions changed and no valid grid point became missing. Maximum displacement was 36.81 L0 voxels. The terminal assertion belongs to our reproducer. Villa does not throw an exception. A full atlas with overlapping patches could overwrite these same positions.

**Trade-off.** The check rejects the entire conflicting patch, including usable parts. The source changes are real. Whether any of the rejected patches are physically wrong remains unknown. Strong distortion, torn or incorrectly connected grids and angular undersampling can cause false alarms. Holes and uniform integer slips can evade detection. At 90° the first 72 had 7 / 4 changed profile decisions and 5 / 3 changed guard decisions. On the additional 24 those counts went from 0 / 2 to 1 / 1. Even the guard can increase sensitivity. [CPU guard times](guard.jsonl) were 3.6–5.4 ms per 72 patches at the median of eleven calls. The guard assumes Villa’s row-major packed IDs, loops over eligible patches and copies angles to host if necessary. GPU, very large atlases and interactive latency remain untested.

**Rejected alternative.** [Changing the row link](row-crossing.patch) removed direct edge contradictions in these tests. It also changed the benchmark and admitted 4 / 2 previously rejected patches among the first 72. On the extra 24, rotating by 90° changed 233 / 166 strict flags before that edit and **790 / 623** after. Keep this diff for replication only. In [results.json](results.json) `patched` refers to this rejected edit. `original.changes.*.guard_gate_changes` applies the separate export veto to original targets.

## Reproduce

Use a private work directory. Set SJ to the ScrollJoin root, V to a clean Villa clone and FR20 to the data directory, all absolute. Follow [the data terms](https://dl.ash2txt.org/LICENSE.txt). The scan-free first check needs only NumPy and Villa's CPU extension. Use a built spiral-fitting environment or the targeted Linux build below with the [CPU requirements](../../experiments/spiral/requirements.txt), PyTorch 2.12.1 CPU, nanobind 2.9.2 and a C++20 compiler. We ran the panel on Python 3.12.16 and also reproduced the case with Python 3.14.11, NumPy 2.5.5 and SciPy 1.18.1.

```bash
set -e
PIN=728f25be9a086c530cfaed82836b3da0036dc1db
C="$SJ/contrib/uv"
E="$SJ/experiments"
W="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 FIT_SPIRAL_DEVICE=cpu
git -C "$V" worktree add --detach "$W/before" "$PIN"
git -C "$V" worktree add --detach "$W/guard" "$PIN"
git -C "$W/guard" apply "$C/splice-guard.patch"
export VILLA="$W/before/spiral-fitting"
sh "$E/chart/build_native.sh"
cp "$VILLA/vc_spiral/__init__.py" vc_spiral/
paths="$W:$E/fr20:$E/chart:$E/ordered"
export PYTHONPATH="$paths:$VILLA"
python "$C/minimal.py"  # [3,3,3] along a row, [3,3,4] down a column
python "$E/fr20/fr20_fetch.py" --seed 1 --models-only --data-dir "$FR20"
python "$C/export_case.py" "$FR20" --out plain
if python "$C/export_case.py" "$FR20" --check; then exit 1; fi
export PYTHONPATH="$paths:$W/guard/spiral-fitting"
python "$C/export_case.py" "$FR20" --out checked --check
python "$C/compare_export.py" plain checked
python -m pytest -q "$W/guard/spiral-fitting/tests/test_preview_splice.py"
```

The larger comparison requires both fits, two score JSONs and the 96 patch directories. Run the following in the same shell. For the archived scorer comparison build its own extension in a separate directory. The two patches are alternatives.

```bash
python "$E/fr20/fr20_fetch.py" --data-dir "$FR20"
python "$E/chart/obtain.py" "$FR20" > first
python "$E/chart/confirm.py" "$FR20" 0 > extra
python "$C/fetch_reserve.py" "$FR20" > reserve
cmp first "$E/chart/mesh-hashes.txt"
cmp extra "$E/chart/extra-hashes.txt"
cmp reserve "$C/reserve.txt"
for i in 1 2; do python "$C/guard_check.py" "$FR20" --seed "$i"; done
git -C "$V" worktree add --detach "$W/rows" "$PIN"
git -C "$W/rows" apply "$C/row-crossing.patch"
export VILLA="$W/rows/spiral-fitting"
mkdir rowbuild
(cd rowbuild && sed 's/d4331c3b5864c20fd05df4a55a1c864004e964a0/3f1cd9aa4b259d4dd9ee5321590e87c34bbee998/' "$E/chart/build_native.sh" | sh)
cp "$VILLA/vc_spiral/__init__.py" rowbuild/vc_spiral/
# PARIS is the private original Paris run directory described below.
for side in env post; do
    if [ "$side" = env ]; then export PYTHONPATH="$paths:$W/before/spiral-fitting"
    else export PYTHONPATH="$W/rowbuild:$paths:$VILLA"; fi
    for i in 1 2; do
        python "$C/replay.py" "$FR20" "$side$i" --seed "$i"
        python "$C/replay.py" "$FR20" "${side}r$i" --seed "$i" --reserve --turns 0 1
    done
    (cd "$PARIS" && PYTHONPATH="$PYTHONPATH:$E/spiral:$SJ" python "$C/replay.py" "$PARIS" "$W/${side}paris" --paris)
done
python "$C/summarize.py" "$W" > local-results.json
```

Use the [Paris setup](../../experiments/spiral/README.md#reproduce-privately) through assets, then run `python "$EXP/run.py" 10340 --arms base --seeds 1`. The base model is a reduced 1,200-update fit. Paris provides a second-scroll diagnostic only. No Paris patch passed the splice gate in this case.
