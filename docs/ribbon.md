# Growing a 1,024-voxel path from a short seed

Can a reviewer trace the next part of a winding using only two seed points and five planes of existing machine tracks? We took two positions 16 voxels apart along a verified PHercParis4 section, hid its continuation from the estimator and asked for the next 1,024 voxels. We left the machine tracks intact. This experiment tests an extension under real variations in track coverage. It does not assign a winding number.

On 18 additional depths, the moving fit followed **347 of 958** reference paths within six voxels, compared with **260** using the center alone and **265** using a flat fit to the same five planes. It beat the center on 14 depths, tied on two and lost on two. At four voxels the counts fell to **163, 112 and 93**. Two depths contributed 454 of the 958 seeds.

| Path check | Seeds | Center only | Five planes, flat | Five planes, tilt |
| --- | ---: | ---: | ---: | ---: |
| [Pilot](../results/ribbon.json), six voxels | 524 | 125 | 136 | 170 |
| [Additional depths](../results/ribbon_repeat.json), six voxels | 958 | 260 | 265 | 347 |
| Additional depths, four voxels | 958 | 112 | 93 | 163 |
| Additional depths with interrupted center coverage, six voxels | 608 | 19 | 36 | 87 |

**Review filter.** Start again from the predicted end, facing backward, with no inherited tilt. Keep an extension when the two walks stay within two voxels of each other at matching distances and the weakest eight-step average of local support exceeds 0.5. We chose these thresholds on the pilot and froze them before running the 18 additional depths. No model was trained.

The filter retained 120 pilot paths and 98 passed the six-voxel check. On the additional depths it retained **229 of 958** and **183 of 229** passed. Only 109 passed at four voxels. Among the 50 retained cases with interrupted coverage, just 22 passed at six. Reviewers should check the underlying scan before using an extension.

With equal review counts per depth and every method ranked solely by maximum reverse discrepancy, 182 of 229 passed for the moving fit, 172 for the center and 160 for the flat fit. This advantage is smaller than the difference over all seeds. The ranked lists can include proposals that fail the separate support filter.

## Did the path reach the intended endpoint?

[Additional checks](../results/ribbon_checks.json) on the 18 depths were designed **after** seeing these results. We kept the estimator and filter fixed. Of the 347 checks passed by the moving fit, 118 predictions ended more than six voxels from the exact target endpoint. The primary check allows 32 voxels of progress error along the line.

For a stricter test, we also required the exact endpoint to be within six voxels and every four-voxel reference sample to have a predicted point within six voxels and 32 voxels of expected progress. **227 of 958** passed for the moving fit, 121 for center only and 176 for the flat fit. The moving fit retained 135 such matches in its 229 filtered proposals.

Of the 608 interruptions, 500 had a center track sample within four voxels of a reference point somewhere on each side. On this subset, 66 passed the original six-voxel test for the moving fit, 11 for center only and 28 for the flat fit. Across all 958 seeds, the moving fit recovered 109 paths that center alone missed and lost 22 that center alone recovered.

## A fresh test with the stricter outcome fixed in advance

After examining the first 32 sections, we froze the walk, thresholds and endpoint check. We chose 24 targets at the midpoints of equally spaced depth bins from 7,200 to 17,400. Each center was the nearest available depth on the eight-voxel lattice at least 40 voxels from any of the earlier centers and a separate transverse-annotation sample. The [center list](../scrolljoin/paris.py) was fixed before fetching these slabs. All 24 contributed seeds.

| Outcome on 1,198 mesh starts | Center | Flat | Tilt |
| --- | ---: | ---: | ---: |
| **Primary** · arc, endpoint and two-way coverage at six voxels | 154 | 228 | **293** |
| Arc check at six voxels | 327 | 352 | 435 |
| Arc check at four voxels | 140 | 150 | 227 |
| Arc at six voxels on 754 interrupted segments | 22 | 64 | 107 |
| Arc at six voxels on 314 reverse-ranked attempts per method | 211 | 216 | 241 |

[Strict counts](../results/ribbon_holdout_checks.json) · [Arc and filter counts](../results/ribbon_holdout.json) · [Comparison with the original measured tracks](raw_track.md)

The primary improvement over the flat control was 65 additional matches, or 5.43 percentage points. The tilt fit won on 14 depths and tied on ten. Against the single-plane control it won on 17 and tied on seven. The busiest three depths contributed 645 of 1,198 starts. Averaging the difference in success rates equally across depths gave a 5.96 percentage point gain over the flat control. Neither measure is a cross-scroll estimate.

Among 314 proposals retained by the ribbon filter, 241 passed the arc check and **167** passed the primary check. Thresholds for the filter were set using only the pilot. The later [observed-start comparison](raw_track.md) and example selection are exploratory. No independent set of scrolls or live reviewer study was involved.

The private acquisition notebook recorded the following SHA-256 values before downloading the 24 groups. This is a study log, without external preregistration.

```text
0047b2b65c35fe18c32cbc62e0a65e51f473a8348b9fc7332b0c752eb1b622ec  scrolljoin/ribbon.py
c89a56c022d8e220f7a7a9cbdb124df36409787a61e7674f5a397e6460d7e8e4  scrolljoin/ribbon_checks.py
```

## How the walk works

At each four-voxel step, predict a point ahead and a corresponding position in each adjacent plane. The moving fit remembers how far the sheet shifts along its local normal per eight voxels of depth. Each plane contributes its nearest measured point and a local tangent estimated from the chord spanning up to five samples on each side. Tangent sign follows the current heading.

The [implementation](../scrolljoin/ribbon.py) reduces the influence of implausible angles, large offsets and samples that stop short of the predicted position. A weighted linear fit estimates a sideways correction and a change in tilt across depth. A wider neighborhood influences turning direction, so a nearby parallel layer can help predict a bend with little effect on position. The center-only and flat controls use the same integrator with zero tilt. The estimator never sees the target, another mesh position or trace IDs.

## What counts as a match

- We intersected the six [reference surfaces](paris.md) at each center and sampled connected lines every voxel. Tips start at arclength 24 and recur every 1,088 voxels on each line when the full target fits. The tail is 16 voxels behind the tip. This leaves nonoverlapping test intervals on each line. Thirteen of 14 pilot centers and all 18 additional centers had eligible seeds.
- At every four-voxel step, the nearest reference sample anywhere in the same patch must be within the distance threshold, on the same connected line and within 32 voxels of expected arclength. This checks which part of a folded path was reached. On the additional depths, the arc condition rejected 144 moving-fit predictions that passed distance alone, including eight that passed the review filter.
- **Interrupted** means that for five consecutive target samples spanning 16 voxels, each has no center-plane track sample within six voxels. This diagnostic requires the hidden target. It can include long unsupported regions and offsets between sources.
- The JSON reports contain per-depth counts. Plain method names cover every seed, the `_gate` suffix applies the review filter and `_rank` takes the same number of slots per depth as the moving fit's filter. A depth without a valid seed has an empty record.

The check is sampled and directed from prediction to mesh. It allows some progress error. A missing neighboring layer in the reference can conceal a jump. Conversely, a noisy reference or a closer parallel turn can veto a good extension. A successful check is evidence of agreement with that mesh. Reliability on user-placed seeds, other scrolls and downstream unwrapping remains unknown. The same six surfaces span multiple depths, so these are correlated observations.

## Run locally

Use a local family-0 XY slab with five planes eight voxels apart, matching the Paris 4 sampling. Supply two observed YX positions about 16 voxels apart, pointing from tail toward tip. This example uses placeholder coordinates. Choose a fresh output path and keep the result private.

```bash
python -m scrolljoin.ribbon trace local.npz --tail 100 200 --tip 100 216 -o private.json
```

The result contains the seed, center depth, proposed YX positions and review checks. A failed filter still returns the attempted path for inspection. No mesh is needed for tracing.

For the comparisons, follow the [Paris data instructions](paris.md#reproduce) and run from the repository root with the mesh dependencies installed. The checks work offline once the data are available.

```bash
for sample in paris-pilot paris-repeat
do
  python -m scrolljoin.ribbon evaluate "$sample" --patches paris-pilot/0000_* -o "$sample/ribbon.json"
done
python -m scrolljoin.ribbon_checks paris-repeat --patches paris-pilot/0000_* -o paris-repeat/ribbon_checks.json
python -m unittest discover -s tests -p test_ribbon.py -v
```

For the 24 fresh centers, use a new private folder. The download command reads a separate set of five-plane slabs. Reuse the six patch directories from the pilot.

```bash
python -m scrolljoin.paris paris-holdout --holdout
python -m scrolljoin.ribbon evaluate paris-holdout --patches paris-pilot/0000_* -o paris-holdout/ribbon.json
python -m scrolljoin.ribbon_checks paris-holdout --patches paris-pilot/0000_* -o paris-holdout/checks.json
python -m scrolljoin.raw_track paris-holdout --patches paris-pilot/0000_* -o paris-holdout/raw.json
```
