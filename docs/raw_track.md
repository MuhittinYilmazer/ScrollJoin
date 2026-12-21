# What if we just follow the existing trace?

On the 335 starts where the center trace ran far enough, the unchanged trace passed the stricter landing check 189 times. The ribbon estimator passed 179 times. The more useful question is what happens on the **760 starts where the trace ends early**. Ribbon passed 124 strict checks there. Its review filter retained 131 of those 760 starts, with 64 strict passes.

These results are from the original 14 and 18 sections of PHercParis4. The [observed start procedure](seed_stability.md) produced 1,095 usable starts out of 1,482 reference locations. Both methods receive the same measured point and direction. The reference supplies the requested neighborhood and the sign of travel. A start can be in the middle of an extracted line.

## Same starting point, two ways forward

We followed the supplied track in the chosen direction without changing rows, extrapolating through gaps or wrapping around its ends. A track that runs out before 1,024 voxels abstains. The table uses the calibrated distance calculation below. Ribbon runs from the original observed start, including when the available track ends early.

| Starts and method | Attempts | Within 6 | Within 4 | Strict landing |
| --- | ---: | ---: | ---: | ---: |
| Sufficient track, follow it | 335 | 242 | 111 | 189 |
| Sufficient track, ribbon | 335 | 260 | 145 | 179 |
| Sufficient track, ribbon passes filter | 277 | 229 | 135 | 158 |
| Same 277, follow the track | 277 | 213 | 100 | 166 |
| Short track, ribbon | 760 | 180 | 86 | 124 |
| Short track, ribbon passes filter | 131 | 87 | 48 | 64 |

The arc checks require all 257 predicted positions to fall within the given tolerance of the sampled mesh. The nearest point must also lie within 32 voxels of the corresponding reference arc address. A strict landing requires the six-voxel arc check, a final point within six voxels of the intended endpoint and coverage of every sampled reference position within six voxels by a prediction at most eight steps away in either direction.

Among the 335 paired attempts, 166 passed the strict check under both methods, 23 under the supplied track alone and 13 under ribbon alone. Both failed on 133. The supplied track had more strict passes in each batch, 57 against 56 and 132 against 123. On short tracks ribbon added 45 and 79 strict passes, respectively. The review filter retained 23 and 41 of these.

A possible fallback is to keep a sufficiently long original trace and use ribbon when it runs out. On these data that gives 313 strict passes out of 1,095 starts, compared with 303 for ribbon throughout. Filtering just the ribbon fallback gives 253 strict passes in 466 attempts, leaving 629 starts unresolved. This calculation is exploratory. Nearby traces share geometry, and the test does not measure reviewer time or establish physical winding identity.

## What happened at 24 new depths?

On the [new sections](../results/raw_holdout.json), 878 of 1,198 seeds were eligible. We could follow 288 original tracks for the full distance. The original passed **166** strict checks, the walk **145**. Both passed 138, the original alone passed 28 and the walk alone passed seven. A policy that always replaces the measured line would lose useful geometry.

On the remaining 590 starts, the original stopped early. The walk passed 140 arc checks and 94 strict checks. Its filter retained 125 proposals, with 73 arc passes and **49 strict passes**. The reviewer now sees 413 full proposals instead of 288. Their strict matches rise from 166 to 215, while their fraction of matches falls from 57.6% to 52.1%. This trades review effort for coverage. Time per confirmed path is unknown. The remaining 465 short starts yield no filtered proposal, and 320 original requests lacked an eligible starting chord.

This comparison is exploratory. In particular, the 24-depth acquisition fixed the primary mesh-start comparison in advance, but did not specify this fallback policy.

## Why distance calibration matters

On a pixel grid, tiny zigzags can add up to a large travel distance before the path reaches its destination. We first summed every edge length and sampled every four voxels. At this speed 352 tracks could span the requested distance, yet only three passed the six-voxel arc check. This result prompted the following additional control.

Starting at the observed point, group consecutive edges in blocks of eight, using the remaining edges for the last block. Give each block the straight-line distance between its ends. Divide this distance among the original edges in proportion to their lengths. A closed block with nonzero travel retains its original length. Sample at four-voxel intervals along this adjusted distance. All sampled points still lie on the supplied polyline. No future reference position enters this calculation. The calibration changes which tracks can reach the target, and can also underestimate travel around real bends. The short-track count always refers to the chosen distance calculation.

## Reproduce

Use the [Paris 4 caches](paris.md#reproduce). The [aggregate report](../results/raw_track.json) gives both distance calculations. Under each batch and the combined `all` group, `calibrated` contains the main comparison and `arc` contains the original edge-length control. Paired counts exclude all abstentions. The `raw_on_gate` counts apply the ribbon filter to the subset of long tracks.

```bash
python -m scrolljoin.raw_track paris-pilot paris-repeat --patches paris-pilot/0000_* --workers 2 -o local-raw-track.json
```
