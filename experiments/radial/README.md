# A reversible correction for a fitted spiral

Can machine traces improve an existing Villa fit without another training run? We adjusted only radius in the fitted spiral frame. The correction improved agreement with short human lines and sampled contours in all five groups of starting fits. **It did not reliably improve whole-patch agreement.** A separate depth lost strict quads. Treat the corrected map as an alternative to inspect and retain the original.

## What the correction guarantees

In fitted spiral space let $a$ be angle in turns and $r$ be radius divided by the fitted winding spacing. A point on an ideal sheet has integer phase $r-a$. [The CPU solver](repair.py) leaves angle and depth unchanged and maps radius to $r+u(a,r)$. It uses 320 periodic angular cells and 72 radial cells two windings wide. Displacement is zero at the axis and at or beyond radius 144.

The map limits each radial knot slope to $[0.35,2.5]$. Between angular knots the slope is a convex combination of adjacent slopes and remains positive. Every ray therefore has exactly one inverse. A binary search finds the interval, then linear interpolation recovers the original radius. The correction preserves radial order. It can still move a point to the wrong sheet and cannot repair angular order or defects inherited from the starting fit.

For each slab we sample every eighth vertex and the final vertex of each shell-filtered XY trace on five planes. We unwrap the angle along each trace. Pairs 2, 8 and 32 samples apart should have the same corrected phase. Three robust least-squares updates enforce these differences. Three more include attraction to the closest integer phase. The nearest control uses only this attraction for all six updates. Both use identical grids, regularization and slope bounds. The original proposal additionally used signed neural ray pairs. All starting fits include neural winding evidence, even when the correction uses only tracks.

## What happened on PHercParis4

The first two windows are 40 voxels deep, centered at 10340 and 10604. These are familiar regions from [the earlier Villa runs](../spiral/README.md). Four seeds repeat the same references. Each row below covers 44,172 strict quad evaluations, 4,916 human point evaluations and 52,180 contour samples. The two deviation columns give mean absolute error about each strip's unsnapped median in winding units. Lower is better.

| Base checkpoints | Strict quads | Human points | Contours | Human deviation | Contour deviation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 15.6% | 48.5% | 43.8% | 0.210 | 0.385 |
| Nearest | 18.7% | 64.6% | 52.0% | 0.235 | 0.397 |
| Tracks and neural pairs | 25.3% | 69.0% | 49.4% | 0.080 | 0.335 |
| Tracks only | 35.9% | 68.9% | 64.6% | 0.087 | 0.231 |

The [original protocol](protocol.md) required a five-point gain in strict quad percentage over both controls without a pooled human loss against the original fit. Tracks plus neural pairs passed on the base fits. They failed on the [Windcon repeat](repeat_protocol.md), scoring 26.7% against 23.0% original and 23.6% nearest. The stronger tracks-only variant emerged from that follow-up. Of its 8,944 extra strict hits on the base fits, **8,688 came from depth 10340**.

We [fixed a further comparison](transfer_protocol.md) on four other starting conditions. Each triple lists original / nearest / tracks only. The same quad criterion applied, with no pooled human or contour loss against the original.

| Starting supervision | Strict quads | Human points | Contours | Criterion |
| --- | ---: | ---: | ---: | --- |
| Windcon | 23.0 / 23.6 / 22.4% | 47.0 / 60.5 / 64.9% | 48.9 / 57.5 / 54.9% | Missed |
| Single rows | 19.7 / 24.0 / 24.6% | 52.1 / 65.7 / 71.6% | 42.0 / 50.4 / 64.7% | Missed |
| Flow | 16.6 / 19.7 / 32.6% | 53.7 / 67.8 / 70.9% | 36.8 / 43.8 / 66.7% | Passed |
| Witnessed links | 16.9 / 22.8 / 35.7% | 53.5 / 66.9 / 68.1% | 38.6 / 47.0 / 71.5% | Passed |

Across the 40 starting fits, tracks only beat the original on 31 strict quad counts, 38 human counts and 34 contour counts. Against nearest the counts were 26, 27 and 29. These comparisons share geometry and are dependent. Median time for transforming observations, assembling equations and solving the track correction was about 3.2 seconds per fit on a shared CPU, excluding data loading, initial Villa training and evaluation.

[Base and Windcon scores](primary.json) and [other starting fits](alternate.json) include every seed, the early difference-only stages tagged `_diff`, and checkpoint fingerprints. Local protocol timestamps record the order of exploration. They are not an external preregistration.

## Additional top-band depth

[Before fitting 14068](fresh_protocol.md) we selected this center for its six planar lines, different mesh and available training fibers. Other ScrollJoin experiments had already studied the area. We used two seeds. The [fixed repeat](fresh.json) **failed**.

| Starting from the base fit | Strict quads of 4,170 | Human points of 448 | Contours of 4,288 |
| --- | ---: | ---: | ---: |
| Original | 81 | 240 | 1,901 |
| Nearest | 113 | 294 | 1,967 |
| Tracks only | 69 | 366 | 2,241 |

The short window cuts the top-band mesh into disconnected pieces. Villa propagates a target from the central column to only 92 of 2,085 quads per seed. Even perfect agreement on these quads could reach only 4.4% of the fixed denominator. The five-point improvement criterion was therefore unreachable. Tracks only also lost to both controls among those quads with targets. All mid-band quads had targets. No tested fit passed the 95% patch or 90% boundary threshold. These geometry checks do not measure readable area or ink recovery.

## Reuse or reproduce

The numerical core needs NumPy and SciPy with `cg(rtol=...)` support. Run `python test_repair.py` in this directory for synthetic order, inversion, seam and solver tests. In Python, supply concatenated ordered **fitted spiral YX** samples in voxel units, a length per polyline, and the model's positive spacing `dr` in voxels per winding.

```python
from repair import fit_corrections

stages = dict(fit_corrections(track_yx, lengths, dr))
correction = stages["coupled"]
updated = correction.apply_zyx(spiral_zyx)
restored = correction.apply_zyx(updated, back=True)
```

Use the same frozen coordinate frame for estimation and application. Each fit shares one correction across its local slab. Applying it across unrelated depths or a different model has not been tested. Consecutive trace samples must span less than half a turn. The optional `Edited` adapter supports CPU evaluation without gradients.

For the real data, follow the [private spiral setup](../spiral/README.md#reproduce-privately), including the pinned Villa modules and data terms. Set `RAD` to this directory's absolute path and `EXP` to the sibling `spiral` directory. From the private workspace, with the environment active, run the following for the base comparison and the additional depth.

```bash
for z in 10340 10604
do
    python "$EXP/run.py" "$z" --arms base --seeds 1 2 3 4
done
python "$RAD/compare.py" --include-pairs -o local-base.json
python "$RAD/fresh.py" --prepare --train -o local-fresh.json
```

The top-band script uses [separate checksums](fresh_inputs.json) for the additional slab, mesh and four fiber ranges. To repeat all other starts, first generate the Flow, link and Windcon inputs described in the spiral setup.

```bash
python "$EXP/rows.py" -o local-match.json
for z in 10340 10604
do
    python "$EXP/run.py" "$z" --arms ctrl rows joins links --seeds 1 2 3 4
done
python "$RAD/compare.py" --starts ctrl base --include-pairs -o local-primary.json
python "$RAD/compare.py" --starts rows joins links -o local-alternate.json
```

The runner prints preparation and solve times. `--private-grids` optionally saves offsets. Keep geometry, offsets and model weights private. Software licensing does not alter the [source data terms](https://dl.ash2txt.org/LICENSE.txt).
