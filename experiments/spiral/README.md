# Does the spiral fit change when we add ScrollJoin groups?

We used the [pinned Villa model](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting) on two short PHercParis4 windows. The [protocol](https://github.com/MuhittinYilmazer/ScrollJoin/blob/d9f59ed9942d263ef77fb8d3c67a80943545fc00/docs/fit_protocol.md) was fixed before scoring. We had already studied these reference regions. We selected them for their concentration of human annotations, so this is an exploratory downstream test.

**Decision.** Stop adding Flow groups. At equal extra supervision from existing rows, Flow scored 2,640 versus 2,561 on human point evaluations, but 19,177 versus 21,918 on mesh contours and 7,334 versus 8,701 on strict quads. Human counts reuse the same 35 lines at four seeds. The [branch sensitivity check](branch_stability.md) also changes strict counts without retraining. A [separate replay](../acquisition/) tests real logged relative constraints.

## Results

The primary comparison gave **90 extra satisfied human point evaluations** across seeds 1 and 2. Anchored Flow gained 600 and lost 510. Its net change was +208 on seed 1 and −118 on seed 2. On sampled mid-band contours, all four initial window and seed combinations got worse. These results give no secure basis for recommending automatic insertion into a full fit.

Each seed repeats the same 1,229 human points on 35 arcs and the same 13,045 sampled mesh points on six curves. Across four seeds, this gives 4,916 human and 52,180 contour evaluations. Neighboring points on one curve can move together. The fractions below give each point equal weight. Deviations are mean absolute distances to the unsnapped median in winding units.

### [Recorded comparison at seeds 1 and 2](initial.json)

| Input arm | Human of 2,458 | Mesh of 26,090 | Human deviation | Mesh deviation |
| --- | ---: | ---: | ---: | ---: |
| Base | 1,209 (49.2%) | 11,854 (45.4%) | 0.202 | 0.351 |
| Anchored Flow | 1,299 (52.8%) | 9,398 (36.0%) | 0.204 | 0.432 |
| Witnessed links | 1,440 (58.6%) | 9,925 (38.0%) | 0.207 | 0.343 |
| Windcon paths | 1,210 (49.2%) | 13,335 (51.1%) | 0.246 | 0.352 |

The added measurements cover very few annotations directly. Within 64 voxels of an added measurement, we found 51 distinct human points for Flow, 69 for links and 171 for Windcon. Across seeds 1 and 2, the Flow arm gained eight and lost 25 such evaluations. Most changes occurred farther away. A rise in overall counts cannot establish better joins at particular locations.

### Repeats on the same data

We ran seeds 3 and 4 after seeing the initial results. The [repeat](replication.json) used the same data and fitting settings. The [combined results](all-seeds.json) include all 32 fits in the original four arms.

| Input arm | Human seeds 3–4 | Mesh seeds 3–4 | Human seeds 1–4 | Mesh seeds 1–4 |
| --- | ---: | ---: | ---: | ---: |
| Base | 1,176 (47.8%) | 10,976 (42.1%) | 2,385 (48.5%) | 22,830 (43.8%) |
| Anchored Flow | 1,341 (54.6%) | 9,779 (37.5%) | 2,640 (53.7%) | 19,177 (36.8%) |
| Witnessed links | 1,191 (48.5%) | 10,195 (39.1%) | 2,631 (53.5%) | 20,120 (38.6%) |
| Windcon paths | 1,099 (44.7%) | 12,169 (46.6%) | 2,309 (47.0%) | 25,504 (48.9%) |

The second pair of seeds added 165 satisfied human point evaluations for Flow and 15 for links. Across all seeds, both arms lost contour samples in seven of eight window and seed combinations. Their mean human deviations both rose from 0.210 to 0.213 winding. The human count gain persisted on this small set of arcs, with little evidence of local repair. Within the 64-voxel distance, Flow gained 36 and lost 54 over the four seeds.

Each cell below counts satisfied human points (out of 1,229) and contour samples (out of 13,045) in that order.

| Seed | Base | Anchored Flow | Witnessed links | Windcon paths |
| --- | ---: | ---: | ---: | ---: |
| 1 | 475 / 5,846 | 683 / 5,023 | 712 / 4,532 | 589 / 6,530 |
| 2 | 734 / 6,008 | 616 / 4,375 | 728 / 5,393 | 621 / 6,805 |
| 3 | 561 / 4,528 | 636 / 4,888 | 622 / 5,042 | 530 / 6,212 |
| 4 | 615 / 6,448 | 705 / 4,891 | 569 / 5,153 | 569 / 5,957 |

### Additional check on the patch itself

We also ran villa's strict `get_patch_satisfied_areas` after the initial comparisons. This [post-hoc diagnostic](quads.json) uses a common target winding anchored at the central column of the patch. It tests the centers of all valid quads touching either window. The two windows contributed 5,506 and 5,537 quads per seed. All received a target. The denominator is 22,086 for each pair of seeds and 44,172 for all four. The same area weight applies to each quad of this patch.

| Input arm | Satisfied quads at seeds 1–2 | At seeds 3–4 | All four seeds |
| --- | ---: | ---: | ---: |
| Base | 2,705 (12.2%) | 4,207 (19.0%) | 6,912 (15.6%) |
| Anchored Flow | 2,307 (10.4%) | 5,027 (22.8%) | 7,334 (16.6%) |
| Witnessed links | 2,758 (12.5%) | 4,709 (21.3%) | 7,467 (16.9%) |
| Windcon paths | 4,201 (19.0%) | 5,969 (27.0%) | 10,170 (23.0%) |

For Flow the quad-area effect changed sign between the two seed pairs. None of these 32 fits cleared the 95% patch threshold or the 90% boundary threshold. These are two narrow windows through the same withheld mesh, with several different ways to measure agreement.

### Does the same extra weight help on existing tracks?

After the four original arms we fixed a [separate control protocol](../../docs/control_protocol.md) and ran eight more fits. We replaced every anchored Flow strip with a segment of a single existing center-plane machine track. This tests whether the extra loss on already connected points produces similar changes. No annotation, mesh or model prediction guided the matches.

The [matcher](rows.py) retained each strip's point count and used a distinct row for each match. Starting at the nearest eligible vertex to the Flow midpoint, it searched for a centered segment within 1% of the original polyline length. Only observed vertices in increasing order entered the loss. Every group matched. The 66 strips totaled 20,296 voxels of polyline length for the single-row control and 20,317 for Flow. The [matching diagnostics](row-match.json) summarize the remaining differences.

| Matching check | 10340 | 10604 |
| --- | ---: | ---: |
| Matched groups | 41 of 41 | 25 of 25 |
| Measured points | 421 | 291 |
| Median absolute length error | 0.32% | 0.25% |
| Maximum absolute length error | 0.98% | 0.93% |
| Median distance from Flow midpoint to selected vertex | 20.4 voxels | 24.1 voxels |
| Maximum distance | 280.8 voxels | 134.4 voxels |

The [point comparisons](row-control.json) use the single-row arm as the reference for gains and losses. The [quad results](row-quads.json) cover the same windows, checkpoints and four seeds. All arms have 4,916 human, 52,180 contour and 44,172 quad evaluations.

| Input | Human | Contours | Strict quads | Human deviation | Contour deviation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 2,385 (48.5%) | 22,830 (43.8%) | 6,912 (15.6%) | 0.210 | 0.385 |
| Single row | 2,561 (52.1%) | 21,918 (42.0%) | 8,701 (19.7%) | 0.211 | 0.375 |
| Anchored Flow | 2,640 (53.7%) | 19,177 (36.8%) | 7,334 (16.6%) | 0.213 | 0.441 |

Repeating existing tracks alone gained 176 satisfied human point evaluations over the base. Flow's advantage over this control was **79 evaluations, or 1.6 percentage points**, with 1,032 gains and 953 losses. The net changes by seed were +53, +52, −103 and +77. Flow lost contour samples on all four seeds and scored lower on strict quads overall. These comparisons weaken the case for attributing the original gains to new connections. Location, curvature, orientation and point spacing still differ between matched strips.

## What was fitted

Each run starts a new upstream `SpiralAndTransform` from its usual deterministic initialization. The inputs in every arm include five planes of XY surface tracks, sampled fiber portions, the outer shell, the umbilicus and the neural winding-inference store. We optimize all model parameters using the upstream track, strip, winding, shell, umbilicus, minimum-spacing and symmetric Dirichlet loss functions. The custom [training loop](fit.py) uses AdamW with the same weights on shared terms across arms. It resets both random number generators before each step. The extra strip loss runs last, preserving the original fiber draws.

| Input | Center 10340 | Center 10604 |
| --- | ---: | ---: |
| XY tracks kept by the outer-shell filter | 26,898 | 28,773 |
| Sampled automatic fiber portions | 407 | 110 |
| Neural rays intersecting the depth window | 13,805 | 16,551 |
| Extra groups in the anchored Flow arm | 41 | 25 |
| Extra groups in the witnessed link arm | 90 | 85 |
| Extra groups in the Windcon arm | 14 | 22 |
| Withheld human strips | 17 | 18 |
| Withheld human points | 712 | 517 |

A ray intersecting a window may have no usable pair of crossings there. The upstream loss checks both points against depth and the outer shell, then drops invalid pairs. Across the initial two seeds, 9,172 of 614,400 relative draws (1.5%) and 27,961 of 614,400 adjacent draws (4.6%) survived in a replay of the sampling sequence for [10340](rays-10340.json) and [10604](rays-10604.json). This limits effective winding supervision.

Median wall time per 1,200-step run on a shared CPU was 80.0 s for base, 81.5 s for Flow, 85.6 s for links, 78.9 s for the Windcon input and 74.6 s for the row control. These are descriptive measurements from the saved run metadata. They exclude input generation and the initial window load. Background load varied. We matched optimizer steps and draws, without a wall-time or expert-minute constraint.

### What each extra loss means

* **Anchored Flow** uses 2,048 sampled tips and the adaptive 0.4 queue, without reference information. Its preferred observed group must start on the input tip and contain a measurement assigned to a second row. Incoming measurements at 32-voxel intervals up to 256 voxels supply context. At least one is required. Different rows can belong to the same connected component.
* **Witnessed links** use 2,048 sampled tips without the residual-only filter. One group concatenates the nine observed incoming points and the observed interval on a different center-plane component. No unmeasured gap coordinates are inserted.
* **Windcon** uses [these control paths](../windcon/controls.py) from four machine-track-guided CT crops per center. The first length cutoff, 224 voxels, gave only one and two paths. We lowered it to 96 before evaluating the resulting arm. These strips are an exploratory input control. They cannot reproduce the full Windcon system, its through-depth chains or its relative winding pairs.

All groups are automatic hypotheses. None received human approval. The strip objective treats each ordered group as same winding, with seam crossings handled by villa. Additional arms use up to 16 groups per step. This preserves the common inputs and increases the total weight on strips. Counts, lengths and spatial coverage differ across proposal sources.

### Scale and limitations

The two windows are 40 voxels deep. For each arm and window we ran 1,200 updates per seed, initially with two paired seeds and then with two additional ones. Training activates distance-to-sheet terms in the final 200 steps. The coarse grids, one RK4 step, one flow stage, compressed schedule, low sampling counts and limited evidence differ substantially from a production fit. The runner uses official module functions directly. Three helpers for the shell and flat strip buffers are loaded from the verified source of `fit_spiral.py`. This avoids relying on the C++ object store or service launch. No vertical track families, explicit track-crossing graph, CT normals, linked fiber graph or fitted patches enter this experiment.

The [fiber reader](fiber.py) takes four checksummed 24 MiB ranges of the public `fibers.afv` file, whose complete size exceeds 10 GiB. It decodes only complete SQLite leaf records matching the point-block schema. The archive stores XYZ as float64 at level 0, or 2.4 µm. We reverse axes to ZYX and divide by four for the 9.6 µm fitting grid. Each contiguous in-window portion of a block at least 40 voxels long is sampled at approximately 40-voxel spacing. Several portions can come from one fiber. The spatial sampling is uneven. [Dataset conventions](https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md).

## How we score

The primary count comes from villa's `get_unattached_pcl_satisfied_counts` on 35 withheld planar same-winding collections. We sort each collection by numeric point ID and retain the original fractional depths. A point must be within 0.45 winding of its strip's snapped median target and within six scan voxels of the corresponding point mapped back from that target. We also report mean absolute deviation about the unsnapped strip median in winding units.

The mesh diagnostic uses the same *point-strip* metric on connected intersections of `0000_mid_band_final` at the center and at offsets of ±12 voxels. Contours must reach 256 voxels and are sampled every 16. This diagnostic does not measure quad-area satisfaction. A separate overlap check counts annotation points and paired gains and losses within 64 voxels of any added measurement. We chose that distance after recording the protocol and before seeing results.

## Reproduce privately

Review the [data terms](https://dl.ash2txt.org/LICENSE.txt). Keep downloaded geometry, generated groups and checkpoints private. Only the aggregate report is intended for redistribution. Use an isolated Python 3.12 environment on Linux. This command sequence starts at the root of the ScrollJoin checkout.

```bash
ROOT="$PWD"
EXP="$ROOT/experiments/spiral"
WORK="$(mktemp -d)"
cd "$WORK"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r "$EXP/requirements.txt" "$ROOT[mesh]"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export FIT_SPIRAL_DEVICE=cpu
python "$EXP/assets.py"
python "$EXP/evidence.py"
python "$EXP/verify.py"
python "$EXP/run.py" 10340
python "$EXP/run.py" 10604
python "$EXP/score.py" -o local-primary.json
```

The asset script verifies 30 source files, the input arrays, both track slabs and all seven winding-inference shards. It stops on a digest mismatch. The data server must support HTTP range reads. The test script checks the AFV coordinate conversion and compares the actual random track samples, fiber choices and neural pairs in a four-step trial with and without the extra loss. The run command saves one final state per arm, seed and window and skips existing checkpoint names. Use a fresh working directory for a new experiment.

The optional additional arm uses a pinned Windcon source checkout. The published Windcon package requests Python 3.14. For this control we imported its tracing modules directly under Python 3.12.

```bash
git clone https://github.com/praysimanjuntak/windcon.git
git -C windcon checkout 5c100102911d57968d034a42e44c53e40483d9b6
python -m pip install numcodecs==0.17.1 matplotlib
PYTHONPATH="$WORK/windcon/src" python "$ROOT/experiments/windcon/controls.py" data data
python "$EXP/run.py" 10340 --arms ctrl
python "$EXP/run.py" 10604 --arms ctrl
python "$EXP/score.py" --arms base joins links ctrl -o local-all.json
```

To inspect which ray draws survived the physical masks, repeat the common sampling sequence.

```bash
python "$EXP/sampling.py" 10340 -o local-ray-counts-10340.json
python "$EXP/sampling.py" 10604 -o local-ray-counts-10604.json
```

Hardware and library differences can change exact optimization trajectories. The JSON reports include SHA-256 fingerprints of the final model tensors for each run.

A second run of the entire 1,200-step baseline at center 10340, seed 1, on this CPU reproduced every tensor exactly. To check this on a new machine, compare the two state dictionaries under the same environment.

```bash
python "$EXP/run.py" 10340 --arms base --seeds 1 --out repeat-runs
python - <<'PY'
from pathlib import Path
import torch
def weights(folder):
    path = Path(folder) / "10340-1-base.pt"
    return torch.load(path, map_location="cpu", weights_only=True)["model"]
a, b = weights("runs"), weights("repeat-runs")
assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
PY
```

### Additional checks after the first two seeds

We chose to repeat all arms at seeds 3 and 4 after observing differences between the first two seeds. The two-seed primary result stays fixed. The replication and four-seed totals are descriptive. The data windows, parameters and update schedule stayed unchanged.

```bash
for z in 10340 10604
do
    python "$EXP/run.py" "$z" --seeds 3 4 --arms base joins links ctrl
    python "$EXP/gradients.py" "$z" -o "local-gradients-$z.json"
done
python "$EXP/score.py" --arms base joins links ctrl --seeds 3 4 -o local-replication.json
python "$EXP/score.py" --arms base joins links ctrl --seeds 1 2 3 4 -o local-all-seeds.json
python "$EXP/quads.py" -o local-quads.json
```

The gradient diagnostic measures each strip term separately at identical model states. It uses the initial model and the two primary baseline endpoints, with a fresh seam map at each state. Eight fixed random batches measure the ratio of each weighted gradient's Euclidean norm to the norm of the combined baseline gradient. The diagnostic also reports the cosine with that gradient and repeats both measurements for the flow and gap lattices alone. The initial probe omits distance-to-sheet terms, as the initial training step does. Ratios depend on the model's parameterization. AdamW rescales gradients, so these norms cannot predict the size of an update or the resulting fit quality.

In the [first](gradients-10340.json) and [second](gradients-10604.json) windows, the median norm ratios for Flow and links ranged from 3–5% at initialization to 25–41% at the four baseline endpoints. The common fiber term alone reached 50–74% at these endpoints. Restricted to the flow and gap parameters, Flow and links reached 28–35% with cosines from −0.04 to +0.08. Even a few dozen extra strips can exert a substantial gradient in a different direction from the existing terms.

### Additional continuous-track control

After fitting the base and Flow arms at seeds 1–4, use the same working directory. In the control report the first arm, `rows`, is the reference for gains and losses. The tests check identical shared batches and identical sampled strip indices for Flow and the control at both centers.

```bash
python "$EXP/rows.py" -o local-row-match.json
python "$EXP/verify.py" --row-control
for z in 10340 10604
do
    python "$EXP/run.py" "$z" --arms rows --seeds 1 2 3 4
done
python "$EXP/score.py" --arms rows joins base --seeds 1 2 3 4 -o local-row-control.json
python "$EXP/quads.py" --arms rows joins base -o local-row-quads.json
```
