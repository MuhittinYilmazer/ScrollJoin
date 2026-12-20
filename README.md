# ScrollJoin

**CPU tools for Vesuvius spiral fitting and surface reconstruction.** We tested where ScrollJoin can save work for someone already using [Villa](https://github.com/ScrollPrize/villa). Three CPU results are available below. We have no evidence yet of additional readable text or saved human review time.

| Task | Tested change | Limits |
| --- | --- | --- |
| [Train a spiral on CPU](experiments/spiral/cpu/) | Skip the flow calculation for pairs the existing loss discards. Two reduced Paris 4 runs were 1.50× and 1.73× faster per optimizer step. | All 20 paired updates matched exactly. Two short windows, one CPU thread, no GPU timing. |
| [Inspect a published PHerc0332 fit](experiments/fr20/) | A C++ CPU kernel made complete point transforms 5.58–6.33× faster for 32,768 samples. | Two specific FR20 models. Use PyTorch for exact scoring. |
| [Fill only holes meeting a chosen edge limit](experiments/holes/) | Skip infeasible Ceres solves before interpolation. The 1.5-pitch experiment retained identical output to solving everything then applying the same rule. | This is an optional rejection policy. It leaves gaps and cannot identify the correct sheet. |

We stopped recommending automatic trace insertion. Simple repeated traces beat Flow on both surface measures in the [controlled comparison](experiments/spiral/README.md). A [reversible radial correction](experiments/radial/) improved some local diagnostics but **hurt both published PHerc0332 fits**. See [the transfer results](experiments/fr20/README.md#a-failed-transfer). The [sparse mesh interpolator](experiments/holes/recovery.md) also failed a real-hole quality check.

## When reindexing a mesh changes what gets spliced

[Run the small counterexample without data](experiments/chart/reproducer.py) · [72 held patches, a native replay and limitations](experiments/chart/) · [Optional continuity check](experiments/chart/continuity.py)

On PHerc0332 changing the UV direction while retaining the same physical quads changed Villa's decisions about which patches enter the spiral mesh. On **24 additional patches**, a quarter rotation changed the source of 1,553 / 1,496 output grid nodes in the two FR20 runs. Following angular crossings consistently across both axes removed these differences. Stable indexing is a reproducibility result. We do not know which output is closer to real papyrus.

A simpler local veto rejected induced one-turn jumps as often as the alternative on both samples. Across all 72 original patches it flagged seven / six. Of those, only one per run would have been spliced. Manual verification is still needed. Keep the [CPU winding-loss optimization](experiments/spiral/cpu/) separate from this experimental change to splice policy.

| Research question | Decision |
| --- | --- |
| [Optimize all turns together after FR20](experiments/ordered/) | Stop this configuration. More quads passed but wrong held anchor counts rose from 498 / 488 to 514 / 496. |
| [Prioritize errors from two fits](experiments/localization/) | One model's distance from an integer turn worked better on existing traces. Neither rule found most mistakes without known trace locations. |
| [Buy half the logged Paris 4 constraints](experiments/acquisition/) | No labor claim. Full supervision itself lost to zero in both windows on average. |
| [Use text-line locations as weak training labels](experiments/line_mixtures/) | The CT-only predictor missed its transfer criterion on a separate fragment from EduceLab-Scrolls. |

## Archived XY reviewer

ScrollJoin 0.5 proposes continuations on five sections. A reviewer can check the original CT and export observed samples to VC point-collection JSON. Inferred gaps stay out of that export.

[Download the synthetic demo](https://github.com/MuhittinYilmazer/ScrollJoin/raw/refs/heads/main/ribbon-demo.html) · [Inspect a scan](docs/review.md) · [Recreate four CT comparisons](experiments/windcon/README.md#see-the-same-region-side-by-side) · [Check a link across a gap](docs/links.md) · [Compare with Windcon](experiments/windcon/README.md) · [Spiral experiment](experiments/spiral/README.md)

## What changes for a reviewer?

The optional `--rank coverage` order discounts paths close to earlier selections. It substantially reduced spatial overlap. **Which queue yields more usable surface remains unknown.** Of 490 real queue entries in each order, only 35 in the learned order and 29 in the discounted order had enough reference data to evaluate. The subsets differ.

Earlier gains of 38.7% and 31.9% in full-budget distinct length used reference-selected endpoints before review filters. After the filters, still restricted to endpoints with references, the full-budget changes were **+2.0%** on Paris 4 and **+0.5%** on PHerc0139. Strict hits fell from 235 to 231 and 47 to 45. The filtered queues had fewer slots. Early-budget gains were larger but also exchanged hits for length. [Original study](docs/diversity.md) · [Recomputed budgets and actual queues](experiments/audit/)

## What changes for a reconstruction?

| Question | Finding |
| --- | --- |
| Can neighboring planes complement a CT tracer? | On 28 public Paris 4 arcs, adding paired neighbors to machine tracks plus Windcon raised coverage from 78.46% to 81.50% with 10% more proposed length. One depth supplied 66% of the increment. [Same scorer, controls and ATLAS transfer](experiments/windcon/README.md) |
| Does the neighbor selection transfer? | On PHerc0841 only 3% of the paired additions received a score. A simple clipped control added more covered length with more errors. Splitting paths without changing any edges also moved error totals. [Sensitivity and coverage](experiments/audit/) |
| Should automatic proposals enter a spiral fit? | We advise against routine insertion. In 40 reduced villa fits with fibers and neural winding predictions, much of the human-point gain also appeared with repeated existing traces. Flow lost on both surface diagnostics against that control. [All seeds and code](experiments/spiral/README.md) |
| Does progress correction apply outside ScrollJoin? | In Villa-style interpolation with ideal anchors at actual crossing candidates, median worst error fell from 1.185 to 0.282 voxels on Paris 4. Simple projection reached 0.385. [Track geometry and limits](docs/stations.md) |
| Why did PHerc0139 lose a match in 0.4? | The original slots already covered many easy cases. Changing paths added one hit on those slots. Changing the order lost two. [Additional sections and threshold sensitivity](docs/transfer_audit.md) |

## Try it locally

Python 3.10+, NumPy and SciPy. The mesh extra adds Pillow. A matching local Zarr volume also needs the `ct` extra.

```bash
git clone https://github.com/MuhittinYilmazer/ScrollJoin.git
cd ScrollJoin
python -m pip install '.[mesh]'
python -m scrolljoin.ribbon_review demo -o local-demo.html
```

Open the local HTML, choose **Inspect**, and toggle the old walk and known reference. This demo is synthetic. For private data you can ask for a ranked queue at natural endpoints. Replace the example paths with your five-plane archive and a ZYX array in matching coordinates.

```bash
python -m pip install '.[ct]'
python -m scrolljoin.ribbon_review queue slab.npz --ct scan.zarr/2 --flanks --limit 512 --count 6 -o review.html
```

Leave off `--ct` to view extracted traces alone. The optional `--adaptive` mode keeps shorter continuations when the full path fails its checks. For exploration use `--rank coverage`. The experimental `--rank learned` orders full paths using a [small fitted model](docs/confidence.md). A passing score cannot rule out a jump between layers.

[Review instructions](docs/review.md) cover local `.vctracks` input, choosing a start, comparing the five planes and exporting a checked group of observed points in VC point-collection JSON. The tool never changes a source trace. Check the corresponding CT and coordinate frame before using any group. Unobserved positions are excluded from export. Live VC3D ingestion remains untested.

## Why local tracking stopped

We retired local continuation as the main research direction. In [31 Paris 4 sections](docs/flow.md) the historical **57 → 92** strict matches combine three changes. At the original 132 starts, correcting Ribbon's progress raised 57 to **95**. Substituting corrected Flow raised 95 to **97**. Reselecting from 728 candidates by Flow's reverse error brought 97 down to **92**. Corrected Ribbon's own reverse ranking reached **94**. The +35 difference over the original system does not measure the contribution of Flow.

The six surfaces determined the start region and direction. At the 132 fixed starts, agreement along the arc within six voxels was 85 → 97 → 98 before requiring coverage and arrival. At all 728 short starts corrected Ribbon and Flow reached 214 and 272 arc matches. Neither check identifies the physical sheet independently. Protocol files record project decisions without external registration.

Only 3,810 of 302,044 real trace ends could be checked. On this selected subset strict counts rose from 238 to 371 of 465, while arc matches went from 326 to 378. On PHerc0139 strict counts fell from 54 to 53 of 62. None of these counts measure human time.

## Earlier experiments

The [0.3 study](docs/ribbon.md) used a different start protocol on 24 depths. Those depths now count as development data. The [private overlay generator](docs/review.md#recreate-four-real-overlays-locally) retains its original 0.3 selection so its examples remain reproducible.

### Earlier gap review

The [0.2 tool](docs/gaps.md) ranks pairs of broken traces. Its [trained ranker](docs/transfer.md) lost to a two-neighbor rule on the main artificial-cut comparison. The 0.3 five-plane walk uses geometry and requires no training.

For a family-0 XY track directory, choose a distinct volume name and a center with at least two planes on either side. Verify the coordinate frame and sampling before use.

```bash
python -m scrolljoin local /path/to/scan.vctracks --name myscan --center 8500 --cache cache-local
python -m scrolljoin review cache-local/myscan-*.npz -o private-review.html
```

Open the HTML locally. Review the original CT separately. Press **K**, **R**, **D** or **U** to keep, reject, defer or clear. The arrow keys navigate. Save decisions before closing. Loading checks the queue fingerprint. A point-collection export requires coordinate confirmation and a positive, uniform XYZ scale. Use 1 only when the target and input frames match. Only the two observed endpoints of each kept pair are exported. Import into a live VC3D session remains untested.

The default queue requires both neighbors. `--mode either` accepts at least one. `--mode geometry` displays all eligible links, ordered by neighbor count and cost. For a geometry-only comparison use the blinded workflow below. Use `--grid-step 4` for a four-voxel sample lattice. The reported runs used the default two.

## Reproduce the eight-scroll controls

Check the [data terms](https://dl.ash2txt.org/LICENSE.txt) before downloading. Use fresh cache folders, keep real geometry and review files private, and check for 60 sections per batch. The upstream files can change.

```bash
python -m scrolljoin sample --cache cache-a
python -m scrolljoin sample --scroll PHerc0483B PHerc0175A PHerc0813 PHerc0490A --budget-mib 1500 --cache cache-b
python -m scrolljoin benchmark cache-a --stress -o a.json
python -m scrolljoin benchmark cache-b --stress -o b.json
python -m scrolljoin.sensitivity cache-a -o checks.json
```

Two reserved sections supported 67 of 96 guarded proposals and 45 of 96 geometry proposals. This measures agreement with the same predictor. The [first batch](guarded.json) and [second batch](guarded_b.json) include every link touching a labeled tip in the cut tests. Use `--legacy` for the [original](summary.json) and [follow-up](followup.json) 0.1 controls. See [Paris 4](docs/paris.md) for the independent surface source, caveats and commands.

## Compare review queues without labels

```bash
python -m scrolljoin.blind prepare cache-a/PHerc0139-*.npz --output blind.html --key private-key.json
python -m scrolljoin.blind score private-key.json decisions.json
```

For the Paris 4 reference overlay, run `python -m scrolljoin review paris-pilot/*.npz --patches paris-pilot/0000_* -o private-overlay.html` after following the [data instructions](docs/paris.md#reproduce). Keep that overlay separate from the blinded task.

Use only `blind.html` during review. Compare the center traces to the original volume. Rename the downloaded decisions file or substitute its path in the second command. The key stays separate until scoring. The two lists have equal length per center. An overlapping item appears once and counts in both lists. The score separates missing and deferred decisions. A kept proposal is a reviewer judgment.

## Tests

```bash
python -m unittest discover -s tests -v
node tests/viewer.cjs demo.html
node tests/ribbon.cjs ribbon-demo.html
```

The Node tests run the embedded viewers against small DOM test doubles. No scan downloads are required.

## Attribution

Muhittin Yılmazer · MIT · Independent work on [Vesuvius Challenge winding annotations](https://scrollprize.org/open_problems/winding_annotations). OpenAI Codex assisted with algorithm design, implementation, experiments and documentation. No official endorsement is implied.

Measurements use [Vesuvius Challenge spiral datasets](https://dl.ash2txt.org/datasets/spiral_datasets/), including [PHercParis4](https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md) and the M7 L0 tracks in [source.py](scrolljoin/source.py). Data used in this work were obtained in part from EduceLab-Scrolls. See [Parsons et al. (2023)](https://doi.org/10.48550/arXiv.2304.02084). MIT covers the software. Original data remain subject to the source terms. See the [Windcon and ATLAS study](experiments/windcon/README.md) for additional credit. This repository distributes only code, documentation, aggregate measurements and synthetic examples.
