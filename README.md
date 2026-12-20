# ScrollJoin

**How far can we follow one papyrus sheet after a machine trace stops?** ScrollJoin works on cross-sections of carbonized scrolls. Pick a point and a direction on an existing trace. If the trace is long enough, the viewer keeps it. Otherwise it estimates the next 1,024 voxels from five adjacent slices and shows the reviewer where to check the scan.

[Download the offline demo](https://github.com/MuhittinYilmazer/ScrollJoin/raw/refs/heads/main/ribbon-demo.html) · [Review a real trace](docs/review.md) · [Reproduce the measurements](docs/ribbon.md) · [Earlier gap experiments](docs/gaps.md)

![A synthetic gap above a separate chart of strict mesh agreement on 24 PHercParis4 depths](docs/ribbon.svg)

Save the HTML and open it in a browser. **Inspect** magnifies the part of the path under the slider. Switch the gray traces between depths to see what evidence remains at the gap. The demo contains only synthetic geometry.

## Results on PHercParis4

**Can the method follow a known surface?** Given a short starting chord from a verified mesh, the walk estimates how the sheet shifts sideways across depth. On 24 new sections it reached the intended endpoint and followed the reference in both directions of the distance check **293 times in 1,198 trials**. Using the same five slices without estimating that shift gave 228. The single-plane walk gave 154. The moving fit beat the flat fit on 14 depths and tied on ten. The full [test and per-depth results](docs/ribbon.md) include stricter distance thresholds and failures.

**Is it better than keeping the original line?** This requires a separate test. We could place an oriented start on a machine trace for 878 of the 1,198 locations. The reference supplied the neighborhood and direction. The table uses the [calibrated length of the supplied trace](docs/raw_track.md).

| Available forward trace | Approach | Complete proposals | Strict matches |
| --- | --- | ---: | ---: |
| Long enough, 288 starts | Follow the supplied trace | 288 | **166** |
| Same 288 starts | Five-plane walk | 288 | 145 |
| Too short, 590 starts | Five-plane walk | 590 | 94 |
| Same 590 starts | Walk with review filter | 125 | **49** |

The reviewer can examine 125 extra paths beyond what the original lines can supply. **76 of those 125 missed the strict target.** We keep this a review tool. There is no evidence yet of faster annotation or better global flattening. The 24 sections share six surfaces on one scroll. No official fiber or winding-inference baseline was run.

[Regenerate four real overlays privately](docs/review.md#recreate-four-real-overlays-locally), including a case where the filter accepts a wrong path. An exploratory [observed-point check](docs/review.md#which-measured-points-reach-past-a-short-trace) found 102 eligible groups beyond the original track length. Both the measured group and its predicted approach agreed with the reference in 69 cases.

A path can follow a mistaken trace perfectly. In a [deliberately difficult control](docs/discrepancy.md), five restorations scored as exact even though their two sides appeared far apart along the verified surface. This is why we report agreement with the reference separately from artificial gap recovery.

## Try it locally

Python 3.10+, NumPy and SciPy. The optional mesh extra adds Pillow.

```bash
git clone https://github.com/MuhittinYilmazer/ScrollJoin.git
cd ScrollJoin
python -m pip install '.[mesh]'
python -m scrolljoin.ribbon_review demo -o local-demo.html
```

[Review instructions](docs/review.md) cover local `.vctracks` input, choosing a start, comparing the five planes and exporting a checked group of observed points in VC point-collection JSON. The tool never changes a source trace. Check the corresponding CT and coordinate frame before using any group. Unobserved positions are excluded from export. A live VC3D import and a spiral-fit comparison are still outstanding.

## Earlier gap review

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

Measurements use [Vesuvius Challenge spiral datasets](https://dl.ash2txt.org/datasets/spiral_datasets/), including [PHercParis4](https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md) and the M7 L0 tracks in [source.py](scrolljoin/source.py). Data used in this work were obtained in part from EduceLab-Scrolls. See [Parsons et al. (2023)](https://doi.org/10.48550/arXiv.2304.02084). MIT covers the software. Original data remain subject to the source terms. The repository includes aggregate counts and synthetic examples only.
