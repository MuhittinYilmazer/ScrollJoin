# ScrollJoin

**Can you follow the same papyrus sheet after a machine trace ends?** ScrollJoin 0.4 proposes a continuation, shows it over a local CT slice and lets a reviewer export groups of measured points. Its CPU tracker estimates how the sheet changes across five XY slices. It can also flag a bad continuation that looks plausible in one slice.

[Download the offline demo](https://github.com/MuhittinYilmazer/ScrollJoin/raw/refs/heads/main/ribbon-demo.html) · [Inspect a scan](docs/review.md) · [Regenerate five real cases](docs/flow.md#see-five-contrasting-cases) · [Experiments and limits](docs/flow.md) · [Fixed protocol](docs/protocol.md)

On **31 additional PHercParis4 sections** we asked how often a 1,024-voxel continuation follows the right reference branch and reaches its intended end. At **132 review slots**, the new method raised strict matches from **57 to 92**. Reusing exactly the old starting locations gave 97. The primary count is 92 because we [specified the ranking before scoring](https://github.com/MuhittinYilmazer/ScrollJoin/commit/1788f586319463806d82ede9df798bfa791fac4c).

![Fixed-count selection and geometry on the new PHercParis4 depths](docs/flow.svg)

The region and direction for this test come from six reference surfaces. At **actual machine-trace ends**, we could check 3,810 of 302,044 tips on these sections. At equal review counts the methods scored 238 and 371 out of 465 on that subset. On PHerc0139, the same endpoint comparison **fell from 54 to 53 of 62**. See the [transfer checks and eligibility counts](docs/flow.md). These are measures of local geometry. Human review speed and downstream spiral-fit improvement remain untested.

### Why it works

A path can stay on a sheet but arrive late. Summing small zigzags overestimates how far the tracker has advanced. Smoothing the path before measuring distance lifted the original walk from 111 to 208 strict matches across 728 short starts. The new **Flow** update takes direction cues from nearby layers while allowing only very close observations to pull the path sideways. With both changes we got 258 matches. The 470 misses include eight cases the old walk solved.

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
python -m scrolljoin.ribbon_review queue slab.npz --ct scan.zarr/2 --limit 512 --count 6 -o review.html
```

Leave off `--ct` to view extracted traces alone. The optional `--adaptive` mode keeps shorter continuations when the full path fails its checks. The experimental `--rank learned` orders full paths using a [small fitted model](docs/confidence.md). A passing score cannot rule out a jump between layers.

[Review instructions](docs/review.md) cover local `.vctracks` input, choosing a start, comparing the five planes and exporting a checked group of observed points in VC point-collection JSON. The tool never changes a source trace. Check the corresponding CT and coordinate frame before using any group. Unobserved positions are excluded from export. A live VC3D import and a spiral-fit comparison are still outstanding.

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

Measurements use [Vesuvius Challenge spiral datasets](https://dl.ash2txt.org/datasets/spiral_datasets/), including [PHercParis4](https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md) and the M7 L0 tracks in [source.py](scrolljoin/source.py). Data used in this work were obtained in part from EduceLab-Scrolls. See [Parsons et al. (2023)](https://doi.org/10.48550/arXiv.2304.02084). MIT covers the software. Original data remain subject to the source terms. The repository includes aggregate counts and synthetic examples only.
