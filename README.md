# ScrollJoin

**Which two broken papyrus traces should a reviewer check next?** On an XY slice, one trace can end beside several turns of a tightly rolled sheet. ScrollJoin proposes a short connection, looks for a continuous trace above and below it, and gives the reviewer the two observed endpoints. It never edits the input.

[Try the offline demo](https://github.com/MuhittinYilmazer/ScrollJoin/raw/refs/heads/main/demo.html) · [Experiments and limitations](docs/paris.md) · [Learned ranking](docs/transfer.md) · [Original protocol](docs/methods.md) · [Sensitivity checks](docs/sensitivity.md)

Save the demo as HTML and open it locally. The five examples are synthetic. The white dots are observed endpoints. The orange path is a hypothesis. Toggle the neighboring lines, make a decision and save it.

## What we found in 0.2

**A learned ranker did not improve the queue.** We trained a small logistic model on 5,739 labeled proposals from four other scrolls. We then cut individual traces at random positions in PHercParis4. With a 30% chance of losing one of the two fragments, each method selected 13,954 proposals.

| Method | Exact hidden interval | Wrong mate | Unknown |
| --- | ---: | ---: | ---: |
| Geometry cost | 9,197 | 18 | 4,739 |
| At least one neighbor first, then cost | 11,902 | 11 | 2,041 |
| Learned ranking with neighbors | 13,573 | 5 | 376 |
| Both neighbors required | 13,618 | 3 | 333 |

The default requires both neighbors. It recovered 42.6% of 31,964 surviving pairs. The model and the rule tied on known failures in 28 of 32 sections. These artificial cuts leave neighboring sections intact. [Training, controls and limitations](docs/transfer.md) · [Counts](transfer.json)

**A separate strip test.** We hid strips of varying width in machine-extracted traces on **32 sections of PHercParis4**. This makes it possible to check whether a proposed link recovers the original interval. We also ran the test after randomly removing fragments.

The table shows **failed reconnections at the same review budget**. Each method draws from the same pool of proposals touching at least one labeled cut. This restriction needs information available only in the experiment.

| Artificial cuts | Slots per method | Shortest gap | Geometry | At least one neighbor first, then geometry | Both neighbors required |
| --- | ---: | ---: | ---: | ---: | ---: |
| No further loss | 17,797 | 352 | 164 | 56 | **22** |
| 30% fragment removal rule | 11,379 | 469 | 179 | 79 | **37** |

Coverage matters. With no extra loss, the two-neighbor filter recovered **17,775 of 56,961** hidden pairs (31.2%). With the restriction removed, many slots go to natural gaps with unknown answers. Under fragment removal the unrestricted two-neighbor list had 37 known failures against 27 for geometry, with 790 versus 7,490 unknowns. The [full accounting](docs/paris.md) includes both comparisons.

**Where the simple rule won.** On a different test built from six manually verified surfaces, geometry selected one distant decoy in 993 slots. Our two-neighbor filter selected nine. A separate diagnostic found a shortcut in our test design. Knowing the fixed cut length alone solved 2,835 of 2,860 paired choices. The code and negative results are included so that others can detect the same problem.

**Natural breaks remain unresolved.** Of 399 two-neighbor suggestions, 389 had neither endpoint within six voxels of the six available reference surfaces. Nine of the remaining ten followed a short path on one surface. The sample is too sparse to estimate accuracy. Reviewer time savings and downstream unwrapping quality are unmeasured. No winding numbers or text are inferred.

## Local use

Python 3.10+, NumPy and SciPy. Mesh overlays also need an image reader. All review runs locally on CPU.

```bash
git clone https://github.com/MuhittinYilmazer/ScrollJoin.git
cd ScrollJoin
python -m pip install '.[mesh]'
python -m scrolljoin demo demo.html
```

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
```

The Node test runs the embedded viewer code against a small DOM test double. No scan downloads are required.

## Attribution

Muhittin Yılmazer · MIT · Independent work on [Vesuvius Challenge winding annotations](https://scrollprize.org/open_problems/winding_annotations). OpenAI Codex assisted with algorithm design, implementation, experiments and documentation. No official endorsement is implied.

Measurements use [Vesuvius Challenge spiral datasets](https://dl.ash2txt.org/datasets/spiral_datasets/), including [PHercParis4](https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md) and the M7 L0 tracks in [source.py](scrolljoin/source.py). Data used in this work were obtained in part from EduceLab-Scrolls. See [Parsons et al. (2023)](https://doi.org/10.48550/arXiv.2304.02084). MIT covers the software. Original data remain subject to the source terms. The repository includes aggregate counts and synthetic examples only.
