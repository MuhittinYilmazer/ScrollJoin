# ScrollJoin

**Which two ends of a broken papyrus trace should an annotator inspect next?** ScrollJoin finds nearby ends on one XY section and checks whether a single trace on each adjacent section follows the proposed connection. It builds a local review queue and exports selected pairs of observed endpoints in VC point-collection JSON.

[Download the synthetic demo](https://github.com/MuhittinYilmazer/ScrollJoin/raw/refs/heads/main/demo.html) · [Methods and limitations](docs/methods.md) · [Initial counts](summary.json) · [Replication](followup.json)

Save the demo as an HTML file and open it in a browser. It runs offline with five invented examples. Toggle the two neighbors, move between pairs and try saving your decisions. The orange curve is a hypothesis. The two white dots are the observations.

## Evidence from eight papyri

We compared equally long review lists on 24 center sections from eight scrolls. For each list, we counted how many proposed connections could also be followed on **both outer sections**, set aside before selection. ScrollJoin found **108 of 151** with that support. Ranking by geometry alone found **65 of 151**, and ranking by shortest gap found **56 of 151**. The improvement over geometry was positive on each scroll, ranging from one to ten additional pairs.

![Per-scroll counts for geometry and ScrollJoin at equal review budgets](docs/support.svg)

| Group | Candidates | Review slots | Shortest gap | Geometry | ScrollJoin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial four | 1,605 | 59 | 21 | 24 | 44 |
| Four more, fixed method | 3,475 | 92 | 35 | 41 | 64 |
| Total | 5,080 | 151 | 56 | 65 | 108 |

The strict queue retains only 2.97% of eligible pairs. Outer sections come from the same surface predictor and can repeat the same mistake. The counts measure cross-section consistency. Physical winding identity, time saved by annotators and downstream fit quality remain unverified.

In a separate control we cut intact traces along artificial strips. The strict queue recovered 27,204 of 64,054 known crossing pairs (42.47%). It made zero wrong matches among those 27,204 scorable proposals. A further 25 proposals touched a labeled tip but could not be scored. When we also removed fragments, 21 of 20,516 tips missing their partner were still used. See [all trade-offs and exclusions](docs/methods.md).

## Try it locally

Python 3.10+ with NumPy and SciPy. No GPU or server required.

```bash
git clone https://github.com/MuhittinYilmazer/ScrollJoin.git
cd ScrollJoin
python -m pip install .
python -m scrolljoin demo demo.html
```

For a local family-0 XY track directory, choose a center Z with at least two sections on each side. Give each volume a distinct name.

```bash
python -m scrolljoin local /path/to/scan.vctracks --name myscan --center 8500 --cache cache-local
python -m scrolljoin review cache-local/myscan-*.npz -o private-review.html
```

Open the resulting file locally. Compare the observed traces with the proposal and inspect the original CT separately. Keys **K**, **R**, **D** and **U** keep, reject, defer and clear a decision. Use the arrow keys to navigate. Save the decisions JSON before closing. The queue fingerprint prevents accidental loading into a different review.

The default mode requires both neighbors. Use `--mode either` to include single-neighbor support, or `--mode geometry` to inspect all eligible proposals. Each export requires explicit coordinate verification and a positive uniform XYZ scale. Enter 1 only when your target frame matches the input. Never feed unverified suggestions into a fit.

## Reproduce the measurements

Read the [Vesuvius Challenge data terms](https://dl.ash2txt.org/LICENSE.txt) before using the dataset. The following commands make ranged requests to the official server. Use fresh directories and keep caches, reviews and exports private. The benchmark runs offline once the samples are cached.

```bash
python -m scrolljoin sample --cache cache-a
python -m scrolljoin benchmark cache-a --stress -o initial-local.json
python -m scrolljoin review cache-a/PHerc0139-*.npz -o review-139.html

python -m scrolljoin sample --scroll PHerc0483B PHerc0175A PHerc0813 PHerc0490A --budget-mib 1500 --cache cache-b
python -m scrolljoin benchmark cache-b --stress -o replication-local.json
```

Check for 60 sections per batch. Compare counts with the two JSON files above. See the [protocol](docs/methods.md) for the original split download and deterministic controls. The source files are hosted externally and can change.

## Tests

```bash
python -m unittest discover -s tests -v
python -m scrolljoin demo demo.html
node tests/viewer.cjs demo.html
python docs/chart.py
```

The Node check uses a small DOM test double. It exercises the embedded viewer logic and serialized point pairs. A live VC3D import remains to be tested.

## Attribution

Muhittin Yılmazer · MIT · Independent contribution to the [Vesuvius Challenge](https://scrollprize.org/open_problems/winding_annotations). OpenAI Codex assisted with algorithm design, implementation, experiments and documentation. No official endorsement is implied.

The measurements use [Vesuvius Challenge spiral datasets](https://dl.ash2txt.org/datasets/spiral_datasets/), specifically the M7 L0 surface tracks listed in [source.py](scrolljoin/source.py). For background on EduceLab-Scrolls see [Parsons et al. (2023)](https://doi.org/10.48550/arXiv.2304.02084). The MIT license covers this software. The original data remain subject to the source terms. This repository contains no scan data, real point coordinates, ink predictions or transcriptions.
