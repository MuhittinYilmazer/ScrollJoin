# ScrollJoin

ScrollJoin studies how to reconnect broken papyrus traces in CT scans from the Vesuvius Challenge. The project includes a local trace viewer and two studies of [Villa spiral fitting](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting).

[Villa PR #3079](https://github.com/ScrollPrize/villa/pull/3079) · [CPU benchmarks](contrib/winding/) · [Mesh export study](contrib/uv/) · [Research archive](ARCHIVE.md)

## CPU fitting on Paris 4

When a sampled pair falls outside the fit window or shell, it contributes nothing to the winding loss. The [CPU patch](contrib/winding/winding.patch) skips inverse flow for those pairs and restores the original batch order before the next layer.

| Reduced CPU fit | Median step before | Median step after | Median paired speedup |
| --- | ---: | ---: | ---: |
| [Z 10340, 120 updates](contrib/winding/results/train-10340.csv) | 378 ms | 245 ms | 1.55× |
| [Z 10604, 120 updates](contrib/winding/results/train-10604.csv) | 450 ms | 306 ms | 1.51× |
| [Z 10340, 1,200 smaller updates](contrib/winding/results/base-10340.csv) | 50.1 ms | 47.2 ms | 1.06× |

Losses, gradients, weights and optimizer state matched at all 1,440 updates. Each row excludes two warm-up steps from timing. The [PR](https://github.com/ScrollPrize/villa/pull/3079) reports a separate Colab replay of the first row (656 to 430 ms, 1.54×). Dense workloads can slow down. GPU performance and full production fits remain untested.

[Reproduce the measurements](contrib/winding/README.md#reproduce) · [All timing summaries](contrib/winding/results/summary.csv)

## Mesh export on PHerc0332

A patch accepted for splicing had 17 adjacent edges with inconsistent winding assignments. A proposed [export check](contrib/uv/splice-guard.patch) kept the fitted surface in place. The two exports differed at 341 grid points across two windings. We do not know which output follows the physical sheet more closely.

[Case and limitations](contrib/uv/) · [Terminal evidence](contrib/uv/evidence.png) · [Small reproducer](contrib/uv/minimal.py)

## Try the viewer

Download the [synthetic demo](https://github.com/MuhittinYilmazer/ScrollJoin/raw/refs/heads/main/ribbon-demo.html) and open it locally. Select **Inspect** to compare the proposed path with the known reference. No scan download is needed.

To run the checks from a checkout, use Python 3.12 and Node.js 22 in a clean environment.

```bash
python -m pip install '.[mesh]'
python -m unittest discover -s tests
node tests/viewer.cjs demo.html
node tests/ribbon.cjs ribbon-demo.html
```

## Earlier experiments

We stopped automatically inserting proposed joins after a control using existing traces performed better on surface measures. The experiments did not establish improvements in readable text, expert time or verified sheet accuracy. The [archive](ARCHIVE.md) covers the methods, [aggregate reports](results/) and [local review workflow](docs/links.md).

## Attribution

Muhittin Yılmazer. OpenAI Codex assisted with design, implementation, testing and writing. Independent project. [MIT](LICENSE) covers original software. The patches include Villa code under its [MIT notice](VILLA-LICENSE.txt). See [Windcon and ATLAS credits](experiments/windcon/).

Data used in this work were obtained in part from EduceLab-Scrolls. See [Parsons, Parker, Chapman, Hayashida & Seales (2023)](https://doi.org/10.48550/arXiv.2304.02084). [Spiral datasets](https://dl.ash2txt.org/datasets/spiral_datasets/) and all other source data remain subject to the [Vesuvius data terms](https://dl.ash2txt.org/LICENSE.txt). Check the terms before downloading. Keep scan geometry, checkpoints and review outputs private.
