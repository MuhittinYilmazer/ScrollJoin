# ScrollJoin

Two engineering studies of [Villa spiral fitting](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting) on real Vesuvius Challenge data. Research is closed. Both patches are candidates for review. Neither has been submitted upstream.

## A patch can be written to two inconsistent turns

On an unrotated PHerc0332 patch, adjacent quads passed the splice profile with 17 inconsistent edges. A conservative export check left the fitted surface in place. The saved spliced meshes differed at 341 grid points across two windings. The plain meshes matched exactly. We cannot determine which output follows the physical sheet more closely.

On 96 held patches the check blocked one of 69 eligible patches in one fit and two of 71 in another. Both fits used the same patches. The check leaves the score unchanged and cannot fix general UV dependence. A direct change to the scorer regressed on additional patches.

[Real case and limitations](contrib/uv/) · [Terminal evidence](contrib/uv/evidence.png) · [Three-cell example](contrib/uv/minimal.py) · [Export patch](contrib/uv/splice-guard.patch)

## CPU time spent on discarded winding pairs

Skipping inverse flow for geometrically excluded pairs gave **1.55× and 1.51×** median paired step speedups in two reduced Paris 4 fits. A smaller 1,200-step fit reached **1.06×**. Losses, gradients, parameters and optimizer state matched exactly across 1,440 paired updates. Dense workloads can slow down. GPU performance and full production fits remain untested.

[Benchmarks and reproduction](contrib/winding/) · [Timings](contrib/winding/results/summary.csv) · [CPU patch](contrib/winding/winding.patch)

## Earlier work

The [archive](ARCHIVE.md) preserves installation, tests, local review tools and negative results. We retired automatic trace insertion after an existing-trace control beat Flow on surface measures. We found no demonstrated gain in readable text, expert time or verified sheet accuracy.

## Attribution

Muhittin Yılmazer. OpenAI Codex assisted with design, implementation, testing and writing. Independent project. [MIT](LICENSE) covers original software. The patches include Villa code under its [MIT notice](VILLA-LICENSE.txt). See [Windcon and ATLAS credits](experiments/windcon/).

Data used in this work were obtained in part from EduceLab-Scrolls. See [Parsons, Parker, Chapman, Hayashida & Seales (2023)](https://doi.org/10.48550/arXiv.2304.02084). [Spiral datasets](https://dl.ash2txt.org/datasets/spiral_datasets/) and all other source data remain subject to the [Vesuvius data terms](https://dl.ash2txt.org/LICENSE.txt). Check the terms before downloading. Keep scan geometry, checkpoints and review outputs private.
