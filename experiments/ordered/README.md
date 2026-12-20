# Ordered cuts after FR20 on PHerc0332

**Keep the original fits.** The joint cut fixed 60 / 63 wrong held points and introduced 76 / 71 new ones. Neither seed reached the [frozen target](protocol.md). Values are seed 1 / seed 2 on identical reference data.

| Method | Wrong held points of 3,522 | Mean error across 22 fibers | Within half a turn on 51 lines | Line jumps |
|---|---:|---:|---:|---:|
| FR20 | 498 / 488 | 18.01% / 17.34% | 88.01% / 87.98% | 161 / 169 |
| Radial chain DP | 516 / 520 | 18.00% / 17.89% | 85.98% / 85.89% | 431 / 399 |
| Joint cut | 514 / 496 | 17.95% / 17.27% | 86.65% / 86.70% | 309 / 332 |
| Joint cut without M7 costs | 497 / 488 | 17.73% / 17.44% | 88.00% / 88.00% | 163 / 172 |

[Primary results](results.json) include scan-space distances in L2 voxels along fitted rays. At 19,035 sampled hand-line points, median distance to the nearest turn in spiral radius improved from 3.39 / 3.37 to 3.08 / 3.04. On held fibers the labeled-turn median worsened from 3.33 / 3.26 to 3.59 / 3.52. A [post hoc check](diagnostic.json) also found worse nearest-turn distances on these same fibers. The two trace sets cover different regions. Hand-trace assignments do not establish the number of physical sheet switches or retained surface area.

[Villa](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting/transforms.py) already parameterizes positive gaps. We tested whether a global optimum for new costs helps. [Ishikawa](https://doi.org/10.1109/TPAMI.2003.1233908), [Li et al.](https://doi.org/10.1109/TPAMI.2006.19), [LOGISMOS](https://pmc.ncbi.nlm.nih.gov/articles/PMC3131162/) and [retinal layer segmentation](https://pmc.ncbi.nlm.nih.gov/articles/PMC4076846/) supply the ordered-label and coupled-surface precedents. Here one angular step at the seam continues on the next winding. The optimizer can preserve a wrong ordering offset wherever the data do not identify the correct winding.

## What order can certify

For equal angular and depth samples write each fitted radius in turn units as k + a + d, with phase a in [0,1). Continue from one turn into the next at the seam. Nested threshold vertices encode d on a finite grid. Unary differences go to terminals, positive absolute differences to undirected capacities, and forbidden gaps to hard implications. The cut minimizes this integer energy. With our shared interpolation weights the adjacent gap bound survives between knots. Geometric nonintersection additionally requires an injective map into the scan and faithful meshing. Individual normals can converge. The bound is in fitted coordinates and says nothing about physical thickness.

**Counterexample.** Start with two sheets one turn apart. Give both the same offset sequence 0, ¼, ½, ¾, 1, 1, 1, ¾, ½, ¼, 0 across angle, repeated over depth with matching endpoints. Every gap stays one. The middle is on a neighboring turn. With unit total variation the two paths together cost four. If every deviation from the prescribed path costs five at that site, even the unique global minimum makes this mistake. Ordering alone cannot identify a full turn.

The prior art includes [consistent-snap](https://github.com/ScrollPrize/villa/pull/2712), which already assigns windings jointly per ray, and [multi-sheet CT unrolling](https://github.com/ScrollPrize/villa/pull/2898). Villa also has a [Lasagna maxflow graph](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/volume-cartographer/core/src/lasagna/MaxflowGraph.cpp). These are related approaches. We have no priority claim and have not benchmarked these packages head to head.

A CT profile or recto predictor can contribute calibrated per-label likelihoods along the ray. Both may share information with M7. Same-sheet fibers constrain relative phase. An independently indexed crossing or absolute anchor can resolve a local integer offset. A useful alarm compares the preferred turn to such an anchor or checks closure around independent paths. A phase-only check cannot detect a common integer shift. The tested M7 term reuses evidence seen upstream and supplies no independent turn number. [Downstream surface check](../chart/).

## Reproduce

Use the project's FR20.md instructions through map-cache creation and retain that environment. Set TOOLS to the absolute directory containing fr20.py, VILLA to Villa's spiral-fitting directory, and FR20 to the checked data directory. Also download [training records](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/anchors/anchors_train_records.json) under their original name in FR20 and set M7 to the local [track database](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/tracks/PHerc0332_20251211183505_surface_m7_tta_L2_th0.3.dbm). Both inputs are digest checked. Run here, with private writable storage for intermediate arrays.

```sh
python -m pip install PyMaxflow==1.3.2
export PYTHONPATH="$TOOLS:$VILLA" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 FIT_SPIRAL_DEVICE=cpu
sha256sum -c protocol.sha256
python ordered.py check
python ordered.py make --fr20 "$FR20" --db "$M7"
python ordered.py solve
python ordered.py score --fr20 "$FR20" > private/replay.json
python diagnostic.py --fr20 "$FR20" > private/diagnostic.json
```

The fast C++ flow is used only for fit inputs. Evaluation uses the PyTorch maps and inverse. Each exact solve has 2,321,280 threshold nodes. Fifteen tiny exhaustive checks cover both solvers. The full runs check capacities against the decoded energy, gap feasibility, radial round trips and agreement with the original integer counts. The solver process peaked near 1.12 GiB RSS on Linux x86-64.
