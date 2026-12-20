# PHerc0332 on CPU

We can reproduce the two public FR20 checkpoints, then accelerate their use for geometry exploration. **Do not apply our radial adjustment to these fits.** It made the quarter-winding measure and the independent-of-adjustment fiber test worse on both seeds.

## Transform points without loading training state

[Baseline setup, checksums and Python API](FR20.md) • [PyTorch reproduction](fr20_baseline.json) • [CPU timings](timing.json)

After model setup, the optional [C++17 kernel](fr20_flow.cpp) evaluates the two variable-width cylindrical spline grids and RK4 steps directly on CPU. All other stages use Villa. The end-to-end point transform includes the unchanged stages. Both directions passed our [fixed speed and deviation check](speed_protocol.md) in all 16 paired runs, one CPU thread with 32,768 M7 samples per call. Ratios are medians of paired wall times. Each checkpoint got the same points, batched in 8,192s. Model setup and compilation are outside the timed region and recorded separately.

| Checkpoint | Scan to spiral | Spiral to scan | Worst point discrepancy across both, L2 voxels |
| --- | ---: | ---: | ---: |
| 1 | 5.58× | 5.61× | 0.01459 |
| 2 | 6.33× | 5.67× | 0.00321 |

The 99th percentile was under 0.0005 L2 voxels for each case. Use PyTorch for exact scoring. [On the human lines](fr20_fast_check.json), the compiled path changed two integer counts by one sample each for seed 2. Only these weights, their tensor layout and inference were tested. This is no comparison with GPU throughput. Our [separate optimizer experiment](../spiral/cpu/) uses a different technique.

## A failed transfer

We froze the [test](transfer.md) and [Paris solver](../radial/repair.py) before fitting the correction on PHerc0332. Only machine tracks entered the adjustment. The C++ flow mapped about 2.09 million samples from about 42,500 input tracks per model. The original fits had already used M7. Radius is adjusted in fitted coordinates at 55 depth knots. Interpolating positive-slope radial maps preserves radial order and permits an inverse. We interpolated the forward knots before inverting and verified the round trip. Invertibility alone cannot make the surface correct.

| Seed and treatment | Within 0.25 | Within 0.5 | Jumps | Wrong, mean over held fibers |
| --- | ---: | ---: | ---: | ---: |
| 1 original | 59.97% | 88.01% | 161 | 18.01% |
| 1 nearest | 59.34% | 86.74% | 197 | 19.75% |
| 1 differences only | 54.29% | 83.83% | 144 | 23.29% |
| 1 coupled | 56.37% | 84.92% | 158 | 22.93% |
| 2 original | 60.02% | 87.98% | 169 | 17.34% |
| 2 nearest | 59.32% | 86.72% | 205 | 18.81% |
| 2 differences only | 54.22% | 83.82% | 133 | 22.48% |
| 2 coupled | 56.04% | 84.45% | 149 | 22.08% |

[All tests, baselines and both denominators](transfer.json). Every line sample counts in the fraction columns, including off-model points. The 51 lines cover a narrow band of windings and were used in upstream development. Re-centering each line on its own median misses whole-turn errors. Of 22 held fibers, 14 had more errors and none had fewer under the coupled correction in each run. The jump count alone gives the opposite impression. We stopped before further patch scoring. The team's newer **NTW** recipe disables tracks and has no published checkpoint in this snapshot.

## What the input can identify

Differences along a track are unchanged if every sample on that track moves by a constant number of windings. The nearest-integer residual also stays unchanged for an integer shift. A shared field, fixed endpoints and spatial regularization restrict which shifts are possible, but these two data terms supply no independent evidence for which of two neighboring sheets is one winding away. This explains how smaller jumps and worse fiber assignments can coexist. It does not identify the cause of each measured error. [Windcon](https://github.com/praysimanjuntak/windcon) also reports winding-count ambiguity with tracks alone. Any new correction should be checked against independent between-sheet measurements before interpreting improved within-track consistency.

## Replay

Follow [FR20.md](FR20.md) including the map-cache step. Run here, with a C++17 compiler and the same environment. Use the [M7 archive](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/tracks/PHerc0332_20251211183505_surface_m7_tta_L2_th0.3.dbm) in a private folder. The calibration script checks the digest and reads typed byte buffers without unpickling Python objects.

```sh
export PYTHONPATH="$PWD/../radial:$PYTHONPATH"
export FR20_DIR=/absolute/path/to/FR20
DB=/absolute/path/to/M7.dbm
python timing.py "$DB"
python calibrate.py "$DB" 1 "$FR20_DIR/c1.npz"
python calibrate.py "$DB" 2 "$FR20_DIR/c2.npz"
python evaluate.py "$FR20_DIR/c1.npz" "$FR20_DIR/c2.npz"
```
