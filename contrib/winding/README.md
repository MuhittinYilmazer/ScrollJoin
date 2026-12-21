# CPU winding loss on Paris 4

The [patch](winding.patch) reduced median wall time per optimizer step from **378 to 245 ms** at Z 10340 and **450 to 306 ms** at Z 10604 in two reduced CPU fits. The median paired speedups were **1.55×** and **1.51×**. Small batches benefited much less. With 99% valid draws, two threads produced a slight slowdown.

The useful case is CPU fitting with a partial shell, many rejected rays and enough integration work per step. The patch changes one production file and adds a regression test. [Villa PR #3079](https://github.com/ScrollPrize/villa/pull/3079) contains the patch and a separate Colab replay at Z 10340. In that replay the median step took 656 ms before and 430 ms after the change. The tables below report the original Linux runs. Compare times within each run because the hosts differ.

## What changes

[Villa at 728f25be](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting/winding_supervision.py) already removes rays whose full depth intervals miss the fit. Sampled endpoints can still fall outside the half-open Z interval or fail the shell test. Those pairs always have zero loss weight.

The patch reuses the shell mask. It gathers eligible pairs in draw order for the pointwise inverse Cartesian flow and restores their original positions before the gap layer. Masked slots get finite placeholders away from the polar origin. Keeping the gap batch full-sized avoids the rounding changes observed in [an earlier experiment](../../experiments/spiral/cpu/README.md#first-experiment-and-rounding). The sampler, target checks, residuals, reduction order and metrics are unchanged. No public API or config changes.

The fast path applies to the standard CPU FP32 composition. Non-CPU inputs, other precisions, active loss-map recording, nonfinite input coordinates, zero retained pairs and batches retaining more than 75% go through the original transform. The 75% guard conservatively requires at least a quarter of the flow work to be removable. It is a heuristic. Other field types run each part at full size. The change assumes finite model computations and pointwise stages after the flow. A different transform that mixes samples could invalidate this argument.

## Optimizer steps

Both arms start at equal weights with separate AdamW, scheduler and fiber state. Each step uses the same seed, alternates which implementation runs first, and includes gradient zeroing, nine weighted terms, backward, application of accumulated flow gradients, AdamW and scheduling. Window construction, reseeding and comparisons are outside the timers. Two warm-up updates per fit count toward equality checks only.

| Window and fit | Valid draws | Original median ms | Patched median ms | Paired median [p05, p95] | Faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| [10340, 120 updates](results/train-10340.csv) | 3.71% | 377.6 | 245.4 | 1.55× [1.09, 2.05] | 115/118 |
| [10604, 120 updates](results/train-10604.csv) | 2.36% | 450.1 | 305.5 | 1.51× [1.06, 2.02] | 114/118 |
| [10340, 1,200 smaller updates](results/base-10340.csv) | 3.74% | 50.1 | 47.2 | 1.06× [0.76, 1.47] | 803/1,198 |

The 120-step runs use two flow stages, three RK4 steps and 64-voxel flow and gap grids. Seven Villa batch counts are divided by 64 and rounded. That gives 750 tracks, 2,000 relative pairs, 2,000 adjacent pairs, 384 shell samples, 70 regularization points, 31 minimum-spacing samples and one fiber strip. Each fit spans 40 voxels in Z. The 1,200-step run reproduces the original [ScrollJoin base fit](../../experiments/spiral/fit.py) at seed 1 with one stage, one RK4 step, 96 tracks and 128 pairs per component. Distance-to-sheet terms start at steps 100 and 1,000 respectively, counting from zero.

**All 1,440 paired updates matched exactly.** At every update we compared sampled tracks, ray coordinates and targets, shell and final validity masks, PyTorch and NumPy random states, scalar losses, returned metrics, each parameter gradient, model tensors, AdamW state and scheduler. The long run finished with identical model bytes in both arms. An independent replay of the original uninstrumented training loop also matched the [previously recorded endpoint](../../experiments/spiral/initial.json) at model SHA-256 `c194fe5b112ff5ae901bbff09477b843ba802ec5bbe4982c9cdd740e70cd067f`. That smaller fit improved only modestly. The patch was slower in 395 of the 1,198 timed pairs.

## Isolated winding loss

The broad test uses all seven Paris 4 ray shards, Z `[4000, 17000)`, the default 720-angle shell table, 128-voxel flow and gap grids, and a fixed nonzero model state. Wall time includes both samplers, transform, both weighted loss components, backward and application of accumulated field gradients. Optimizer updates are excluded. The count is **per component**. Unless specified, each row uses one thread, a minimum shell confidence of 0.25 and two stages of three RK4 steps each.

| Draws | Condition | Valid | Original median ms | Patched median ms | Paired median [p05, p95] | Faster |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | Standard shell | 17.71% | 39.5 | 39.3 | 1.02× [0.95, 1.33] | 8/12 |
| 64 | Standard shell | 21.81% | 50.8 | 44.8 | 1.18× [0.79, 1.75] | 9/12 |
| 512 | Standard shell | 21.83% | 110.7 | 59.2 | 1.78× [1.38, 2.50] | 12/12 |
| 4,096 | Standard shell | 21.16% | 530.4 | 280.3 | 1.95× [1.39, 3.26] | 12/12 |
| 16,384 | Standard shell | 21.18% | 2,316.6 | 1,118.9 | 2.12× [1.94, 2.35] | 12/12 |
| 128,000 | Default draw counts | 21.17% | 21,418.7 | 9,506.2 | 2.31× [2.19, 2.49] | 4/4 |
| 4,096 | Truncated at one step | 21.16% | 316.9 | 196.5 | 1.53× [1.14, 1.97] | 12/12 |
| 4,096 | Two threads | 21.16% | 433.1 | 212.2 | 2.03× [1.38, 3.10] | 11/12 |
| 4,096 | Confidence 0 | 99.00% | 617.6 | 566.9 | 1.05× [0.83, 1.22] | 9/12 |
| 4,096 | Confidence 0, two threads | 99.00% | 363.9 | 371.5 | 0.95× [0.66, 1.40] | 5/12 |
| 4,096 | Confidence 1 | 0.00% | 687.4 | 663.0 | 1.01× [0.83, 1.24] | 8/12 |

The last three rows deliberately change the confidence threshold in **both** arms to stress the fallback. They use the same real rays. At high or zero acceptance there is no flow work saved, while checking eligibility still costs time. The sign of the dense result changed with thread count. Treat these small differences as overhead and timing variation. At four draws, fixed work dominates. None of the threshold changes are proposed for training.

The separate [default-count run](results/default.csv) used two warm-ups and four measured pairs on core 1. It tests both default draw counts together, on a coarser grid. It does not time a full default fit.

[One-thread draws](results/loss.csv) and [two-thread draws](results/loss-2t.csv) include two warm-ups with metrics followed by 12 timed pairs without metrics, seeds 6000–6011. The loss, metrics when enabled, parameter gradients, pairs, targets, validity masks and RNG states matched exactly on every call. [One separate PyTorch CPU profile](results/profile.csv) at 4,096 draws found 48 calls to `grid_sampler_3d` in each arm. Their combined self time fell from 138 to 18 ms. Indexing fell from 205 to 67 ms. The table above uses unprofiled timings.

## Reading the numbers

[Summary CSV](results/summary.csv) includes means, percentiles, order splits, ratios of total times and paired process-time speedups. Each speedup in the tables is the median of original time divided by patched time within a pair. Percentiles describe the spread of observed pairs. Valid percentages pool both components after the final loss mask. Warm-ups are excluded from all summaries. The shared host introduces load and memory-bandwidth variation. Separate jobs ran on disjoint CPU affinities.

We used ScrollJoin's reduced training harness on Linux x86-64, AMD EPYC 9V74, Python 3.12.16, PyTorch 2.12.1+cpu and NumPy 2.3.5. Villa's complete service environment requires Python 3.14. The service, default 16-voxel flow grid, other scrolls, other backends and reconstruction quality remain untested. Numerical agreement here does not guarantee identical results across all platforms, transforms or histories.

## Reproduce

Use the [private setup](../../experiments/spiral/README.md#reproduce-privately) through `python "$EXP/assets.py"`. Keep that shell, the private working directory, and a local Villa clone in `VILLA_REPO`. The regression test also needs pytest. The commands below apply the patch in a separate worktree. The benchmark verifies both source versions and imports them side by side. All CSV files contain timings and aggregate counts. Keep raw geometry, ray arrays and fitted weights private.

```bash
C="$ROOT/contrib/winding"
PIN=728f25be9a086c530cfaed82836b3da0036dc1db
git -C "$VILLA_REPO" worktree add --detach "$WORK/candidate" "$PIN"
git -C "$WORK/candidate" apply --check "$C/winding.patch"
git -C "$WORK/candidate" apply "$C/winding.patch"
NEW="$WORK/candidate/spiral-fitting"
PATCHED="$NEW/winding_supervision.py"
export PYTHONPATH="$EXP:$EXP/cpu:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export FIT_SPIRAL_DEVICE=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH="$NEW:$PYTHONPATH" python -m pytest -q "$NEW/tests/test_winding_supervision.py"
python "$C/check_patch.py" "$PATCHED"
python "$C/losses_cpu.py" "$PATCHED" -o loss.csv
python "$C/losses_cpu.py" "$PATCHED" --threads 2 -o loss-2t.csv
python "$C/default_draws.py" "$PATCHED" -o default.csv
python "$C/losses_cpu.py" "$PATCHED" --profile -o profile.csv
for z in 10340 10604
do
    python "$C/trajectory.py" "$PATCHED" "$z" -o "train-$z.csv"
done
python "$C/trajectory.py" "$PATCHED" 10340 --base-fit -o base-10340.csv
python "$C/summarize.py" train-10340.csv train-10604.csv base-10340.csv loss.csv loss-2t.csv default.csv > summary.csv
```

The measured runs used `taskset -c 6` for both 120-step fits, `-c 7` for one-thread loss, `-c 8` for the long fit and profile, and `-c 6,7` for the two-thread loss. Choose available cores locally. The winding patch also applied to a fresh source copy on Python 3.14.11 with NumPy 2.5.5 and PyTorch 2.12.1 CPU. Of eight relevant Villa test modules, 81 tests passed and one required MPS. The patched winding test file passed 13 tests including the new regression. The supplemental script checked 32 paired cases covering mixed masks, empty components, shell boundaries, metrics and diagnostic recording. Three more checks cover nonfinite inputs, FP64 and a meta tensor standing in for a non-CPU device.

An optional independent endpoint check uses an unmodified base checkpoint and runs the patched fitter without timing hooks.

```bash
python "$EXP/run.py" 10340 --arms base --seeds 1
python "$C/endpoint.py" "$PATCHED"
```
