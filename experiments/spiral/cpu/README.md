# Skip wasted flow work in the CPU winding loss

The [adapter](masked_winding.py) skips the integrated flow for a sampled pair when either point is outside the fit depth or fails Villa's shell check. On two short Paris 4 windows the median paired speedups for a complete reduced optimizer step were **1.50× and 1.73×**. Every checked loss, gradient, parameter and AdamW state matched exactly across 20 paired updates. These are CPU measurements under a reduced training configuration.

## Use in an existing experiment

Use the [pinned Villa source](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting). Put this directory and Villa's spiral-fitting directory on your Python path. In the calling script, import the loss from this module. Continue importing the store loader from Villa.

```python
from masked_winding import get_winding_inference_losses
from winding_supervision import load_winding_inference_store
```

The call signature and two dictionaries returned by Villa are preserved. This is opt-in. The adapter uses the original sampler, shell lookup, residuals, reductions, metrics and loss recording. It uses the full implementation for non-CPU devices, active loss-map recording, nonfinite input batches or when every pair passes or fails the geometric check. It introduces no extra accelerator tensor reads. The non-CPU delegation test uses a meta tensor. No accelerator benchmark was run.

The default **flow-only** path expects Villa's pointwise inverse transform. It gathers eligible pairs for the integrated flow in their original order, writes the results back and keeps the gap computation full-sized. The original function still rejects zero targets and checks transformed positions and predictions for finiteness. This assumes the pinned transform and finite model computations. Recheck parity before using a different revision, device, field type or numerical precision.

## Measured steps

| Experiment | Original wall ms | With screening, wall ms | Median paired speedup | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| [Nine-term optimizer step, center 10340](train-10340.json) | 333.9 | 211.8 | 1.50× | 6/8 |
| [Nine-term optimizer step, center 10604](train-10604.json) | 392.9 | 227.0 | 1.73× | 8/8 |
| [Winding loss and backward, Z 4000–16999](broad-flow.json) | 541.4 | 207.3 | 2.32× | 8/8 |

The two time columns are medians. The speedup column takes the median of the within-pair time ratios. The CPU was a shared x86-64 AMD EPYC 9V74 with one PyTorch thread. Timing varied, including two slower steps at 10340. All individual times and process-time results are in the linked files.

The [step test](train_step.py) starts two models at the same initialization and compares ten updates per window, alternating execution order. It checks sampled track points, ray pairs and targets, NumPy and PyTorch random states, every objective term, metrics, parameter gradients, model weights, optimizer state and learning-rate schedule. Both independent trajectories ran through the final two steps with distance-to-sheet terms enabled. The first two updates warm caches and do not enter the timings. Measurements include zeroing gradients, forward, backward, accumulated flow gradients, AdamW and scheduling. Checks and seeding take place outside the timed region.

We used the [existing reduced training loop](../fit.py) with two flow stages, three RK4 steps per stage and 64-voxel flow and gap grids. Seven batch counts use 1/64 of Villa's defaults, rounded. Each step draws 750 tracks, 2,000 relative and 2,000 adjacent pairs, 384 shell samples, 70 regularization samples, 31 minimum-spacing samples and one fiber strip. The other settings come from that loop. The slabs are only 40 voxels deep. The production service, full default training batch, native-resolution grids and other input families were outside this test. There is no measured effect on reconstruction quality.

## Why the broad window still rejects many pairs

[Windcon](https://github.com/praysimanjuntak/windcon) already reported that the partial Paris 4 shell allows rays in roughly a quarter of its test windows. We make no priority claim for the sparse support. We tested moving a necessary validity check ahead of integration while retaining the existing objective, thresholds and draw sequence.

We loaded all seven ray shards and constructed Villa's default 720-angle shell table for Z 3840 through 17160, including its margins. The 468,046 valid shell vertices span Z 563.5–17880.6. Only 8,657 of 13,321 integer depth rows had any angle at or above the default 0.25 confidence threshold. The table's confidence check explains most rejections in this particular broad draw.

| Window | Draw type | Both points in fit depth | Also pass shell confidence | Also inside radius |
| --- | --- | ---: | ---: | ---: |
| Z 4000–16999 | Relative | 127,512 | 24,796 | 24,796 |
| Z 4000–16999 | Adjacent | 127,692 | 29,349 | 29,349 |
| Z 10320–10359 | Relative | 19,200 | 2,671 | 2,671 |
| Z 10320–10359 | Adjacent | 39,481 | 6,961 | 6,961 |
| Z 10584–10623 | Relative | 14,651 | 1,277 | 1,277 |
| Z 10584–10623 | Adjacent | 32,963 | 4,732 | 4,732 |

Each row starts from **128,000 draws** in a separate [mask audit](inputs.py) at seed 534. The adapter does not resample rejected pairs. Eligibility, supervision density and confidence thresholds remain unchanged.

## First experiment and rounding

The [protocol](protocol.md) was fixed locally before timing. We first compacted the entire transform, including the gap layer. On the [broad window](broad.json) that met the specified gate with 3.87× median paired speedup. The two losses, metrics, draws, masks and random states matched exactly. Changing the gap batch size changed gradient roundoff. The maximum absolute changes were 2.96 × 10⁻⁵ for the winding spacing logit and 3.58 × 10⁻⁷ for the gap logits. These passed the combined absolute and relative tolerances of 10⁻⁵ each. For this reason, the default adapter limits compaction to the flow stage. The flow-only and optimizer-step checks are follow-ups. Exact agreement in those runs is a measured result, with no general guarantee across hardware or training histories.

The [loss benchmark](benchmark.py) uses 4,096 pairs of each type, times both official loss components together with backward and flow gradient application, and excludes the optimizer. It runs two warm-ups with metrics, then eight alternating pairs without metrics. The broad test uses 128-voxel grids, the default two stages and three RK4 steps, and a small fixed perturbation of the initial parameters. The optional full-transform path also ran on the older [10340](10340.json) and [10604](10604.json) checkpoints with a single stage and RK4 step. Those isolated speedups of 7.37× and 8.19× apply only to that different loss benchmark. To replay this variant explicitly, pass `flow_only=False` to the adapter.

## Reproduce privately

Follow the [installation and acquisition steps](../README.md#reproduce-privately) through `assets.py`. Keep the same private working directory, activated environment and `EXP` variable. The scripts expect the verified local `upstream/` and `data/` directories. All produced files below contain aggregate measurements. Keep the original data and training checkpoints private.

```bash
export PYTHONPATH="$EXP${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export FIT_SPIRAL_DEVICE=cpu
CPU="$EXP/cpu"
python "$CPU/check.py"
python "$CPU/benchmark.py" broad --flow-only -o local-broad-flow.json
for z in 10340 10604
do
    python "$CPU/train_step.py" "$z" -o "local-train-$z.json"
done
```

The small [checks](check.py) need the pinned source files only. They cover mixed, all-valid and all-rejected geometric checks, empty components, the half-open Z interval, metrics, original per-sample loss recording and non-CPU delegation. To repeat the initial full-transform benchmark, omit the CLI flag. The two additional loss-only cases use the saved seed-1 base checkpoints.

```bash
python "$CPU/benchmark.py" broad -o local-broad.json
for z in 10340 10604
do
    python "$EXP/run.py" "$z" --arms base --seeds 1
    python "$CPU/benchmark.py" "$z" -o "local-$z.json"
done
```
