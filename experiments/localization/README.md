# Can two optimizer seeds direct review of PHerc. 0332?

**Disagreement fails the half-budget test.** On these pre-existing traces a single fit did better by prioritizing fibers it frequently placed between integer windings. No held winding target enters that ranking. It requires trace geometry already in hand. This experiment measures how many existing errors a reviewer might encounter. It supplies no measured labor savings or change in reconstruction quality.

The [protocol](protocol.md) was hashed before ranking and scoring. The two [FR20 runs](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fr20/README.md) share data and differ in optimizer seed. Sampling can change too. The outputs cannot isolate initialization variance. Counts matched the [published scorer](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/eval/frozen_s1_scorer/s1_score.py) on all 51 lines and 22 held fibers.

## Half-budget error capture

The [results](results.json) pool 498 and 488 wrong records across runs. The same physical location can contribute twice. Each column uses a different cost proxy. Random entries are medians. Filename timestamps approximate chronology across annotators.

| Priority | ≤1,761 of 3,522 trace samples, whole fibers | 11 of 22 fibers | 3,990 of 7,980 bins, no held locations |
|---|---:|---:|---:|
| Mean squared seed difference | 66.84% | 57.30% | 39.76% |
| Mean squared distance to nearest integer, seed 1 | 78.40% | 74.54% | 43.81% |
| Within-fiber spread, seed 1 | 77.48% | 72.82% | — |
| Farthest first | 43.41% | 46.45% | 52.03% |
| Timestamp | 37.53% | 33.47% | — |
| Random | 51.42% | 49.95% | 50.00% |

The single-fit rule spent 1,731 sampled records on 14 fibers and captured 390 and 383 mistakes. Even a perfect whole-fiber selection can capture only 784/986 (79.51%) at this budget. [Exploratory checks](sensitivity.md) enumerated all subsets. Covering 90% in each seed costs at least 2,461 records. This bound assumes direct review without propagation. Changing the margin seed preserved counts. Of 3,522 held records, 1,378 were within 64 L2 voxels of training anchors.

Of 453 shared failures, 449 missed by the same signed integer and 408 had less than 0.1 turn of disagreement. No held discrepancy reached half a turn, so circular wrapping made no difference there. Shifting both outputs by +1 preserves disagreement while raising errors to 3,284 and 3,290. The median-centered line metric misses a uniform shift. Across 152,139 line points, 62 seed differences reached half a turn and circular distance hid 13 of these below 0.1.

Only 973 eligible bins contain held anchors. Disagreement covered 30.75% of held records and 39.76% of errors. Selecting outer bins captured 99.03% of half-turn line errors by covering 99.57% of those line points. The lines were used in tuning. Unobserved bins have unknown quality.

## Replay

Use the CPU environment in ScrollJoin's `experiments/fr20/FR20.md` and [villa](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting). Set `CODE` to that FR20 code directory and `VILLA` to the spiral-fitting directory. From this folder, use a fresh local data directory. Keep caches private.

```sh
export PYTHONPATH="$CODE:$VILLA"
export FIT_SPIRAL_DEVICE=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c protocol.sha256
python "$CODE/fr20_fetch.py" --data-dir FR20 --models-only
curl -fL https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/anchors/anchors_train_records.json -o FR20/anchors_train_records.json
python locations.py FR20 local.npz
python "$CODE/fr20_fetch.py" --data-dir FR20
python "$CODE/fr20_score.py" --data-dir FR20 --map-cache FR20
python audit.py FR20 local.npz replay.json
cmp results.json replay.json
```

The training record hash is checked on load. The grid digest in the aggregate output records both the frozen orders and the training failure mask. Platform differences near ties may change this digest.
