# How much does an exact starting chord help?

We repeated the 1,024-voxel extension test on the same PHercParis4 sections. The second run started from two observed samples on a machine trace. Among 1,095 paired starts, the ribbon estimator followed the intended mesh arc within six voxels in 447 cases with the exact start and 440 with the observed start. It succeeded in both runs 433 times, only with the exact start 14 times and only with the observed start seven times.

The test still uses a reference point to request a start and a reference direction to determine the sign of travel. We take the nearest center-plane sample within six voxels, orient the local track tangent with that direction, then go back eight sample steps on the same track for the tail. We drop the start from both runs if the sample is too far away, the tail falls off the track or the chord collapses. This excluded 387 of 1,482 starts. The observed chord can come from the middle of a trace. The test leaves automatic start selection and operation at natural endpoints open.

| Method | Exact start, 1,095 | Observed start, 1,095 | Observed start with interruption, 606 | Observed starts ranked by reverse error, 408 |
| --- | ---: | ---: | ---: | ---: |
| Center plane | 357 | 359 | 22 | 294 |
| Five planes, flat | 363 | 360 | 47 | 269 |
| Five planes, ribbon | 447 | 440 | 83 | 316 |

Every cell counts full extensions that stay within six voxels and pass the local arc check. An interruption means the center plane has no sample within six voxels for at least five consecutive reference positions spaced four voxels apart. For the last column we set each center's budget to the number of measured starts passing the ribbon review filter. Each method ranks its own extensions by reverse discrepancy. Separately, the filter itself accepted 408 ribbon extensions and 316 passed the reference check. The lists differ.

These are exploratory, correlated measurements from six surfaces in one scroll. The tests assess reference agreement. They cannot establish winding identity everywhere or time saved by reviewers.

## Reproduce

Use the local caches from the [Paris 4 instructions](paris.md#reproduce). The [aggregate report](../results/seed_stability.json) lists the first and second folders as separate batches.

```bash
python -m scrolljoin.seed_stability paris-pilot paris-repeat --patches paris-pilot/0000_* --workers 2 -o local-seeds.json
```
