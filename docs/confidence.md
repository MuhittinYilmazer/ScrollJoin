# Which short-track continuations should a reviewer see first?

At 24 development depths of PHercParis4, the original review filter retained 125 of the 590 measured starts where the center track ended early. Ranking the original ribbon proposals raised the strict count from **49 to 62** at the same number of slots at every depth. Changing the geometry mattered more. The flow walk with corrected progress reached 98 strict matches with either reverse discrepancy alone or the learned ranking.

| Geometry | Original slots | Own reverse | Tangent scatter | Learned rank |
| --- | ---: | ---: | ---: | ---: |
| Original ribbon | 49 / 73 / 41 | 50 / 74 / 42 | 60 / 75 / 44 | 62 / 78 / 46 |
| Corrected ribbon | 91 / 97 / 72 | 90 / 96 / 71 | 91 / 94 / 72 | 97 / 102 / 79 |
| Corrected flow | 92 / 96 / 71 | 98 / 103 / 74 | 83 / 84 / 64 | 98 / 101 / 79 |

Each cell gives **strict / six-voxel arc / four-voxel arc** matches out of 125. The [strict check](raw_track.md) adds endpoint accuracy and reference-to-prediction coverage to the six-voxel arc check. For flow, ranking by reverse alone retained two more six-voxel arc matches and five fewer four-voxel matches than the fitted rule.

## What determines priority?

The [scorer](../scrolljoin/confidence.py) uses the proposed path and existing machine traces. It never reads a reference, depth, trace identifier, or absolute heading as a predictor. The reference requests the starting neighborhood and sign of travel as in the [measured seed test](seed_stability.md). The two observations used to start the walk lie on the same measured track.

- **Reverse discrepancy** measures the maximum distance between the original 1,024-voxel walk and a fresh walk back from its end. This check uses the unsmoothed parent in the candidate's own mode.
- **Tangent scatter** probes the submitted geometry every eight voxels. At each probe we average the absolute sine of the angle between the local heading and the nearest measured tangent on each of the five planes. The standard deviation of that average along the path captures localized disagreement.
- **Excess length** applies only to the original ribbon. We measure the shortening from replacing each overlapping eight-step span by its chord. The 90th percentile measures how much travel small bends consume. Smoothing already addresses this effect on corrected walks.

Each input is log transformed after adding 0.25 voxels, 0.01, and 0.03 voxels respectively. We standardized the columns and minimized summed binary logistic loss plus half the sum of squared slopes, with an unpenalized intercept. The stored weights absorb standardization. We fit separate strict-landing models on original and corrected ribbon paths. Corrected flow uses the corrected ribbon weights unchanged.

A stable line can also be a straight extrapolation through empty space. Five consecutive probes with no measurement within 12 voxels on any of the five planes force priority to zero. The rule affects scoring only. Sort descending, keeping request order for ties. The score is a relative priority for review. Its numerical value does not establish the chance that a particular winding is correct.

## Study limits and reproduction

The [fit](../results/confidence_fit.json) used 760 short starts from the initial 14 and 18 depths. We explored alternative features and ranking rules, including support, shifted seeds and lateral competitors. The [24 further depths](../results/confidence_dev.json) informed model selection and count as development data. These measurements share six surfaces in one scroll. The comparison measures agreement with those references and leaves actual reviewer effort unmeasured.

Each depth contributes as many slots as the old ribbon filter accepts among its calibrated short tracks. Ranking can include proposals that miss the original thresholds. A depth with zero slots contributes no selections. All three geometries use identical eligible starts and slot counts.

Use local caches described in the [Paris data instructions](paris.md) and choose new output filenames. The fit command writes proposed weights and in-sample counts. Evaluation always uses the weights stored in the module. Neither command edits the package.

```bash
python -m scrolljoin.confidence_train fit paris-pilot paris-repeat --patches paris-pilot/0000_* --workers 2 -o local-fit.json
python -m scrolljoin.confidence_train evaluate paris-holdout --patches paris-pilot/0000_* --workers 2 -o local-development.json
python -m unittest discover -s tests -p test_confidence.py -v
```

For inference, use a batch of 257 YX samples per path and one reverse discrepancy per row. A corrected path must be accompanied by its own unsmoothed parent's discrepancy.

```python
from scrolljoin.confidence import score

priority = score(field, corrected_paths, reverse, corrected=True, mode='flow')
order = (-priority).argsort(kind='stable')
```
