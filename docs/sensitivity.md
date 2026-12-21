# How sensitive is the 0.1 result?

These exploratory checks revisit **ScrollJoin 0.1** on the initial four scrolls. The two-neighbor rule selected 59 of 1,605 geometry candidates in 12 sections. We retained the original list length separately for each section. Results count proposals supported on both outer planes. All planes come from the same surface predictor, so agreement alone cannot establish sheet identity.

## What changes the ranking?

We froze all review lists and tightened the allowed maximum offset on both outer planes. Every column has 59 review slots. The common candidate pool and near-plane radius of six voxels stay fixed.

| Maximum outer offset | Lowest cost | At least one witness, then lowest cost | Smallest witness offset | Both witnesses required |
| --- | ---: | ---: | ---: | ---: |
| 4 voxels | 4 | 4 | 14 | 11 |
| 6 voxels | 11 | 10 | 25 | 22 |
| 8 voxels | 16 | 17 | 27 | 35 |
| 10 voxels, original endpoint | 24 | 26 | 36 | 44 |

The smallest-offset rule considers either or both near witnesses. For each candidate it takes the better of their maximum offsets, then ranks those values from smallest to largest. It breaks ties by original candidate order. Seven of twelve sections had a tie at the cutoff. At six voxels the alternative could score **19 to 32** depending on tie order, with mean 25.21 under random tie breaking. Its apparent lead over 22 is sensitive to that choice. At the original threshold even its best possible tie order yields 42, below 44. Bounds are diagnostic and never feed into selection.

## How consistent was the difference?

- At the original threshold the two-neighbor queue beat geometry on nine centers, tied on two and lost on one. Leaving out any one scroll yielded a pooled advantage of 31.9 to 35.4 percentage points.
- Against the smallest-offset rule it won seven centers, tied two and lost three. The pooled advantage fell to 13.6 points. On PHerc0211 the alternative scored eight versus seven.
- The 256 ordered bootstrap samples of four whole scrolls with replacement give descriptive 2.5th and 97.5th percentiles of 0 and 31.6 points against the smallest-offset rule. Four scrolls provide limited evidence about generalization. No independent physical labels were used.
- A shuffle control breaks the candidate–outcome association within each section while preserving the support count and overlap of the lists. Across 10,000 simulated shuffles of outer support, the central 95% of differences between the two-neighbor and geometry lists ranged from −8 to +8, versus +20 observed. This check destroys spatial dependence. It provides no calibrated significance test.

## Geometry and direction controls

For a harder comparison we restricted the control pool to candidates with exactly one near witness. Within each section we paired each selected proposal with a distinct control when possible. Absolute differences could be at most five voxels in gap, one unit in geometry cost, 0.1 in tangent agreement and 0.1 in the smaller tangent projection onto the chord. The assignment maximized the number of matches and then minimized the sum of squared differences divided by the squared limits. Of 59 proposals, 51 had matches. Of those 51, both outer planes supported 37 selected proposals and 21 controls. Unmeasured differences such as local trace density may remain.

We then used only one side's near witness and chose up to four lowest-cost proposals per center. Each direction had 48 review slots, including repeats across directions. We scored **one outer plane at a time**. The comparison is always the same number of lowest-cost geometry proposals.

| Near side used | Same-side support | Geometry | Opposite-side support | Geometry |
| --- | ---: | ---: | ---: | ---: |
| Lower Z | 42 | 27 | 32 | 25 |
| Higher Z | 38 | 25 | 28 | 27 |

The advantage is larger on the side used to select candidates. Nearby predictions can share model errors and real physical continuity. Distinguishing those explanations requires independent evidence, such as blinded review of the source CT.

## Reproduce offline

Use the initial sample from the [main instructions](../README.md). The cache must contain three groups each for PHerc0139, PHerc0211, PHerc0814 and PHerc0826. The module runs the 0.1 algorithm through `audit(slab, legacy=True)`. It reuses the original 10-voxel witness measurements for the tighter scoring thresholds. It does not tune the algorithm or write per-candidate records.

```bash
python -m scrolljoin.sensitivity cache-a -o local-checks.json
python -m unittest discover -s tests -p test_sensitivity.py -v
```

The [aggregate results](../results/sensitivity.json) include thresholds 1 through 10, ties, all section counts and the controls. Group numbers follow lexicographic cache order. Outcomes were already known when these checks were designed. The [original counts](../results/summary.json) remain the reference for the initial comparison.
