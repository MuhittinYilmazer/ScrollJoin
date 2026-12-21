# Can a trained ranker replace the two-neighbor check?

**Decision for 0.2** — keep the existing filter. At the same review count on PHercParis4, a small logistic model made slightly more known mistakes and recovered fewer hidden intervals. The difference is small and many natural breaks remain unscorable. We did not tune a second model on these results.

## Why use a different cut?

Regular [strips](paris.md) reveal a pattern. An algorithm with access to the mask generator could favor opposite edges of the same strip, then sort by geometry. This artificial advantage raised the number of exact recoveries from 17,775 to 17,922 in 18,656 slots without extra loss. Known failures also rose from 22 to 121. With removal the same shortcut found 11,485 exact, 97 failed and 587 unknown versus 11,342, 37 and 790. See the [first](../results/strip.json) and [second](../results/strip_repeat.json) checks. Such a mask is unavailable on natural breaks.

For the new test, each center trace of at least 64 samples loses a randomly located run of 4–24 samples, leaving at least 20 on either side. There is no common strip. A second condition removes one randomly chosen fragment with probability 0.30 per cut. We shuffle fragments and retain the original pairing only for scoring. Each center uses NumPy's default generator seeded with Z + 7351. We preserve the cut locations between conditions. Adjacent sections stay intact, which makes the test easier than damage persisting across planes. A trace can itself contain a sheet jump.

## What the model sees

We trained on the **12 center sections of four M7 scrolls** in the [initial batch](methods.md), with fragment removal. Of 7,112 eligible proposals, 5,614 recovered the original interval and 125 linked a cut tip incorrectly. We excluded 1,373 pairs involving only natural tips from fitting. Positive labels assert continuity of the extracted line only.

Both models are L2-regularized logistic regressions on standardized features with unit penalty and a free intercept. We fit by minimizing summed logistic loss plus half the squared coefficient norm. We use the linear predictor for ranking. We make no probability calibration claim.

- Learned geometry uses tangent drift, disagreement between tangents and the worse tangent projection loss.
- The full model adds indicators for at least one and both nearby witnesses and the larger and smaller of their closeness values. Closeness is six minus the maximum path discrepancy, with missing evidence set to zero.
- Neither model sees absolute coordinates, Z, row IDs, original order, endpoint sides, gap length, outer-plane evidence or mesh labels. A score tie favors lower geometry cost, which does include gap length. All methods use the same geometry-based candidate generator.

The test scroll, PHercParis4, supplied no training examples. Both the 14- and 18-center batches were used in earlier research. This is a cross-volume experiment on a known dataset, with one test scroll and one draw per center. Counts on related tracks and the two removal conditions are dependent.

## What happened

Each ranking gets the same number of slots as the two-neighbor rule in each center and condition. **All eligible proposals** are ranked, including ones that cannot be scored. Each cell below gives exact / failed / unknown. Recovery counts depend on the frequency of artificial gaps in the review pool.

| Ranking | No loss · 19,772 slots | 30% removal rule · 13,954 slots |
| --- | ---: | ---: |
| Geometry cost | 14,015 / 24 / 5,733 | 9,197 / 18 / 4,739 |
| At least one witness first, then cost | 17,313 / 13 / 2,446 | 11,902 / 11 / 2,041 |
| Learned geometry | 17,144 / 77 / 2,551 | 11,710 / 86 / 2,158 |
| Learned with neighbors | 19,328 / 2 / 442 | 13,573 / 5 / 376 |
| Require both neighbors | 19,373 / 0 / 399 | 13,618 / 3 / 333 |

With removal the rule recovered 13,618 of **31,964** surviving intervals (42.6%). Another 13,700 cut tips lacked a mate. The full model made fewer known errors than the rule on one center, tied on 28 and made more on three. A difference of two known errors does not establish a reliable advantage.

Restricting all rankings to the same known-attempt pool before selection is a diagnostic that uses labels. In this setting the rule, full model and geometry cost had 3, 5 and 42 failed matches in 13,621 slots with removal. Without removal the corresponding counts were 0, 2 and 50 in 19,373 slots. Zero here excludes natural gaps and many unselected pairs.

## Unmodified Paris 4 sections

We also froze each ranking on the original traces, then measured agreement with short connected paths in [six separately supplied surfaces](paris.md#natural-breaks-and-reference-coverage). At six voxels, out of 399 slots per method, the two-neighbor rule had **10 with at least one nearby tip and 9 with path support**, the full model had 8 and 7, and geometry cost had 4 and 4. Mesh coverage dominates this comparison. A missing match does not imply a wrong link. The counts do not justify a claim of improved physical winding accuracy.

## Reproduce offline

Use the [four-scroll cache](../ARCHIVE.md#reproduce-the-eight-scroll-controls) and [two Paris 4 folders](paris.md#reproduce) with six TIFXYZ directories in the pilot folder. The published files contain only aggregate counts. Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and Pillow were used for this run.

```bash
python -m scrolljoin.strip_control paris-pilot --workers 2 -o local-strip.json
python -m scrolljoin.strip_control paris-repeat --workers 2 -o local-strip-repeat.json
OPENBLAS_NUM_THREADS=1 python -m scrolljoin.transfer cache-a paris-pilot paris-repeat --workers 4 -o local-transfer.json
```

Compare the last report with [transfer.json](../results/transfer.json). The command fits both models from scratch and writes no weights or candidate coordinates. The next useful endpoint is verified links per reviewer-hour on original CT, with sheet jumps and unresolved calls reported separately.
