2026-12-20T18:45:00+00:00
# Periodic monotone correction in fitted spiral coordinates

Exploratory pilot. The underlying PHercParis4 data and earlier Villa results are known. No new correction was scored at protocol time. No fitting on reference curves, points or patches.

For all eight reduced Villa base fits (10340 and 10604, seeds 1–4), freeze Villa. Estimate a depth-shared post-map in its spiral space. On each fixed angle preserve depth and angle, remap radius by a bilinearly interpolated offset in winding units. Use 320 periodic angle cells and 72 radial cells of width 2. Fix endpoints at 0 and 144, identity outside, limit radial slopes to [0.35,2.5] after each update using monotone envelopes. Thus every correction is invertible by 1D piecewise linear inversion, independent of the quality of the upstream fit. No correction can fix its angular ordering errors.

Use original five planes of M7 tracks after the same shell filter and subsample every eighth point plus final point. Use all in-window, in-shell neural pairs at lags 1 and 6, signed by Villa. Fit robust weighted least squares on a sparse periodic grid. Compare:
- Original base checkpoint, no iteration.
- Simple nearest-sheet correction. Six iterations snapping individual M7 measurements to their nearest winding, same grid and regularization.
- Coupled correction. First three iterations use within-track phase differences at sample lags 2,8,32 and signed ray differences. Last three also snap each point to the nearest winding in the updated map. Use wrapped angle differences along tracks and shortest angular differences for rays. Huber weights with thresholds 0.2 for differences, 0.12 for snapping. Track, ray, and snap weights 1, 2, 1. Per-knot squared displacement weight 0.05 and first-difference weight 0.30 on each axis.
- Report the third coupled iteration before snapping as a secondary ablation.

Primary gate is improved pooled Villa strict mid-band patch quad satisfaction by at least five percentage points over BOTH base and nearest-only, without a pooled loss on Villa same-winding human satisfaction against base. Report each window/seed, deltas, contours and unsnapped deviations too, failures included. No threshold sweep. Scores from fixed Villa machinery, same reference definitions as 0.5. A win is a follow-up signal only, since all eight runs reuse two short slabs and one withheld mesh. Test invertibility of the correction separately from Villa itself.
