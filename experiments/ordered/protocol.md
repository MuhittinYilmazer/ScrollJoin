# PHerc0332 ordered cut test, fixed before scoring the new methods

The two published FR20 checkpoints already constrain gap sign. A cut can optimize a new data term globally but cannot recover a missing or doubled crossing if its graph has the wrong sheet count. A shared integer shift preserves order. This is a falsification attempt for one post-fit intervention.

## Fit

Use both 25,000-step seeds separately. Only official training anchor records and M7 horizontal tracks are observations for the update. No hand slice lines, held fibers, patch labels or evaluation-time tuning. The published baseline scores and test support are known. The fitter used related anchor data and tracks upstream.

Work in fitted z, phase a in turns and q = radius / dr minus a. Represent each sheet k by q = k + d(z,k+a). Flatten the angular index across turns so that phase 1 continues at phase 0 of the next turn. Use 48 phase knots per turn, k = 1 through 65, z = 640 through 8448 every 128 L2 voxels. At knots d ranges from -1 to 1 in sixths. Require adjacent gaps from 1/3 through 5/3, including zero residual neighbors outside the modeled band. Interpolate d linearly over z and unwrapped phase, extending edge z values and using zero outside the angular grid with one linear taper step. Invert the resulting piecewise linear radial function to reassign scan points.

M7 sample horizontal levels starting at 690 every 32 through 8394, tracks of at least 32 samples, every 12th point. Accumulate at nearest z and phase with seam shift, then linear splat in q at sixths. Smooth each radial histogram with a Gaussian of width 1.25 bins. Let h(d) be the value at k + d divided by one plus the maximum over the 13 candidates. For training anchors use the official accepted label k = round(w_cont - a), excluding ambiguity over 0.4 and out-of-fit z. Splat weights bilinearly in z and k + a. Let A(d) be the weighted sum of Huber costs on q - k - d, divided by max(1, total weight). Use |e| - 0.175 above 0.35 and e² / 0.7 below, capped at 1.25.

Unaries are 0.5 d² - 0.75 h(d) + 6 A(d). Multiply by 600, round each unary to integer. Add absolute difference penalties of 17 per sixth along the unwrapped angle, 14 along z, and 16 between turns. Free angular and depth ends. The primary algorithm is one global ordered threshold cut. The simpler algorithm exactly optimizes each radial chain by dynamic programming, dropping only angular and z penalties. Include untouched FR20. Also run the global cut without M7 as a diagnostic only. Verify the two optimizers against exhaustive enumeration on tiny cases, check feasibility, energy and inverse consistency. A lower energy is not a successful outcome by itself.

## Evaluation

Each seed must have at least 30% fewer official wrong held winding assignments than **both** FR20 and chain DP by count and by mean of within-fiber error rates. All 3,522 points on 22 held hand-traced fibers, frozen S1 rejection and off rule. Guard against more rejections or any drop in pooled within-0.25 and within-0.5 fractions on all 152,139 line samples (51 lines, no censoring). Track how many fibers improve or worsen. Report sustained wrong intervals of at least three consecutive wrong records in a fiber and direct changes of the rounded winding error between adjacent accepted records, descriptively.

Test geometry additionally by projecting at fixed fitted z and angle through the original inverse map. For every eighth scored line point, project to the sheet nearest in fitted q. For held anchors use the accepted reference winding. Report median and 95th percentile L2 distances in scan voxels. Any increase against either comparator fails the geometry guard. Also report line jumps and off-model counts. These projections are along fitted rays, not nearest Euclidean distances.

A passing screen would still need independently inspected 3D sheet switches and held surface area before a claim of 30% fewer physical errors with no surface loss. These are hand-trace assignment tests on one scroll. The two upstream seeds use the same data. Whole-line shifts escape the centered line score and this experiment cannot certify the volume.
