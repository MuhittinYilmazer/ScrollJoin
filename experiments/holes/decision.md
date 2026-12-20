# Masked reconstruction test fixed before candidate scoring

The 12 development crops of PHerc0846A favored squared Laplacian over harmonic interpolation. A CT slope solve won only five paired XYZ comparisons against squared Laplacian and raised median rendering error from 7.98 to 8.08 intensity levels. Stop the CT branch. Four of the first five default Ceres pilot calls took over 30 seconds. The remaining development calls and the two test folds' default upstream outputs are being computed separately before inspecting test-fold quality. The original procedure is in pilot.md.

## Test

Use already extracted sets of 20 nonintersecting crop boxes per scan (PHerc0846B and PHerc0841). These are hash-ordered eligible centers in ATLAS shard 12. The latter scan has appeared in earlier path experiments, but neither set has been scored in hole reconstruction. No models are trained. Completely erase the central 33 by 33 cells of the 55 by 55 XYZ grid before each fit. Use the same visible rim and no CT or labels for any fill. Include all cases.

Primary method is the ordinary linear biharmonic solve from fill.py with two known rings, no learned parameters. Compare against unmodified Villa inpaintSurfaceHoles with its defaults, the same solver capped at five iterations, and discrete harmonic interpolation. The goal is to test a known simpler algorithm against a specific application, with no claim of inventing it.

Require in **each scan separately**:

1. Median per-crop 3D RMSE in voxels at least 10% lower than each control, with strict RMSE wins on at least 12 of 20 versus each. Median advantage must survive deleting any one crop.
2. Lower median per-crop mean absolute CT sampling error than default Villa. Compare trilinear intensities at corresponding UV, at offsets -2, 0 and +2 along each grid's own unit normal. No extra crops with any error above six voxels or with reversed normals relative to truth versus default. Report edge-spacing and tail errors even if they move against the primary.
3. At least 10x lower median single-thread process time than default including assembly and solve, excluding file access, compile and scoring. Report wall times too. Controls are separate calls on a shared CPU. This is a pilot of a workflow substitution, not a library benchmark.

A strict failure precludes a blanket recommendation. No claim about human minutes, unknown holes, ink readability or a fractured sheet. A native implementation of the same equations is an engineering follow-up, to be checked against the reference first.
