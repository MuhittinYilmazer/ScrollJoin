# New tests after 0.4

Fixed before computing outcomes on these sections. Downloads and coverage checks may overlap registration. Earlier samples are development data. Use a separate comparison per scan. The six published Paris surfaces remain correlated across depths. No independent-scroll or human-time inference from a depth count.

## Sections

Paris 4 centers (the track frame, five planes per sample)

[7284, 7468, 7596, 7780, 7940, 8052, 8196, 8380, 8812, 9252, 9476, 9828, 10556, 11500, 11604, 11772, 12204, 12660, 13204, 13572, 13860, 14468, 14780, 15180, 16164, 16500, 16684, 16980, 17060, 17140, 17396]

Use the published native catalog on other scans matching the track volume ID and 9.362 µm resolution. Exclude previously used segment directories, ignore alternate t2 versions, examine the first 16 matching canonical meshes on PHerc0139 and eight elsewhere, in listing order (first 120 catalog entries). Require readable data and at least 100 voxels between the 5th and 95th valid depth percentiles. Take 12 equally spaced proposals over this range per segment, rounded to the 8-voxel lattice starting at 4. Require five available consecutive XY planes, and at least 48 voxels from previous sample centers. Select the smallest eligible depth then greedily maximize the minimum distance to selected centers, ties by lower depth, minimum separation 80 voxels, cap 32 on PHerc0139 or 16 otherwise. Skip empty intersections. Report missing sources and failures. Only PHerc0139 and Paris 4 are primary scans.

## Questions

1. [Can support or agreement improve ranking?](consensus_protocol.md) Use the existing natural-end benchmark. Its reference association limits the evaluation population. It does not model the prevalence of correct links in a blind queue.
2. Can a recalibrated distance preserve original vertices? At 1,024 voxels on all long rows of 0.4 compare.starts, report median endpoint error of smooth_track minus that of a 29-edge sliding chord estimate. For each edge multiply raw length by the centered window chord divided by window length, with odd reflection by 14 vertices at the ends. Short rows use the earlier eight-edge estimate. Include raw Euclidean sums and a quadratic Savitzky–Golay control (55 points). Secondary checks include signed drift, strict hits and sensitivity to length.
3. Does changing the distance matter in a real interpolation rule? Reproduce TrackUV.uv_at in ScrollPrize/villa at 728f25be9a086c530cfaed82836b3da0036dc1db, spiral-fitting/grow_track_graph.py. Project measured vertices onto adjacent unit mesh chords near the nearest sample in the assigned patch. Stop above six voxels of error or a station jump outside [−1, 6]. Choose the surviving vertex closest in station to the +1,024 target, requiring Euclidean error at most six. Assign first and last vertices their projected stations as U. Compare raw and sliding-29 by median per-track worst absolute interior U error. Also inspect brackets split near multiples of 128. This deliberately uses endpoint anchors to test interpolation only. A global constant length factor cancels.

All other analyses on these samples are exploratory unless independently registered before scoring. Record failed transfers alongside gains.

Secondary interpolation variant selected on development data. Smooth vertex positions P with a Gaussian of sigma 8 samples and 32-sample odd reflection at each end to obtain Q. Assign each original vertex station arc(Q) plus the tangential projection of P−Q using the normalized gradient of Q. Replace nonpositive increments with raw edge length, then recompute the cumulative sum. Compare with smoothing without projection.
