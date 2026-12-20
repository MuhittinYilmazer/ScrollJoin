# Transfer of paired flanks to a different scan

Chosen after the Paris 4 comparison and before computing any PHerc0846A scores. Use the ATLAS-15k train shard 00012, revision fabd0c5496d5584a5f4c5783ee60d471198e182f. Use the following M7 family-0 depths from the large-area patch feasibility screen on scan 20250728152254 at 9.362 µm.

2692, 3444, 3516, 3692, 4556, 5260, 5868, 6100, 6340, 6948, 7044, 7156, 7212, 8172, 8852

For **every** PHerc0846A patch in the shard, intersect all these planes within its valid Z extent. Keep its longest connected intersection per depth of length at least 256. No prediction-based sample filter. A patch may contribute at more than one depth. Also report just the 15 feasibility patches at the corresponding centers.

Use the frozen Windcon auto scoring rules and 128-voxel margins, raw supplied tracks versus raw plus guarded paired flanks. Report change in coverage alongside precision, wrong length and path volume. As a control add immediate-neighbor paths from longest down within the flank length budget per crop. Do not tune. No new CT inference. The reference is published reconstruction geometry. Upstream training overlap is unknown, so treat this as a different scan and reference source, not independent human verification.

Acquisition found some depths outside M7 coverage. Omit unavailable centers from both sets and report the omissions, without substituting other locations.
