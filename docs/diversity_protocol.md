# Do useful paths cover the same ground?

A natural tip can sit on top of an opposite tip, and different starts can solve the same stretch. On the first 0.5 transfer sample eight apparent losses even shared one failure location. This follow-up changes the objective. Freeze before scoring the following extra sections. Initial samples are for discovery. No training or tuning on the additional sections.

## Final sections

Paris 4 uses 25 additional depths on the same six surfaces, at least 40 voxels from earlier centers and 80 apart.

[8500,9724,10292,10644,11092,11316,11940,12580,12740,13148,13260,13404,14260,14412,14532,15220,16124,16236,16444,16540,16644,16724,16812,17020,17100]

PHerc0139 uses the remaining canonical segment directories (first 120 in the listing, cap 24 after excluding both earlier sets), excluding centers within 48 voxels of those from the earlier sets and the initial cache. Otherwise keep the [native selection](extension_protocol.md). These are new surfaces in the same scan, with possible spatial dependence. Use the existing natural-end procedure with 1,024 voxels ahead, unaltered strict checks, corrected Flow and the old raw Ribbon gate count K at each depth.

## Test

* Main question per scan is how much **distinct reference length** the strictly successful proposals cover at a fixed review count. Compare the frozen learned Flow order with greedy overlap discount. Do this at K and, as a secondary early-review check, at ceil(K/4) on each depth. Zero stays zero. Reference-selected eligibility applies to both. Count only full strict successes. Merge their directed intervals, ignoring direction, within each (depth, connected reference line). Sum the union lengths in voxels. Also report hits and per-depth signs. No credit for a failed path's correct prefix.
* Keep the learned priority q from 0.4. Greedily choose the highest q times the fraction of the proposal still uncovered. Check every fourth predicted sample including both endpoints (16-voxel spacing). Covered means within six voxels in XY of any four-voxel sample on an already selected proposal. Discount duplicates even if a previous path will fail. Break ties on original input order. Labels, mesh coordinates and acceptance by a reviewer never enter ranking.
* Controls include the old reverse ranking and a cheaper rule. Consider candidates by descending q, keep those with tips more than 256 voxels from all previously kept tips, then backfill from the discarded list in ranked order. Record the total union obtainable from all passing candidates and sensitivity to removing any one depth.
* Treat any additional search as exploratory. Gains with losses in absolute hit count are a tradeoff. Overlap in XY may penalize nearby sheets. Distinct length per slot in an evaluable subset is different from net coverage of a scroll, time saved, or validation on a blind queue.
