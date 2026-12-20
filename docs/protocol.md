# Prospective comparison for ScrollJoin 0.4

This file defines our comparison before scoring new data. Acquisition is already underway. This Git commit is a record of our choices, without independent preregistration. Code and experiments were developed with OpenAI Codex. Data terms and attribution are in the [README](../README.md#attribution).

## Locked question

On the new PHercParis4 depths below, for the **same number of reviews per depth**, how many short observed starts yield a 1,024-voxel path meeting the existing strict target? Compare the released 0.3 filter (`original_gate`) to **flow sorted by unsmoothed reverse discrepancy** (`flow_reverse`). The number of slots at each depth equals the number of short starts passing the 0.3 filter. Zero slots stay zero. Ranking ties preserve input order. The primary result is the difference in total strict hits. Report per-depth wins, ties and losses, counts of all eligible starts, and both fractions of proposals passing. The old filter and the new rank can pick different starts.

- Freeze [the scoring program](../scrolljoin/compare.py), [walk](../scrolljoin/ribbon.py), [progress correction](../scrolljoin/progress.py), [graph control](../scrolljoin/contour_graph.py), [learned priority](../scrolljoin/confidence.py), and the 0.3 eligibility and mesh checks.
- Use the same six surfaces and [observed starts](seed_stability.md). Each supplied line must have an eight-edge chord, with location and direction requested by the reference. Short means the [calibrated](raw_track.md) forward length is below 1,024 voxels. Each method receives only machine traces and the measured start. Human-chosen seeds, natural endpoints and fully autonomous tracing are different tasks.
- Retain the existing strict test. Sample every four voxels. Each prediction must be within six voxels of the correct reference branch with at most 32 voxels of arc drift. Every reference position must have corresponding predicted coverage under the same distance and progress tolerances. Endpoint error must be at most six. Also report the original directional arc checks within six and four.
- Distinguish selection from geometry. Score both methods on the **exact same** old slots and on every short start. Report loss as well as gain on paired starts. Include the smooth single-plane and flat fits, a center-only uniform-cost contour graph with abstentions, smoothed Ribbon and new flow before correction. Show the effect of doubling the fixed budget, capped at available starts. Test the learned rank as secondary only. Its weights were fitted on the original 14 + 18 sections. On long tracks keep the supplied polyline and compare with denoising it.
- The earlier 24 additional depths were used for development checks. Do not count them as a new test. The new 31 centers come from 32 evenly spaced depth-bin midpoints snapped to the nearest eligible plane, with one duplicate removed. Exclude centers within 64 voxels of any earlier pilot, repeat, 24-depth evaluation or transverse sample plane. The new slabs do not overlap previous slabs, but are correlated through the same six reference meshes.
- Use [PHerc0139 native published segment geometry](https://vesuviuschallenge.org/tutorial5) and PHerc0814 when accessible as separate transfer checks, never pooled with PHercParis4. Use only the matching scan and resolution and preserve per-mesh identity. For each matched segment take 12 depths spanning the 5th to 95th percentiles of its valid Z coordinates. Snap to the XY lattice, then select well-separated centers by farthest-first coverage. Cap at 32 centers for PHerc0139 and 16 for PHerc0814. Log missing data. Unlike the Paris 4 reference set, these are published reconstructions with potentially different noise and provenance. Results measure agreement, not independently established physical truth.
- Secondary length sensitivity compares the original and progress-corrected Ribbon at 512, 1,024 and 2,048 on starts where the longest reference fits. This subset is distinct from the main test. No inference on ink, global fit improvement, annotation time or prize eligibility follows from these scores.

## Paris 4 commands

Install the mesh extra and prepare the six patch directories using the [Paris instructions](paris.md#reproduce). Keep all private inputs and overlays outside the repository.

```bash
python -m scrolljoin.paris paris-prospective --prospective
python -m scrolljoin.compare paris-prospective --patches paris-pilot/0000_* -o local-comparison.json
python -m scrolljoin.lengths paris-prospective --patches paris-pilot/0000_* -o local-lengths.json
```
