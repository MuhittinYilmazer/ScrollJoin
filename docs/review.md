# Review a path on five XY planes

Start with the [synthetic example](https://github.com/MuhittinYilmazer/ScrollJoin/raw/refs/heads/main/ribbon-demo.html). Download and open it locally. The yellow dashes estimate a continuation using all five planes. The blue line shows a measured track, and the green line in this example shows the known curve. Hide each layer to see where they disagree.

## Prepare real tracks

Use an extracted surface-track directory in the family-0 layout supported by [the reader](../scrolljoin/source.py). The walk expects five ordered XY planes, eight voxels apart. It was tested on the [PHercParis4 spiral input](https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md) at 9.6 microns per voxel. The length of 1,024 voxels is approximately 9.83 mm in this coordinate system. The same numbers mean something different on a finer volume.

Read the [data terms](https://dl.ash2txt.org/LICENSE.txt) and keep actual track files, HTML views and point collections private. Install the package following the [README](../ARCHIVE.md#try-it-locally). Pack a local slab or use a slab from the [Paris 4 experiments](paris.md#reproduce). Example coordinates and file names below are placeholders.

```bash
python -m scrolljoin local /path/to/surface.vctracks --name myscan --center 8500 --cache cache-local
python -m scrolljoin.ribbon_review review cache-local/myscan-8500.npz --near 100 200 100 216 -o first.html
```

The cache uses the actual closest center depth. Replace the name in the second command with that of the slab written on your machine. Pick two points about 16 voxels apart on one trace in the center slice. Enter **tail Y, tail X, tip Y, tip X**. We snap the tip to a measured sample within six voxels, then infer the direction of travel from the two points. Inspect this choice especially carefully near intersections. Starts without eight samples behind them are rejected.

If you already know the center row, use `--row 0 --index 16 --sign 1` instead of `--near`. The row and sample indices are zero-based in the unpacked center plane. Sign −1 follows decreasing indices. The working chord runs from eight samples behind the chosen index to the index itself.

## Queue at machine-trace ends

```bash
python -m scrolljoin.ribbon_review queue cache-local/myscan-8500.npz --limit 512 --count 6 -o tips.html
python -m scrolljoin.ribbon_review queue cache-local/myscan-8500.npz --adaptive --limit 512 --count 12 -o more-tips.html
```

The queue considers both ends of each row with eight preceding edges and a nonzero chord. It samples at most `--limit` ends without replacement with a fixed seed and restores input order. It batches the walk, retains proposals passing both checks, orders by increasing reverse error and skips starts within 32 voxels of a retained tip. A displayed case needs at least four consecutive measured samples in a group reaching beyond the start. The command returns fewer than `--count` if necessary and reports an empty queue without creating a file.

With `--adaptive`, failed walks get another chance at 512 and then 256 voxels. Full-length walks are shown first. A repeated failure at every length leaves the start out. The optional `--rank learned` replaces reverse ranking on full-length proposals only. Review filtering, spacing and group requirements make this operational queue distinct from the fixed-count study, which preselects starts using references and keeps a fixed number without these extra checks.

Use [`--rank coverage`](diversity.md) on the full-length queue to reduce repeated proposals. It gives priority to high-scoring walks that spend little time near earlier ones. Choose either ranking option without `--adaptive`. For two identified components and an explicit supporting trace on another plane, try the [link viewer](links.md).

### Cross-check the gap

Add `--flanks` to either `review` or `queue`. The purple overlay shows [paired paths](../experiments/windcon/README.md) inferred from consistent observations at Z − 8 and Z + 8. Toggle it and inspect each donor in gray. A correlated error on both planes can cross a sheet boundary. A missing purple path may just mean the center has enough observations already. The overlay is computed after ranking and never changes the group, review code or export.

## Add the center CT

Install `python -m pip install '.[ct]'`. Add `--ct /path/to/volume.zarr/2` to `review` or `queue` for a local array, or pass a memory-mapped `.npy` file. Supply the matching ZYX array level. The tool assumes zero-based indices, matching voxel centers and no offset or rotation. An in-bounds result cannot prove registration. For the published Paris 4 tracks, use level 2 of the [specified 2.4 µm scan](https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md). Each local image includes up to 100 voxels of context and uses the 1st and 99th percentiles for contrast. The HTML embeds the pixels. Keep it private.

## Review

The command-line default is Flow. Use `--method ribbon` on `review` for the previous geometry. The **0.3 walk** toggle compares the old predicted walk from the same seed. A long supplied track takes precedence and is shown with denoising in Flow. At a natural endpoint the blue forward segment has zero length.

1. **Check the start.** Confirm the blue trace and direction on the original CT. Gray lines show nearby extracted traces. Change Z to see the surrounding evidence. Colored overlays stay at the original center depth.
2. **Inspect disagreements.** Use the slider and **Inspect** to check sharp turns, gaps, close parallel traces and the endpoint. The cursor follows the selected path. A long measured track takes precedence. When the input is short, the walk predicts from the original start, so the paths can separate even before the measured trace ends.
3. **Select one group.** White points are observations on the center plane. We search at nominal 32-voxel intervals and drop positions without an observation within two voxels. A local check also rejects some competing parallel strands. Every missing position breaks the group. Groups containing a single observation are discarded. The check is heuristic and can miss a jump. The viewer lists how many distinct input rows can explain the coordinates. A pink ring marks a shared coordinate, an unresolved source or a change of row since the previous point. Separate rows can belong to one sheet, and a single row can cross a sheet boundary. Check both cases.
4. **Verify the whole selected interval on CT.** The viewer includes a CT crop only when one was supplied. On a short track, a reverse discrepancy over two voxels or a minimum window support of 0.5 or less disables export. Passing that filter still leaves many incorrect proposals. If the interval is ambiguous, leave it unexported.

## Save one checked group

For an eligible group the review shows arguments beginning with `--method` and ending with `--match` and a code. Substitute that entire line for `GROUP_ARGUMENTS` below. The acknowledgment is for the person who checked the CT and verified that the working frame matches the intended frame.

```bash
python -m scrolljoin.ribbon_review export cache-local/myscan-8500.npz GROUP_ARGUMENTS --checked-ct -o checked.json
```

For 0.3 reviews, regenerate the HTML first because the code now binds the method and length. The command reads the slab again, recomputes the proposal, compares the review code and looks up the exact group boundaries. The file contains a single VC point collection in version 1 JSON, ordered points in **XYZ** in the slab's native units, a new UUID and no winding number. Every saved coordinate comes from a center-plane measurement. There is no rescaling. In particular, Paris 4 spiral-input coordinates and level-0 CT coordinates differ by a factor of four. Never import these numbers directly into a different frame.

Test in an isolated copy of the target volume. Confirm that the points coincide with the reviewed sheet. Live VC3D ingestion, winding accuracy and an improvement to the global spiral fit have not been demonstrated.

## A useful independent test

Record wall time and the verified arc length for manual review and for assisted review on matched regions. Randomize the order and avoid showing a reviewer the same region twice. Count discarded proposals and layer changes. Compare the accepted constraints against a fit using the same fibers and winding predictions with all other settings fixed. Keep the evaluation surfaces out of the fit. A useful gain means more checked length per minute with no increase in wrong-sheet joins, or better agreement on excluded regions at fixed cost.

## Which measured points reach past a short trace?

The default selection on a short trace looks for at least four consecutive observations at the nominal 32-voxel spacing. The last must be at least 32 voxels beyond the original track's [calibrated length](raw_track.md). We choose the group with the most points and use the earliest group to break ties. If none qualify, the viewer starts with the first available group. This selection is separate from export eligibility.

On the new 24-depth sample, 125 short starts passed the ribbon filter. Of these, **102** had a qualifying group. All observed points in the chosen group agreed with the original reference arc in **85 of 102** cases. Requiring every predicted step from the seed through that group's end to agree as well reduced the count to **69 of 102**. This uses the six-voxel distance and 32-voxel progress tolerances. A group may start after the old track has already ended. Only 34 chosen groups straddled the old endpoint in calibrated path distance, and 29 of these had all observed points in tolerance.

We designed this diagnostic after seeing the path results. The group test is shorter and less demanding than the full strict landing test. [Counts](../results/group_holdout.json) are exploratory. The original track may curve differently, so distance beyond its end does not prove a physical connection.

### Recreate four real overlays locally

Use the pilot meshes and the [24 fresh slabs](ribbon.md). This command produces a private HTML file and aggregate JSON. The overlays are selected examples. They illustrate a strict success on a short track, a filter pass that failed the arc test, a rejected error and an original path that beat ribbon. Within each category the script takes the first qualifying seed in sorted patch and line order at the earliest available unused depth, reusing a depth only when necessary.

```bash
python -m scrolljoin.ribbon_examples paris-holdout --patches paris-pilot/0000_* --counts local-groups.json -o local-overlay.html
```

Hide the green reference to inspect the two predictions. Restore it to see the disagreement. The overlay file is for comparison only. It does not offer export.
