# Linking two separate XY traces

A short extension can be useful when it reaches another measured piece of papyrus. The [link finder](../scrolljoin/links.py) asks whether one of the neighboring XY planes has a single trace spanning both pieces. It starts the return walk on the **second measured trace**. A reviewer can inspect the proposed path in both directions and save the two observed intervals in one point collection.

## Try it on a local slab

Use a five-plane XY slab at the sampling used by [Flow](flow.md). Keep all real data, HTML and exports private. With the optional CT reader, the viewer can show each of the five corresponding CT slices.

```bash
python -m scrolljoin.link_review queue slab.npz --limit 512 --count 6 --ct scan.zarr/2 -o links.html
```

Omit `--ct` to inspect traces alone. Verify the depth, origin, scale and orientation against the source scan before accepting a link. See the [coordinate and data instructions](review.md). The estimator uses no CT intensities or reference meshes. By default it samples up to 512 ends reproducibly, excludes ends where any of the three Flow 0.4 gates pass and keeps one link per unordered pair of center components. The remaining links appear in ascending order of maximum return error. Add `--all-tips` to include ends already passing a Flow gate. The tip limit still applies.

1. Blue shows the two measured intervals at center Z. Follow the dashed forward walk across the entire gap. Inspect the return walk and the nearby traces for switches to a different sheet.
2. Select a depth marked **witness**. Its green trace must support both intervals and the path between them. Changing depth switches the CT, gray traces and green witness. Blue observations and both walks remain at center Z.
3. Verify both observed intervals, the entire connection and the coordinate frame on the original CT. Skip ambiguous cases. Only after verification, substitute the displayed arguments for `LINK_ARGUMENTS` below.

```bash
python -m scrolljoin.link_review export slab.npz LINK_ARGUMENTS --checked-ct -o link.json
```

The command recomputes the link and verifies a review code tied to the slab and both observed intervals. It emits one VC v1 point collection containing nine incoming and 9–16 destination samples in native XYZ. It omits all intermediate predictions, off-plane samples and winding numbers. The gap between the intervals can be large. Test in an isolated project. A passing link can still reach the wrong sheet.

## What was measured

The [protocol](link_protocol.md) describes the [additional depths](extension_protocol.md). A **residual tip** failed the Flow 0.4 reverse and support gate at each of 1,024, 512 and 256 voxels. We asked how many such tips could yield a short link. The budget control uses the same starting points and possible destinations, picks the lowest measured return error for each tip and takes the same number of tips per depth. It does not require a witness.

Both methods start with exactly the same corrected 512-voxel Flow walk. We examine five prefixes from 128 through 512 voxels. A destination must be a measured interval, with ordered samples from one row, in a different component. Rows sharing any exact center sample are joined transitively before proposing links. One neighboring row must stay within six voxels of the incoming samples and forward walk throughout. A fresh return from the measured destination chord must stay within three voxels of the reversed walk throughout. We accept the first passing prefix. A witness and Flow share machine observations, so their errors can be correlated.

**Strict** requires the full prefix to agree with the assigned reference line in both directions at four-voxel sampling, with six voxels of spatial tolerance, 32 voxels of progress tolerance and the requested landing within six voxels. Every measured destination sample, including those between the seven matched positions, must pass distance, progress and ordering checks. The final observed point must land within six voxels as well.

| New sections | All ends | Eligible | Residual | Witnessed strict / offered | Return rank | Depth wins / ties / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Paris 4, 31 depths](../results/links_paris.json) | 302,006 | 2,818 | 1,725 | **77 / 90** | 72 / 90 | 8 / 20 / 3 |
| [PHerc0139, 15 depths](../results/links_139.json) | 33,516 | 2,408 | 1,219 | **77 / 92** | 75 / 92 | 6 / 4 / 5 |
| [PHerc0814, 8 depths](../results/links_814.json) | 38,756 | 26 | 17 | 1 / 1 | 1 / 1 | 0 / 8 / 0 |

The primary Paris 4 difference was **five extra strict links in 90 reviews**. Thirteen witnessed links failed. Thirteen of 31 depths had no residual slots. Omitting any one depth left a gain between three and seven. For PHerc0139 the gain of two ranged from zero to four after deleting one depth. The reference picks eligible source tips and already requires 1,024 voxels available on the mesh. The blind queue has no such filter. Its precision on arbitrary tips is unknown.

### What counts as new?

Separate components can almost touch. On Paris 4, 49 of 90 witnessed offers had five consecutive samples spanning 16 voxels with no center observation within six voxels. Of those, 46 passed. The control had 48 passes among 52 such offers. On PHerc0139 it was 42 of 48 versus 49 of 58. The endpoint distance exceeded six voxels in every witnessed offer. This distance alone says little about how close the source and destination rows come elsewhere.

On Paris 4 the five tested lengths gave 14,090 tip-length attempts. We removed 6,543 lacking a destination and 2,081 staying in the same component, leaving 5,466 possible links across all eligible tips. For PHerc0139 the corresponding counts were 12,040, 5,960, 975 and 5,105. Removing duplicate unordered component pairs within each depth by lowest return error left 69 strict of 81 residual offers on Paris 4 and 71 of 86 on PHerc0139. Controls gave 67 of 85 and 69 of 86 respectively.

### Exploratory checks after scoring

The first-passing rule often selected shorter intervals. Of the 90 Paris 4 offers, 73 ended at 128 or 192 voxels, versus 57 in the matched control. The corresponding PHerc0139 counts were 72 and 62 of 92. We therefore [matched the exact number at every horizon and depth](../results/links_post.json). A linear assignment minimized the sum of return errors with at most one slot per tip. This raised the residual control to 74 of 90 in Paris 4 and 76 of 92 in PHerc0139. The witnessed method retained a small advantage.

We also asked whether these links contributed new connections beyond all supported destination pairs from eligible 0.4 tips. For each depth we first connected **every candidate pair** at a tested horizon no longer than its tip’s passing 0.4 length. We then considered residual offers in ascending return error, skipping any pair already connected, including indirectly. This used no reference labels. Paris 4 retained 47 strict links among 54 new edges versus 46 of 55 for the exact-length control. PHerc0139 retained 36 of 49 versus **38 of 52**. The graph comparison does not show a consistent advantage. It includes unchecked edges and covers only eligible tips and five tested prefixes. It cannot tell whether another part of the existing spiral model already supplies the constraint.

### Coverage and quality tradeoffs

| Selection | Paris 4 strict / offered | PHerc0139 strict / offered |
| --- | ---: | ---: |
| Residual, first measured destination | 593 / 1,222 | 444 / 917 |
| Residual, return check only | 191 / 262 | 180 / 240 |
| Residual, witness only | 172 / 228 | 150 / 233 |
| Residual, both checks | 77 / 90 | 77 / 92 |
| All eligible, both checks | 323 / 354 | 638 / 706 |
| All eligible, matched return rank | 309 / 354 | 618 / 706 |
| All eligible, first prefix within a passing 0.4 horizon | 421 / 488 | 655 / 724 |

Removing either check increases overall hits and failures. The adaptive prefix row is an extra control using the same destination test within the longest passing 0.4 length. The original 0.4 export uses different group rules. Do not add rows. The [earlier sections](../results/links_dev.json) include the original Paris 4 pilot, repeat, 24-depth development set, 31-depth 0.4 test, and older transfer data. None count as a new test here.

These scores measure local agreement with reconstructions from correlated data. Multiple tips can refer to the same material. Results alone do not establish physical winding identity, expert time saved or better global fits.

## Reproduce

Read the [installation and data terms](../README.md) first. Use fresh, private directories. Acquisition uses the network. The [scoring code](../scrolljoin/link_check.py) outputs aggregate counts and per-depth summaries. The [exploratory test](../scrolljoin/link_lengths.py) takes the same arguments and a distinct output file.

```bash
python -m scrolljoin.sections Paris4 local-paris
python -m scrolljoin.link_check local-paris --patches local-paris/0000_* -o paris-results.json
python -m scrolljoin.link_lengths local-paris --patches local-paris/0000_* -o paris-extra.json
python -m scrolljoin.sections PHerc0139 local-139
python -m scrolljoin.link_check local-139 --native-lines -o 139-results.json
python -m scrolljoin.link_lengths local-139 --native-lines -o 139-extra.json
python -m scrolljoin.sections PHerc0814 local-814
python -m scrolljoin.link_check local-814 --native-lines -o 814-results.json
python -m scrolljoin.link_lengths local-814 --native-lines -o 814-extra.json
```

Only aggregate counts are stored here. Both commands also produce the per-depth rows locally.
