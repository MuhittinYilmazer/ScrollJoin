# Original protocol for 0.1

Run the benchmark with `--legacy` to reproduce this historical comparison. See [0.2 and Paris 4](paris.md) for the new controls and a stricter accounting of all links touching labeled tips.

![Original outer-plane comparison on eight scrolls](support.svg)

## Question and scope

A broken line on a predicted papyrus surface can end beside several plausible continuations. The tool prioritizes pairs for [same-winding review](https://scrollprize.org/open_problems/winding_annotations). It makes no changes to input tracks, assigns no winding numbers and does no ink detection. We have no human labels of physical connectivity at the natural breaks.

## Input and selection

The reader uses the packed family-0 XY tracks in the M7 L0 files with threshold 0.2. It checks offsets and constant Z, keeps tracks with at least eight samples, and selects three center planes by flooring 0.31, 0.51 and 0.71 times the last index in the sorted list of available Z values. Each group has five consecutive planes. The measured sets have eight voxels between planes. The input is stored as ZYX and the export uses XYZ. For a different track release, verify those assumptions before use.

1. Use only the middle plane to generate candidates. Require at least 20 samples, endpoints at least eight voxels apart on their own trace and locally smooth ends. Fit outward directions over roughly 14 voxels of arc. Reject large jumps and severe local turns.
2. Pair different traces separated by 6–60 voxels. Orient tangent vectors v and w from the first end toward the second. With unit chord u, require both tangent projections on u to be at least 0.75, their dot product at least 0.45 and drift ‖u − (v+w)/2‖ at most 0.35.
3. Draw a cubic Hermite curve with tangent length equal to the gap d. Veto proposals with an observed central point within two voxels of a sampled interior position. The geometry cost is d × (0.10 + drift) + 4 × (1 − v·w). Each end must choose the other. A second candidate, when present, must cost more than 1.2 times the minimum plus 0.5.
4. Look one plane in each direction. Each witness must be a single trace that reaches both observed anchors roughly ten voxels inside the fragments and the curve samples spaced at roughly three voxels. For each trace choose its nearest sample at each query position within a radius of six. Require monotone sample order in either direction, a maximum inter-sample jump of three and an arc length ratio in [0.70, 1.35]. The strict queue needs two witnesses. A single nearby trace can still be on the wrong sheet.
5. Only after selection, test the same criterion at the two outer planes with radius ten. The main endpoint is support on both outer planes. The secondary count, outer_one, means support on at least one. In each center plane set K to the strict queue size. Take the K lowest costs and K shortest gaps from the same eligible set. Candidate lists can overlap. The comparison asks how to allocate a fixed review budget.

There were 605,732 trace records with 34,955,632 sample points on 120 sections. Center sections account for 24 of the 120. Near and outer predictions are correlated. A dense region may contain several possible witnesses. The witness check allows offsets and tests monotonicity at discrete positions. A missing witness can reflect damage, incomplete extraction, slope or the tolerance itself. A match on every section can still cross layers. The measured counts do not establish superiority to fiber tracing or the winding inference model.

## Replication

The initial batch used PHerc0139, PHerc0211, PHerc0814 and PHerc0826. We kept the same code and recorded the primary comparison before running PHerc0175A, PHerc0483B, PHerc0490A and PHerc0813. These four were separate for this workflow. Earlier, different gap experiments had used the scrolls. This is a descriptive replication with no independent human adjudication.

The original replication hit a 1,200 MiB read budget after 11 groups. We ran the remaining PHerc0490A group at 0.71 separately with the same scoring code and summed disjoint counts. The README allows 1,500 MiB to run all twelve together. The first set used Python 3.12, NumPy 2.3.5 and SciPy 1.17.0 locally. Replication ran on Kaggle CPU. No model was trained. The score files are [summary.json](../results/summary.json) and [followup.json](../results/followup.json).

## Positive controls and missing partners

We hid strips across each center section, separately for X and Y, repeating every 448 voxels. The strip width is 18 or 36 voxels. Samples lie on a two-voxel grid, so the gap between observed tips can exceed the width. A positive pair is a specific continuous source-trace run that disappeared between opposite edges of one strip. The method only sees the surviving fragments and the two adjacent sections. Held-out labels are used for scoring. Other sections stay intact.

| Width | Rule | Known pairs | Scorable proposals | Exact | Wrong | Unscored |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 18 | Geometry | 34,311 | 22,346 | 22,281 | 65 | 746 |
| 18 | At least one | 34,311 | 19,785 | 19,782 | 3 | 156 |
| 18 | Both | 34,311 | 15,766 | 15,766 | 0 | 17 |
| 36 | Geometry | 29,743 | 17,515 | 16,588 | 927 | 864 |
| 36 | At least one | 29,743 | 14,521 | 14,512 | 9 | 101 |
| 36 | Both | 29,743 | 11,438 | 11,438 | 0 | 8 |

A scorable proposal joins labeled tips on opposite sides of the same strip. The specific hidden interval must match to count as exact. Unscored proposals touch at least one labeled tip but fail that pairing definition. Links involving only unlabeled tips are out of scope. The denominator includes known pairs that are too short, oblique, distant or ambiguous for the method to propose. These artificial crossings are easier to label than real breaks. Repeated measurements share traces.

In a second run each labeled crossing has a 30% chance to lose the high-side fragment. A discarded piece can participate in multiple crossings. We count remaining labeled tips whose original partner disappeared and how often a proposal still used one. Seed = center Z + axis index + 17, with Y set to 0 and X to 1.

| Width | Orphan tips | Geometry used | At least one used | Both used |
| ---: | ---: | ---: | ---: | ---: |
| 18 | 10,972 | 589 | 125 | 14 |
| 36 | 9,544 | 865 | 54 | 7 |

The 21 orphan tips used by the strict method show a specific failure mode. Reviewers should inspect competing sheets in the original volume, including the gaps with strong projected support.

## Integration boundary

In 0.2 the UUID uses the volume, Z and the unordered pair of endpoint positions. The viewer writes the [VC point-collection v1 structure](https://github.com/ScrollPrize/villa/blob/main/vc_object_store/src/formats/PointCollectionInput.cpp) with one collection per kept pair, unique point IDs within the document, a deterministic collection UUID and two observed XYZ positions. The interpolated curve is excluded. Names carry the volume, central depth, packed row indices and endpoint sides. The JSON carries no winding attributes. Only positive uniform scale with a common origin is supported. The viewer displays sparse tracks, so original CT and frame verification are separate steps. The exporter has structural tests. A full ingest and downstream fit have yet to be evaluated.

A useful next experiment is a blinded comparison against current annotation practice. Shuffle lists, mask the generating method, log seconds per confirmed pair, inspect sheet jumps in CT and compare fit residuals on independent annotations before passing any pairs to a production fitter.
