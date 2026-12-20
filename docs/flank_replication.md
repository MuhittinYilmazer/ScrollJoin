# Can a selection rule for neighboring tracks transfer again?

The first ATLAS check used PHerc0846A. Two post hoc controls on those data suggest that selecting runs accounts for most of the coverage gain. We now specify a repeat before scoring another scan.

Use all PHerc0841 rows in [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) train shard 00012 at the [same revision and settings](atlas_protocol.md). We also checked availability for PHerc0846B. The corresponding M7 file returned HTTP 404. No PHerc0846B results are planned here.

On scan 20250821151531, rank valid five-plane centers by the number of patch IDs centered within 128 voxels, higher first, ties to lower Z. Take at most ten with at least four such IDs, skipping depths less than 256 from an earlier pick. This gives 4788, 5900, 7444, 9812, 10068, 11532, 11980 and 12236. As before, intersect every patch with every selected plane it reaches, and keep the longest connected intersection of length at least 256 per patch and plane. Keep Windcon crop and auto-scoring settings. Only the depth and crop bounds enter proposal generation.

All arms include the raw central tracks. Compare the same additions used on PHerc0846A.

* Paired. Interpolate matches from both sides with the index-jump guard.
* Neighbor. Add the longest whole runs on the two neighboring planes that fit the paired length budget in each crop.
* Novel. As for Neighbor, first require at least ten samples more than four voxels from the center observations.
* Lower. Use exactly the lower donor samples that produced each selected paired run. No interpolation, reclipping or length matching after selection.

Primary comparison is Paired versus Novel on the union of covered reference length and on total scored wrong length. A win requires higher coverage and less wrong length. Compare Paired against Lower to isolate interpolation at fixed samples. Show all arms, including raw, even if few claims are scored. Do not tune on these data. Unknown provenance and repeated patches still limit inference.
