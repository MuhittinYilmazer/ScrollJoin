# Adding paired traces to Windcon

We ran [Pray Apostel's Windcon](https://github.com/praysimanjuntak/windcon/tree/5c100102911d57968d034a42e44c53e40483d9b6) from source and reproduced the published **97.6% precision and 38.8% coverage**. The following results use its scoring primitives and the same 28 public human arcs over five depths in Paris 4. The center plane alone already covers 67.4% of their combined length of 22,761 pixels.

| Paths | Coverage | Precision | Wrong px | Traced px | Claims |
| --- | ---: | ---: | ---: | ---: | ---: |
| Windcon CT only | 38.77% | 97.55% | 225.0 | 276,124 | 109 |
| Raw center | 67.39% | 98.13% | 313.3 | 770,872 | 44 |
| All five planes | 97.10% | 69.21% | 32,281.7 | 4,003,630 | 231 |
| Raw + Flow | 78.34% | 94.41% | 1,388.2 | 1,062,730 | 79 |
| Raw + Windcon | 78.46% | 97.92% | 538.3 | 1,046,996 | 153 |
| Raw + paired flanks | 72.09% | 98.27% | 313.3 | 877,247 | 55 |
| Raw + Windcon + paired flanks | 81.50% | 98.03% | 538.3 | 1,153,371 | 164 |
| Raw + length-limited Windcon | 72.53% | 97.70% | 484.3 | 875,318 | 79 |
| Raw + length-limited neighbors | 74.94% | 93.76% | 1,474.6 | 877,079 | 52 |

[Protocol](../../docs/arc_protocol.md) · [All seven depths](../../results/human_arcs.json) · [Code](compare_arcs.py)

**Post hoc concentration check.** In [the replication](../../results/human_arcs.json) 459 of the 692 extra union pixels from adding paired flanks to Raw + Windcon came from depth 14068. Omitting it leaves +1.32 percentage points. Only about 1.28% of the 106,375 extra traced pixels scored correct or wrong. Zero added scored wrong pixels does not establish safety on the rest. Paired flanks interpolate to the rounded annotation depth. At some depths the raw center comes from another plane. At 14068 these integer depths coincide, so that offset alone cannot account for the gain.

The first six rows were specified in advance. Windcon uses a five-slice CT mean at rounded Z. The machine tracks come from earlier upstream inference and are eight voxels apart. Input and compute budgets differ. All methods see the crop bounds. Only the scorer sees the human curve. These public annotations were previously inspected for another task.

[Interpolate](../../scrolljoin/flanks.py) where the immediate neighbors of the center agree on a contiguous track. Check distance, orientation and a nearest-neighbor round trip. Skip runs already explained by center observations.

* Paired flanks gained 4.70 coverage points over raw tracks. Three depths improved, two tied. Using all neighboring tracks raises coverage at a severe cost in wrong length.
* Adding flanks after Windcon gained another 3.04 points without increasing scored wrong length. This exploratory comparison submitted about 10% more total path length. The extra coverage on 22 development arcs was 0.79 points.
* We tried adding the longest whole Windcon paths fitting inside each crop's additional flank length, or using adjacent plane paths. The matched Windcon control covers slightly more than paired flanks. Flanks have less wrong length.

Length precision scores traces that align with a reference for five consecutive samples within three pixels. The scorer stops at its extent. Three successive misses beyond six pixels mark a departure. Coverage merges correct intervals. Precision counts even repeated correct paths. Seventeen of the 28 arcs share one plane. Most proposed length is unannotated. Zero additional scored wrong length cannot establish zero false links.

### Reproduce

Install ScrollJoin and use a local MIT-licensed Windcon checkout at the revision linked above. Its full package declares Python ≥3.14. We loaded the unmodified modules on Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. The script reads S3 directly. Allow a few GB for the CT cache. Keep inputs private.

```bash
export PYTHONPATH="/path/to/windcon/src:$PYTHONPATH"
python -m pip install numcodecs==0.17.1
python - <<'PY'
from pathlib import Path
from scrolljoin.paris import BASE, fetch
from scrolljoin.source import Reader

folder = Path('local-arcs')
fetch(folder, [7892, 10340, 10604, 12420, 12996, 13500, 14068], meshes=False)
with (folder/'same_windings.json').open('xb') as f:
    f.write(Reader(10).read(BASE, 'same_windings.json'))
PY
python experiments/windcon/compare_arcs.py local-arcs/same_windings.json local-arcs local-arcs.json
```

For [spiral fitting](../spiral/README.md), use the separate controls.py. It chooses boxes from a deterministic sample of machine points. Reusing the benchmark boxes in a fit would leak evaluation locations.

A post hoc check also broke a run whenever its match advanced or reversed by more than three indices on the same donor trace. The extra guard leaves the replication scores unchanged. It is enabled by default in Flanks.paired. It cannot rule out a switch to another sheet.

## Transfer to PHerc0846A

[Protocol](../../docs/atlas_protocol.md) · [Results by depth](atlas.json) · [Scorer](atlas.py) · [Additional controls](ablation.json)

We used [Samir Lerognon's ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f), train shard 00012, with the matching 9.362 µm M7 grid on scan 20250728152254. The 80 largest patches supplied a feasibility screen. We fixed 15 depths at least 48 voxels apart before scoring. Four fell outside available M7 coverage (2692, 3444, 3516, 3692). On the other 11 we intersected all 581 PHerc0846A entries, keeping the longest connected intersection of at least 256 voxels per patch and depth. The result was 545 curves from 340 patch IDs.

| Input | Coverage | Precision | Added coverage px | Added wrong px | Added path px |
| --- | ---: | ---: | ---: | ---: | ---: |
| M7 center | 55.45% | 74.28% | 0 | 0 | 0 |
| + length-limited neighbors | 56.12% | 73.79% | 1,526 | 3,343 | 177,857 |
| + paired flanks | **56.86%** | 74.55% | **3,217** | **627** | 181,928 |
| + lower donor only, same selection | 56.90% | 74.58% | 3,299 | 688 | 188,185 |
| + neighbors with novelty check | 56.50% | 73.57% | 2,392 | 4,164 | 175,630 |

Each row adds to the same center tracks. Baseline wrong length was 45,588 px. Added coverage is the change in interval union over 228,461 reference pixels. Repeated correct paths contribute to precision, but covered intervals count once per curve. Only the first three rows were fixed in advance. The paired arm beat the length-limited neighbor control on coverage at 10 of 11 depths and reduced wrong length at eight. Both aggregate differences kept their sign after omitting any one depth. **On the 11 feasibility examples alone** the paired arm raised coverage from 62.94% to 63.89% and lowered precision from 77.27% to 76.61%.

### What part of the method matters?

We ran two [exploratory controls](ablation.py). First we kept exactly the selected lower-plane observations and discarded the interpolation. On Paris 4 coverage was 71.67% with 353 wrong pixels versus 72.09% with 313. On PHerc0846A coverage rose slightly with the single donor. Selecting a run by agreement across planes seems more useful here than calculating a precise intermediate position.

Second, we added the same novelty condition to the longest-first neighbor rule. A run needs at least ten points farther than four voxels from center observations. As before, take only whole runs fitting the additional length available per crop. This comparator covered **more** in Paris 4 (74.94%, 1,475 wrong pixels) but had more wrong length on both scans. The cap can leave unused space. The matched-sample control has no cap after substituting coordinates.

The ATLAS scores concern **intersections of reconstructed surfaces**, with crops selected using their footprints. The upstream lineage of the surfaces and M7 training may overlap. Curves from one volume are correlated. These results cannot establish independent physical identity, blind precision or a reliable winding label.

## Fixed repeat on PHerc0841

[Protocol committed before scores](https://github.com/MuhittinYilmazer/ScrollJoin/commit/1b68f1f9d2252d11bc6d04ab2e1f3fe870e430ba) · [Results by depth](repeat.json) · [Code](repeat.py)

On a second scan from the same ATLAS shard, 72 patch IDs supplied 80 intersections over eight depths. The reference curves total 34,457 px. The center alone produced 11,560 wrong pixels. The comparison fixed in advance required both more coverage and less wrong length than the neighbor rule with the novelty check.

| Input | Coverage | Precision | Added coverage px | Added wrong px | Added path px |
| --- | ---: | ---: | ---: | ---: | ---: |
| M7 center | 65.16% | 66.78% | 0 | 0 | 0 |
| + length-limited neighbors | 65.54% | 66.82% | 129 | 954 | 43,594 |
| + neighbors with novelty check | 65.52% | 66.36% | 121 | 284 | 43,400 |
| + paired flanks | **67.27%** | 67.77% | **724** | **78** | 44,495 |
| + lower donor only, same selection | 67.34% | 67.82% | 749 | 128 | 46,245 |

The primary comparison passed. Paired flanks covered 604 more reference pixels, with 206 fewer scored wrong pixels, at 2.5% more additional path length. Four depths gained coverage and four tied. Omitting any one depth retained at least 222 extra pixels after rounding. **All of the wrong-length difference came from depth 11980.** Omitting that depth leaves a tie on errors. The result again favors the selection rule. Interpolation itself lost 25 pixels of coverage and saved 50 wrong pixels relative to using selected lower samples directly. PHerc0846B had no matching M7 file at the tested path.

### Reproduce both transfer tests

Use the Windcon environment above and the pinned ATLAS parquet file. The fetch commands need new private folders. Drop `--fetch` to reuse the slabs.

```bash
python -m pip install pyarrow==26.0.1
SHARD=/path/to/ATLAS15k-train-00012.parquet
python experiments/windcon/atlas.py "$SHARD" local-atlas --fetch > local-atlas.json
python experiments/windcon/ablation.py local-arcs "$SHARD" local-atlas > local-ablation.json
python experiments/windcon/repeat.py "$SHARD" local-repeat --fetch > local-repeat.json
```

Try the paired overlay in the [reviewer](../../docs/review.md) with `--flanks`. It uses the area around each proposed path. The benchmark used annotation boxes, so the visible runs can differ. The overlay never supplies coordinates to the export.

## See the same region side by side

After the two ATLAS commands above, generate a [local comparison](gallery.py) with actual CT from both scans. Run from the repository root with the same Windcon environment and Pillow. The script retrieves four small regions from the public S3 volumes and uses the local geometry. Keep the result private.

```bash
python experiments/windcon/gallery.py "$SHARD" local-atlas local-repeat local-comparison.html
```

Open the resulting HTML. Compare the novelty-filtered neighbors and the paired alternative on the same reference. Use the slider to move both panels together. White dashes show the ATLAS intersection, blue shows center tracks and red marks scored errors. Only paths that claimed the reference appear. The totals stay fixed when hiding layers.

The two examples per scroll maximize added coverage and added wrong length over the raw center, respectively. Selection uses the scores and intentionally shows extremes. On PHerc0841 the largest gain covers 218 previously unclaimed pixels. The worst case adds 78 wrong pixels and only 36 new covered pixels. On PHerc0846A even the largest gain over raw covers **less** than the novelty control. See the tables for performance across all eligible crops.
