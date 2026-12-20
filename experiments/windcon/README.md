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

[Protocol](../../docs/arc_protocol.md) · [All seven depths](../../human_arcs.json) · [Code](compare_arcs.py)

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
