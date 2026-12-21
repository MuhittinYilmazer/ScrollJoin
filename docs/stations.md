# Distance at the original track vertices

An XY track can pass through the right voxels and still assign them uneven distances. [Villa](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting/grow_track_graph.py#L476-L516) uses the fraction of distance between anchors to interpolate a flattened coordinate U. A single correction factor cancels in that fraction. We tested whether a local correction helps, keeping every original crossing vertex fixed.

**The size of the gain depends on anchor spacing.** With two known anchors about 1,024 voxels apart, our projected distances lowered the median worst U error from 6.38 to 0.71 voxels on Paris 4. With anchors at actual crossing candidates the change was **1.18 to 0.28**. Both tests supply ideal anchor values from a mesh. Neither estimates errors in a grown surface, recovered text or winding assignments.

## Registered comparisons

We used the [fixed sections and questions](extension_protocol.md). The reference requests a position and direction. [Measured starts](seed_stability.md) with 1,024 voxels of forward travel by the [eight-edge rule](raw_track.md) enter the endpoint comparison. No new paths are generated. For interpolation we also require the observed track to follow the reference. We project each vertex onto the adjacent unit chords of its nearest sample in the same mesh. Stop before a distance above six or a jump in mesh distance outside [−1, 6]. The surviving vertex closest in mesh distance to the target must land within six voxels of it.

Assign the first and last vertices their projected mesh distances as U. For each window take the largest absolute interpolation error at an interior vertex, then the median across windows. The registered comparison is raw edge sums versus a centered 29-edge chord correction. The projected method is a registered secondary check.

| Sample | Long starts / requests | Windows | Raw | Sliding 29 | Sliding better / worse | Guide alone | Projected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Paris 4](../results/stations_paris.json) | 220 / 1,018 | 136 | 6.383 | 1.461 | 134 / 2 | 1.840 | 0.713 |
| [PHerc0139](../results/stations_139.json) | 668 / 1,699 | 377 | 7.679 | 1.111 | 375 / 2 | 1.413 | 0.639 |
| [PHerc0814, exploratory](../results/stations_814.json) | 4 / 25 | 2 | 5.631 | 1.411 | 2 / 0 | 1.934 | 1.244 |

Sliding 29 had a lower median than raw at all 21 contributing Paris depths and all 15 PHerc0139 depths. The windows use 108 and 211 distinct machine tracks respectively. Depths share surfaces and several windows can belong to one track. The outcome measures agreement with that reconstruction, including its own smoothing and registration errors.

**Separate endpoint test.** Starting with the same long tracks, ask where 1,024 voxels land without giving a terminal anchor. Cells show median endpoint distance in voxels and the number passing the [strict branch, return coverage and endpoint check](protocol.md). The registered statistic is the difference of the two medians for 0.4 smoothing minus sliding 29.

| Sample | Raw | Eight-edge | Sliding 29 | Savitzky–Golay, 55 | 0.4 smoothing | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paris 4 | 61.24 / 0 | 4.76 / 116 | 2.74 / 147 | 2.52 / 176 | 2.61 / 186 | −0.128 |
| PHerc0139 | 58.12 / 0 | 2.82 / 386 | 3.05 / 373 | 3.09 / 394 | 2.99 / 401 | −0.057 |
| PHerc0814 | 50.69 / 0 | 1.94 / 2 | 4.13 / 3 | 4.29 / 3 | 4.54 / 3 | +0.406 |

On PHerc0139, 0.4 smoothing improved individual endpoint error on only 279 of 668 starts versus sliding 29. Smoothing positions alone at the old eight-edge distances scored 406 strict matches. On Paris 4 that control scored 135. The quadratic Savitzky–Golay control used the same four-voxel grid, odd reflection and up to 64 extra voxels as 0.4, then remeasured distance. An insufficient length falls back to eight-edge sampling. The reports include signed displacement, a constant 1.003 multiplier, distance-only correction and the 512/1,024/2,048 comparison restricted to [matched](../scrolljoin/lengths.py) starts with enough observed travel.

## How far apart are crossings?

The two-anchor comparison is a stress test. [Villa's default graph](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting/grow_track_graph.py#L1540-L1577) caps ordinary non-gauge spans at 200 voxels. We subsequently read the official crossing sidecars for the same XY centers, checked source IDs and verified every selected stored position against raw cumulative distance. We counted gaps between distinct vertex indices with an opposite-family crossing.

| Center traces | Gaps | Median | Above 32 | At least 128 |
| --- | ---: | ---: | ---: | ---: |
| [Paris 4](../results/crossings_paris.json) | 849,300 | 18.49 | 21.43% | 0.44% |
| [PHerc0139](../results/crossings_139.json) | 393,244 | 18.49 | 10.43% | 0.09% |

For this exploratory test give each crossing candidate its ideal reference U, exclude both unbracketed tails and score only non-anchor vertices. The graph can filter these candidates. We did not run that selection. There were 5,724 candidate intervals across the 136 Paris windows and 20,239 across the 377 PHerc0139 windows.

| Median worst error | Raw | Sliding 29 | Project on anchor chord | Project on 8-edge chords | Projected | Projected vs raw, better / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paris 4 | 1.185 | 0.979 | 0.385 | 0.373 | 0.282 | 134 / 2 |
| PHerc0139 | 0.711 | 0.678 | 0.329 | 0.348 | 0.292 | 364 / 13 |

Direct projection onto the line between consecutive anchors came close. Projected distances beat it on 105 Paris windows and lost on 31, with 260 wins and 117 losses on PHerc0139. Using the complete original track to estimate distances before taking the directed window gave 0.282 and 0.295. At artificial 16-voxel spacing sliding 29 slightly increased the worst median error on both scans. Reports include spacings from 8 to 128.

## Try the correction

[vertex_stations](../scrolljoin/stations.py) needs NumPy and SciPy. It returns one strictly increasing distance per original vertex. A Gaussian guide Q uses sigma eight samples and 32 samples of odd reflection. For each vertex P, add the component of P−Q along the guide's unit tangent to the cumulative distance at Q. Replace nonpositive increments with the original edge length. Sliding 29 instead scales each edge by the chord-to-length ratio in its centered window with 14 samples of odd reflection. Sharp physical bends can be shortened. Both defaults were tested on two-voxel XY grids.

This isolated Villa example assumes a single horizontal track and at least two known anchors in increasing vertex order. Each tuple supplies a local index and its U and V coordinates.

```python
from grow_track_graph import TrackUV
from scrolljoin.stations import vertex_stations

def interpolate_track(points_zyx, anchors):
    s = vertex_stations(points_zyx)
    uv = TrackUV(0, [(s[i], u, v) for i, u, v in anchors])
    return [uv.uv_at(x) for x in s[anchors[0][0]:anchors[-1][0]+1]]
```

A full integration must keep cached crossing positions, track lengths and all vertex distances consistent. [Stored crossing positions](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/spiral-fitting/grow_track_graph.py#L239-L257) take precedence over a fresh distance lookup. The experiment leaves the original files untouched.

[Digital length estimation](https://doi.org/10.1109/TPAMI.2004.1262194), [filtering and remeasuring curves](https://doi.org/10.1016/0165-1684(79)90020-3) and [tangent-based parameter correction](https://www.cin.ufpe.br/~mdlm/files/Farin-5a_edicao.pdf#page=172) have long precedents. Our contribution is the track-specific implementation and test against existing Vesuvius inputs. The reports include a [corner-count control](https://www.cs.auckland.ac.nz/~rklette/Books/MK2004/pdf-LectureNotes/19slides.pdf#page=4).

## Reproduce

Follow the [data terms](https://dl.ash2txt.org/LICENSE.txt) and [installation](../ARCHIVE.md#try-it-locally). Use fresh private directories. For direct parity checks, put the [pinned Villa checkout](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db) on the path as below. We called its actual `PackedTracks.cumulative_length` and `TrackUV.uv_at`. The largest absolute difference from the local U calculation was below 2.3 × 10⁻¹³ voxels. Omit `--villa` to use the local formula alone.

```bash
export PYTHONPATH=/path/to/villa/spiral-fitting
python -m scrolljoin.sections Paris4 private-paris
python -m scrolljoin.station_check private-paris --patches private-paris/0000_* --villa -o local-paris.json
python -m scrolljoin.crossing_index Paris4 private-paris private-crossings
python -m scrolljoin.crossing_check private-paris private-crossings --patches private-paris/0000_* --villa > local-crossings.json
python -m scrolljoin.sections PHerc0139 private-139
python -m scrolljoin.station_check private-139 --native-lines --villa -o local-139.json
python -m scrolljoin.crossing_index PHerc0139 private-139 private-crossings-139
python -m scrolljoin.crossing_check private-139 private-crossings-139 --native-lines --villa > local-crossings-139.json
python -m scrolljoin.sections PHerc0814 private-814
python -m scrolljoin.station_check private-814 --native-lines --villa -o local-814.json
```
