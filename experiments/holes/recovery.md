# Can a fast interpolator replace the exporter’s solver?

**No general replacement.** The ordinary biharmonic equation can predict concealed coordinates very well on some continuous meshes. It increased extreme edge counts in seven of eight real files. We therefore kept the default Ceres geometry in [the early rejection tool](README.md).

## Two grid spacings, two answers

In [the pilot](pilot.md), a CT refinement sampled normal profiles and integrated local slope estimates with a sparse gradient constraint. On 12 PHerc0846A development crops it slightly improved median 3D RMSE from 0.844 to 0.829 voxels but lost median CT intensity error, 7.98 to 8.08, and won only five paired RMSE comparisons. We dropped it.

We fixed [this test](decision.md) before scoring either of two other scans. We concealed the central 33×33 of a 55×55 mesh. The same known rim went to every method. All coordinates inside the hole were erased. A harmonic solve sets the discrete Laplacian to zero in the hole. The biharmonic solve minimizes the sum of squared Laplacians, also including residuals centered on the known rim. It uses all three XYZ channels with common coefficients. These are established interpolation techniques. The contribution here is the comparison with Villa and a test of their failure modes.

| Scan | Villa | Villa, 5 iterations | Harmonic | Biharmonic | Wins over Villa | CT error, Villa → biharmonic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [PHerc0841](PHerc0841.json) | 1.360 | 1.536 | 1.516 | **0.862** | 19/20 | 17.27 → 11.54 |
| [PHerc0846B](PHerc0846B.json) | 1.158 | 1.122 | 1.123 | **0.851** | 16/20 | 10.48 → 8.32 |

The first four columns of numbers are medians of per-crop XYZ RMSE, in voxels. CT error is median crop mean absolute intensity difference on the original uint8 scans at corresponding UVs and offsets −2, 0, +2 along each surface's own normal. It measures how well the original sampling is reproduced. It cannot tell whether the traced surface is correct. We used hash-ordered, nonintersecting crop boxes per scan in [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f), shard 12, restricted by the allowed flag. The grid pitch was about two voxels. Some PHerc0841 patches may have appeared in prior tracing work.

Both groups passed the planned criteria. Cases with any error above six voxels went from 6 to 2 and from 0 to 0. No normal reversals occurred. The biharmonic median of per-crop 95th percentile errors was 1.69 and 1.82 versus 2.90 and 2.52 voxels. However, grid uniformity deteriorated. The typical maximum pitch deviation rose from 1.7% to 5.4% and from 1.5% to 4.2%. Median process time for the SciPy solve was 8.3 and 5.8 ms versus 34.84 and 38.63 seconds for Ceres with its default ceiling of 2,000 iterations. Capping Ceres at five took 136 and 83 ms and changed the answers. Times exclude I/O. The early runs used one OpenMP and BLAS thread and the OpenCV default pool. The timing ratio depends strongly on problem size, iterations and solver objective.

## Coarser files and irregular masks

[Field protocol](field_protocol.md) • [Size census](shapes.json). The earlier eight PHerc0814 files contained 248 internal holes. We took the lower-quartile, median and largest shape by area per file. In each of two scans we placed all 24 on intact meshes at **20-voxel pitch**. We rejected overlapping 3D boxes within each scan and concealed the entire shape before any prediction. These are paired workloads on related geometry.

| Target | Villa | Harmonic | Biharmonic | Wins over Villa | Any error above one pitch, Villa → biharmonic | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [PHerc0139](PHerc0139.json) | 3.089 | 4.587 | 2.103 | 20/24 | 7 → 3 | Pass |
| [PHerc0814](PHerc0814.json) | 3.863 | 7.130 | 2.744 | 14/24 | 2 → 4 | Fail |

On PHerc0814, the median improved and the large-error count doubled. We required at least 15 wins and no increase in that count. Different masks, scan sources and sampling pitches changed together. No single cause is identified.

[Real missing cells](natural.json) have no hidden labels. The native [Eigen implementation](biharmonic.hpp) reproduced SciPy's coordinates on all 40 square tests. It filled the same cells as Villa in the eight source files, but 5,890 of 89,094 grid edges touching fills were outside half to 1.5 times nominal spacing, versus 5,157 with Villa. This alone fails the gate. The auxiliary area check used a fixed top-left to bottom-right diagonal and is not an OBJ topology check. Even the original solver stretched some edges substantially, which led to the [fixed-boundary experiment](screen_protocol.md).

## Replay

Build the bridge as in [README.md](README.md). Use the [Windcon dependencies](../windcon/README.md) with the pinned checkout on PYTHONPATH and PyArrow. Set SHARD to the ATLAS file data/train-00012-of-00018.parquet (SHA256 e3bcf7f5e59c148657ab4b38a0ee3ab47b15e23007241ce732707a4f8f61a431). Keep DATA outside the repository. The serial commands can take many minutes.

```sh
python select_patch.py "$SHARD" PHerc0846A "$DATA/dev" 12
python probe.py "$DATA/dev"
for scan in PHerc0841 PHerc0846B
do
    python select_patch.py "$SHARD" "$scan" "$DATA/$scan" 20
    python cache_native.py "$DATA/$scan" "$DATA/ref-$scan" 0 1
    python score.py "$DATA/$scan" "$DATA/ref-$scan"
done
python shapes.py "$DATA/real"
python volumes.py "$DATA/real"
python time_real.py "$DATA/real" "$DATA/native" 0 1 2 3 4 5 6 7
python natural.py "$DATA/PHerc0841" "$DATA/PHerc0846B" "$DATA/real" "$DATA/native"
python transplant.py "$DATA/real" PHerc0139 3
python transplant.py "$DATA/real" PHerc0814 3
```
