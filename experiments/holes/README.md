# Skip hole fills that cannot meet an edge limit

For researchers who reject a **whole** fill if a new horizontal or vertical edge exceeds a chosen length, the [C++ check](stretch.hpp) can save some of the cost of [Villa’s optional OBJ inpainting](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/volume-cartographer/apps/src/vc_tifxyz2obj.cpp). On a 23-file workload at 1.5 grid steps, the single-thread replay took **17.1 s versus 69.7 s** with the same accepted coordinates. The rule left 8,694 of 15,940 initially missing vertices empty. Use it only when that tradeoff fits the task. It cannot improve a retained vertex or prove sheet identity.

**Scope.** The unmodified exporter has inpainting off by default. The comparison is with its Ceres kernel followed by the same user-imposed rejection rule. We measured no saving for default OBJ export, VC3D's separate tracer, human correction, GPU fitting or ink detection. A remaining hole may still prevent flattening.

## How it works

Take a horizontal run with k missing vertices between fixed endpoints A and B. A filled run has k+1 edges. If every edge has length at most L, the triangle inequality requires

$$\|A-B\|_2 \le (k+1)L.$$

Check vertical runs as well. One violation rules out every completion satisfying that cap while preserving the boundary and grid connectivity. The checked runs share no edges, so their violation count is also a lower bound on the number of oversized edges. The test rounds conservatively near equality. It is sufficient for rejection and incomplete for acceptance. Passing cases still go through Ceres and a final check.

[The build hook](instrument.py) inserts one early exit in a **separate** local build of the pinned source. It leaves Villa's original invalid mask intact, including in overlapping bounding boxes. The original implementation remains available as a control. Both methods keep the same eight-connected components, border padding and fixed boundary. [The trial](screen.py) compares every acceptance flag and every final coordinate, including unchanged cells. Unlike a bounding-box size threshold, the check uses both physical endpoint distance and the actual number of grid edges available.

## Try a private mesh

Linux, C++17, Eigen, Ceres and OpenCV core and imgproc development headers and libraries. Tested with Ceres 2.2 and OpenCV 4.10. Install the ScrollJoin mesh extra from the repository root. The two upstream sources stay in the ignored local upstream directory under their original terms. The shim sets OpenCV to one thread in its process.

```sh
python -m pip install '.[mesh]'
export PYTHONPATH="$PWD:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd experiments/holes
python prepare.py
sh build_native.sh
python test_holes.py
python checked_fill.py /path/to/input.tifxyz /path/to/new-output --max-pitch 1.5
```

[The command](checked_fill.py) takes a plain float32 XYZ mesh with isotropic scale, no user mask and a **new** output directory. It writes a separate candidate.tifxyz, inferred.tif (255 at newly filled vertices) and audit.json. It reloads the result and verifies its coordinates. We tested the output using ScrollJoin's reader. No VC3D import, flattening or human acceptance test was performed. Ancillary channels are not transferred. Treat all interpolated coordinates as hypotheses. Never use them as ground truth. Keep source scans, masks and derivatives private.

## Results

The [protocol](screen_protocol.md) used a second file list after a [failed attempt](recovery.md) to replace Ceres. The PHerc0814 files share a scan with development and could cover related tissue. Files measure computational workloads, not independent archaeological examples. We excluded the file named as a copy. All seven further PHerc0814 and sixteen PHerc0139 files entered the total, including fifteen without interior holes.

| Single-thread replay | Failures caught before solve | Retained vertices | Solve then check | Check first | Speed ratio | Worst ratio deleting one file |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1.5 pitch](single.json) | 40 / 40 | 7,246 | 69.72 s | 17.12 s | 4.07× | 1.67× |
| [2 pitch](single2.json) | 32 / 35 | 10,335 | 70.46 s | 33.35 s | 2.11× | 1.07× |
| [3 pitch](single3.json) | 29 / 34 | 10,339 | 71.39 s | 31.76 s | 2.25× | 1.12× |
| [1.5 pitch, 5 solver iterations](single_five.json) | 40 / 44 | 6,178 | 1.00 s | 0.54 s | 1.83× | 1.32× |

There were 104 holes. Every arm preserved the coordinates of its **own** solve-then-check control exactly. The five-iteration control is much cheaper, changes geometry and retains fewer vertices. The original cap was 1.5. The other caps and iteration limit are sensitivity checks. In the primary replay, 42.88 of 52.60 seconds saved came from one file. Seven files were slower, one by 2.09 seconds. Almost all absolute savings came from PHerc0814. On PHerc0139 only four files had holes and the total time change was negligible. The 377 forced runs certify at least 377 long edges in any complete fill. The default solution had 2,322.

[Separate PHerc0009B test](third_protocol.md) on the example in [Villa PR 1884](https://github.com/ScrollPrize/villa/pull/1884). At 1.5 pitch **one** expensive hole out of 35 was impossible. Both arms retained 3,197 of 4,880 vertices. [Wall time](single_third.json) went from 17.62 to 4.11 seconds. At 2 and 3 pitch, no holes were rejected. Attribute no benefit to the check in those runs.

The limit is a choice. In [a post hoc measurement](edge_stats.json) 167 of 23,561 existing edges within two grid steps of the holes exceeded 1.5 pitch in the 23 files. The 99th percentile there was 1.13 pitch. Even observed meshes can violate this rule. The times are totals of matched file calls on a shared AMD EPYC 9V74, including labeling, masking, solver and post-check, excluding disk I/O and library loading. We alternated order by file. Each replay processed files serially. Different cap sweeps could share the host. No confidence interval is implied by a single pair per file.

**Thread correction.** The first runs pinned OpenMP and BLAS, but OpenCV reported a pool of nine threads. We fixed this in the bridge and used the explicit single-thread replays above. Earlier figures are retained for [1.5](screen.json), [2](screen2.json), [3](screen3.json), [five iterations](five.json), [one worker](serial.json) and [PHerc0009B](third.json). Pool settings and contention changed timing. For example the first 2-pitch run lost its speed advantage after one file was removed.

## Reproduce

After building, set DATA to a private directory outside Git. The scripts reconstruct the fixed [source list](../../scrolljoin/sections.py) and [third case](third.py). These tests are separate from the [masked reconstruction study](recovery.md).

```sh
python more.py "$DATA/more"
python screen.py "$DATA/more" 1
python screen.py "$DATA/more" 1 2
python screen.py "$DATA/more" 1 3
python screen.py "$DATA/more" 1 1.5 5
python third.py "$DATA/third"
python context.py "$DATA/more" "$DATA/third"
```

The early test is an application of a standard geometric bound. Related public work covers [harmonic initialization](https://github.com/ScrollPrize/villa/pull/2464), [tracer inpainting with scan support](https://github.com/ScrollPrize/villa/pull/2790), and [avoiding bridges in decimated OBJ exports](https://github.com/ScrollPrize/villa/pull/2777). Our result is confined to skipping infeasible fixed-grid solves under an explicit policy.
