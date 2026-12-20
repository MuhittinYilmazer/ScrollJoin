"""Deterministic centered patches and independent CT crops from an ATLAS shard."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def select(shard, scroll, n=12, side=55):
    assert side % 2
    parquet = pq.ParquetFile(shard)
    meta = parquet.read(
        columns=["id", "scroll", "scan", "3DINK_PRIZE_ALLOWED"]
    ).to_pylist()
    idxs = {
        i
        for i, m in enumerate(meta)
        if m["scroll"] == scroll and m["3DINK_PRIZE_ALLOWED"]
    }
    options = []
    start = 0
    for batch in parquet.iter_batches(columns=["x", "y", "z"], batch_size=8):
        for i in sorted(idxs.intersection(range(start, start + len(batch)))):
            raw = [batch[j][i - start].values for j in range(3)]
            r, c = len(raw[0]) // 2, len(raw[0][0].values) // 2
            k = side // 2
            if min(r, c) <= k:
                continue
            xyz = np.stack(
                [
                    np.stack(
                        [
                            a[t].values.to_numpy()[c - k : c + k + 1]
                            for t in range(r - k, r + k + 1)
                        ]
                    )
                    for a in raw
                ],
                axis=-1,
            )
            if not (xyz >= 0).all():
                continue
            boundary = np.concatenate(
                (xyz[[0, -1]].reshape(-1, 3), xyz[:, [0, -1]].reshape(-1, 3))
            )
            lo = np.floor(boundary.min(0)).astype(int) - 24
            hi = np.ceil(boundary.max(0)).astype(int) + 25
            key = hashlib.sha256(meta[i]["id"].encode()).hexdigest()[:20]
            options.append((key, lo, hi, xyz, meta[i]["scan"]))
        start += len(batch)
        if start > max(idxs):
            break
    crops = []
    for key, lo, hi, xyz, url in sorted(options):
        if any(np.all((a < hi) & (lo < b)) for _, a, b, _, _ in crops):
            continue
        crops.append((key, lo, hi, xyz, url))
        if len(crops) >= n:
            break
    return crops


def fetch(shard, scroll, out, count, side=55):
    from windcon import zarr_io

    out.mkdir(parents=True, exist_ok=True)
    items = select(shard, scroll, count, side)
    if not items:
        raise RuntimeError("No usable patch")
    print("selected", len(items), flush=True)
    url = items[0][-1].replace(
        "open-data.s3.amazonaws", "open-data.s3.us-east-1.amazonaws"
    )
    zarr_io.OPEN_DATA_MIRROR = zarr_io.S3_OPEN_DATA
    vol = zarr_io.ZarrArray(url, workers=3, cache_dir=out / "chunks")

    def one(row):
        key, lo, hi, xyz, source = row
        target = out / (key + ".npz")
        if target.exists():
            return
        assert source == items[0][-1]
        im = vol.read(tuple(zip(lo[::-1], hi[::-1])))
        assert im.shape == tuple((hi - lo)[::-1]) and im.max() > im.min()
        np.savez_compressed(target, xyz=xyz, origin=lo, ct=im)
        print(key, im.shape, flush=True)

    with ThreadPoolExecutor(3) as t:
        list(t.map(one, items))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("shard", type=Path)
    p.add_argument("scroll")
    p.add_argument("folder", type=Path)
    p.add_argument("count", type=int)
    a = p.parse_args()
    fetch(a.shard, a.scroll, a.folder, a.count)
