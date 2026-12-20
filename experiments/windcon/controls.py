"""Windcon inputs for the short spiral experiment, selected without any human arcs."""
import argparse
from pathlib import Path

import numpy as np
from windcon import evaluate as ev, zarr_io

from scrolljoin.ribbon import _read

VOLUME = (zarr_io.S3_OPEN_DATA + '/PHercParis4/volumes/'
          '20260411134726-2.400um-0.2m-78keV-masked.zarr/2')


def volume():
    # Use the original public S3 bucket. A CDN miss would be read as a zero chunk.
    zarr_io.OPEN_DATA_MIRROR = zarr_io.S3_OPEN_DATA
    return zarr_io.ZarrArray(VOLUME, workers=4)


def sample(vol, slab):
    z, rows, _ = slab[2]
    yx = np.concatenate(rows)
    candidates = []
    for yi, xi in yx[np.arange(1, 8, 2)*len(yx)//8]:
        x, y = int(xi//128)*128, int(yi//128)*128
        img = ev.read_crop(vol, z, x-128, x+256, y-128, y+256, 2)
        field = ev.SliceField(img, ev.TraceParams())
        for path in ev.trace_region(field, min_length=96):
            p = path.xy + [x-128, y-128]
            s = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
            r = np.arange(0, min(s[-1]+1.e-6, 1023), 32)
            pts = np.column_stack([np.full(len(r), z), np.interp(r, s, p[:, 1]),
                                   np.interp(r, s, p[:, 0])])
            candidates.append((s[-1], pts))
    keep = [p for _, p in sorted(candidates, key=lambda t: -t[0])][:32]
    if not keep:
        raise RuntimeError(f'No usable Windcon strips at {z}')
    return dict(lengths=np.asarray(list(map(len, keep))), points=np.concatenate(keep))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slabs', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    vol = volume()
    for z in (10340, 10604):
        with (args.out/f'altctrl-{z}.npz').open('xb') as f:
            np.savez(f, **sample(vol, _read(args.slabs/f'Paris4-{z}.npz')))
