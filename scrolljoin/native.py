"""Recreate the non-Paris transfer samples from the published segment catalog."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .patches import intersect, load_patch
from .source import Reader, VOLUMES, iter_slabs, location


ROOT = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
# The first eight matching directories per scan, or every match if fewer.
# Keep the observed identifiers and centers fixed if the upstream listing grows.
SEGMENTS = {
    'PHerc0139': (
        ('20250108000000-w025_2025010863', '-t2'),
        ('20250108000000-w025_2025010863', ''),
        ('20250108000001-w026_2025010854', '-t2'),
        ('20250108000001-w026_2025010854', ''),
        ('20250108000002-w027_2025010845', '-t2'),
        ('20250108000002-w027_2025010845', ''),
        ('20250108000003-w028_2025010836', '-t2'),
        ('20250108000003-w028_2025010836', ''),
    ),
    'PHerc0814': (
        ('20250925161630-auto_grown_20250925161630635', ''),
        ('20250925182632-auto_grown_20250925182632715', ''),
        ('20250925204843-auto_grown_20250925204843950', ''),
        ('20250925212701-auto_grown_20250925212701145', ''),
        ('20250925222237-auto_grown_20250925222237459', ''),
        ('20250926051122-auto_grown_20250926051122829', ''),
        ('20250926165636-auto_trace_20250926165636789', ''),
        ('20250926203608-auto_grown_20250926203608932', ''),
    ),
    'PHerc0211': (
        ('20261028201525-crop1711-lines123-v9', ''),
    ),
}
CENTERS = {
    'PHerc0139': (4668, 4820, 5204, 5348, 5732, 5876, 6252, 6412, 6788, 6956, 7308, 7508, 7836, 8052),
    'PHerc0814': (4556, 4676, 4860),
    'PHerc0211': (7772, 7892, 8020, 8140, 8260, 8380, 8500, 8628, 8748, 8868, 8988, 9108),
}


def sources(scan, single=False):
    for i, (segment, suffix) in enumerate(SEGMENTS[scan]):
        if single and suffix:
            continue
        stem = f'{segment[:14]}-on-{VOLUMES[scan]}-9.362um{suffix}.tifxyz'
        yield i, f'{ROOT}{scan}/segments/{segment}/mesh/{stem}/'


def acquire(folder, scan, *, single=False):
    return acquire_at(folder, scan, sources(scan, single), CENTERS[scan])


def acquire_at(folder, scan, meshes, centers):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    budget = Reader(1500)
    patches = {}
    for i, url in meshes:
        # No mask files were present for these snapshots.
        with TemporaryDirectory() as tmp:
            for name in ('meta.json', 'x.tif', 'y.tif', 'z.tif'):
                (Path(tmp)/name).write_bytes(budget.read(url, name))
            patches[i] = load_patch(tmp)
    seen = []
    for pack in iter_slabs(Reader(1900), location(scan), centers=centers):
        z = int(pack['z'][2])
        if z not in centers or z in seen:
            raise ValueError('Track coverage changed')
        seen.append(z)
        lines = {f's{k}_{j}': line for k, p in patches.items()
                 for j, line in enumerate(intersect(p, z))}
        with (folder/f'{scan}-{z}.npz').open('xb') as out:
            np.savez_compressed(out, **pack)
        with (folder/f'lines-{z}.npz').open('xb') as out:
            np.savez_compressed(out, **lines)
    if tuple(seen) != centers:
        raise ValueError('Not all expected slabs were saved')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scan', choices=sorted(SEGMENTS))
    parser.add_argument('folder', type=Path)
    parser.add_argument('--single', action='store_true',
                        help='Skip the second mesh representation on PHerc0139')
    args = parser.parse_args()
    acquire(args.folder, args.scan, single=args.single)


if __name__ == '__main__':
    main()
