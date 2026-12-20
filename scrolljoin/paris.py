"""Request small portions of the official Paris 4 dataset. Keep all output private."""
import argparse
from pathlib import Path

import numpy as np

from .source import Reader, ROOT, iter_slabs

BASE = ROOT + 'PHercParis4/'
TRACKS = BASE + 'tracks/2um_ds2_ps256_surf_v2.dbm.vctracks/'
PATCHES = ('0000_low_band_final', '0000_mid_band_final', '0000_top_band',
           '0000_top_vt_strip_1', '0000_top_vt_strip_2', '0000_top_vt_strip_3')
# First ten centers chosen for high annotation density, last four by depth fraction.
PILOT = (10340, 10604, 14068, 12420, 7884, 8748, 8452, 15332, 8876, 16916,
         7228, 9564, 12028, 14372)
# Separate depth groups within the same six patch ranges, fixed before download.
REPEAT = (7524, 7732, 8132, 9156, 9364, 9772, 10004, 10852, 11204, 11556,
          13460, 13764, 14628, 14980, 15700, 16052, 16404, 17268)

# New depths selected before acquiring the 24 slabs. See docs/ribbon.md.
HOLDOUT = (7412, 7836, 8260, 8684, 9116, 9524, 9964, 10444, 10812,
           11276, 11660, 12084, 12468, 12940, 13364, 13804, 14220,
           14668, 15108, 15572, 15924, 16340, 16764, 17188)


PROSPECTIVE = (7348, 7668, 7996, 8324, 8548, 9052, 9428, 9684, 10068, 10124,
               10916, 11140, 11364, 11900, 12148, 12356, 12780, 13028, 13300,
               13644, 13924, 14308, 14732, 14916, 15260, 15804, 15988, 16276,
               16604, 16852, 17332)


def fetch(folder, centers, *, meshes=True):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    reader = Reader(1300)
    for pack in iter_slabs(reader, TRACKS, centers=centers):
        z = int(pack['z'][2])
        if z not in centers:
            raise ValueError('Section location changed')
        with (folder / f'Paris4-{z}.npz').open('xb') as out:
            np.savez_compressed(out, **pack)
        print('Group saved', z, flush=True)
    if meshes:
        # These six public patch folders had no additional mask at sampling time.
        # Fail if the catalog changes to require a mask or uses a different layout.
        for name in PATCHES:
            url = BASE + 'verified_patches/' + name + '/'
            index = reader.read(url, '').lower()
            if b'mask.' in index or not all(f.encode() in index for f in ('meta.json','x.tif','y.tif','z.tif')):
                raise ValueError('Patch catalog changed. Review the mesh and mask files.')
            directory = folder / name
            directory.mkdir(exist_ok=False)
            for file in ('meta.json', 'x.tif', 'y.tif', 'z.tif'):
                (directory / file).write_bytes(reader.read(url, file))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--prospective', action='store_true', help='Read the 31 new 0.4 centers')
    choice.add_argument('--holdout', action='store_true', help='Read the 24 fresh centers only')
    choice.add_argument('--repeat', action='store_true', help='Read the 18 additional centers only')
    args = parser.parse_args()
    centers = (PROSPECTIVE if args.prospective else HOLDOUT if args.holdout
               else REPEAT if args.repeat else PILOT)
    fetch(args.directory, centers, meshes=centers is PILOT)
