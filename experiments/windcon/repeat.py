"""Repeat the ATLAS test on PHerc0841 at the fixed depths."""
import argparse
import json
from pathlib import Path
import numpy as np
from windcon import evaluate as ev

from scrolljoin.source import ROOT, Reader, iter_slabs
from scrolljoin.flanks import Flanks
from scrolljoin.ribbon import _read
if __package__:
    from .ablation import evaluate, report
    from .atlas import references
else:
    from ablation import evaluate, report
    from atlas import references

CENTERS = (4788, 5900, 7444, 9812, 10068, 11532, 11980, 12236)
URL = (ROOT + 'PHerc0841/20250821151531/tracks/'
       'PHerc0841_20250821151531_surface_m7_L0_th0.2.dbm.vctracks/')


def run(folder, refs):
    seen = {k for items in refs.values() for k, _ in items}

    def measure(z):
        slab = Flanks(_read(folder/f'PHerc0841-{z}.npz'))
        if slab.field.z != z:
            raise ValueError('Unaligned input')
        arcs = [ev.Arc(k, z, yx[:, ::-1]) for k, yx in refs[z]]
        return z, evaluate(arcs, slab, full=True)

    return dict(patches=len(seen), **report(measure(z) for z in CENTERS))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shard', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--fetch', action='store_true')
    args = parser.parse_args()
    if args.fetch:
        args.folder.mkdir(parents=True, exist_ok=False)
        for d in iter_slabs(Reader(1200), URL, centers=CENTERS):
            np.savez_compressed(args.folder/f"PHerc0841-{d['z'][2]}.npz", **d)
    curves = references(args.shard, 'PHerc0841', CENTERS)
    print(json.dumps(run(args.folder, curves), indent=2, allow_nan=False))
