"""Transfer to ATLAS-15k intersections with PHerc0846A."""
import argparse
import hashlib
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from windcon import evaluate as ev

from scrolljoin.patches import Patch, intersect
from scrolljoin.flanks import Flanks, portions, inside, length
from scrolljoin.ribbon import _read
from scrolljoin.source import Reader, iter_slabs, ROOT

if __package__:
    from .compare_arcs import same_length, score
else:
    from compare_arcs import same_length, score

URL = (ROOT + 'PHerc0846A/20250728152254/tracks/'
       'PHerc0846A_20250728152254_surface_m7_L0_th0.2.dbm.vctracks/')
EXAMPLES = {
    7212: 'e8c9566c439759aed5',
    5868: '6257e912eba21fdedc',
    6100: '1fc43885e2d806dfc0',
    6948: '891ecada9487e2ed32',
    8172: '24263423facd70e982',
    7156: '304c2958830f64bf29',
    8852: '641e12349349bcfaf5',
    4556: 'b4b43824ff2107b2a8',
    5260: '54ab9348373d2f5cf2',
    6340: '6a07205d4e5aab0c26',
    7044: '284604d48891567dd1',
}


def references(shard, scroll='PHerc0846A', centers=EXAMPLES):
    refs = defaultdict(list)
    cols = ['id', 'scroll', 'x', 'y', 'z']
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=4, columns=cols):
        for row in batch.to_pylist():
            if row['scroll'] != scroll:
                continue
            xyz = np.stack([np.asarray(row[k], dtype=np.float32) for k in 'xyz'], axis=-1)
            name = row['id']
            p = Patch(xyz, xyz[:, :, 0] >= 0, (0.5, 0.5), name)
            zv = xyz[:, :, 2][p.valid]
            if not len(zv):
                continue
            for z in centers:
                if zv.min() <= z <= zv.max():
                    line = max(intersect(p, z), key=length, default=None)
                    if line is not None and length(line) >= 256:
                        refs[z].append((name, line))
    return refs


def audit(folder, refs):
    stats = defaultdict(lambda: defaultdict(list))
    seen = set()
    for z, items in refs.items():
        field = Flanks(_read(folder/f'PHerc0846A-{z}.npz'))
        if field.field.z != z:
            raise ValueError('Unaligned input')
        for name, yx in items:
            seen.add(name)
            arc = ev.Arc(name, z, yx[:, ::-1])
            box = ev.arc_box(arc, 128)
            raw, before, after = ([r for p in field.rows(k, box) for r in portions(p, inside(p, box))]
                                  for k in (2, 1, 3))
            extra = field.paired(box, z)
            side = same_length(before + after, sum(map(length, extra)))
            for key, curves in [('raw', raw), ('paired', raw+extra), ('neighbors', raw+side)]:
                result = score(arc, curves)
                stats['all'][key].append(result)
                stats[str(z)][key].append(result)
                if hashlib.sha256(name.encode()).hexdigest()[:18] == EXAMPLES[z]:
                    stats['initial'][key].append(result)
    return dict(patches=len(seen), results={
        k: {m: dict(**ev.summarize_auto(rows), traced_px=sum(s.crop_paths_px for s in rows),
                    total_arc_px=sum(s.arc_length for s in rows))
            for m, rows in group.items()} for k, group in stats.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shard', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--fetch', action='store_true')
    args = parser.parse_args()
    if args.fetch:
        args.folder.mkdir(parents=True, exist_ok=False)
        for d in iter_slabs(Reader(2300), URL, centers=sorted(EXAMPLES)):
            np.savez_compressed(args.folder/f"PHerc0846A-{d['z'][2]}.npz", **d)
    print(json.dumps(audit(args.folder, references(args.shard)), indent=2, allow_nan=False))
