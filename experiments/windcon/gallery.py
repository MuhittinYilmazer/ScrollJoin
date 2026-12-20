"""Make a local CT comparison of two ATLAS scans. Do not redistribute the HTML."""
import argparse
import base64
import io
from pathlib import Path
import json
import numpy as np
from PIL import Image
from windcon import evaluate as ev, zarr_io

from scrolljoin.ribbon import _read
from scrolljoin.flanks import Flanks
if __package__:
    from .atlas import EXAMPLES, references
    from .repeat import CENTERS
    from .compare_arcs import score
    from .ablation import alternatives
else:
    from atlas import EXAMPLES, references
    from repeat import CENTERS
    from compare_arcs import score
    from ablation import alternatives

SCANS = {
    'PHerc0846A': ('20250728152254-9.362um', 9.362, EXAMPLES),
    'PHerc0841': ('20250821151531-9.366um', 9.366, CENTERS),
}


def cases(folder, name, z, items):
    slab = Flanks(_read(folder/f'{name}-{z}.npz'))
    if slab.field.z != z:
        raise ValueError('Unaligned input')
    for key, yx in items:
        arc = ev.Arc(key, z, yx[:, ::-1])
        box = ev.arc_box(arc, 128)
        curves = alternatives(slab, box, z, full=True)
        raw = curves['raw']
        n = len(raw)
        rows = {k: score(arc, curves[k]) for k in ('raw', 'novel', 'paired')}
        delta = rows['paired'].covered - rows['raw'].covered
        wrong = rows['paired'].wrong - rows['raw'].wrong
        if max(delta, wrong) < 1e-6:
            continue
        shift = np.array([box[0], box[2]])

        def points(p):
            return (p-shift).round(3).tolist()

        paths = {}
        for tag, lines in [('raw', raw), ('novel', curves['novel'][n:]),
                           ('paired', curves['paired'][n:])]:
            keep = []
            for p in lines:
                i = ev.claim_anchor(p, arc.xy, 3., 5)
                if i is None:
                    continue
                mask = ev.score_path(p, i, arc.xy, 6., 3).wrong_mask
                edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
                keep.append([points(p), [points(p[max(0, a-1):b]) for a, b in edges]])
            paths[tag] = keep
        yield dict(scan=name, z=int(z), pitch=SCANS[name][1], box=box, total=arc.length,
                   target=points(arc.xy), paths=paths, covered={k: v.covered for k, v in rows.items()},
                   error={k: v.wrong for k, v in rows.items()}, gain=delta, wrong=wrong)


def examples(items):
    """Take the largest added union and the largest added wrong length separately."""
    best = {}
    for item in items:
        for key in ('gain', 'wrong'):
            if item[key] > 1e-6 and (key not in best or item[key] > best[key][key]):
                best[key] = item
    return best


def picture(case):
    name = case['scan']
    src = (zarr_io.S3_OPEN_DATA + '/' + name + '/volumes/' + SCANS[name][0] +
           '-1.2m-113keV-masked.zarr/0')
    zarr_io.OPEN_DATA_MIRROR = zarr_io.S3_OPEN_DATA
    vol = zarr_io.ZarrArray(src, workers=6)
    im = ev.read_crop(vol, case['z'], *case['box'], 2)
    lo, hi = np.percentile(im, [.75, 99.25])
    if not hi > lo:
        raise ValueError('Empty CT crop')
    buf = io.BytesIO()
    Image.fromarray(np.clip((im-lo)*(220./(hi-lo)), 0, 220).astype('uint8')).save(
        buf, 'JPEG', quality=90)
    uri = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()
    return dict(case, img=uri, w=im.shape[1], h=im.shape[0])


def write(output, records):
    template = Path(__file__).with_name('gallery.html').read_text(encoding='utf8')
    payload = json.dumps(records, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    with output.open('x', encoding='utf8') as f:
        f.write(template.replace('__CASES__', payload))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('shard', 'atlas', 'repeat', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    records = []
    for scan, folder in zip(SCANS, (args.atlas, args.repeat)):
        depths = SCANS[scan][2]
        refs = references(args.shard, scan, depths)
        selected = examples(row for center in sorted(depths)
                            for row in cases(folder, scan, center, refs[center]))
        records.extend(dict(picture(row), criterion=kind) for kind, row in selected.items())
    write(args.output, records)
