"""Build a portable local queue. Only observed endpoints can leave as points."""
from pathlib import Path
import hashlib
import json
import uuid

import numpy as np
from scipy.spatial import cKDTree

from .core import screen
from .source import VOLUMES, unpack_slab


def synthetic():
    """Procedural toy folds at known coordinates. No scroll samples."""
    planes = []
    for plane, z in enumerate((4, 12, 20, 28, 36)):
        lines = []
        for band in range(5):
            x = np.arange(0., 186.)
            y = (28. + band * 27 + 4.5*np.sin(x/24 + band*.6)
                 + (plane - 2)*1.2 + 1.1*np.cos(x/11))
            xy = np.stack((y, x), axis=1)
            left, right = 60 + band*7, 77 + 12*band
            if plane == 2 or (band == 3 and plane == 1) or (band == 4 and plane == 3):
                lines.extend([xy[:left], xy[right:]])
            else:
                lines.append(xy[::-1] if plane % 2 else xy)
        planes.append((z, lines, np.arange(len(lines)) + 100*plane))
    return planes


def xy(points):
    return np.round(points[:, ::-1], 3).tolist()


def context(index, owners, lines, center, half, exclude):
    rows = sorted(set(owners[index.query_ball_point(center, half*1.45)]) - set(exclude))
    result = []
    for row in rows:
        p = lines[row]
        inside = np.flatnonzero(np.max(np.abs(p - center), axis=1) <= half + 2)
        for group in np.split(inside, np.flatnonzero(np.diff(inside) != 1) + 1):
            if len(group) > 1:
                result.append(xy(p[group]))
    return result


def queue(three, volume, mode='both', *, grid_step=2, patches=None):
    if mode not in ('both', 'either', 'geometry'):
        raise ValueError('Unknown queue mode')
    z, lines, keys = three[1]
    records = screen(three, grid_step=grid_step)
    if not records:
        return []
    owners = np.repeat(np.arange(len(lines)), list(map(len, lines)))
    index = cKDTree(np.concatenate(lines))
    reference = None
    if patches is not None:
        from .patches import intersect
        from .reference import Reference
        reference = Reference([line for patch in patches for line in intersect(patch, z)])
    items = []
    for p, near in records:
        hits = sum(map(bool, near))
        if hits < {'both': 2, 'either': 1, 'geometry': 0}[mode]:
            continue
        center = (p.a.point + p.b.point) / 2
        half = max(36, int(p.gap/2 + 22))
        wings = []
        for end in (p.a, p.b):
            line = lines[end.row]
            wings.append(xy(line[:45] if end.side == 0 else line[:-46:-1]))
        witnesses = []
        for witness, layer in zip(near, (three[0], three[2])):
            w = {'z': layer[0]}
            if witness:
                lo, hi = sorted((witness.start, witness.end))
                w.update(path=xy(layer[1][witness.row][lo:hi+1]), error=round(witness.error, 2))
            witnesses.append(w)
        tag = '-'.join(f'row{keys[e.row]}.{e.side}' for e in (p.a, p.b))
        name = f'{volume}-{z}-{tag}'
        ends = [[*e.point[::-1].tolist(), z] for e in (p.a, p.b)]
        identity = json.dumps([volume, z, sorted(ends)], allow_nan=False, separators=(',', ':'))
        items.append(dict(id=name, uid=str(uuid.uuid5(uuid.NAMESPACE_URL, 'urn:scrolljoin:'+identity)),
                          z=z, gap=round(p.gap, 2), half=half, points=ends,
                          cost=round(p.cost, 3), wings=wings, curve=xy(p.curve), near=witnesses,
                          background=context(index, owners, lines, center, half, [p.a.row, p.b.row])))
        if reference is not None:
            # Preserve every local mesh crossing, including competing surface layers.
            items[-1]['reference'] = context(reference.tree, reference.owner, reference.paths,
                                             center, half, []) if reference.paths else []
    return sorted(items, key=lambda d: (-sum('path' in w for w in d['near']), d['cost'], d['id']))


def write_review(items, volume, output, demo=False):
    if not items:
        raise ValueError('No matching proposals. Try another center or mode.')
    if any(len({i[k] for i in items}) != len(items) for k in ('id', 'uid')):
        raise ValueError('Duplicate candidates')
    if not all(i['id'].startswith(volume+'-') for i in items):
        raise ValueError('Mixed volumes are not allowed')
    payload = dict(volume=volume, demo=demo, items=items)
    payload['key'] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]
    js = json.dumps(payload, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    template = Path(__file__).with_name('viewer.html').read_text(encoding='utf-8')
    Path(output).write_text(template.replace('/*QUEUE*/null', js), encoding='utf-8')
    return payload['key']


def review_files(paths, output, mode='both', *, grid_step=2, patch_dirs=None):
    volumes = {Path(p).stem.rsplit('-', 1)[0] for p in paths}
    if len(volumes) != 1:
        raise ValueError('Select a single volume')
    name = volumes.pop()
    volume = name+'-'+VOLUMES.get(name, 'local')
    items = []
    patches = None
    if patch_dirs:
        from .patches import load_patch
        patches = [load_patch(directory) for directory in patch_dirs]
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            slab = unpack_slab(data)
        items += queue(slab[1:4], volume, mode, grid_step=grid_step, patches=patches)
    write_review(items, volume, output)
    return len(items)
