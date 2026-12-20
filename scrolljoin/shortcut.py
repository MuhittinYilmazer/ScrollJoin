"""Audit an artificial challenge for a shortcut that needs no adjacent sections.

Each trial presents both alternatives together. Choose the chord length closest
to the generator's fixed 36-voxel hidden arc. Also compare geometry costs when
both alternatives pass separately. These are forced choices on manufactured
breaks. They cannot estimate performance on naturally broken traces.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .benchmark import add
from .challenge import trials
from .core import candidates
from .patches import intersect, load_patch


GAP = 36


def record(counter, local, distant):
    """Lower wins. Never give a tied pair to the local alternative by position."""
    key = 'local' if local < distant else 'distant' if distant < local else 'tie'
    counter[key] += 1


def check(paths):
    def counts():
        return dict(local=0, distant=0, tie=0)

    result = dict(paired=0, chord=counts(), both_geometry_pass=0,
                  chord_on_both=counts(), geometry_on_both=counts())
    for line in paths:
        for left, local, distant in trials(line, gap=GAP):
            result['paired'] += 1
            errors = [abs(np.linalg.norm(right[0]-left[-1])-GAP)
                      for right in (local, distant)]
            record(result['chord'], *errors)
            offers = [candidates([left, right]) for right in (local, distant)]
            for links in offers:
                if links and (len(links) != 1 or (links[0].a.side, links[0].b.side) != (1, 0)):
                    raise ValueError('Expected a unique link across the intended gap')
            if all(offers):
                result['both_geometry_pass'] += 1
                record(result['chord_on_both'], *errors)
                record(result['geometry_on_both'], offers[0][0].cost, offers[1][0].cost)
    return result


def run(files, directories):
    """Read only center depths from the cache. Candidate geometry comes from meshes."""
    files, directories = sorted(files), list(directories)
    if not files or not directories:
        raise ValueError('Supply center groups and patches from one volume')
    if len({f.stem.rsplit('-', 1)[0] for f in files}) > 1:
        raise ValueError('Mixed volume names')
    if len({Path(d).resolve() for d in directories}) != len(directories):
        raise ValueError('Duplicate patch')
    centers = []
    for file in files:
        with np.load(file, allow_pickle=False) as data:
            z = data['z']
        if z.shape != (5,) or z.dtype.kind not in 'iu' or not (z[1:] > z[:-1]).all():
            raise ValueError('Expected five ordered section depths')
        centers.append(int(z[2]))
    if len(set(centers)) != len(centers):
        raise ValueError('Duplicate center')
    patches = [load_patch(d) for d in directories]
    rows = [check(line for p in patches for line in intersect(p, z)) for z in centers]
    sizes = sorted((row['paired'] for row in rows), reverse=True)
    return dict(gap_voxels=GAP, centers=len(rows), contributing_centers=sum(n > 0 for n in sizes),
                largest_center=sizes[0], largest_two_combined=sum(sizes[:2]), **add(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--patches', nargs='+', type=Path, required=True)
    parser.add_argument('-o', '--output', type=Path, default=Path('shortcut.json'))
    args = parser.parse_args()
    result = run(args.cache.glob('*.npz'), args.patches)
    args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
