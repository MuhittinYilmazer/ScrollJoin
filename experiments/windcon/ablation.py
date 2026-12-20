"""Exploratory controls for paired interpolation on preselected crops."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
from windcon import evaluate as ev, annotations
from scrolljoin.ribbon import _read
from scrolljoin.flanks import Flanks, inside, portions, length
if __package__:
    from .compare_arcs import PLANE, same_length, score
    from .atlas import references
else:
    from compare_arcs import PLANE, same_length, score
    from atlas import references


def alternatives(field, box, z, full=False):
    """Compare two output controls without using any annotation inside the crop."""
    raw = [r for p in field.rows(2, box) for r in portions(p, inside(p, box))]
    pairs = field.matched(box, z)
    inferred = [m for m, _ in pairs]
    lower = [p for _, p in pairs]
    center = field.field.trees[2]
    both = [r for plane in (1, 3) for p in field.rows(plane, box)
            for r in portions(p, inside(p, box))]
    pool = [r for r in both if (center.query(r[:, ::-1])[0] > 4).sum() >= 10]
    budget = sum(map(length, inferred))
    result = dict(paired=raw+inferred, lower=raw+lower, novel=raw+same_length(pool, budget))
    if full:
        result.update(raw=raw, neighbors=raw+same_length(both, budget))
    return result


def evaluate(arcs, slab, full=False):
    stats = defaultdict(list)
    for arc in arcs:
        box = ev.arc_box(arc, 128)
        for key, lines in alternatives(slab, box, arc.z, full).items():
            stats[key].append(score(arc, lines))
    return stats


def summarize(stats):
    return {key: dict(**ev.summarize_auto(rows),
                      traced_px=sum(r.crop_paths_px for r in rows),
                      total_arc_px=sum(r.arc_length for r in rows))
            for key, rows in stats.items()}


def report(by_z):
    totals = defaultdict(list)
    results = {}
    for z, stats in by_z:
        results[str(z)] = summarize(stats)
        for key, rows in stats.items():
            totals[key].extend(rows)
    return dict(all=summarize(totals), depths=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paris', type=Path)
    parser.add_argument('shard', type=Path)
    parser.add_argument('atlas', type=Path)
    args = parser.parse_args()
    arcs = defaultdict(list)
    for a in ev.flat_z_arcs(annotations.load_collections(args.paris/'same_windings.json')):
        if a.z not in (12418, 10604):
            arcs[a.z].append(a)
    paris = report((z, evaluate(items, Flanks(_read(args.paris/f'Paris4-{PLANE[z]}.npz'))))
                   for z, items in arcs.items())
    atlas = report((z, evaluate([ev.Arc(k, z, yx[:, ::-1]) for k, yx in items],
                                Flanks(_read(args.atlas/f'PHerc0846A-{z}.npz'))))
                   for z, items in references(args.shard).items())
    print(json.dumps(dict(paris=paris, atlas=atlas), indent=2, allow_nan=False))
