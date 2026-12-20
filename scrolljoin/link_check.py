"""Score witnessed XY links on eligible natural tips. Outputs counts only."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import natural
from .links import LENGTHS, RETURN_LIMIT, LinkField, first_per_tip
from .ribbon import STEP, _read
from .ribbon_checks import _landing


def _selections(links, adaptive):
    """Freeze predictions without reading any evaluation coordinates."""
    chosen = first_per_tip(x for x in links if x.passes)
    # Select the best interval of each tip, before taking the review budget.
    ranked = {}
    for link in sorted(links, key=lambda x: (x.error, x.seed, x.length)):
        ranked.setdefault(link.seed, link)
    return {
        'witnessed_return': chosen,
        'matched_return_rank': list(ranked.values())[:len(chosen)],
        'return_only': first_per_tip(x for x in links if x.error <= RETURN_LIMIT),
        'witness_only': first_per_tip(x for x in links if x.witnesses),
        'ungated': first_per_tip(links),
        'adaptive_prefix': first_per_tip(x for x in links if x.length <= adaptive[x.seed]),
    }


def _labels(slab, starts, links):
    """Check continuous prefix samples and all observed receiver samples."""
    labels = {}
    for length in LENGTHS:
        batch = [link for link in links if link.length == length]
        if not batch:
            continue
        path = np.stack([x.path for x in batch])
        target = starts.target[[x.seed for x in batch], :length//STEP+1]
        landed = _landing(path, target)[1]
        offsets = np.arange(0, length+1, STEP)
        for j, link in enumerate(batch):
            i = link.seed
            ref = starts.references[starts.reference_id[i]]
            address = ref.address[starts.reference_index[i]]
            direction = starts.reference_sign[i]
            distance, index = ref.tree.query(path[j])
            error = direction*(ref.address[index]-address) - offsets
            route = landed[j] and distance.max() <= 6. and np.abs(error).max() <= 32.

            source, observed = link.observed(slab)
            distance, index = ref.tree.query(observed)
            progress = direction*(ref.address[index]-address)
            expected = np.linspace(length-24, length, len(observed))
            receiver = (distance.max() <= 6.
                        and np.abs(progress-expected).max() <= 32.
                        and np.diff(progress).min() >= -1.
                        and np.linalg.norm(observed[-1]-target[j, -1]) <= 6.)
            close = np.linalg.norm(source[-1]-observed[-1]) <= 6.
            labels[link.seed, link.length] = bool(route), bool(receiver), bool(close)
    return labels


def _summary(links, labels):
    pairs, correct_pairs = set(), set()
    by_length = {str(length): 0 for length in LENGTHS}
    route = destination = hits = gaps = gap_hits = close = 0
    for link in links:
        a, b, near = labels[link.seed, link.length]
        route += a
        destination += b
        hits += a and b
        gaps += link.gap
        gap_hits += link.gap and a and b
        close += near
        if link.pair not in pairs and a and b:
            correct_pairs.add(link.pair)
        pairs.add(link.pair)
        by_length[str(link.length)] += 1
    return dict(offers=len(links), strict=hits, failed=len(links)-hits,
                strict_path=route, strict_destination=destination,
                with_gap=gaps, with_gap_strict=gap_hits, end_distance_le6=close,
                unique_pairs=len(pairs), unique_pairs_strict=len(correct_pairs),
                horizons=by_length)


def compare(slab, starts):
    """The primary comparison is over tips failing every adaptive Flow gate."""
    field = LinkField(slab)
    adaptive = field.adaptive_lengths(starts.endpoint_id)
    links, counts = field.candidates(starts.endpoint_id)
    residual = [link for link in links if adaptive[link.seed] == 0]
    selections = {'residual': _selections(residual, adaptive),
                  'all': _selections(links, adaptive)}
    picked = {(link.seed, link.length): link for methods in selections.values()
              for group in methods.values() for link in group}
    labels = _labels(slab, starts, list(picked.values()))
    result = dict(coverage=starts.coverage, residual_tips=int((adaptive == 0).sum()),
                  destination_screen=counts)
    for name, methods in selections.items():
        result[name] = {key: _summary(sorted(group, key=lambda x: (x.error, x.seed)),
                                      labels) for key, group in methods.items()}
    return result


def _contrast(rows, name):
    delta = [row[name]['witnessed_return']['strict']
             - row[name]['matched_return_rank']['strict'] for row in rows]
    return dict(strict_difference=sum(delta), depth_wins=sum(d > 0 for d in delta),
                ties=delta.count(0), losses=sum(d < 0 for d in delta))


def evaluate(directory, patch_dirs=(), *, native_lines=False):
    """Aggregate a single-volume set of non-overlapping five-plane slabs."""
    directory = Path(directory)
    paths = sorted(path for path in directory.glob('*.npz')
                   if not path.name.startswith('lines-'))
    if not paths or not (patch_dirs or native_lines):
        raise ValueError('Supply slab files and reference patches or native lines')
    if len({path.stem.rsplit('-', 1)[0] for path in paths}) != 1:
        raise ValueError('Use a single volume')
    patches = natural.load_patches(patch_dirs)
    seen, by_depth = set(), {}
    for path in paths:
        slab = _read(path)
        planes = {plane[0] for plane in slab}
        if seen & planes:
            raise ValueError('Overlapping slabs')
        seen.update(planes)
        z = slab[2][0]
        native = natural._native_lines(path, z) if native_lines else ()
        starts = natural.collect(slab, patches, native)
        by_depth[str(z)] = compare(slab, starts)
    rows = list(by_depth.values())
    return dict(centers=len(rows), total=natural._add(rows),
                matched={key: _contrast(rows, key) for key in ('residual', 'all')},
                by_depth=by_depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--patches', type=Path, nargs='+')
    parser.add_argument('--native-lines', action='store_true')
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new file')
    report = evaluate(args.directory, args.patches or (), native_lines=args.native_lines)
    with args.output.open('x', encoding='utf-8') as out:
        out.write(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
