"""Run with python -m scrolljoin --help."""
import argparse
import re
from pathlib import Path
import numpy as np

from .benchmark import run
from .review import synthetic, queue, write_review, review_files
from .source import FIRST, Reader, VOLUMES, save_slabs, iter_slabs


def main():
    parser = argparse.ArgumentParser(description='Propose pairs for Vesuvius trace review.')
    sub = parser.add_subparsers(dest='command', required=True)
    demo = sub.add_parser('demo', help='Create an offline synthetic demonstration')
    demo.add_argument('output', nargs='?', default='demo.html')
    local = sub.add_parser('local', help='Pack five XY planes of a local .vctracks directory')
    local.add_argument('directory', type=Path)
    local.add_argument('--center', type=int, required=True, help='Nearest available central Z')
    local.add_argument('--name', required=True, help='Unique local scan name using letters and digits')
    local.add_argument('--cache', type=Path, required=True)
    fetch = sub.add_parser('sample', help='Read official track ranges into a private directory')
    fetch.add_argument('--cache', required=True)
    fetch.add_argument('--scroll', nargs='+', choices=list(VOLUMES), default=list(FIRST))
    fetch.add_argument('--budget-mib', type=int, default=1200)
    bench = sub.add_parser('benchmark', help='Aggregate natural and optional controlled tests')
    bench.add_argument('cache')
    bench.add_argument('--stress', action='store_true', help='Also mask real traces and drop fragments')
    bench.add_argument('-o', '--output', default='metrics.json')
    review = sub.add_parser('review', help='Create a private offline HTML file for one volume')
    review.add_argument('paths', nargs='+', type=Path)
    review.add_argument('--mode', choices=['both', 'either', 'geometry'], default='both')
    review.add_argument('--patches', nargs='+', type=Path,
                        help='Optional TIFXYZ reference directories using the same volume and frame')
    review.add_argument('-o', '--output', required=True)
    bench.add_argument('--legacy', action='store_true', help='Use v0.1 filters and its conditional counts')
    for command in (bench, review):
        command.add_argument('--grid-step', type=int, default=2, choices=[2, 4],
                             help='Spacing of the XY sample lattice in input voxels')
    args = parser.parse_args()
    if args.command == 'demo':
        items = queue(synthetic()[1:4], 'DEMO', 'geometry')
        write_review(items, 'DEMO', args.output, demo=True)
    elif args.command == 'local':
        if not re.fullmatch('[a-zA-Z0-9_]+', args.name) or args.name in VOLUMES:
            parser.error('Choose an alphanumeric name distinct from the reference set')
        args.cache.mkdir(parents=True, exist_ok=True)
        for s in iter_slabs(Reader(), args.directory, centers=[args.center]):
            target = args.cache/f"{args.name}-{s['z'][2]}.npz"
            with target.open('xb') as f:
                np.savez_compressed(f, **s)
            print(target)
    elif args.command == 'sample':
        report = save_slabs(args.cache, args.scroll, args.budget_mib)
        if any(isinstance(value, str) for value in report.values()):
            raise SystemExit('Partial download. Inspect sections.json before benchmarking.')
    elif args.command == 'benchmark':
        print(run(args.cache, args.output, args.stress, legacy=args.legacy, grid_step=args.grid_step)['total'])
    elif args.command == 'review':
        print(review_files(args.paths, args.output, args.mode, grid_step=args.grid_step,
                           patch_dirs=args.patches), 'proposals')


if __name__ == '__main__':
    main()
