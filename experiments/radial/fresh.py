"""Recreate the additional top-band check in a private spiral workspace."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CENTER = 14068


def configure(spiral_dir):
    # The stock asset loader and trainer read these settings on module import.
    # Update the in-memory configuration before importing the fitting helpers.
    sys.path.insert(0, str(spiral_dir.resolve()))
    import assets

    additional = json.loads((HERE / "fresh_inputs.json").read_text())
    assets.CENTERS = (CENTER,)
    assets.FIBER_MB = tuple(map(int, additional["fiber_ranges"]))
    common = {
        k: v
        for k, v in assets.DATA["files"].items()
        if not k.startswith("verified_patches/")
    }
    assets.DATA = {
        "files": {**common, **additional["files"]},
        "slabs": additional["slabs"],
        "fiber_ranges": additional["fiber_ranges"],
    }
    return assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spiral-dir", type=Path, default=HERE.parent / "spiral")
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Download and verify pinned private inputs",
    )
    parser.add_argument(
        "--train", action="store_true", help="Train any missing baseline checkpoints"
    )
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output filename")
    if not (args.prepare or args.train or args.output):
        parser.error("Specify --prepare, --train or -o")
    assets = configure(args.spiral_dir)
    if args.prepare:
        assets.acquire()
    if args.train:
        from run import run

        run(CENTER, [1, 2], ["base"], Path("data"), Path("runs"))
    if args.output:
        import compare

        settings = argparse.Namespace(
            spiral_dir=args.spiral_dir,
            root=Path("data"),
            runs=Path("runs"),
            centers=[CENTER],
            seeds=[1, 2],
            starts=["base"],
            include_pairs=False,
            private_grids=None,
            output=args.output,
        )
        compare.run(settings, patch_name="0000_top_band")


if __name__ == "__main__":
    main()
