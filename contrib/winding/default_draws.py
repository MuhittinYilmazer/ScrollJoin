"""Villa's 128,000 pairs per component. Keep the same coarser field as the sweep."""
import argparse
from pathlib import Path

from losses_cpu import implementations, initialize, paired, runner, write


def run(candidate):
    modules = implementations(candidate)
    window, models = initialize(modules)
    cfg = window.cfg
    count = cfg["sample_count_winding_model_relative_pairs"]
    assert count == cfg["sample_count_winding_model_density_pairs"] == 128000
    step = runner(window, models, count, cfg["shell_min_confidence"], None)
    yield from paired(modules, step, 6, 5998, "default-draws")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("-o", type=Path, required=True)
    args = ap.parse_args()
    write(args.o, run(args.candidate))
