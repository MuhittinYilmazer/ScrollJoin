"""Evaluate support/reverse-gated variable-length proposals at natural endpoints.

Eligibility is frozen by the 1,024-voxel natural-endpoint collector. At each
eligible endpoint, each walk mode is tried at 256, 512 and 1,024 voxels. Its
longest proposal passing the existing reverse/support gate is selected without
using mesh agreement. Strict arc6 plus landing labels are computed afterward
at the selected horizon. A fixed-1,024 gated result is also reported. Shorter
horizon strict hits are not 1,024-voxel completions.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import natural
from .ribbon import STEP, TraceField, _read, review_gate
from .flow import review_walk

LENGTHS = (256, 512, 1024)
MODES = {"flow_corrected": ("flow", True), "ribbon_raw": ("ribbon", False)}


def _strict_at_length(path, starts, length):
    """Adapt natural's arc6 and exact landing checks to a target prefix."""
    n = len(starts.tip)
    offsets = np.arange(0, length + STEP, STEP, dtype=float)
    target = starts.target[:, :len(offsets)]
    arc6 = np.zeros(n, dtype=bool)
    for i in range(n):
        ref = starts.references[int(starts.reference_id[i])]
        distance, index = ref.tree.query(path[i], k=1)
        expected = (ref.address[int(starts.reference_index[i])]
                    + int(starts.reference_sign[i]) * offsets)
        local = np.abs(ref.address[index] - expected) <= 32.0
        arc6[i] = bool(local.all() and distance.max(initial=0.0) <= 6.0)
    landed = natural._landing(path, target)[1]
    return arc6 & landed


def _walk_at_length(field, starts, mode, length, *, corrected):
    """Return corrected/raw path and gate computed on unsmoothed parent walks."""
    if corrected:
        path, reverse, weak = review_walk(field, starts.tail, starts.tip, length)
        return path, reverse, weak, review_gate(reverse, weak)
    parent, support = field._walk(starts.tail, starts.tip, mode, length=length)
    steps = length // STEP
    raw = parent[:, :steps + 1]
    back_tail = 2.0 * raw[:, -1] - raw[:, -5]
    back, _ = field._walk(back_tail, raw[:, -1], mode, length=length)
    reverse = np.linalg.norm(raw - back[:, ::-1], axis=2).max(1)
    windows = np.lib.stride_tricks.sliding_window_view(
        support[:, :steps], 8, axis=1)
    weakest = windows.mean(2).min(1)
    gate = review_gate(reverse, weakest)
    return raw, reverse, weakest, gate


def _summarize_mode(field, starts, mode, corrected):
    n = len(starts.tip)
    gates, strict = {}, {}
    for length in LENGTHS:
        path, _, _, gate = _walk_at_length(
            field, starts, mode, length, corrected=corrected)
        # Mesh labels are computed for reporting only, after the support/reverse gate.
        gates[length] = gate
        strict[length] = _strict_at_length(path, starts, length)

    chosen = np.zeros(n, dtype=np.int16)
    for length in LENGTHS:
        chosen[gates[length]] = length  # ascending loop leaves the longest accepted

    adaptive_hits = int(sum(
        np.count_nonzero((chosen == length) & strict[length]) for length in LENGTHS))
    adaptive_span = int(sum(
        length * np.count_nonzero((chosen == length) & strict[length])
        for length in LENGTHS))
    adaptive_samples = int(sum(
        (length // STEP + 1) * np.count_nonzero((chosen == length) & strict[length])
        for length in LENGTHS))
    fixed_gate = gates[1024]
    fixed_hits = int(np.count_nonzero(fixed_gate & strict[1024]))
    full_strict = int(np.count_nonzero((chosen == 1024) & strict[1024]))
    return {
        "gate_accepts_by_length": {str(length): int(gates[length].sum())
                                   for length in LENGTHS},
        "selected_horizons": {str(length): int((chosen == length).sum())
                              for length in LENGTHS},
        "adaptive_target_span": {
            "accepted": int((chosen > 0).sum()),
            "strict_hits": adaptive_hits,
            "strict_span_voxels": adaptive_span,
            "strict_target_samples": adaptive_samples,
        },
        "fixed_1024": {
            "gate_accepted": int(fixed_gate.sum()),
            "strict_hits": fixed_hits,
            "strict_span_voxels": fixed_hits * 1024,
            "strict_target_samples": fixed_hits * (1024 // STEP + 1),
        },
        "adaptive_full_1024_strict_hits": full_strict,
        "none_accepted": int((chosen == 0).sum()),
    }


def compare(field, starts):
    """Score the two gate-only adaptive variants on a frozen eligible population."""
    if not len(starts.tip):
        return {"eligible": 0, "flow_corrected": _empty_mode(),
                "ribbon_raw": _empty_mode()}
    return {
        "eligible": int(len(starts.tip)),
        "flow_corrected": _summarize_mode(field, starts, *MODES["flow_corrected"]),
        "ribbon_raw": _summarize_mode(field, starts, *MODES["ribbon_raw"]),
    }


def _empty_mode():
    return {
        "gate_accepts_by_length": {str(length): 0 for length in LENGTHS},
        "selected_horizons": {str(length): 0 for length in LENGTHS},
        "adaptive_target_span": {"accepted": 0, "strict_hits": 0,
                                  "strict_span_voxels": 0,
                                  "strict_target_samples": 0},
        "fixed_1024": {"gate_accepted": 0, "strict_hits": 0,
                       "strict_span_voxels": 0, "strict_target_samples": 0},
        "adaptive_full_1024_strict_hits": 0,
        "none_accepted": 0,
    }


def _process(path, patches, include_native):
    slab = _read(path)
    z = slab[2][0]
    native = natural._native_lines(path, z) if include_native else ()
    starts = natural.collect(slab, patches, native)
    row = compare(TraceField(slab), starts)
    return str(z), {"coverage": starts.coverage, **row}, {r[0] for r in slab}


def evaluate(directory, patch_dirs=(), *, native_lines=False, limit=None):
    """Evaluate one cache directory and return JSON-safe totals and per-depth rows."""
    directory = Path(directory)
    files = sorted(path for path in directory.glob("*.npz")
                   if not path.name.startswith("lines-"))
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        files = files[:limit]
    patch_dirs = tuple(sorted(map(Path, patch_dirs)))
    if not files or (not patch_dirs and not native_lines):
        raise ValueError("Supply cache slabs and mesh patches or native lines")
    if len({path.stem.rsplit("-", 1)[0] for path in files}) != 1:
        raise ValueError("Use slabs from one volume")
    patches = natural.load_patches(patch_dirs)
    by_depth, seen = {}, set()
    for path in files:
        z, row, depths = _process(path, patches, native_lines)
        if seen & depths:
            raise ValueError("Overlapping depth groups")
        seen.update(depths)
        by_depth[z] = row
    rows = list(by_depth.values())
    return {
        "lengths": list(LENGTHS),
        "step": STEP,
        "gate": {"reverse_max": 2.0, "weakest_32_voxel_support_min_exclusive": 0.5},
        "selection": "longest horizon passing support and reverse checks",
        "centers": len(rows),
        "total": natural._add(rows),
        "by_depth": by_depth,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--patches", nargs="*", type=Path, default=[])
    parser.add_argument("--native-lines", action="store_true")
    parser.add_argument("--limit", type=int, help="run only the first sorted slab files")
    args = parser.parse_args()
    try:
        result = evaluate(args.directory, args.patches,
                          native_lines=args.native_lines, limit=args.limit)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
