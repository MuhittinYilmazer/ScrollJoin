"""Construct one continuous machine track control for every anchored Flow group."""

import argparse
import json
from pathlib import Path

import numpy as np
from scrolljoin.ribbon import _read

from fit import Window, read_strips
from tracks import filter_tracks_to_outer_shell


def distance(track):
    p = np.asarray(track, dtype=np.float64)
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def snap(s, positions):
    high = np.searchsorted(s, positions).clip(1, len(s) - 1)
    return high - ((positions - s[high - 1]) <= (s[high] - positions))


def fit_span(row, s, mid, n, length):
    span = length
    max_span = 2.0 * min(s[mid], s[-1] - s[mid])
    best = None
    for _ in range(8):
        idx = snap(s, s[mid] + np.linspace(-span / 2, span / 2, n))
        if (np.diff(idx) <= 0).any():
            break
        actual = distance(row[idx])[-1]
        err = abs(actual - length)
        if best is None or err < best[0]:
            best = err, idx, actual
        if not actual:
            break
        span = min(max_span, span * length / actual)
    return best


def match(anchors, rows):
    cumulative = [distance(r) for r in rows]
    coords = np.vstack(rows).astype(np.float64)
    margins = np.concatenate([np.minimum(s, s[-1] - s) for s in cumulative])
    begins = np.cumsum([0] + list(map(len, rows)))
    used = set()
    controls, errors, offsets, lengths, targets = [], [], [], [], []
    for proposal in anchors:
        s = distance(proposal)
        n, length = len(proposal), s[-1]
        halfway = [np.interp(length / 2, s, v) for v in proposal.T]
        eligible = np.flatnonzero(margins >= length / 2)
        d2 = np.sum((coords[eligible] - halfway) ** 2, axis=1)
        # Flat order breaks ties by source row and then measured vertex index.
        for k in np.argsort(d2, kind="stable"):
            flat = eligible[k]
            row_id = int(np.searchsorted(begins, flat, side="right") - 1)
            row = rows[row_id]
            candidate = fit_span(row, cumulative[row_id], flat - begins[row_id], n, length)
            if candidate is None or candidate[0] > 0.01 * length:
                continue
            err, ids, actual = candidate
            if row_id in used or len(ids) != n or not (np.diff(ids) > 0).all():
                raise AssertionError("Invalid matched row")
            controls.append(row[ids])
            errors.append(float(err / length))
            offsets.append(float(np.sqrt(d2[k])))
            targets.append(float(length))
            lengths.append(float(actual))
            used.add(row_id)
            margins[begins[row_id] : begins[row_id + 1]] = -1
            break
        else:
            raise ValueError(f"No admissible match for group {len(controls)}")
    stats = {
        "strips": len(controls),
        "distinct_rows": len(used),
        "points": sum(map(len, controls)),
        "flow_total_length": sum(targets),
        "row_total_length": sum(lengths),
        "median_absolute_relative_length_error": float(np.median(errors)),
        "max_absolute_relative_length_error": max(errors),
        "median_midpoint_to_anchor": float(np.median(offsets)),
        "max_midpoint_to_anchor": max(offsets),
    }
    return controls, stats


def build(root, center):
    window = Window(root, center)
    z, yx, _ = _read(root / f"Paris4-{center}.npz")[2]
    rows = [np.column_stack([np.full(len(r), z), r]).astype("f4") for r in yx]
    kept, _ = filter_tracks_to_outer_shell(rows, window.shell)
    anchors = read_strips(root / f"joins-{center}.npz")
    controls, stats = match(anchors, kept)
    outfile = root / f"rows-{center}.npz"
    np.savez_compressed(
        outfile, lengths=np.array(list(map(len, controls))), points=np.vstack(controls)
    )
    saved = read_strips(outfile)
    if list(map(len, saved)) != list(map(len, anchors)):
        raise AssertionError("Changed strip counts or sizes")
    print(center, stats, flush=True)
    return stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("data"))
    cli.add_argument("-o", type=Path, required=True)
    args = cli.parse_args()
    results = {center: build(args.root, center) for center in (10340, 10604)}
    args.o.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
