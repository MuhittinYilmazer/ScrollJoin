"""Summarize complete paired runs. Exclude both warm-ups in each case."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(paths):
    groups = defaultdict(list)
    for path in paths:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                groups[row["case"]].append(row)
    for name, all_rows in groups.items():
        expected = 120 if name in ("10340", "10604") else 14
        if name == "default-draws":
            expected = 6
        if name.startswith("base-"):
            expected = 1200
        if len(all_rows) != expected or any(
            (int(r["index"]), int(r["warmup"]), r["first"])
            != (i, int(i < 2), "original" if i % 2 == 0 else "patched")
            for i, r in enumerate(all_rows)
        ):
            raise ValueError("Incomplete or unbalanced run " + name)
        rows = all_rows[2:]

        def col(key):
            return np.array([float(row[key]) for row in rows])

        a, b = col("original_ms"), col("patched_ms")
        ratio = a / b
        valid = (col("valid_relative") + col("valid_adjacent")).sum()
        draws = (col("relative") + col("adjacent")).sum()
        out = dict(case=name, pairs=len(rows), valid_pct=100 * valid / draws)
        for label, values in [("original_ms", a), ("patched_ms", b), ("speedup", ratio)]:
            out[label + "_mean"] = np.mean(values)
            for q in (5, 50, 95):
                out[f"{label}_p{q}"] = np.percentile(values, q)
        out.update(faster=int((a > b).sum()), total_ratio=a.sum() / b.sum(),
                   original_first_p50=np.median(ratio[::2]), patched_first_p50=np.median(ratio[1::2]),
                   cpu_p50=np.median(col("original_cpu_ms") / col("patched_cpu_ms")))
        yield {k: round(float(v), 4) if isinstance(v, np.floating) else v for k, v in out.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()

    writer = None
    for row in summarize(args.files):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
