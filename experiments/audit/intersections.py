"""Post hoc scoring diagnostics for the two ATLAS transfer experiments.

Run from the repository root with the Windcon and ATLAS dependencies installed.
Writes aggregate measurements only. No geometry or individual outcomes are saved.
"""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from experiments.windcon.atlas import EXAMPLES, references
from experiments.windcon.compare_arcs import same_length
from experiments.windcon.repeat import CENTERS
from scipy.spatial import cKDTree
from scrolljoin.flanks import Flanks, inside, length, portions
from scrolljoin.ribbon import _read
from windcon import evaluate as ev

SIZES = (128, 96, 64, 48)


def proposals(slab, box, z):
    """Use no annotation coordinates beyond the original crop bounds and depth."""

    def clipped(k):
        return [r for p in slab.rows(k, box) for r in portions(p, inside(p, box))]

    raw = clipped(2)
    paired = slab.paired(box, z)
    budget = sum(map(length, paired))
    center = slab.field.trees[2]
    whole, runs = [], []
    for p in clipped(1) + clipped(3):
        novel = center.query(p[:, ::-1])[0] > 4.0
        if novel.sum() >= 10:
            whole.append(p)
            runs.extend(portions(p, novel))
    return raw, {
        "paired": paired,
        "novel": same_length(whole, budget),
        "clipped": same_length(runs, budget),
    }


def split(p, target):
    """Move no vertices. Split near equally spaced stations, sharing endpoints."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(1, round(float(s[-1]) / target))
    while n > 1:
        bounds = np.searchsorted(s, np.linspace(0, s[-1], n + 1))
        if np.all(np.diff(bounds) >= 14) and np.all(np.diff(s[bounds]) >= 40):
            pieces = [p[a : b + 1] for a, b in itertools.pairwise(bounds)]
            if not np.isclose(sum(map(length, pieces)), s[-1], rtol=1e-10):
                raise ValueError("Split changed path length")
            return pieces
        n -= 1
    return [p]


class Scorer:
    def __init__(self, arc):
        self.xy = arc.xy
        self.tree = cKDTree(arc.xy)
        # If a point is <= 3 from a segment, one of its endpoints is <= this
        # far away. Only skip paths that cannot have five qualifying points.
        self.radius = 3.000001 + 0.5 * np.linalg.norm(np.diff(arc.xy, axis=0), axis=1).max()

    def measure(self, paths, previous=()):
        spans = list(previous)
        totals = Counter(
            paths=len(paths),
            claims=0,
            submitted_px=sum(map(length, paths)),
            correct_px=0.0,
            wrong_px=0.0,
        )
        for p in paths:
            near = self.tree.query(p, distance_upper_bound=self.radius)[0]
            if np.isfinite(near).sum() < 5:
                continue
            anchor = ev.claim_anchor(p, self.xy, 3.0, 5)
            if anchor is None:
                continue
            score = ev.score_path(p, anchor, self.xy, 6.0, 3)
            totals.update(claims=1, correct_px=score.correct, wrong_px=score.wrong)
            spans.append((score.s_lo, score.s_hi))
        gain = ev._union_length(spans) - ev._union_length(previous)
        totals.update(
            covered_px=gain,
            scored_px=totals["correct_px"] + totals["wrong_px"],
            crops_claimed=int(totals["claims"] > 0),
            crops_gaining=int(gain > 1e-6),
            crops_with_error=int(totals["wrong_px"] > 0),
        )
        return totals, spans


def rounded(counts):
    return {
        k: round(float(v), 3) if isinstance(v, (float, np.floating)) else int(v)
        for k, v in counts.items()
    }


def audit(shard, folder, scan, centers):
    refs = references(shard, scan, centers)
    if set(refs) != set(centers):
        raise ValueError("Missing or unexpected ATLAS intersections")
    raw_total = Counter()
    output = {key: {t: Counter() for t in (0,) + SIZES} for key in ("paired", "novel", "clipped")}
    per_depth = {}
    for z in sorted(centers):
        slab = Flanks(_read(folder / f"{scan}-{z}.npz"))
        if slab.field.z != z:
            raise ValueError("Unexpected center depth")
        depth = {k: Counter() for k in output}
        for name, yx in refs[z]:
            arc = ev.Arc(name, z, yx[:, ::-1])
            raw, extra = proposals(slab, ev.arc_box(arc, 128), z)
            scorer = Scorer(arc)
            base, spans = scorer.measure(raw)
            raw_total.update(base)
            raw_total.update(crops=1, reference_px=arc.length)
            for key, paths in extra.items():
                added, _ = scorer.measure(paths, spans)
                output[key][0].update(added)
                depth[key].update(added)
                for target in SIZES:
                    pieces = [part for p in paths for part in split(p, target)]
                    changed, _ = scorer.measure(pieces, spans)
                    if abs(changed["submitted_px"] - added["submitted_px"]) > 1e-6:
                        raise ValueError("Split changed submission budget")
                    output[key][target].update(changed)
        per_depth[z] = {
            "crops": len(refs[z]),
            "additions": {k: rounded(r) for k, r in depth.items()},
        }
    return {
        "raw": rounded(raw_total),
        "additions": {k: rounded(v[0]) for k, v in output.items()},
        "split_additions": {t: {k: rounded(v[t]) for k, v in output.items()} for t in SIZES},
        "unsplit_by_depth": per_depth,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("atlas", type=Path, help="PHerc0846A five-plane slabs")
    parser.add_argument("repeat", type=Path, help="PHerc0841 five-plane slabs")
    args = parser.parse_args()
    result = {
        "PHerc0846A": audit(args.shard, args.atlas, "PHerc0846A", EXAMPLES),
        "PHerc0841": audit(args.shard, args.repeat, "PHerc0841", CENTERS),
    }
    print(json.dumps(result, indent=2, allow_nan=False))
