"""Move the shapes of real missing areas to known, disjoint test sites."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import villa
from fill import fill
from scrolljoin.patches import load_patch
from shapes import masks


def load(root, scan):
    indices = range(1, 8, 2) if scan == "PHerc0139" else range(8)
    patches = [load_patch(root / f"{scan}_{j}") for j in indices]
    assert all(np.allclose(p.scale, 0.05) for p in patches)
    return patches


def shapes(patches):
    choices = []
    for j, p in enumerate(patches):
        valid = sorted((m for _, m in masks(p.xyz[:, :, 0])), key=lambda m: m.sum())
        n = len(valid)
        for i in [n // 4, n // 2, n - 1]:
            choices.append((j, i, valid[i]))
    return sorted(choices, key=lambda row: -int(row[2].sum()))


def place(src, dst):
    rng = np.random.default_rng(1207)
    integrals = [
        np.pad((~p.valid).astype("i4"), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        for p in dst
    ]
    boxes = []
    for source, i, m in shapes(src):
        mask = np.pad(m, 3)
        h, w = mask.shape
        for j in rng.permutation(len(dst)):
            s = integrals[j]
            counts = s[h:, w:] + s[:-h, :-w] - s[:-h, w:] - s[h:, :-w]
            rr, cc = np.where(counts == 0)
            for u in rng.permutation(len(rr))[:1500]:
                r, c = rr[u], cc[u]
                x = dst[j].xyz[r : r + h, c : c + w].copy()
                low = x.min((0, 1))
                high = x.max((0, 1))
                if any(np.all((a <= high) & (low <= b)) for a, b in boxes):
                    continue
                boxes.append((low, high))
                yield source, i, mask, x
                break
            else:
                continue
            break


def trial(job):
    source, i, mask, truth = job
    x = truth.copy()
    x[mask] = -1
    vals = {}
    for name, p in (
        ("villa", villa.run(x, mask)),
        ("harmonic", fill(x, mask, True)),
        ("biharmonic", fill(x, mask)),
    ):
        assert np.array_equal(p[~mask], truth[~mask]) and (p[..., 0] != -1).all()
        e = np.linalg.norm((p.astype(float) - truth)[mask], axis=1)
        vals[name] = [float(np.sqrt(np.mean(e**2))), float(e.max())]
    return {"source": source, "rank": i, "area": int(mask.sum()), "errors": vals}


def summary(rows):
    a = np.array([r["source"] for r in rows])
    report = {}
    for k in ("villa", "harmonic", "biharmonic"):
        y = np.array([r["errors"][k] for r in rows])
        report[k] = {
            "median_rmse": float(np.median(y[:, 0])),
            "median_pitch": float(np.median(y[:, 0]) / 20),
            "max_voxels": float(y[:, 1].max()),
            "max_pitch": float(y[:, 1].max() / 20),
            "crops_exceed_pitch": int((y[:, 1] > 20).sum()),
        }
    tests = {"placed": len(rows) >= 16}
    cand = np.array([r["errors"]["biharmonic"][0] for r in rows])
    for k in ("villa", "harmonic"):
        v = np.array([r["errors"][k][0] for r in rows])
        wins = int((cand < v).sum())
        worst = max(np.median(cand[a != j]) / np.median(v[a != j]) for j in range(8))
        report[k].update(candidate_wins=wins, worst_deletion_ratio=float(worst))
        tests[k] = bool(
            np.median(cand) <= 0.90 * np.median(v)
            and wins >= 0.6 * len(v)
            and worst < 1
        )
    tests["tails"] = (
        report["biharmonic"]["crops_exceed_pitch"]
        <= report["villa"]["crops_exceed_pitch"]
    )
    return {
        "tests": tests,
        "passed": all(tests.values()),
        "summary": report,
        "placements": len(rows),
        "crops": rows,
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    src = load(root, "PHerc0814")
    scan = sys.argv[2]
    jobs = list(place(src, load(root, scan)))
    print(len(jobs), "placements", file=sys.stderr, flush=True)
    with ProcessPoolExecutor(int(sys.argv[3])) as pool:
        rows = list(pool.map(trial, jobs))
    print(json.dumps(summary(rows), indent=1))
