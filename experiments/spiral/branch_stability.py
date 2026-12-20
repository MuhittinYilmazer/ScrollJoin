"""Audit the Paris 4 patch scorer on fixed weights. Run in the private spiral workspace."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from assets import DATA, verified_bytes
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
from score import load_terminal, sm
from tifxyz import load_tifxyz


def angular_target(valid, phase, angle):
    """Lift angle along all four-neighbor edges, refusing disconnected or inconsistent charts."""
    ids = np.full(valid.shape, -1)
    ids[valid] = np.arange(len(angle))
    a = np.r_[ids[:-1].ravel(), ids[:, :-1].ravel()]
    b = np.r_[ids[1:].ravel(), ids[:, 1:].ravel()]
    ok = (a >= 0) & (b >= 0)
    a, b = a[ok], b[ok]
    graph = csr_matrix((np.ones(len(a)), (a, b)), shape=(len(angle),) * 2)
    order, parent = breadth_first_order(graph, 0, directed=False)
    if len(order) != len(angle):
        raise ValueError("Disconnected ROI")
    lift = np.zeros(len(angle), dtype=int)
    delta = np.rint(angle[parent[order[1:]]] - angle[order[1:]]).astype(int)
    for i, d in zip(order[1:], delta):
        lift[i] = lift[parent[i]] + d
    gap = np.max(np.abs((angle[a] + lift[a]) - (angle[b] + lift[b])))
    if not gap < 0.5:
        raise ValueError("Ambiguous edge or nonzero cycle in angular lift")
    cols = np.flatnonzero(valid.any(axis=0))
    center = np.nonzero(valid)[1] == cols[len(cols) // 2]
    offset = torch.as_tensor(lift)
    anchor = (phase - offset)[center].median()
    return offset + torch.floor(anchor + 0.5).long(), float(gap)


def bridges(valid, angle, phase):
    """Upper minus lower phase at Villa's shared subrow midpoints."""
    edges = {}
    for i in range(len(valid) - 1):
        overlap = valid[i] & valid[i + 1]
        runs = np.flatnonzero(np.diff(np.r_[False, overlap, False])).reshape(-1, 2)
        for lo, hi in runs:
            j = int((lo + hi - 1) // 2)
            diff = phase[i, j] - phase[i + 1, j]
            edges[i, j] = (
                float(diff),
                float(np.rint(diff) + angle[i, j] - angle[i + 1, j]),
            )
    return edges


@torch.no_grad()
def score(model, patch, z, steps):
    model.flow_integration_steps = steps
    f = model.get_slice_to_spiral_transform()
    dr = model.get_dr_per_winding()
    out = sm.get_patch_satisfied_areas(f, dr, [patch], z - 20, z + 20)
    p = patch.zyxs
    zs = p[..., 0].unfold(0, 2, 1).unfold(1, 2, 1)
    valid = (
        patch.valid_quad_mask
        & (zs.amax((-2, -1)) >= z - 20)
        & (zs.amin((-2, -1)) < z + 20)
    )
    q = ((p[:-1, :-1] + p[1:, :-1] + p[:-1, 1:] + p[1:, 1:]) / 4)[valid]
    target = out[5][0][valid]
    if (target < 0).any():
        raise ValueError("Incomplete reference target assignment")
    sp = f(q)
    theta, _, shifted = sm.get_theta_and_radii(sp[:, 1:], dr)
    angle, phase = theta / (2 * np.pi), shifted / dr
    if not torch.isfinite(sp).all() or (shifted <= 0).any():
        raise ValueError("Invalid or near-axis projection")

    def hits(t):
        r = t * dr + angle * dr
        snap = torch.stack((sp[:, 0], theta.sin() * r, theta.cos() * r), dim=1)
        tol = sm.metrics_config
        return ((phase - t).abs() <= tol["satisfaction_radius_tolerance"]) & (
            torch.linalg.norm(f.inv(snap) - q, dim=1)
            <= tol["satisfaction_distance_tolerance"]
        )

    alt, gap = angular_target(valid.numpy(), phase, angle.numpy())
    exact = out[3][0][valid]
    grid = np.zeros((2, *valid.shape))
    grid[:, valid.numpy()] = np.stack([angle, phase])
    return {
        "villa": (target, exact),
        "lift": (alt, hits(alt)),
        "angle": angle,
        "max_edge_turns": gap,
        "check": int((hits(target) != exact).sum()),
        "edges": bridges(valid.numpy(), *grid),
    }


@torch.no_grad()
def probe(model, patch, baseline):
    """Stress the scorer only, changing a single projected radius and leaving the inverse fixed."""
    model.flow_integration_steps = 1
    f = model.get_slice_to_spiral_transform()
    dr = model.get_dr_per_winding()
    p = patch.zyxs
    q = (p[:-1, :-1] + p[1:, :-1] + p[:-1, 1:] + p[1:, 1:]) / 4

    class Shift:
        inv = f.inv

        def __call__(self, points):
            mapped = f(points)
            i = (points == q[58, column]).all(1)
            if int(i.sum()) != 1:
                raise ValueError("Expected a single matching quad in one batch")
            mapped[i, 1:] += delta * dr * torch.nn.functional.normalize(mapped[i, 1:])
            return mapped

    rows = []
    for column, delta in [
        (473, -0.002),
        (473, 0.001),
        (473, 0.002),
        (472, 0.002),
        (474, 0.002),
    ]:
        out = sm.get_patch_satisfied_areas(Shift(), dr, [patch], 10584, 10624)
        valid = out[5][0] >= 0
        t, h = baseline["villa"]
        rows.append(
            {
                "row": 58,
                "col": column,
                "delta_turns": delta,
                "delta_spiral_voxels": float(delta * dr),
                "targets_changed": int((out[5][0][valid] != t).sum()),
                "hits": int(out[3][0][valid].sum()),
                "flags_changed": int((out[3][0][valid] ^ h).sum()),
            }
        )
    return rows


def compare(patch, z, seed, arm, runs):
    model, meta = load_terminal(runs / f"{z}-{seed}-{arm}.pt", z, seed, arm)
    a, b = (score(model, patch, z, steps) for steps in (1, 4))
    row = {
        "center": z,
        "seed": seed,
        "arm": arm,
        "model_sha256": meta["model_sha256"],
        "quads": len(a["angle"]),
        "max_edge_turns": max(a["max_edge_turns"], b["max_edge_turns"]),
        "reconstructed_mask_mismatches": [a["check"], b["check"]],
    }
    for key in ("villa", "lift"):
        t, h = a[key]
        u, k = b[key]
        # Treat crossing theta=0 as a coordinate change, not a target jump.
        moved = (u - t) + (b["angle"] - a["angle"]).round() != 0
        row[key] = {
            "hits_1": int(h.sum()),
            "hits_4": int(k.sum()),
            "flags_changed": int((h ^ k).sum()),
            "targets_changed": int(moved.sum()),
            "both_changed": int(((h ^ k) & moved).sum()),
        }
    row["bridges"] = len(a["edges"])
    row["changed_bridges"] = [
        {"upper_row": i, "column": j, "delta_1": v, "delta_4": b["edges"][i, j][0]}
        for (i, j), (v, slope) in a["edges"].items()
        if abs(slope - b["edges"][i, j][1]) > 0.5
    ]
    if (z, seed, arm) == (10604, 2, "base"):
        row["scorer_probe"] = probe(model, patch, a)
    return row


def audit(root, runs, all_fits):
    folder = "verified_patches/0000_mid_band_final"
    for name, digest in DATA["files"].items():
        if name.startswith(folder + "/"):
            verified_bytes(root / name, digest)
    patch = load_tifxyz(root / folder)
    arms = ["base", "joins", "rows", "links", "ctrl"]
    cases = (
        [(z, s, a) for a in arms for z in (10340, 10604) for s in range(1, 5)]
        if all_fits
        else [(10604, 2, "base")]
    )
    rows = [compare(patch, *case, runs) for case in cases]
    summary = {}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        rr = [r for r in rows if r["arm"] == arm]
        summary[arm] = {"quads": sum(r["quads"] for r in rr)}
        for key in ("villa", "lift"):
            summary[arm][key] = {k: sum(r[key][k] for r in rr) for k in rr[0][key]}
    if all_fits:
        extra = [r for r in rows if r["arm"] in ("links", "ctrl")]
        summary["links_and_ctrl"] = {
            "fits": len(extra),
            "quads": sum(r["quads"] for r in extra),
            "fewer_flag_changes_with_lift": sum(
                r["lift"]["flags_changed"] < r["villa"]["flags_changed"] for r in extra
            ),
            "more_flag_changes_with_lift": sum(
                r["lift"]["flags_changed"] > r["villa"]["flags_changed"] for r in extra
            ),
            **{
                key: {k: sum(r[key][k] for r in extra) for k in extra[0][key]}
                for key in ("villa", "lift")
            },
        }
    return {"summary": summary, "by_fit": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument(
        "--all",
        action="store_true",
        help="Include every fit from the original comparison.",
    )
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    report = audit(args.root, args.runs, args.all)
    args.o.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
