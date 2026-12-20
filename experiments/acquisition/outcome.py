"""Evaluate all interventions on one immutable buffered mask per window."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from replay import DATA, arms, base, candidates, model_digest, winding
from sample_spiral import get_theta_and_radii
from satisfaction_metrics import get_patch_satisfied_areas, metrics_config
from tifxyz import load_tifxyz


def far_centers(patch, z, lines):
    p = patch.zyxs
    q = (p[:-1, :-1] + p[1:, :-1] + p[:-1, 1:] + p[1:, 1:]) / 4
    inside = patch.valid_quad_mask & (q[..., 0] >= z - 20) & (q[..., 0] < z + 20)
    pts = q[inside].double().numpy()
    far = np.ones(len(pts), dtype=bool)
    for line in lines:
        v = np.diff(line, axis=0)
        d = pts[:, None] - line[:-1]
        t = ((d * v).sum(2) / np.maximum(1e-10, (v * v).sum(1))).clip(0, 1)
        far &= ((d - t[:, :, None] * v) ** 2).sum(2).min(1) > 128**2
    mask = inside.clone()
    mask[inside] = torch.from_numpy(far)
    return q[mask], mask, int(inside.sum())


def official(model, patch, z, mask):
    result = get_patch_satisfied_areas(
        model.get_slice_to_spiral_transform(),
        model.get_dr_per_winding(),
        [patch],
        z - 20,
        z + 20,
    )
    return result[3][0][mask], result[5][0][mask]


def fixed(model, points, old_theta, target):
    transform = model.get_slice_to_spiral_transform()
    dr = model.get_dr_per_winding()
    p = transform(points)
    theta, _, _ = get_theta_and_radii(p[:, 1:], dr)
    # Keep the same turn when the angle crosses the 0/2pi branch.
    radius = (
        target + ((old_theta - theta) / (2 * np.pi)).round() + theta / (2 * np.pi)
    ) * dr
    close = (p[:, 1:].norm(dim=1) - radius).abs() <= dr * metrics_config[
        "satisfaction_radius_tolerance"
    ]
    snap = torch.stack([p[:, 0], radius * theta.sin(), radius * theta.cos()], dim=1)
    error = (transform.inv(snap) - points).norm(dim=1)
    assert error.isfinite().all()
    return (
        close
        & (target >= 0)
        & (error <= metrics_config["satisfaction_distance_tolerance"])
    )


def auc(value, error):
    p = sum(error)
    if p == 0 or p == len(error):
        return None
    return round(
        float(
            (rankdata(value)[error].sum() - p * (p + 1) / 2) / (p * (len(error) - p))
        ),
        6,
    )


@torch.no_grad()
def evaluate(path, z, patch):
    lines, sites, times = candidates(z)
    q, mask, n = far_centers(patch, z, lines)
    obj = torch.load(
        Path("runs") / f"{z}-3-base.pt", map_location="cpu", weights_only=True
    )
    options = arms(z, sites, times, obj["axis"][20].numpy())
    buy = {}
    for name, idx in options.items():
        length = sum(
            np.linalg.norm(np.diff(lines[i], axis=0), axis=1).sum() for i in idx
        )
        buy[name] = dict(
            strips=len(idx),
            points=sum(len(lines[i]) for i in idx),
            length=round(float(length), 2),
            trials=[],
        )
    misses = []
    for seed in [3, 4]:
        m = base(z, seed)
        parent = model_digest(m.state_dict())
        theta = get_theta_and_radii(
            m.get_slice_to_spiral_transform()(q)[:, 1:], m.get_dr_per_winding()
        )[0]
        native, target = official(m, patch, z, mask)
        assert torch.equal(fixed(m, q, theta, target), native)
        misses.append(~native.numpy())
        for name, idx in options.items():
            obj = torch.load(
                path / f"{z}-{seed}-{name}.pt", map_location="cpu", weights_only=True
            )
            assert obj["ids"] == sorted(idx) and obj["parent"] == parent
            assert obj["digest"] == model_digest(obj["state"])
            m.load_state_dict(obj["state"])
            hits = fixed(m, q, theta, target)
            guard, _ = official(m, patch, z, mask)
            if name == "none":
                zero = hits
            buy[name]["trials"].append(
                dict(
                    seed=seed,
                    fixed=int(hits.sum()),
                    native=int(guard.sum()),
                    gain_vs_none=int((hits & ~zero).sum()),
                    loss_vs_none=int((~hits & zero).sum()),
                    digest=obj["digest"],
                )
            )
    (a, x), (b, y) = (winding(base(z, s), q) for s in (1, 2))
    d = a - b + np.rint(x - y)
    errors = misses[0] & misses[1]
    return dict(
        inside=n,
        kept=len(q),
        shared_errors=int(errors.sum()),
        phase_auc=auc(abs(d - np.rint(d)), errors),
        full_auc=auc(abs(d), errors),
        arms=buy,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    patch = load_tifxyz(DATA / "verified_patches" / "0000_mid_band_final")
    outcome = {z: evaluate(args.path, z, patch) for z in [10340, 10604]}
    args.out.write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n")
