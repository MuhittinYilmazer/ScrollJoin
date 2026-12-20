"""One-step retrospective acquisition on the two existing reduced Paris 4 windows."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist

from fit import Window, train
from score import load_terminal, model_digest
from sample_spiral import get_theta_and_radii

DATA = Path("data")
RUNS = Path("runs")
BUDGET = 8


def candidates(z):
    logged = json.loads((DATA / "same_windings.json").read_text())["collections"]
    lines, times = [], []
    for row in logged.values():
        points = row["points"]
        if len(points) < 2:
            continue
        a = np.array([points[i]["p"][::-1] for i in sorted(points, key=int)])
        if np.ptp(a[:, 0]) >= 0.01 or np.any((a[:, 0] < z - 20) | (a[:, 0] >= z + 20)):
            continue
        assert all(p.get("wind_a") is None for p in points.values())
        lines.append(a)
        times.append(min(p["creation_time"] for p in points.values()))
    assert len(lines) == len(set(times)) == {10340: 17, 10604: 18}[z]
    order = np.random.default_rng(z).permutation(len(lines))
    lines, times = [lines[i] for i in order], [times[i] for i in order]
    sites = np.array([line[0] for line in lines])
    sites[:, 0] = z
    sites[:, 1:] = np.floor(sites[:, 1:] / 64) * 64 + 32
    return lines, sites, times


def base(z, seed):
    return load_terminal(RUNS / f"{z}-{seed}-base.pt", z, seed, "base")[0]


@torch.no_grad()
def winding(m, x):
    dr = m.get_dr_per_winding()
    pos = m.get_slice_to_spiral_transform()(torch.as_tensor(x, dtype=torch.float32))
    theta, _, shift = get_theta_and_radii(pos[:, 1:], dr)
    return (shift / dr).numpy(), (theta / (2 * np.pi)).numpy()


def design(k, weight):
    cov = k * np.outer(weight, weight)
    cov /= np.mean(np.diag(cov))
    selected = []
    for _ in range(BUDGET):
        gain = (cov**2).sum(0) / (0.1 + cov.diagonal())
        gain[selected] = -np.inf
        i = np.argmax(gain)
        selected.append(i)
        cov -= np.outer(cov[:, i], cov[i]) / (0.1 + cov[i, i])
    return selected


def allocation(sites, axis, pair):
    """No logged lengths, direction, exact point coordinates or labels as inputs."""
    radial = sites[:, 1:] - axis[None, 1:]
    tangent = np.column_stack([np.zeros(len(sites)), -radial[:, 1], radial[:, 0]])
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    left, right = sites - 128 * tangent, sites + 128 * tangent
    probes = np.vstack([sites, left, right])
    (q, a), (r, b) = (winding(m, probes) for m in pair)
    point, dl, dr = np.split(q - r + np.rint(a - b), 3)

    def kernel(u, v):
        return np.exp(-0.5 * (cdist(u, v) / 256) ** 2)

    k = (
        kernel(left, left)
        + kernel(right, right)
        - kernel(left, right)
        - kernel(right, left)
    )
    dist = cdist(sites, sites)
    spatial = [np.argmin(dist.sum(axis=1))]
    while len(spatial) < BUDGET:
        near = dist[spatial].min(axis=0)
        near[spatial] = -1
        spatial.append(np.argmax(near))
    return dict(
        differential=design(k, np.hypot(dl - dr, 0.05)),
        unweighted=design(k, np.ones(len(k))),
        unwrapped=np.argsort(-np.abs(point), kind="stable")[:BUDGET],
        phase=np.argsort(-np.abs(point - np.rint(point)), kind="stable")[:BUDGET],
        spatial=spatial,
    )


def arms(z, sites, times, axis):
    choices = allocation(sites, axis, [base(z, 1), base(z, 2)])
    choices["chronology"] = np.argsort(times)[:BUDGET]
    for j in range(3):
        choices[f"random{j}"] = np.random.default_rng(10 * z + j).permutation(
            len(sites)
        )[:BUDGET]
    assert all(len(set(a)) == BUDGET for a in choices.values())
    return dict(none=[], full=list(range(len(sites))), **choices)


def run(z, seed, path):
    path.mkdir(exist_ok=True, parents=True)
    w = Window(DATA, z)
    lines, sites, times = candidates(z)
    options = arms(z, sites, times, w.axis[20].numpy())
    warm = base(z, seed).state_dict()
    construct = w.model

    def restart():
        model = construct()
        model.load_state_dict(warm)
        return model

    w.model = restart
    for name, ids in options.items():
        # Identical sets have identical auxiliary sampling, regardless of query order.
        out = path / f"{z}-{seed}-{name}.pt"
        if out.exists():
            raise FileExistsError(out)
        selected = [lines[i] for i in sorted(ids)]
        print("arm", name, flush=True)
        m = train(w, selected, seed + 100, 160)
        state = m.state_dict()
        assert all(torch.isfinite(x).all() for x in state.values())
        torch.save(
            dict(
                state=state,
                digest=model_digest(state),
                parent=model_digest(warm),
                ids=list(map(int, sorted(ids))),
            ),
            out,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("center", type=int, choices=(10340, 10604))
    p.add_argument("seed", type=int, choices=(3, 4))
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    run(args.center, args.seed, args.destination)
