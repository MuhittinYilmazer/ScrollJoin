"""No scroll data. Show one-turn contamination accepted only in one UV orientation."""

import numpy as np
import torch

from satisfaction_metrics import get_patch_satisfied_areas, SPLICING_METRICS_CONFIG
from tifxyz import Patch


class Identity:
    def __call__(self, x):
        return x

    inv = __call__


def make(hop):
    # A 32 by 40 quad chart of an Archimedean spiral. Its last eight rows
    # either stay on the same turn or end up on the adjacent turn.
    z = torch.arange(33, dtype=torch.float32) * 20 + 100
    phase = torch.arange(41, dtype=torch.float32) / (2 * np.pi * 20) + 0.1
    offset = torch.zeros_like(z)
    if hop:
        offset[25] = 0.88
        offset[26] = 1.1
        offset[27:] = 1
    radius = (20 + phase[None, :] + offset[:, None]) * 20
    return torch.stack(
        [
            z[:, None].expand_as(radius),
            radius * (2 * np.pi * phase).sin(),
            radius * (2 * np.pi * phase).cos(),
        ],
        dim=2,
    )


def check(zyx, r):
    p = Patch(
        torch.rot90(zyx, r, [0, 1]).contiguous(), torch.tensor([0.05, 0.05]), None, None
    )
    passed, _, _, hit, boundary, targets = get_patch_satisfied_areas(
        Identity(),
        torch.tensor(20.0),
        [p],
        0,
        1000,
        metrics_overrides=SPLICING_METRICS_CONFIG,
    )
    # On this short sector the polar angle never crosses the branch cut.
    # A target change along an edge therefore jumps to a different sheet.
    n = sum(int((targets[0].diff(dim=i) != 0).sum()) for i in (0, 1))
    return int(hit[0].sum()), bool(passed[0] | boundary[0]), n


if __name__ == "__main__":
    for hop in [False, True]:
        mesh = make(hop)
        assert all(mesh.diff(dim=i).norm(dim=2).max() < 30 for i in (0, 1))
        rows = [check(mesh, i) for i in range(4)]
        print("injected" if hop else "clean", rows)
        assert [r[1] for r in rows] == (
            [True, False, True, False] if hop else [True] * 4
        )
        assert (
            all(not (ok and breaks == 0) for _, ok, breaks in rows)
            if hop
            else all(n == 0 for _, _, n in rows)
        )
