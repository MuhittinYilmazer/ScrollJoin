"""Create full-depth CPU inputs, checking the shell and the ray archive."""

from pathlib import Path
from types import SimpleNamespace

import assets
import fit
import numpy as np
import torch
from PIL import Image


def shell(window, patch, axis):
    cfg = window.cfg
    lo, hi = cfg["z_begin"], cfg["z_end"]
    pad = cfg["model_flow_bounds_z_margin"]
    return fit.ShellPolarMap(
        patch,
        axis,
        lo - pad,
        hi + pad,
        cfg["shell_num_theta_bins"],
        fit.CPU,
        config=cfg,
    )


def broad(root=Path("data")):
    for name, digest in assets.DATA["files"].items():
        if name.startswith("outer_shell/") or name in (
            "umbilicus.json",
            "winding_inference/manifest.json",
        ):
            assets.verified_bytes(root / name, digest)
    cfg = fit.config.Config().as_dict()
    cfg.update(model_flow_voxel_resolution=128, model_gap_expander_logit_resolution=128)
    lo, hi = cfg["z_begin"], cfg["z_end"]
    axis = fit.json_umbilicus_z_to_yx(root / "umbilicus.json")
    z = np.arange(lo, hi)
    window = SimpleNamespace(
        cfg=cfg, axis=torch.as_tensor(np.column_stack([z, axis(z)]), dtype=torch.float32)
    )
    mesh = np.stack(
        [np.asarray(Image.open(root / "outer_shell" / f"{a}.tif")) for a in "zyx"], axis=-1
    )
    vertices = mesh[(mesh >= 0).all(axis=-1)]
    patch = SimpleNamespace(valid_zyxs=torch.as_tensor(vertices, dtype=torch.float32))
    window.shell = shell(window, patch, axis)
    table = window.shell.lookup_table
    assert torch.isfinite(table).all()
    c = table[1, :, :-1]
    window.support = {
        "mesh_z_range": [float(f(vertices[:, 0])) for f in [np.min, np.max]],
        "valid_vertices": len(vertices),
        "map_z_range_inclusive": [window.shell.z_min, window.shell.z_max],
        "theta_bins": window.shell.num_theta_bins,
        "map_rows": len(c),
        "map_rows_passing_some_angle": int((c >= cfg["shell_min_confidence"]).any(dim=1).sum()),
    }
    window.rays = fit.load_winding_inference_store(
        root / "winding_inference",
        fit.CPU,
        z_range=(lo, hi),
        z_to_umbilicus_yx=axis,
    )
    return window


@torch.no_grad()
def audit(window):
    cfg, store = window.cfg, window.rays
    gen = torch.Generator().manual_seed(534)
    result = {"eligible_rays": store.num_z_eligible_rays}
    for name, sample in (
        (
            "relative",
            store.sample_relative(128000, *cfg["winding_model_relative_pair_delta"], generator=gen),
        ),
        ("adjacent", store.sample_adjacent(128000, generator=gen)),
    ):
        p = sample["points"]
        radius, measured, _, valid = window.shell.lookup(p)
        z = p[..., 0]
        bounded = ((z >= cfg["z_begin"]) & (z < cfg["z_end"])).all(dim=1)
        confidence = bounded & valid.all(dim=1)
        inside = confidence & (measured <= radius).all(dim=1)
        complete = inside & torch.isfinite(p).all(dim=(1, 2)) & (sample["target"] != 0)
        result[name] = {
            "count": len(p),
            "in_z": int(bounded.sum()),
            "in_z_and_confident": int(confidence.sum()),
            "inside": int(inside.sum()),
            "eligible": int(complete.sum()),
        }
    return result


if __name__ == "__main__":
    import resource

    window = broad()
    print(window.support, audit(window), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
