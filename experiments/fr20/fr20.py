"""CPU inference for the two PHerc0332 FR20 checkpoints at step 25,000.

Coordinates are (z,y,x) in L2 voxels, including the umbilicus file. Import
with the pinned villa/spiral-fitting directory on PYTHONPATH. Model inputs
are byte ranges of fixed shape and known digest. No pickle is interpreted.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

VILLA_REV = "728f25be9a086c530cfaed82836b3da0036dc1db"
BASE = "https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/"
MODEL_RANGE = (1312586198, 1630258792)  # half-open, ZIP local headers included
DIGESTS = {
    1: "15e039920804832de42a6bf2e55b22808ff3317965c5180fd2bda8a2a3cfb0d9",
    2: "e67b470c894fdaaf3886c3d77d9ffd789029d530fc71ed24ae1f5e8a9652a3bd",
}
AXIS_SHA256 = "c00ac929eb4760834412b76e41b121fcc58e509953aa17eb2acb0be3104f8978"
LINE_PREFIX = "dj_20261023T141346553_"
LINE_IDS = tuple(f"{i:06}" for i in range(1001, 1052))
DEFAULT_DIR = Path(os.environ.get("FR20_DIR", "FR20"))
# Offsets inside the extracted range, in bytes, as stored in both ZIPs.
# These tensor names, dtypes and shapes were read from the two checkpoints.
LAYOUT = (
    ("dr_per_winding_logit", 106, "<f4", ()),
    ("linear_logits", 234, "<f4", (167, 2, 2)),
    ("flow_field._lr_num_phi", 2986, "<i8", (16,)),
    ("flow_field._hr_num_phi", 3242, "<i8", (100,)),
    ("flow_field._lr_offsets", 4138, "<i8", (17,)),
    ("flow_field._hr_offsets", 4394, "<i8", (101,)),
    ("flow_field.flows.0", 5290, "<f4", (2, 3, 66, 755)),
    ("flow_field.flows.1", 1201322, "<f4", (2, 3, 401, 31103)),
    ("gap_expander_params.logits", 300536682, "<f4", (1, 1, 334, 12826)),
    ("gap_expander_params.winding_first_logit_idx", 317672298, "<f4", (70,)),
)
# Inference settings from the FR20 Vb overrides and training revision
# 0bddf2757. The public fit is ACW in this frame.
CFG = {
    "model_num_flow_stages": 2,
    "model_flow_voxel_resolution": 20,
    "model_flow_field_type": "bspline_cylindrical",
    "model_flow_field_direct_lr": True,
    "model_linear_z_resolution": 48,
    "model_gap_expander_logit_resolution": 24,
    "model_gap_expander_num_windings": 70,
    "model_gap_expander_capacity_windings": 70,
    "model_gap_expander_lr_scale": 0.3,
    "model_gap_expander_min_gap": 1.0,
    "model_gap_expander_softplus_bias": 4.0,
    "model_initial_dr_per_winding": 20.0,
}
Z_BEGIN, Z_END = 690, 8395


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_model(seed=1, data_dir=DEFAULT_DIR, chunk_size=8192):
    """Build the frozen transform on CPU, without loading the optimizer."""
    import torch
    from transforms import SpiralAndTransform
    from umbilicus import json_umbilicus_z_to_yx

    root = Path(data_dir)
    blob = root / f"s{seed}.bin"
    axis = root / "umbilicus.json"
    if seed not in DIGESTS or chunk_size < 1:
        raise ValueError("Expected seed 1 or 2 and positive chunk size")
    if sha256(axis) != AXIS_SHA256 or sha256(blob) != DIGESTS[seed]:
        raise ValueError(
            "FR20 input hash mismatch. Check the selected seed and dataset."
        )
    array = np.memmap(blob, mode="c", dtype=np.uint8)
    weights = {}
    for name, start, dtype, shape in LAYOUT:
        tensor = np.frombuffer(
            array, dtype=dtype, count=math.prod(shape), offset=start
        ).reshape(shape)
        weights[name] = torch.from_numpy(
            tensor.copy() if not tensor.flags.aligned else tensor
        )
    z = np.arange(Z_BEGIN, Z_END)
    centers = json_umbilicus_z_to_yx(str(axis))(z)
    line = torch.from_numpy(np.column_stack([z, centers]).astype(np.float32))
    with torch.inference_mode():
        model = SpiralAndTransform(
            flow_integration_steps=3,
            flow_integration_solver="rk4",
            flow_min_corner_zyx=torch.tensor([Z_BEGIN - 160, -2000, -2000]),
            flow_max_corner_zyx=torch.tensor([Z_END + 160, 2000, 2000]),
            umbilicus_zyx=line,
            config=CFG.copy(),
            spiral_outward_sense="ACW",
        )
        model.load_state_dict(weights, strict=True)
        model.eval()
        return FR20(model, seed, chunk_size)


class FR20:
    """Reusable forward (scan to spiral) and inverse (spiral to scan) maps."""

    def __init__(self, model, seed, chunk_size):
        self.seed = seed
        self.model = model
        self.transform = model.get_slice_to_spiral_transform()
        self.dr = float(model.get_dr_per_winding())
        self.chunk_size = chunk_size

    def _apply(self, fn, zyx):
        import torch

        a = np.asarray(zyx, dtype=np.float32)
        if a.ndim < 1 or a.shape[-1] != 3:
            raise ValueError("Expected (..., 3) coordinates in L2 zyx order")
        flat = np.ascontiguousarray(a.reshape(-1, 3))
        if not flat.flags.writeable:
            flat = flat.copy()
        out = np.empty_like(flat)
        with torch.inference_mode():
            for i in range(0, len(flat), self.chunk_size):
                sl = slice(i, i + self.chunk_size)
                out[sl] = fn(torch.from_numpy(flat[sl])).numpy()
        return out.reshape(a.shape)

    def forward(self, zyx):
        return self._apply(self.transform, zyx)

    def inverse(self, spiral_zyx):
        return self._apply(self.transform.inv, spiral_zyx)

    def winding(self, zyx, unwrap=True):
        """Use unwrap=True only on a single continuous ordered point series."""
        return winding_from_spiral(self.forward(zyx), self.dr, unwrap)


def winding_from_spiral(sp, dr, unwrap=True):
    """Compute the team's line coordinate, preserving float32 arithmetic."""
    import torch
    from sample_spiral import get_theta

    points = torch.from_numpy(np.ascontiguousarray(sp, dtype=np.float32))
    theta, yx = get_theta(points[..., 1:])
    angles = theta.numpy()
    if unwrap:
        if angles.ndim != 1:
            raise ValueError("Supply a single ordered line of shape (N, 3)")
        angles = np.unwrap(angles)
    return (
        torch.linalg.vector_norm(yx, dim=-1).numpy() - angles / (2 * np.pi) * dr
    ) / dr


def load_line(seq, data_dir=DEFAULT_DIR, step=8):
    """Return a single official slice line in L2 zyx. seq e.g. '001001'."""
    if seq not in LINE_IDS or step < 1:
        raise ValueError("Unknown slice line or invalid stride")
    data = json.loads((Path(data_dir) / f"{LINE_PREFIX}{seq}.json").read_bytes())
    coords = [
        p["position"] if isinstance(p, dict) else p for p in data["line_points"][::step]
    ]
    return np.ascontiguousarray(np.asarray(coords, dtype=np.float64)[:, ::-1] / 4)


def load_lines(data_dir=DEFAULT_DIR, step=8):
    """All 51 evaluation lines in the published scorer, in sequence order."""
    return [(s, load_line(s, data_dir, step)) for s in LINE_IDS]
