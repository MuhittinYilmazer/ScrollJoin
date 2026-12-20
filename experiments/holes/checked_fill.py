"""Create a separate, edge-limited experimental TIFXYZ and an inference mask."""

import argparse
import json
import uuid
from pathlib import Path

import numpy as np
from natural import valid
from PIL import Image
from screen import process
from scrolljoin.patches import load_patch


def save(source, output, cap):
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("Expected a positive pitch multiplier")
    if any(q.stem.lower() == "mask" for q in source.iterdir()):
        raise ValueError(
            "This exporter supports plain XYZ meshes only. It cannot infer user mask intent."
        )
    patch = load_patch(source)
    if patch.xyz.dtype != np.float32 or not np.isclose(*patch.scale):
        raise ValueError("Expected isotropic float32 grids")
    if not np.array_equal(valid(patch.xyz), patch.valid):
        raise ValueError("Unsupported validity conventions in source")
    limit = cap / patch.scale[0]
    pred, flags, report = process(patch.xyz, limit, True)
    inferred = valid(pred) & ~valid(patch.xyz)
    if not np.array_equal(patch.xyz[~inferred], pred[~inferred], equal_nan=True):
        raise ValueError("Unexpected change to source values")
    if not np.isfinite(pred[inferred]).all() or (pred[inferred, 2] <= 0).any():
        raise ValueError("Invalid inferred points")
    report.update(
        source=source.name,
        pitch_multiplier=cap,
        edge_limit_voxels=limit,
        components=len(flags),
        skipped=flags.count("skip"),
        rejected_after_solve=flags.count("reject"),
        kept=flags.count("keep"),
        policy="Experimental interpolation. Check against CT. Never treat inferred.tif as observations.",
    )
    pts = pred[valid(pred)]
    meta = {
        "uuid": str(uuid.uuid4()),
        "format": "tifxyz",
        "type": "seg",
        "scale": list(patch.scale),
        "bbox": [pts.min(axis=0).tolist(), pts.max(axis=0).tolist()],
    }
    output.mkdir(parents=True, exist_ok=False)
    folder = output / "candidate.tifxyz"
    folder.mkdir()
    for i, axis in enumerate("xyz"):
        Image.fromarray(pred[..., i]).save(folder / (axis + ".tif"))
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    Image.fromarray(inferred.astype("u1") * 255).save(output / "inferred.tif")
    (output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    if not np.array_equal(load_patch(folder).xyz, pred, equal_nan=True):
        raise OSError("Output coordinates changed on disk")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--max-pitch",
        required=True,
        type=float,
        help="Maximum axial edge in grid steps",
    )
    a = ap.parse_args()
    print(json.dumps(save(a.source, a.output, a.max_pitch), indent=2))
