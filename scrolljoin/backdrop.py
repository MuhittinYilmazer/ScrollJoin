"""Create a pixel-aligned PNG backdrop from a local CT volume.

The optional reader accepts an in-memory ``(Z, Y, X)`` NumPy array or a
path to a local .npy or Zarr array at the desired pyramid level.  It reads one plane
and returns a crop containing the review path with up to 100 native voxels of
context on every side.  Each output pixel is one input voxel; the half-voxel
origin returned here places pixel centres on integer XY coordinates in SVG.
"""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


_PATH_POINTS = (65, 129, 257)
_MARGIN = 100


def _load_source(source: Any) -> Any:
    """Return an array-like ZYX source without making a full-volume copy."""
    if isinstance(source, np.ndarray):
        return source
    if isinstance(source, (str, Path)):
        source = Path(source)
        if source.suffix == '.npy':
            return np.load(source, mmap_mode='r', allow_pickle=False)
        try:
            import zarr
        except ImportError as exc:  # Keep Zarr optional for array callers.
            raise ImportError(
                "Reading a Zarr CT requires the optional 'zarr' package"
            ) from exc
        return zarr.open(str(source), mode="r")
    raise TypeError("source must be a NumPy array or a pathlib path to a Zarr array")


def _index(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"case {name!r} must be an integer voxel index")
    return int(value)


def _gray8(plane: np.ndarray) -> np.ndarray:
    """Window a scalar plane by its 1st/99th percentiles for PNG display."""
    if plane.ndim != 2 or plane.size == 0:
        raise ValueError("the selected CT plane must be a non-empty 2D image")
    if plane.dtype.kind not in "uif":
        raise TypeError("CT voxels must be unsigned integer or floating-point values")
    if plane.dtype.kind == "f" and not np.isfinite(plane).all():
        raise ValueError("floating-point CT voxels must all be finite")

    # Float input must contain contrast. Integer planes can be constant; render
    # those as a valid solid image rather than dividing by a zero window.
    low_value = float(np.min(plane))
    high_value = float(np.max(plane))
    if low_value == high_value:
        if plane.dtype.kind == "f":
            raise ValueError("floating-point CT plane must be nonconstant")
        return np.zeros(plane.shape, dtype=np.uint8)

    values = plane.astype(np.float64, copy=False)
    low, high = np.percentile(values, (1.0, 99.0))
    # Sparse integer levels can make both percentiles equal. The full data
    # range is a stable fallback and still avoids changing spatial sampling.
    if not high > low:
        low, high = low_value, high_value
    clipped = np.clip(values, low, high)
    return np.rint((clipped - low) * (255.0 / (high - low))).astype(np.uint8)


def backdrop(case: dict, source: Path | np.ndarray) -> dict[str, Any]:
    """Return a data-URI CT crop aligned to a ScrollJoin review case.

    ``case['path']`` must contain 65, 129 or 257 finite Y,X positions and ``case['z']``
    the zero-based central plane index.  The crop covers the path bounds plus
    100 voxels in X and Y, clipped only at volume edges.  A path outside the
    source's voxel-centre domain is rejected instead of being silently clipped.

    The returned SVG image box starts half a voxel before the first sample,
    so sample centres at ``(x, y)`` remain at integer SVG coordinates.
    """
    if not isinstance(case, dict):
        raise TypeError("case must be a dict")
    if "path" not in case or "z" not in case:
        raise ValueError("case must contain 'path' and 'z'")

    volume = _load_source(source)
    shape = getattr(volume, "shape", None)
    if shape is None or len(shape) != 3:
        raise ValueError("source must be a three-dimensional ZYX array")
    depth, height, width = map(int, shape)
    if min(depth, height, width) <= 0:
        raise ValueError("source dimensions must be positive")

    z = _index(case["z"], "z")
    if not 0 <= z < depth:
        raise ValueError(f"case z index {z} is outside source depth {depth}")

    try:
        path = np.asarray(case["path"], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("case path must be numeric Y,X coordinates") from exc
    if path.ndim != 2 or len(path) not in _PATH_POINTS or path.shape[1] != 2:
        raise ValueError(f"case path must have shape (N, 2) with N in {_PATH_POINTS}")
    if not np.isfinite(path).all():
        raise ValueError("case path coordinates must all be finite")
    if ((path[:, 0] < 0).any() or (path[:, 0] > height - 1).any()
            or (path[:, 1] < 0).any() or (path[:, 1] > width - 1).any()):
        raise ValueError("case path contains coordinates outside source YX bounds")

    # The lower bound is inclusive and upper bound exclusive. Rounding the
    # extrema outward preserves every path position and one pixel per voxel.
    y0 = max(0, int(np.floor(path[:, 0].min())) - _MARGIN)
    x0 = max(0, int(np.floor(path[:, 1].min())) - _MARGIN)
    y1 = min(height, int(np.ceil(path[:, 0].max())) + _MARGIN + 1)
    x1 = min(width, int(np.ceil(path[:, 1].max())) + _MARGIN + 1)
    plane = np.asarray(volume[z, y0:y1, x0:x1])
    gray = _gray8(plane)

    buffer = BytesIO()
    Image.fromarray(gray).save(buffer, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return {
        "uri": uri,
        "x": x0 - 0.5,
        "y": y0 - 0.5,
        "w": x1 - x0,
        "h": y1 - y0,
    }


__all__ = ["backdrop"]
