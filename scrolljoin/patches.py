"""Slice a TIFXYZ reference patch into connected polylines on a constant-Z plane.

A patch can wind many times. Only local paths through its mesh may support a
candidate. Coordinates are in the patch's native frame, with no XYZ rescaling.
"""
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass
class Patch:
    """XYZ vertex positions, vertex mask, and grid density in columns/rows per voxel."""
    xyz: np.ndarray
    valid: np.ndarray
    scale: tuple[float, float]
    name: str = ''

    def __post_init__(self):
        xyz = np.asarray(self.xyz)
        valid = np.asarray(self.valid)
        scale = np.asarray(self.scale, dtype=float)
        if (xyz.ndim != 3 or xyz.shape[2] != 3 or min(xyz.shape[:2]) < 2
                or xyz.dtype.kind not in 'iuf'):
            raise ValueError('Expected a numeric H x W x 3 TIFXYZ grid with at least one quad')
        if valid.shape != xyz.shape[:2] or valid.dtype.kind != 'b':
            raise ValueError('Expected one boolean validity flag per vertex')
        if scale.shape != (2,) or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError('Invalid TIFXYZ grid density')
        self.xyz = np.ascontiguousarray(xyz)
        self.valid = valid & np.isfinite(xyz).all(axis=2) & (xyz[..., 2] > 0)
        self.scale = tuple(map(float, scale))


def _read(path):
    """Read the first image, returning channel-last samples when multichannel."""
    if path.suffix.lower() in ('.tif', '.tiff'):
        try:
            import tifffile
        except ImportError:
            pass
        else:
            with tifffile.TiffFile(path) as tif:
                page = tif.pages[0]
                try:
                    data = page.asarray()
                except ValueError as error:
                    # Compressed TIFFs may require imagecodecs. Pillow often
                    # handles those via libtiff even when imagecodecs is absent.
                    if 'imagecodecs' not in str(error):
                        raise
                else:
                    return np.moveaxis(data, 0, -1) if page.axes == 'SYX' else data
    try:
        from PIL import Image
    except ImportError as e:
        raise ImportError('Install Pillow or tifffile to open TIFXYZ images') from e
    with Image.open(path) as im:
        return np.array(im)


def _mask_vertices(mask, shape):
    if mask.ndim == 3 and mask.shape[2] > 0:
        mask = mask[..., 0]
    h, w = shape
    if (mask.ndim != 2 or min(mask.shape) == 0 or mask.shape[0] % h
            or mask.shape[1] % w or mask.dtype.kind not in 'iufb'):
        raise ValueError('Mask dimensions must be integer multiples of the grid')
    good = mask if mask.dtype.kind == 'b' else np.isfinite(mask) & (mask >= 255)
    return good.reshape(h, mask.shape[0] // h, w, mask.shape[1] // w).all(axis=(1, 3))


def load_patch(directory):
    """Read a local TIFXYZ directory. Fail closed on an unreadable or ambiguous mask."""
    folder = Path(directory)
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8'))
    if meta.get('format') != 'tifxyz' or 'scale' not in meta:
        raise ValueError('Expected TIFXYZ metadata with scale')
    channels = [_read(folder / f'{axis}.tif') for axis in 'xyz']
    shape = channels[0].shape
    if len(shape) != 2 or any(a.shape != shape for a in channels):
        raise ValueError('Coordinate TIFFs must be equally sized single-channel grids')
    masks = [p for p in folder.iterdir() if p.stem.lower() == 'mask']
    if len(masks) > 1 or (masks and masks[0].suffix.lower() not in ('.tif', '.tiff', '.png')):
        raise ValueError('Ambiguous or unsupported patch mask')
    valid = _mask_vertices(_read(masks[0]), shape) if masks else np.ones(shape, dtype=bool)
    # The metadata bbox can be stale. Determine intersections from the actual vertices.
    return Patch(np.stack(channels, axis=-1), valid, meta['scale'], folder.name)


def _crossing_quads(patch, z, max_edge):
    """Finite quad indices in TL, TR, BL, BR order. Bound memory for large grids."""
    if max_edge is None:
        dx, dy = (2.0 / s for s in patch.scale)
    else:
        dx = dy = float(max_edge)
    if not (np.isfinite([dx, dy]).all() and min(dx, dy) > 0):
        raise ValueError('Edge length cap must be finite and positive')
    w = patch.valid.shape[1]
    flat = patch.xyz.reshape(-1, 3)
    high = patch.xyz[..., 2] > z
    # A quad crosses if any of its corners differ in side from the top left.
    crosses = ((high[:-1, :-1] != high[:-1, 1:])
               | (high[:-1, :-1] != high[1:, :-1])
               | (high[:-1, :-1] != high[1:, 1:]))
    ok = patch.valid
    crosses &= ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    r, c = np.nonzero(crosses)
    offsets = np.array([0, 1, w, w+1])
    for start in range(0, len(r), 32768):
        block = slice(start, start+32768)
        indices = (r[block]*w + c[block])[:, None] + offsets
        quads = flat[indices].astype(float, copy=False)
        good = np.ones(len(indices), dtype=bool)
        for u, v, cap in ((0, 1, dx), (2, 3, dx), (0, 2, dy), (1, 3, dy),
                          (1, 2, np.hypot(dx, dy))):
            delta = quads[:, v] - quads[:, u]
            length = np.linalg.norm(delta, axis=1)
            good &= (length > 0) & (length <= cap)
        # Match villa's bottom-left to top-right diagonal. An invalid
        # triangle invalidates the entire quad, including its other half.
        diagonal = quads[:, 1] - quads[:, 2]
        for corner in (0, 3):
            normal = np.cross(diagonal, quads[:, corner] - quads[:, 2])
            good &= np.linalg.norm(normal, axis=1) > 1e-10
        yield from indices[good].tolist()


def _walk(graph, points, stops):
    """Emit maximal non-branching paths. A closed cycle repeats its first point."""
    edges = set()

    def walk(a, b):
        path = [points[a]]
        while True:
            edges.add((min(a, b), max(a, b)))
            path.append(points[b])
            if b in stops:
                break
            nxt = next(n for n in graph[b] if n != a)
            if (min(b, nxt), max(b, nxt)) in edges:
                break
            a, b = b, nxt
        return np.asarray(path, dtype=np.float64)

    for start in [*sorted(stops), *sorted(graph)]:
        for target in sorted(graph[start]):
            if (min(start, target), max(start, target)) not in edges:
                yield walk(start, target)


def intersect(patch, z, *, max_edge=None):
    """Return connected N x 2 curves in YX coordinates, restricted to one patch.

    Each crossing obeys min(Z) <= z < max(Z). Coplanar triangles contribute
    nothing. Shared edge identities, never XY proximity, join segments.
    Horizontal and vertical jumps above twice the nominal grid spacing are
    rejected. An explicit max_edge replaces both axis limits in voxels.
    """
    z = float(z)
    if not np.isfinite(z):
        raise ValueError('Slice Z must be finite')
    flat = patch.xyz.reshape(-1, 3)
    graph, points, corners = defaultdict(set), {}, defaultdict(set)

    def cross(i, j):
        # Low endpoint owns equality. Equal vertices are shared between all
        # incident edges so degree > 2 is a branch, never a forced continuation.
        if flat[i, 2] > z:
            i, j = j, i
        key = (i, i) if flat[i, 2] == z else (i, j)
        if key not in points:
            p, q = flat[i].astype(float), flat[j].astype(float)
            t = (z-p[2]) / (q[2]-p[2])
            points[key] = p[1::-1] + t*(q[1::-1]-p[1::-1])
        return key

    for quad in _crossing_quads(patch, z, max_edge):
        for k, vertex in enumerate(quad):
            if flat[vertex, 2] == z:
                corners[vertex].add(k)
        for tri in ((quad[2], quad[0], quad[1]), (quad[2], quad[1], quad[3])):
            hits = [cross(i, j) for i, j in zip(tri, (tri[1], tri[2], tri[0]))
                    if (flat[i, 2] > z) != (flat[j, 2] > z)]
            if len(hits) == 2 and hits[0] != hits[1]:
                a, b = hits
                graph[a].add(b)
                graph[b].add(a)
    stops = {a for a, neighbors in graph.items() if len(neighbors) != 2}
    # Diagonally touching cells would join across a masked corner if their
    # only contact were used as an ordinary degree-two continuation.
    for vertex, incident in corners.items():
        if incident in ({0, 3}, {1, 2}) and (vertex, vertex) in graph:
            stops.add((vertex, vertex))
    return list(_walk(graph, points, stops))


def slice_patch(directory, z, **kwargs):
    return intersect(load_patch(directory), z, **kwargs)


def densify(line, spacing=1.0):
    """Bound sample spacing without smoothing through a corner or across a break."""
    line = np.asarray(line, dtype=float)
    spacing = float(spacing)
    if (line.ndim != 2 or line.shape[1] != 2 or len(line) < 2
            or not np.all(np.isfinite(line)) or not 0 < spacing < np.inf):
        raise ValueError('Expected a finite N x 2 path and positive finite spacing')
    delta = np.diff(line, axis=0)
    n = np.maximum(1, np.ceil(np.linalg.norm(delta, axis=1) / spacing).astype(int))
    starts = np.cumsum(n) - n
    segment = np.repeat(np.arange(len(n)), n)
    t = (np.arange(len(segment)) - starts[segment]) / n[segment]
    return np.vstack((line[segment] + t[:, None]*delta[segment], line[-1]))
