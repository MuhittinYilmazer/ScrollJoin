"""Turn a proposed ribbon path into explicitly reviewed center-plane points.

Coordinates in ``path`` and candidate rows are YX. Candidate locations are
observed points from the center plane (``field.trees[2]``), never points
interpolated from the proposed path.
"""

from math import isfinite
from numbers import Integral, Real
from uuid import UUID, uuid4

import numpy as np


PATH_LENGTH = 257
PATH_STRIDE = 8  # eight 4-voxel ribbon steps, about 32 voxels of arclength
MAX_DISTANCE = 2.0
PARALLEL_DOT = 0.8
MIN_LATERAL_SEPARATION = 0.75


def _unit(vector):
    length = float(np.linalg.norm(vector))
    if length <= 1e-12:
        return None
    return vector / length


def _ambiguous(tree, tangents, point, heading):
    """Detect distinct nearby, similarly oriented center-plane measurements."""
    nearby = tree.query_ball_point(point, MAX_DISTANCE + 1e-9)
    if len(nearby) < 2:
        return False

    coordinates = np.asarray(tree.data[nearby], dtype=float)
    normal = np.asarray([-heading[1], heading[0]])
    offsets = coordinates @ normal

    if tangents is not None:
        local = np.asarray(tangents[nearby], dtype=float)
        lengths = np.linalg.norm(local, axis=1)
        aligned = (lengths > 1e-12) & (np.abs(local @ heading) / np.maximum(lengths, 1e-12)
                                      >= PARALLEL_DOT)
        offsets = offsets[aligned]

    # Consecutive points from a single trace can both be in the search disk;
    # they stay close in the normal direction. Parallel strands do not.
    return len(offsets) >= 2 and float(offsets.max() - offsets.min()) >= MIN_LATERAL_SEPARATION


def candidates(field, path):
    """Return supported, unambiguous observed center-plane points in path order.

    Use a YX path of 65, 129 or 257 samples. Samples are
    taken at path indices 0, 8, ... through the last point. Unsupported or ambiguous samples are
    omitted, leaving index gaps for the caller to split into review groups.
    """
    path = np.asarray(path, dtype=float)
    if (path.ndim != 2 or len(path) not in (65, 129, PATH_LENGTH) or path.shape[1] != 2
            or not np.isfinite(path).all()):
        raise ValueError('Expected a finite YX path with 65, 129 or 257 samples')

    try:
        tree = field.trees[2]
    except (AttributeError, IndexError, TypeError) as exc:
        raise ValueError('Expected a center-plane measurement tree at field.trees[2]') from exc
    if not hasattr(tree, 'query') or not hasattr(tree, 'data') or len(tree.data) == 0:
        raise ValueError('Center-plane measurement tree is empty or invalid')

    tangents = None
    if hasattr(field, 'tangents'):
        try:
            candidate_tangents = np.asarray(field.tangents[2], dtype=float)
            if candidate_tangents.shape == np.asarray(tree.data).shape:
                tangents = candidate_tangents
        except (IndexError, TypeError, ValueError):
            pass

    result = []
    for index in range(0, len(path), PATH_STRIDE):
        point = path[index]
        before = path[max(0, index - 1)]
        after = path[min(len(path) - 1, index + 1)]
        heading = _unit(after - before)
        if heading is None:
            continue

        distance, nearest = tree.query(point, k=1)
        if not np.isfinite(distance) or float(distance) > MAX_DISTANCE:
            continue
        if _ambiguous(tree, tangents, point, heading):
            continue

        observed = np.asarray(tree.data[int(nearest)], dtype=float)
        result.append({'index': int(index), 'y': float(observed[0]), 'x': float(observed[1])})
    return result


def collection(rows, z, *, checked, name='Observed center-plane points', uuid=None):
    """Build one VC pointcollections v1 collection after explicit approval.

    ``rows`` must be one contiguous sampled path group, with adjacent indices
    eight path positions apart. ``checked`` must be the literal boolean True.
    The returned schema deliberately does not include a ``wind_a`` field.
    """
    if checked is not True:
        raise ValueError('Manual approval is required: pass checked=True')
    if not isinstance(name, str) or not name.strip():
        raise ValueError('Collection name must be a non-empty string')
    if not isinstance(z, Real) or isinstance(z, bool) or not isfinite(float(z)):
        raise ValueError('z must be a finite number')

    try:
        rows = list(rows)
    except TypeError as exc:
        raise ValueError('rows must be a non-empty sequence of candidate records') from exc
    if len(rows) < 2:
        raise ValueError('A checked collection needs at least two contiguous points')

    cleaned = []
    for row in rows:
        if not isinstance(row, dict) or not all(k in row for k in ('index', 'y', 'x')):
            raise ValueError('Each row needs integer index and finite y/x coordinates')
        index = row['index']
        if not isinstance(index, Integral) or isinstance(index, bool):
            raise ValueError('Candidate indices must be integers')
        y, x = row['y'], row['x']
        if (not isinstance(y, Real) or isinstance(y, bool) or not isfinite(float(y))
                or not isinstance(x, Real) or isinstance(x, bool) or not isfinite(float(x))):
            raise ValueError('Candidate coordinates must be finite numbers')
        cleaned.append((int(index), float(y), float(x)))

    indices = [row[0] for row in cleaned]
    if any(b - a != PATH_STRIDE for a, b in zip(indices, indices[1:])):
        raise ValueError('Rows must form one contiguous group with no unsupported sample gaps')

    if uuid is None:
        collection_uuid = str(uuid4())
    else:
        if not isinstance(uuid, str):
            raise ValueError('uuid must be a canonical UUID string')
        try:
            collection_uuid = str(UUID(uuid))
        except (ValueError, AttributeError) as exc:
            raise ValueError('uuid must be a canonical UUID string') from exc
        if collection_uuid != uuid:
            raise ValueError('uuid must use canonical lowercase UUID spelling')

    points = {
        str(point_id): {'p': [x, y, float(z)]}
        for point_id, (_, y, x) in enumerate(cleaned, start=1)
    }
    return {
        'vc_pointcollections_json_version': '1',
        'collections': {
            '1': {
                'name': name.strip(),
                'uuid': collection_uuid,
                'metadata': {'winding_is_absolute': False},
                'points': points,
            }
        },
    }
