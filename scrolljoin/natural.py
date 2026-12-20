"""Benchmark ribbon and flow on prediction-blind natural track endpoints.

Each center-track endpoint is selected from its eight observed inward samples.
Its target is fixed from one nearest mesh line before either model is run.
The 0.3 ribbon gate determines the per-center review budget; flow reverse and
learned rankings use that same budget. Counts describe mesh agreement only and
do not label physical winding identity.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .confidence import score
from .flow import review_walk
from .patches import densify, intersect, load_patch
from .ribbon import LENGTH, STEP, TraceField, _read, review_gate
from .ribbon_checks import _landing
from .source import unpack_slab


RADIUS = 4.0
TANGENT_COS = 0.9
OFFSETS = np.arange(0, LENGTH + STEP, STEP, dtype=float)


@dataclass
class ReferenceLine:
    points: np.ndarray
    address: np.ndarray
    tree: cKDTree
    patch: str


@dataclass
class Starts:
    """Seed and target arrays; row i refers to the same eligible endpoint."""
    tail: np.ndarray
    tip: np.ndarray
    target: np.ndarray
    reference_id: np.ndarray
    reference_index: np.ndarray
    reference_sign: np.ndarray
    endpoint_id: np.ndarray
    references: tuple[ReferenceLine, ...]
    coverage: dict


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1.e-12)


def _canonical_key(points):
    """Collapse exact same cross-patch lines, including reversed copies."""
    q = np.round(points, 3).astype('<f8', copy=False)
    a, b = q.tobytes(), q[::-1].tobytes()
    return min(a, b)


def _reference_lines(patches, z, native_lines=()):
    """Join patch intersections and optional native line arrays, deduped."""
    lines, seen = [], set()
    for patch in patches:
        for path in intersect(patch, z):
            if len(path) < 2:
                continue
            points = densify(path, spacing=1.0)
            key = _canonical_key(points)
            if key in seen:
                continue
            seen.add(key)
            address = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            lines.append(ReferenceLine(points, address, cKDTree(points), patch.name))
    for name, path in native_lines:
        path = np.asarray(path, dtype=float)
        if (path.ndim != 2 or path.shape[1] != 2 or len(path) < 2
                or not np.isfinite(path).all()):
            raise ValueError('Expected finite native YX reference lines')
        points = densify(path, spacing=1.0)
        key = _canonical_key(points)
        if key in seen:
            continue
        seen.add(key)
        address = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        lines.append(ReferenceLine(points, address, cKDTree(points), str(name)))
    return tuple(lines)


def _all_endpoints(lines):
    """Return each physical center-track end once and mark usable seed chords."""
    tail, tip, inside_to_tip, ids, seedable = [], [], [], [], []
    for row, line in enumerate(lines):
        n = len(line)
        for side in (0, 1):
            endpoint = 0 if side == 0 else n - 1
            has_chord = n >= 9
            if not has_chord:
                inner = line[endpoint]
                history = np.repeat(line[endpoint][None], 9, axis=0)
            elif side == 0:
                inner = line[8]
                history = line[8::-1]
            else:
                inner = line[n - 9]
                history = line[n - 9:]
            tip.append(line[endpoint])
            tail.append(inner)
            inside_to_tip.append(history)
            ids.append((row, side))
            seedable.append(has_chord)
    return (np.asarray(tail, float), np.asarray(tip, float),
            np.asarray(inside_to_tip, float), np.asarray(ids, np.int64),
            np.asarray(seedable, bool))


def collect(slab, patches=(), native_lines=()):
    """Freeze all eligible starts from a decoded slab and loaded mesh patches.

    Filters, in order: nearest reference line within four voxels; oriented tangent
    cosine at least .9; a full 1,024-voxel forward reference; all nine points
    from the eight-sample incoming chord within four voxels of that same line,
    progressing in the outward direction; and the same reference line is the
    nearest mesh line for every incoming point. The last condition rejects
    switches to a nearby opposite layer. Duplicate cross-patch lines are
    collapsed, and an endpoint is never emitted more than once.
    """
    center_z, lines = slab[2][0], slab[2][1]
    refs = _reference_lines(patches, center_z, native_lines)
    tail, tip, history, endpoint_id, seedable = _all_endpoints(lines)
    coverage = {
        'natural_endpoints': int(len(tip)),
        'eight_sample_seed': int(seedable.sum()),
        'nearest_line_within4': 0,
        'tangent_cos_at_least_0.9': 0,
        'reference_has_1024_forward': 0,
        'incoming_8_match_same_line': 0,
        'eligible': 0,
        'unique_reference_lines': len(refs),
    }
    if not refs or not len(tip):
        empty = np.empty((0, 2), float)
        return Starts(empty, empty, np.empty((0, len(OFFSETS), 2), float),
                      np.empty(0, np.int32), np.empty(0, np.int32),
                      np.empty(0, np.int8), np.empty((0, 2), np.int64),
                      refs, coverage)

    point_counts = np.asarray([len(r.points) for r in refs], int)
    all_points = np.concatenate([r.points for r in refs])
    owner = np.repeat(np.arange(len(refs), dtype=np.int32), point_counts)
    local_index = np.concatenate([np.arange(n, dtype=np.int32) for n in point_counts])
    tree = cKDTree(all_points)
    distance, nearest = tree.query(tip, k=1)
    ref_id = owner[nearest]
    ref_index = local_index[nearest]

    # Tangents are evaluated on the chosen line only. Mesh polyline orientation
    # is arbitrary, so align its sign to the observed outward chord.
    cos = np.full(len(tip), -1.0)
    ref_sign = np.ones(len(tip), np.int8)
    enough = np.zeros(len(tip), bool)
    for i in np.flatnonzero(distance <= RADIUS):
        ref = refs[int(ref_id[i])]
        j = int(ref_index[i])
        lo, hi = max(0, j - 4), min(len(ref.points) - 1, j + 4)
        tangent = ref.points[hi] - ref.points[lo]
        norm = np.linalg.norm(tangent)
        if norm <= 1.e-8:
            continue
        dot = float(np.dot(_unit(tip[i] - tail[i]), tangent / norm))
        cos[i] = abs(dot)
        ref_sign[i] = 1 if dot >= 0 else -1
        if cos[i] >= TANGENT_COS:
            coverage['tangent_cos_at_least_0.9'] += 1
            s, k = ref.address, j
            enough[i] = (s[-1] - s[k] >= LENGTH) if ref_sign[i] > 0 else (s[k] >= LENGTH)
            if enough[i]:
                coverage['reference_has_1024_forward'] += 1
    coverage['nearest_line_within4'] = int((distance <= RADIUS).sum())

    # Verify the incoming chord against its assigned reference. A different
    # nearest line anywhere on those nine points is ambiguous layer support.
    candidate = np.flatnonzero(seedable & (distance <= RADIUS)
                               & (cos >= TANGENT_COS) & enough)
    keep = np.zeros(len(tip), bool)
    for i in candidate:
        rid = int(ref_id[i])
        ref = refs[rid]
        d, idx = ref.tree.query(history[i], k=1)
        projected = ref_sign[i] * ref.address[idx]
        monotone = bool(np.all(np.diff(projected) >= -1.0))
        local_match = bool(np.max(d) <= RADIUS and monotone)
        if not local_match:
            continue
        _, global_idx = tree.query(history[i], k=1)
        same_line = bool(np.all(owner[global_idx] == rid))
        if same_line:
            keep[i] = True
            coverage['incoming_8_match_same_line'] += 1
    eligible = np.flatnonzero(keep)
    coverage['eligible'] = int(len(eligible))

    targets = np.empty((len(eligible), len(OFFSETS), 2), float)
    for row, i in enumerate(eligible):
        ref = refs[int(ref_id[i])]
        start_address = ref.address[int(ref_index[i])]
        addresses = start_address + int(ref_sign[i]) * OFFSETS
        # Eligibility above guarantees the requested monotone address span.
        targets[row] = np.column_stack([
            np.interp(addresses, ref.address, ref.points[:, axis]) for axis in range(2)
        ])
    return Starts(tail[eligible], tip[eligible], targets, ref_id[eligible],
                  ref_index[eligible], ref_sign[eligible], endpoint_id[eligible],
                  refs, coverage)


def _arc_metrics(path, reference, start_index, sign):
    """Match the existing nearest-reference 6- and 4-voxel arc checks."""
    d, idx = reference.tree.query(path, k=1)
    expected = reference.address[start_index] + sign * OFFSETS
    local = np.abs(reference.address[idx] - expected) <= 32.0
    within6 = bool(local.all() and d.max(initial=0.0) <= 6.0)
    within4 = bool(local.all() and d.max(initial=0.0) <= 4.0)
    return within6, within4


def _outcomes(path, starts):
    """Return existing arc6/arc4 and arc6 plus _landing strict masks."""
    n = len(starts.tip)
    arc6, arc4 = np.zeros(n, bool), np.zeros(n, bool)
    for i in range(n):
        arc6[i], arc4[i] = _arc_metrics(
            path[i], starts.references[int(starts.reference_id[i])],
            int(starts.reference_index[i]), int(starts.reference_sign[i]))
    landed = _landing(path, starts.target)[1]
    return {'within6': arc6, 'within4': arc4, 'landed': arc6 & landed,
            'strict': arc6 & landed}


def _rank(mask, quality, count, *, higher_first=False):
    ids = np.flatnonzero(mask)
    if (not 0 <= count <= len(ids) or not np.isfinite(quality[ids]).all()):
        raise ValueError('Invalid review count or ranking scores')
    order = np.argsort(-quality[ids] if higher_first else quality[ids], kind='stable')
    selected = np.zeros(len(mask), bool)
    selected[ids[order[:count]]] = True
    return selected


def _counts(outcomes, mask):
    return dict(n=int(mask.sum()),
                strict=int((mask & outcomes['strict']).sum()),
                arc6=int((mask & outcomes['within6']).sum()),
                arc4=int((mask & outcomes['within4']).sum()))


def compare(field, starts):
    """Return aligned outcome arrays for raw gate and fixed-budget flow ranks.

    The 0.3 raw ribbon path supplies only ``original_gate`` and its per-center
    count K. ``flow_reverse`` ranks by the raw parent reverse error from
    ``review_walk``; ``flow_learned`` uses the fixed confidence model. Both
    select K starts in stable order. The target and endpoint eligibility never
    use walk predictions.
    """
    n = len(starts.tip)
    empty = np.empty(0, bool)
    if not n:
        return {
            'coverage': starts.coverage,
            'original': {'within6': empty, 'within4': empty, 'landed': empty,
                         'strict': empty},
            'flow': {'within6': empty, 'within4': empty, 'landed': empty,
                     'strict': empty},
            'original_gate': empty, 'flow_reverse_rank': empty,
            'flow_learned_rank': empty, 'original_reverse': np.empty(0),
            'flow_reverse': np.empty(0), 'flow_weakest': np.empty(0),
            'flow_priority': np.empty(0), 'slots': 0,
        }

    original_path, original_reverse, original_weak = field.grow(
        starts.tail, starts.tip, mode='ribbon')
    original_gate = review_gate(original_reverse, original_weak)
    flow_path, flow_reverse, flow_weak = review_walk(field, starts.tail, starts.tip)
    original = _outcomes(original_path, starts)
    flow = _outcomes(flow_path, starts)
    slots = int(original_gate.sum())
    reverse_rank = _rank(np.ones(n, bool), flow_reverse, slots)
    priority = score(field, flow_path, flow_reverse, corrected=True, mode='flow')
    learned_rank = _rank(np.ones(n, bool), priority, slots, higher_first=True)
    return {
        'coverage': starts.coverage,
        'original': original,
        'flow': flow,
        'original_gate': original_gate,
        'flow_reverse_rank': reverse_rank,
        'flow_learned_rank': learned_rank,
        'original_reverse': original_reverse,
        'flow_reverse': flow_reverse,
        'flow_weakest': flow_weak,
        'flow_priority': priority,
        'slots': slots,
    }


def summarize(record):
    """Produce the per-center report with a common flow review count."""
    original, flow = record['original'], record['flow']
    return {
        **record['coverage'],
        'slots': record['slots'],
        'original_all': _counts(original, np.ones(len(record['original_gate']), bool)),
        'original_gate': _counts(original, record['original_gate']),
        'flow_all': _counts(flow, np.ones(len(record['flow_reverse_rank']), bool)),
        'flow_reverse': _counts(flow, record['flow_reverse_rank']),
        'flow_learned': _counts(flow, record['flow_learned_rank']),
    }


def load_patches(paths):
    return tuple(load_patch(p) for p in sorted(map(Path, paths)))


def from_npz(path, patches=(), native_lines=()):
    """Convenience wrapper: load one packed center and freeze its natural ends."""
    with np.load(path, allow_pickle=False) as pack:
        slab = unpack_slab(pack)
    return slab, collect(slab, patches, native_lines)


def _native_lines(path, z):
    """Read optional sibling lines-Z.npz arrays, preserving surface names."""
    source = Path(path).with_name(f'lines-{z}.npz')
    if not source.is_file():
        raise FileNotFoundError(f'Missing native reference lines: {source}')
    with np.load(source, allow_pickle=False) as pack:
        return [(name.split('_')[0], np.asarray(pack[name], dtype=float))
                for name in pack.files]


def _process(path, patches, include_native):
    slab = _read(path)
    z = slab[2][0]
    native = _native_lines(path, z) if include_native else ()
    starts = collect(slab, patches, native)
    record = compare(TraceField(slab), starts)
    return str(z), summarize(record)


_PATCHES = ()
_NATIVE = False


def _init_worker(patch_dirs, include_native):
    global _PATCHES, _NATIVE
    _PATCHES = load_patches(patch_dirs)
    _NATIVE = include_native


def _worker(path):
    return _process(path, _PATCHES, _NATIVE)


def _add(rows):
    if not rows:
        return {}
    return {key: (_add([row[key] for row in rows]) if isinstance(rows[0][key], dict)
                  else int(sum(row[key] for row in rows))) for key in rows[0]}


def evaluate(folders, patch_dirs=(), *, native_lines=False, workers=1):
    """Evaluate cache folders from one volume on independent reference lines."""
    folders = [Path(folder) for folder in folders]
    patch_dirs = tuple(sorted(map(Path, patch_dirs)))
    if not folders or workers < 1 or (not patch_dirs and not native_lines):
        raise ValueError('Supply cache folders, reference lines and positive workers')
    batches = [sorted(path for path in folder.glob('*.npz')
                      if not path.name.startswith('lines-')) for folder in folders]
    if not all(batches):
        raise ValueError('Every cache folder must contain at least one slab')
    files = sum(batches, [])
    if len({path.stem.rsplit('-', 1)[0] for path in files}) != 1:
        raise ValueError('Use cache folders from one volume')
    seen_sections = set()
    for path in files:
        slab = _read(path)
        depths = [plane[0] for plane in slab]
        if len(depths) != 5 or not np.all(np.diff(depths) == 8):
            raise ValueError('Expected five consecutive planes spaced by eight voxels')
        if seen_sections.intersection(depths):
            raise ValueError('Overlapping or duplicate slab planes')
        seen_sections.update(depths)
        z = slab[2][0]
        if native_lines:
            # Check once before any optional worker pool starts.
            _native_lines(path, z)

    patches = load_patches(patch_dirs)
    if workers == 1:
        records = [_process(path, patches, native_lines) for path in files]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(patch_dirs, native_lines)) as pool:
            records = list(pool.map(_worker, files))
    by_depth = dict(records)
    rows = list(by_depth.values())
    return dict(centers=len(rows), centers_with_eligible=sum(r['eligible'] > 0 for r in rows),
                total=_add(rows), by_depth=by_depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('caches', nargs='+', type=Path)
    parser.add_argument('--patches', nargs='*', type=Path, default=[])
    parser.add_argument('--native-lines', action='store_true',
                        help='also read lines-<center-z>.npz beside each slab')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    try:
        report = evaluate(args.caches, args.patches, native_lines=args.native_lines,
                          workers=args.workers)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    with args.output.open('x', encoding='utf-8') as out:
        out.write(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
