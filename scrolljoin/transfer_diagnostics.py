"""Post hoc diagnostics at the original natural-end slots. No ranking changes."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .natural import _native_lines, collect, load_patches
from .progress import PADDING, smooth_walk
from .ribbon import LENGTH, STEP, TraceField, _dot, _read, _unit, review_gate
from .transfer_audit import _diagnose, _failure


def measure(slab, s):
    if not len(s.tip):
        return
    field = TraceField(slab)
    full, support = field._walk(s.tail, s.tip, 'ribbon', length=LENGTH + PADDING)
    raw = full[:, :LENGTH // STEP + 1]
    back = field._walk(2*raw[:, -1] - raw[:, -5], raw[:, -1], 'ribbon')[0]
    reverse = np.linalg.norm(raw - back[:, ::-1], axis=2).max(1)
    weak = np.lib.stride_tricks.sliding_window_view(support[:, :LENGTH // STEP],
                                                    8, axis=1).mean(2).min(1)
    keep = review_gate(reverse, weak)
    if not keep.any():
        return
    fields = ('tail', 'tip', 'target', 'reference_id', 'reference_index',
              'reference_sign', 'endpoint_id')
    s = replace(s, **{name: getattr(s, name)[keep] for name in fields})
    f, support = field._walk(s.tail, s.tip, 'flow', length=LENGTH + PADDING)
    old, ribbon, flow = raw[keep], smooth_walk(full[keep]), smooth_walk(f)
    support = np.lib.stride_tricks.sliding_window_view(support[:, :LENGTH // STEP],
                                                       8, axis=1).mean(2).min(1)
    chord = s.target[:, 8:] - s.target[:, :-8]
    turns = np.arccos(np.clip(_dot(_unit(chord[:, 8:]), _unit(chord[:, :-8])), -1., 1.))
    d = field.trees[2].query(s.target)[0]
    incoming, peak = [], []
    for i, (row, side) in enumerate(s.endpoint_id):
        line = slab[2][1][row]
        ref = s.references[s.reference_id[i]]
        incoming.append(ref.tree.query(line[-9:] if side else line[:9])[0].mean())
        distance, idx = ref.tree.query(flow[i])
        peak.append(ref.address[idx[distance.argmax()]])
    data = dict(z=np.full(len(flow), field.z), ref=s.reference_id, peak=np.array(peak),
                incoming=np.array(incoming), turn=np.rad2deg(turns).mean(1), support=support,
                center=d.mean(1), missing=(d > 6.).mean(1), near=(d <= 2.).mean(1),
                reference_shortening=32. - np.linalg.norm(chord, axis=2).mean(1))
    tangent = _unit(s.target[:, -1] - s.target[:, -5])
    for name, path in [('old', old), ('corrected', ribbon), ('flow', flow)]:
        error = _diagnose(path, s)
        data[name] = _failure(error) == 0
        data[name + '_arc'] = (error[0] <= 32.) & (error[1] <= 6.)
        data[name + '_along'] = _dot(path[:, -1] - s.target[:, -1], tangent)
        data[name + '_max'] = error[1]
    data['old_shortening'] = 32. - np.linalg.norm(old[:, 8:] - old[:, :-8], axis=2).mean(1)
    return data


def read(folder, patches=()):
    patches = load_patches(patches)
    rows, seen = [], set()
    for path in sorted(Path(folder).glob('*.npz')):
        if path.name.startswith('lines-'):
            continue
        slab = _read(path)
        z = slab[2][0]
        if z in seen:
            raise ValueError('Duplicate depth')
        seen.add(z)
        native = () if patches else _native_lines(path, z)
        row = measure(slab, collect(slab, patches, native))
        if row is not None:
            rows.append(row)
    if not rows:
        raise ValueError('No original review slots')
    return {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}


FEATURES = ('turn', 'incoming', 'near', 'support')
METHODS = ('old', 'corrected', 'flow')


def _describe(r, weights):
    common = r['old_arc'] & r['corrected_arc'] & r['flow_arc']
    lost = r['old'] & ~r['flow']
    locations = np.column_stack((r['z'], r['ref']))
    unique, counts = np.unique(locations[lost], axis=0, return_counts=True)
    cluster = {}
    if len(unique):
        z, ref = unique[counts.argmax()]
        group = lost & (r['z'] == z) & (r['ref'] == ref)
        cluster = dict(depth=int(z), losses=int(group.sum()),
                       peak_span=round(float(np.ptp(r['peak'][group])), 2),
                       distance_ranges={m: np.round([r[m+'_max'][group].min(),
                                                     r[m+'_max'][group].max()], 2).tolist()
                                        for m in METHODS})
    medians = {k: round(float(np.median(r[k])), 4) for k in
               FEATURES + ('center', 'missing', 'reference_shortening', 'old_shortening')}
    return dict(n=len(lost), medians=medians, biggest_loss_group=cluster,
                strict={m: int(r[m].sum()) for m in METHODS},
                arc={m: int(r[m+'_arc'].sum()) for m in METHODS},
                common_strict={m: int(r[m][common].sum()) for m in METHODS},
                matched_percent={m: round(float(np.average(r[m], weights=weights)*100), 2)
                                 for m in METHODS}, common_arcs=int(common.sum()),
                lag={m: round(float(np.median(r[m+'_along'][common])), 2)
                     if common.any() else None for m in METHODS})


def compare(paris, native):
    """Give each common stratum the smaller of its two counts in both scans."""
    x, y = [np.column_stack([r[k] for k in FEATURES]) for r in (paris, native)]
    cut = np.median(np.vstack((x, y)), axis=0)
    bins = [(v > cut) @ (2**np.arange(len(cut))) for v in (x, y)]
    counts = [np.bincount(b, minlength=2**len(cut)) for b in bins]
    common = np.minimum(*counts)
    if not common.any():
        raise ValueError('No common strata')
    weights = [common[b] / n[b] for b, n in zip(bins, counts)]
    return dict(matched_mass=int(common.sum()), pooled_medians=dict(zip(FEATURES, cut.tolist())),
                Paris4=_describe(paris, weights[0]), PHerc0139=_describe(native, weights[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paris', type=Path)
    parser.add_argument('native', type=Path)
    parser.add_argument('--patches', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    print(json.dumps(compare(read(args.paris, args.patches), read(args.native)),
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
