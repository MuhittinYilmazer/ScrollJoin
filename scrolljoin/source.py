"""Read narrowly selected family-0 sections of packed Vesuvius tracks."""
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

VOLUMES = {
    'PHerc0139': '20250728140407',
    'PHerc0814': '20250804134230',
    'PHerc0826': '20250821151701',
    'PHerc0211': '20250821151803',
}
FIRST = tuple(VOLUMES)
FOLLOWUP = {
    'PHerc0483B': '20251124083638',
    'PHerc0175A': '20250521115057',
    'PHerc0813': '20250821151723',
    'PHerc0490A': '20250521151210',
}
VOLUMES.update(FOLLOWUP)
ROOT = 'https://dl.ash2txt.org/datasets/spiral_datasets/'
MIB = 1024**2


class Reader:
    """HTTP range reader with a byte ceiling. Also supports a local .vctracks directory."""
    def __init__(self, budget_mib=1200):
        self.remaining = int(budget_mib*MIB)
        self.transferred = 0

    def read(self, folder, filename, span=None):
        # span is half-open. Never silently fetch a full coordinates file.
        expected = span[1]-span[0] if span is not None else None
        cap = min(self.remaining, 180*MIB)
        if cap <= 0 or (expected is not None and not 0 < expected <= cap):
            raise ValueError('Read exceeds budget or per-file ceiling')
        if filename=='coordinates.i32' and not span:
            raise ValueError('Full coordinate downloads disabled')
        if isinstance(folder, Path):
            with (folder/filename).open('rb') as f:
                if span:
                    f.seek(span[0])
                data = f.read(expected or cap+1)
        else:
            headers = {'Accept-Encoding':'identity'}
            if span:
                headers['Range'] = f'bytes={span[0]}-{span[1]-1}'
            for attempt in range(3):
                try:
                    req = urllib.request.Request(folder+filename, headers=headers)
                    with urllib.request.urlopen(req, timeout=90) as res:
                        if span and (res.status!=206 or not res.headers.get('Content-Range','').startswith(
                                f'bytes {span[0]}-{span[1]-1}/')):
                            raise ValueError('Server did not honor byte range')
                        size = int(res.headers.get('Content-Length','0'))
                        if size>cap:
                            raise ValueError('Response too large')
                        data = res.read((expected or cap)+1)
                        if size and len(data)!=size:
                            raise IOError('Truncated response')
                    break
                except OSError as exc:
                    if attempt==2 or getattr(exc,'code',0) in (401,403,404):
                        raise
                    time.sleep(2+3*attempt)
        self.remaining -= len(data)
        self.transferred += len(data)
        if len(data)>cap or (expected is not None and len(data)!=expected):
            raise ValueError('Unexpected file length')
        return data


def location(scroll):
    v = VOLUMES[scroll]
    return f'{ROOT}{scroll}/{v}/tracks/{scroll}_{v}_surface_m7_L0_th0.2.dbm.vctracks/'


def iter_slabs(reader, folder, quantiles=(.31,.51,.71), centers=None):
    """Return five consecutive XY planes, centered at the nearest available section."""
    off = np.frombuffer(reader.read(folder,'offsets.i64'),'<i8')
    z = np.frombuffer(reader.read(folder,'z_bounds.i32'),'<i4').reshape(-1,2)
    fam = np.frombuffer(reader.read(folder,'family_codes.i8'),np.int8)
    if len(fam)!=len(z) or len(off)!=len(fam)+1 or off[0]!=0 or (off[1:]<off[:-1]).any():
        raise ValueError('Bad index shape or offsets')
    selected = np.flatnonzero((fam==0)&(np.diff(off)>=8))
    zs = z[selected,0]
    unique = np.unique(zs)
    if len(unique)<5:
        raise ValueError('Not enough family-0 planes')
    if centers is None:
        indices = [int(f*(len(unique)-1)) for f in quantiles]
    else:
        indices = [int(np.argmin(np.abs(unique.astype(float)-c))) for c in centers]
    for idx in dict.fromkeys(indices):
        if idx<2 or idx+2>=len(unique):
            raise ValueError('Requested center is too close to the boundary')
        depths = unique[idx-2:idx+3]
        if np.any(np.diff(depths)>16):
            raise ValueError('Planes too far apart')
        pieces, lengths, keys, counts = [], [], [], []
        for plane in depths:
            ids = selected[zs==plane]
            counts.append(len(ids))
            cuts = np.flatnonzero((np.diff(ids)>200)|(off[ids[1:]]-off[ids[:-1]+1]>200000))+1
            if len(cuts)>80:
                raise ValueError('Too many separate ranges')
            for part in np.split(ids,cuts):
                lo,hi = int(off[part[0]]),int(off[part[-1]+1])
                b = reader.read(folder,'coordinates.i32',(lo*12,hi*12))
                buf = np.frombuffer(b,'<i4').reshape(-1,3)
                for track in part:
                    pts = buf[int(off[track])-lo:int(off[track+1])-lo]
                    if not np.all(pts[:,0]==plane):
                        raise ValueError('Not a constant-Z track')
                    pieces.append(pts[:,1:].copy())
                    lengths.append(len(pts))
                    keys.append(track)
        # Delta coding is lossless. The first point in each row is absolute.
        coords = np.concatenate(pieces)
        enc = np.diff(coords,axis=0,prepend=np.zeros((1,2),dtype=np.int32))
        starts = np.cumsum(lengths)-lengths
        enc[starts] = coords[starts]
        if enc.min()>=-32768 and enc.max()<=32767:
            enc = enc.astype(np.int16)
        yield dict(z=depths,counts=np.asarray(counts),lengths=np.asarray(lengths,np.int32),
                   keys=np.asarray(keys,np.int64),yx=enc)


def unpack_slab(s):
    """Validate the packed layout before using counts to partition tracks."""
    try:
        z, counts, lens, keys, yx = (np.asarray(s[name])
                                     for name in ('z', 'counts', 'lengths', 'keys', 'yx'))
    except KeyError as exc:
        raise ValueError('Missing packed slab field') from exc
    if any(a.dtype.kind not in 'iu' for a in (z, counts, lens, keys, yx)):
        raise ValueError('Expected integer slab arrays')
    if z.shape != (5,) or counts.shape != (5,) or not (z[1:] > z[:-1]).all():
        raise ValueError('Expected five ordered planes')
    # Negative counts can overlap slices even when their sum looks correct.
    # Sum as Python integers to avoid wraparound from a malformed uint64 array.
    if (lens.ndim != 1 or keys.shape != lens.shape or yx.ndim != 2 or yx.shape[1] != 2
            or np.any(counts < 0) or np.any(lens < 2)
            or sum(map(int, counts)) != len(lens) or sum(map(int, lens)) != len(yx)):
        raise ValueError('Corrupted slab')
    lens = lens.astype(np.intp, copy=False)
    pts = np.cumsum(yx, axis=0, dtype=np.int64)
    ends = np.cumsum(lens)
    starts = ends - lens
    pts -= np.repeat(pts[starts] - yx[starts].astype(np.int64), lens, axis=0)
    tracks = np.split(pts, ends[:-1])
    edges = np.r_[0, np.cumsum(counts, dtype=np.intp)]
    return [(int(depth), tracks[i:j], keys[i:j]) for depth, i, j in zip(z, edges[:-1], edges[1:])]


def save_slabs(folder, scrolls, budget_mib=1200):
    out = Path(folder)
    out.mkdir(parents=True,exist_ok=True)
    reader = Reader(budget_mib)
    manifest = {}
    for name in scrolls:
        try:
            for pack in iter_slabs(reader,location(name)):
                path = out/f"{name}-{pack['z'][2]}.npz"
                np.savez_compressed(path,**pack)
                manifest[path.name] = [pack['z'].tolist(),pack['counts'].tolist()]
                print(name,pack['z'],pack['counts'],reader.transferred//MIB,'MiB',flush=True)
        except Exception as e:
            manifest[name] = 'ERROR '+repr(e)[:200]
            print(name,manifest[name],flush=True)
    (out/'sections.json').write_text(json.dumps(manifest,indent=2))
    return manifest
