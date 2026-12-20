"""Read only the center-plane candidate crossings from official NPZ sidecars."""
import argparse
import io
from pathlib import Path
import struct
import urllib.request
import zipfile

import numpy as np

from .paris import TRACKS
from .source import Reader, location


class _Tail(io.BytesIO):
    """Present the final 64 KiB at its true offsets, including ZIP64 records."""
    def __init__(self, data, size):
        super().__init__(data)
        self.offset = size - len(data)

    def tell(self):
        return self.offset + super().tell()

    def seek(self, pos, whence=0):
        super().seek(pos-self.offset if whence == 0 else pos, whence)
        return self.tell()


def _layout(reader, url, size):
    tail = reader.read(url, '', (max(0, size-65536), size))
    arrays = {}
    with zipfile.ZipFile(_Tail(tail, size)) as archive:
        for key in ('source_ids', 'offsets', 'self_local', 'partners', 'positions'):
            info = archive.getinfo(key + '.npy')
            if info.compress_type != zipfile.ZIP_STORED:
                raise ValueError('Expected an uncompressed NPZ')
            start = info.header_offset
            header = reader.read(url, '', (start, min(size, start+512)))
            if header[:4] != b'PK\x03\x04':
                raise ValueError('Invalid ZIP local header')
            stream = io.BytesIO(header)
            stream.seek(30 + sum(struct.unpack_from('<HH', header, 26)))
            payload = stream.tell()
            if np.lib.format.read_magic(stream) != (1, 0):
                raise ValueError('Expected NPY format 1.0')
            shape, order, dtype = np.lib.format.read_array_header_1_0(stream)
            if (len(shape) != 1 or order or dtype.kind not in ('f' if key == 'positions' else 'iu')
                    or stream.tell() - payload + shape[0]*dtype.itemsize != info.file_size):
                raise ValueError('Unexpected NPY layout')
            arrays[key] = (start + stream.tell(), shape[0], dtype)
    return arrays


def acquire(scan, folder, output):
    files = sorted(Path(folder).glob(f'{scan}-*.npz'))
    if not files:
        raise ValueError('No matching slabs')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    root = TRACKS if scan == 'Paris4' else location(scan)
    url = root.removesuffix('.vctracks/') + '.crossings.npz'
    req = urllib.request.Request(url, headers={'Range': 'bytes=0-1023', 'Accept-Encoding': 'identity'})
    with urllib.request.urlopen(req, timeout=60) as response:
        if response.status != 206:
            raise ValueError('Expected byte range support')
        size = int(response.headers['Content-Range'].split('/')[1])
    reader = Reader(300)
    arrays = _layout(reader, url, size)
    family = np.frombuffer(reader.read(root, 'family_codes.i8'), np.int8)
    if len(family) != arrays['source_ids'][1]:
        raise ValueError('Crossing and track row counts differ')

    def part(key, lo, hi):
        a, n, d = arrays[key]
        if not 0 <= lo <= hi <= n:
            raise ValueError('Invalid crossing offsets')
        if hi == lo:
            return np.empty(0, d)
        span = (a + lo*d.itemsize, a + hi*d.itemsize)
        return np.frombuffer(reader.read(url, '', span), d)

    for path in files:
        with np.load(path, allow_pickle=False) as data:
            lo, hi = data['counts'].cumsum()[1:3]
            keys = data['keys'][lo:hi]
            z = int(data['z'][2])
        a, b = int(keys[0]), int(keys[-1])+1
        if np.any(keys[1:] <= keys[:-1]) or b-a > 100000:
            raise ValueError('Expected sorted, nearby rows')
        source = np.frombuffer(reader.read(root, 'source_ids.u64', (8*a, 8*b)), '<u8')
        if not np.array_equal(part('source_ids', a, b), source):
            raise ValueError('Crossing and track IDs differ')
        off = part('offsets', a, b+1)
        if (off[1:] < off[:-1]).any():
            raise ValueError('Invalid crossing index')
        left, right = int(off[0]), int(off[-1])
        local, pos, partner = (part(k, left, right) for k in ('self_local', 'positions', 'partners'))
        if (partner < 0).any() or (partner >= len(family)).any():
            raise ValueError('Invalid crossing partner')
        use = family[partner] == 1
        offsets = np.r_[0, np.cumsum(use)][off-left]
        with (output/f'index-{z}.npz').open('xb') as out:
            np.savez_compressed(out, first=a, offsets=offsets, local=local[use], positions=pos[use])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scan', choices=('Paris4', 'PHerc0139', 'PHerc0814'))
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    acquire(args.scan, args.folder, args.output)


if __name__ == '__main__':
    main()
