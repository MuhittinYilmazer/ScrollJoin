"""Read complete point blobs from a bounded range of the public AFV SQLite store.
The 4 kiB table-leaf pages mix several record types. Only accept the blocks
schema (nil primary key, integer fiber id, integer first segment and XYZ blob).
Never try to decode a record with an overflow page.
"""

import numpy as np
from assets import DATA, FIBER_MB, verified_bytes


def vint(page, cursor):
    n = 0
    for k in range(8):
        b = page[cursor]
        cursor += 1
        n = (n << 7) + (b & 127)
        if b < 128:
            return n, cursor
    return (n << 8) + page[cursor], cursor + 1


def blocks(buf):
    raw = memoryview(buf)
    for beg in range(0, len(raw) - 4095, 4096):
        page = raw[beg : beg + 4096]
        if page[0] != 13:
            continue
        nc = int.from_bytes(page[3:5], "big")
        if nc > 800:
            continue
        for start in np.frombuffer(page, dtype=">u2", count=nc, offset=8):
            try:
                n, off = vint(page, int(start))
                _row, off = vint(page, off)
                if n > 4061 or n < 48 or off + n > 4096:
                    continue
                head, p = vint(page, off)
                if not 5 <= head <= 8:
                    continue
                keys = []
                while p < off + head:
                    v, p = vint(page, p)
                    keys.append(v)
                if (
                    len(keys) != 4
                    or keys[0]
                    or not 1 <= keys[1] <= 6
                    or keys[2] not in (1, 2, 3, 4, 8, 9)
                ):
                    continue
                if keys[-1] < 108 or (keys[-1] - 12) % 48:
                    continue
                ni = (0, 1, 2, 3, 4, 6, 8, 8, 0, 0)
                nf, ns = ni[keys[1]], ni[keys[2]]
                fid = int.from_bytes(page[p : p + nf], "big", signed=True)
                p += nf
                first = int.from_bytes(page[p : p + ns], "big", signed=True) if ns else keys[2] - 8
                p += ns
                if off + n != p + (keys[-1] - 12) // 2 or not (fid > 0 and first >= 0):
                    continue
                pts = np.frombuffer(page[p : off + n], dtype="<f8").reshape(-1, 3)
                if np.all((pts >= 0) & (pts < 8e4)) and pts[:, 2].min() > 24000:
                    # AFV metadata gives XYZ at 2.4 µm. Fit inputs use ZYX at 9.6 µm.
                    yield fid, first, pts[:, ::-1].astype("f4") / 4.0
            except (IndexError, ValueError):
                continue


def fiber_strips(root, center):
    strips = []
    for n in FIBER_MB:
        block = verified_bytes(root / f"fiber-{n}.bin", DATA["fiber_ranges"][str(n)])
        for _, _, p in blocks(block):
            relevant = np.flatnonzero((p[:, 0] >= center - 20) & (p[:, 0] < center + 20))
            if len(relevant) < 2:
                continue
            for run in np.split(relevant, np.flatnonzero(np.diff(relevant) > 1) + 1):
                if len(run) < 2:
                    continue
                q = p[run]
                d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
                if d[-1] < 40:
                    continue
                ix = np.searchsorted(d, np.linspace(0, d[-1], int(d[-1] / 40) + 1))
                strips.append(q[ix])
    return strips
