"""Complete the same list of non-alternate XYZ meshes for local tests."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scrolljoin.native import Reader, sources


def fetch(job):
    url, folder, name = job
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    if not p.exists():
        p.write_bytes(Reader().read(url, name))


if __name__ == "__main__":
    jobs = [
        (url, Path(sys.argv[1]) / f"{scan}_{i}", name)
        for scan in ("PHerc0814", "PHerc0139", "PHerc0211")
        for i, url in sources(scan, single=True)
        for name in ("x.tif", "y.tif", "z.tif", "meta.json")
    ]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, jobs))
