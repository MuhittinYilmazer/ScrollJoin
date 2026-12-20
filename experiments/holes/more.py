import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scrolljoin.sections import sources
from volumes import fetch

if __name__ == "__main__":
    jobs = [
        (url, Path(sys.argv[1]) / f"{scan}_{i}", name)
        for scan in ("PHerc0814", "PHerc0139")
        for i, url in sources(scan)
        if "_copy" not in url
        for name in ("x.tif", "y.tif", "z.tif", "meta.json")
    ]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, jobs))
