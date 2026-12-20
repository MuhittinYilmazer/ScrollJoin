"""Read just the public TIFF strips required here, or check a local copy."""

import argparse
import hashlib
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEPTHS = (26, 30, 34, 38)
# Public source, width, row origin, row count, uncompressed strip offset and dtype.
SOURCES = {
    1: ("PHercParis2Fr47", 6330, 400, 7360, 262, ">u2"),
    3: ("PHercParis1Fr34", 5249, 0, 7600, 8, "<u2"),
}
KNOWN = Path(__file__).with_name("checksums.json")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def acquire(n, directory, check_only=False):
    name, w, y0, h, base, _ = SOURCES[n]
    url = (
        f"https://dl.ash2txt.org/fragments/Frag{n}/{name}.volpkg/"
        "working/54keV_exposed_surface/"
    )
    path = Path(directory) / str(n)
    path.mkdir(exist_ok=True, parents=True)
    hashes = json.loads(KNOWN.read_text())
    start = base + 2 * w * y0
    size = 2 * w * h
    end = start + size - 1
    if n == 3 and len(DEPTHS) * size + 4_000_000 > 330_000_000:
        raise ValueError("Transfer exceeds 330 MB")

    def one(item):
        is_ct = isinstance(item, int)
        dest = path / (f"{item}.bin" if is_ct else item)
        expected = hashes[str(n)][dest.name]
        if dest.exists():
            if is_ct and dest.stat().st_size != size:
                raise ValueError(f"Unexpected data size in {dest}")
            got = digest(dest)
        else:
            if check_only:
                raise FileNotFoundError(dest)
            part = dest.with_suffix(dest.suffix + ".part")
            headers = {"Range": f"bytes={start}-{end}"} if is_ct else {}
            urlpart = f"surface_volume/{item}.tif" if is_ct else item
            request = urllib.request.Request(url + urlpart, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as stream:
                if is_ct and (
                    stream.status != 206
                    or not re.fullmatch(
                        rf"bytes {start}-{end}/[0-9]+",
                        stream.headers.get("Content-Range", ""),
                    )
                ):
                    raise ValueError("Server did not return the requested byte range")
                count = 0
                with part.open("wb") as out:
                    while data := stream.read(1024 * 1024):
                        count += len(data)
                        if count > (size if is_ct else 2_000_000):
                            raise ValueError("Unexpected response size")
                        out.write(data)
            if is_ct and count != size:
                raise ValueError("Truncated download")
            got = digest(part)
            if got != expected:
                raise ValueError(f"Digest mismatch for {part}")
            os.replace(part, dest)
        if got != expected:
            raise ValueError(f"Digest mismatch for {dest}")
        return dest.name, got

    with ThreadPoolExecutor(2) as workers:
        return dict(workers.map(one, [*DEPTHS, "mask.png", "inklabels.png"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--fragment", type=int, choices=[1, 3], required=True)
    args = parser.parse_args()
    acquire(args.fragment, args.data, args.check_only)
    print(f"Frag{args.fragment} verified")
