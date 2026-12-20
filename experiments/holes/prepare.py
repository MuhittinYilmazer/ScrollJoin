"""Stage two original Villa source files privately after verifying their Git IDs."""

import hashlib
from pathlib import Path

from scrolljoin.source import Reader

ROOT = "https://raw.githubusercontent.com/ScrollPrize/villa/728f25be9a086c530cfaed82836b3da0036dc1db/volume-cartographer/core/"
FILES = {
    "src/InpaintSurface.cpp": "82ba1440b72f2178b8db36482aaaad3dfe29906f",
    "include/vc/core/util/InpaintSurface.hpp": "ade0d2691cc1ddf5a6e7bcd9b6f4ee7ca48d7de5",
}


def main():
    for name, expected in FILES.items():
        p = Path(__file__).resolve().parent / "upstream" / name.split("/", 1)[1]
        data = p.read_bytes() if p.exists() else Reader(1).read(ROOT, name)
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != expected:
            raise ValueError(f"Unexpected contents for {name}")
        if not p.exists():
            p.parent.mkdir(exist_ok=True, parents=True)
            with p.open("xb") as out:
                out.write(data)
        print(name, expected)


if __name__ == "__main__":
    main()
