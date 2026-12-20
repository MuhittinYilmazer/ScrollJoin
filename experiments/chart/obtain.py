"""Read a bounded sample of held FR20 evaluation meshes into private storage."""

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request

BASE = "https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/"
FOLDER = "graph_patches/v1/band_graph_4000/"
N = 24


def sample(root):
    scores = [
        json.loads((root / f"scores_s{s}.json").read_bytes())["held_patches"]["patches"]
        for s in (1, 2)
    ]
    size = {k: v["frozen_area"] for k, v in scores[0].items()}
    assert len(size) == 597 and size == {
        k: v["frozen_area"] for k, v in scores[1].items()
    }
    keys = sorted(size, key=lambda k: (-size[k], k))
    sample2 = sorted(keys[N:], key=lambda k: hashlib.sha256(k.encode()).digest())[:N]
    return [keys[:N], sample2]


def content(root, name):
    if not re.fullmatch(r"band-seed[0-9-]+\.tifxyz", name):
        raise ValueError(name)
    path = root / "meshes" / name
    path.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    for part in ("meta.json", "x.tif", "y.tif", "z.tif"):
        file = path / part
        if not file.exists():
            for wait in (0, 1, 3):
                time.sleep(wait)
                try:
                    with urllib.request.urlopen(
                        BASE + FOLDER + name + "/" + part, timeout=30
                    ) as r:
                        b = r.read(300001)
                    if not 40 < len(b) <= 300000:
                        raise ValueError("Unexpected file length")
                    file.write_bytes(b)
                    break
                except OSError:
                    if wait == 3:
                        raise
        h.update(file.read_bytes())
    return h.hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    keys = sum(sample(root), [])
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        for i, digest in enumerate(pool.map(lambda k: content(root, k), keys)):
            print(i, digest, flush=True)


def extra(root):
    first, second = sample(root)
    records = json.loads((root / "scores_s1.json").read_bytes())["held_patches"][
        "patches"
    ]
    rest = set(records) - set(first) - set(second)
    return sorted(rest, key=lambda k: hashlib.sha256(k.encode()).digest())[:N]
