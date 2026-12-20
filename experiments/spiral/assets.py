"""Fetch pinned villa sources and bounded Paris4 inputs in a new private directory."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from scrolljoin.paris import BASE, TRACKS
from scrolljoin.source import Reader, iter_slabs

VILLA = "728f25be9a086c530cfaed82836b3da0036dc1db"
SOURCE = f"https://raw.githubusercontent.com/ScrollPrize/villa/{VILLA}/spiral-fitting/"
CENTERS = (10340, 10604)
HERE = Path(__file__).resolve().parent
VILLA_FILES = json.loads((HERE / "villa-sha256.json").read_text())
DATA = json.loads((HERE / "inputs-sha256.json").read_text())
FIBER_MB = (4240, 4420, 4576, 4720)
MIB = 1024**2


def check(buf, expected, label):
    if hashlib.sha256(buf).hexdigest() != expected:
        raise ValueError(
            f"Unexpected digest for {label}. Check upstream changes before proceeding."
        )


def verified_bytes(path, expected, download=None):
    if path.exists():
        buf = path.read_bytes()
        check(buf, expected, path)
    elif download is not None:
        buf = download()
        check(buf, expected, path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(buf)
        print("Saved", path.name, len(buf), flush=True)
    else:
        raise FileNotFoundError(path)
    return buf


def verify_villa():
    directory = Path("upstream").resolve()
    for name, digest in VILLA_FILES.items():
        verified_bytes(directory / name, digest)
    sys.path.insert(0, str(directory))
    return directory


def slab_hash(pack):
    digest = hashlib.sha256()
    for name in ("z", "counts", "lengths", "keys", "yx"):
        a = np.asarray(pack[name])
        digest.update(f"{name}:{a.dtype.str}:{a.shape}:".encode())
        digest.update(a.tobytes(order="C"))
    return digest.hexdigest()


def verify_slab(path, center):
    with np.load(path, allow_pickle=False) as pack:
        if slab_hash(pack) != DATA["slabs"][str(center)]:
            raise ValueError(f"Unexpected slab at {center}")


def acquire():
    reader = Reader(1600)
    up = Path("upstream")
    data = Path("data")
    for name, digest in VILLA_FILES.items():
        verified_bytes(up / name, digest, lambda name=name: reader.read(SOURCE, name))
    for name, digest in DATA["files"].items():
        verified_bytes(data / name, digest, lambda name=name: reader.read(BASE, name))

    root = data / "winding_inference"
    manifest = json.loads((root / "manifest.json").read_text())
    for shard in manifest["shards"]:
        for arr in shard["arrays"].values():
            name = f"winding_inference/{shard['name']}/{arr['file']}"
            if not re.fullmatch(r"winding_inference/shard_[0-9]+/[a-z_]+\.npy", name):
                raise ValueError("Unexpected array path")
            verified_bytes(data / name, arr["sha256"], lambda name=name: reader.read(BASE, name))
    for n in FIBER_MB:
        verified_bytes(
            data / f"fiber-{n}.bin",
            DATA["fiber_ranges"][str(n)],
            lambda n=n: reader.read(BASE, "fibers.afv", (n * MIB, (n + 24) * MIB)),
        )

    needed = [z for z in CENTERS if not (data / f"Paris4-{z}.npz").exists()]
    if needed:
        for pack in iter_slabs(reader, TRACKS, centers=needed):
            z = int(pack["z"][2])
            if z not in needed or slab_hash(pack) != DATA["slabs"][str(z)]:
                raise ValueError(f"Slab does not match the recorded experiment at {z}")
            with (data / f"Paris4-{z}.npz").open("xb") as f:
                np.savez_compressed(f, **pack)
    verify_villa()
    for z in CENTERS:
        verify_slab(data / f"Paris4-{z}.npz", z)
    print("Pinned sources and data verified.", reader.transferred, "new bytes.")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    acquire()
