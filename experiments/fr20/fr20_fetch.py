"""Fetch only the FR20 inference weights and official evaluation inputs.

Each local file is verified against a fixed SHA256. Only the known tensor
intervals are requested. This script never deserializes checkpoint objects.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import fr20
import numpy as np


def state_digest(blob):
    """Villa checkpoint_io.model_state_sha256 for this run's live tensor bank."""
    raw = np.memmap(blob, dtype=np.uint8, mode="r")
    h = hashlib.sha256(f"z_window|{fr20.Z_BEGIN}|{fr20.Z_END}\n".encode())
    for name, offset, dtype, shape in sorted(fr20.LAYOUT):
        dt = np.dtype(dtype)
        h.update(f"live/{name}|torch.{dt.name}|{shape}\n".encode())
        size = int(np.prod(shape)) * dt.itemsize
        h.update(raw[offset : offset + size])
    return h.hexdigest()


def request_bytes(entry, start, stop):
    size = stop - start
    headers = {"Accept-Encoding": "identity"}
    if "start" in entry:
        headers["Range"] = f"bytes={start}-{stop - 1}"
    url = fr20.BASE + entry["path"]
    for retry in range(4):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=90
            ) as reply:
                if "start" in entry:
                    expected = f"bytes {start}-{stop - 1}/{entry['full_bytes']}"
                    if (
                        reply.status != 206
                        or reply.headers.get("Content-Range") != expected
                    ):
                        raise OSError(f"Expected byte range {expected} for {url}")
                raw = reply.read(size + 1)
                if len(raw) != size:
                    raise OSError(f"Expected {size} bytes from {url}, got {len(raw)}")
                return raw
        except (urllib.error.URLError, OSError) as exc:
            if retry == 3:
                raise RuntimeError(
                    f"Could not fetch {url} at [{start},{stop})"
                ) from exc
            time.sleep(2**retry)


def verify(path, entry):
    if path.stat().st_size != entry["bytes"] or fr20.sha256(path) != entry["sha256"]:
        raise ValueError(f"Unexpected file size or hash for {path}")
    if "state_sha256" in entry and state_digest(path) != entry["state_sha256"]:
        raise ValueError(f"Unexpected model state for {path}")


def fetch_one(path, entry, workers, offline):
    if path.exists() or offline:
        verify(path, entry)
        return
    start = entry.get("start", 0)
    stop = entry.get("stop", entry["bytes"])
    block = 12 * 1024 * 1024
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open("wb") as out:
            if stop - start <= block:
                out.write(request_bytes(entry, start, stop))
            else:
                with concurrent.futures.ThreadPoolExecutor(workers) as pool:
                    for pos in range(start, stop, workers * block):
                        batch = [
                            pool.submit(request_bytes, entry, i, min(stop, i + block))
                            for i in range(pos, min(stop, pos + workers * block), block)
                        ]
                        for future in batch:
                            out.write(future.result())
        verify(tmp, entry)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=fr20.DEFAULT_DIR)
    parser.add_argument(
        "--seed", type=int, choices=[1, 2], help="Only one seed (default both)"
    )
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument(
        "--models-only", action="store_true", help="Skip evaluation files"
    )
    parser.add_argument(
        "--offline", action="store_true", help="Only verify local files"
    )
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("fr20_provenance.json").read_bytes())
    if manifest["base"] != fr20.BASE:
        raise ValueError("Dataset mismatch")
    if not args.offline:
        args.data_dir.mkdir(parents=True, exist_ok=True)
    table = manifest["files"]
    names = ["umbilicus.json"]
    for i in [args.seed] if args.seed else [1, 2]:
        names.append(f"s{i}.bin")
        if not args.models_only:
            names.append(f"scores_s{i}.json")
    if not args.models_only:
        names.append("anchors_held_records.json")
        names.extend(f"{fr20.LINE_PREFIX}{s}.json" for s in fr20.LINE_IDS)

    def fetch(name):
        fetch_one(args.data_dir / name, table[name], args.workers, args.offline)

    for name in names:
        if name.endswith(".bin"):
            fetch(name)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(fetch, [n for n in names if not n.endswith(".bin")]))
    print(
        f"Checked {len(names)} files, {sum(table[n]['bytes'] for n in names):,} bytes in {args.data_dir}"
    )


if __name__ == "__main__":
    main()
