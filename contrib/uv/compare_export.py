"""Compare serialized tifxyz coordinates and ignore generated UUIDs."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read(path):
    return np.stack([np.asarray(Image.open(path / f"{a}.tif"))
                     for a in "zyx"], axis=-1)


def compare(before, after):
    folders = [root / "meshes/mesh" for root in (before, after)]
    names = [set(x.name for x in p.iterdir() if x.is_dir()) for p in folders]
    assert names[0] == names[1] and names[0]
    result = dict(plain_changed=0, spliced_changed=0, lost=0, gained=0,
                  largest_L0_displacement=0.0, by_winding={})
    for name in sorted(names[0]):
        a, b = (read(p / name) for p in folders)
        assert a.shape == b.shape
        moved = np.any(a != b, axis=-1)
        if not name.endswith("_spliced"):
            result["plain_changed"] += int(moved.sum())
            continue
        if not moved.any():
            continue
        result["by_winding"][name] = int(moved.sum())
        result["spliced_changed"] += int(moved.sum())
        va, vb = [np.any(v != -1, axis=-1) for v in (a, b)]
        result["lost"] += int((va & ~vb).sum())
        result["gained"] += int((vb & ~va).sum())
        common = va & vb & moved
        if common.any():
            d = np.linalg.norm(a[common] - b[common], axis=-1)
            result["largest_L0_displacement"] = max(
                result["largest_L0_displacement"], float(d.max()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.before, args.after), indent=2))
