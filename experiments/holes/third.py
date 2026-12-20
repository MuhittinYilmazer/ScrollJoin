"""PHerc0009B replication. Use a private data folder for the four public files."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import villa
from screen import pair
from scrolljoin.native import ROOT
from volumes import fetch

URL = (
    ROOT
    + "PHerc0009B/segments/20250919130642-auto_grown_20250919060642061/mesh/20250919130642-on-20250521125136-8.64um.tifxyz/"
)

if __name__ == "__main__":
    root = Path(sys.argv[1])
    with ThreadPoolExecutor(4) as ex:
        list(
            ex.map(
                fetch,
                [(URL, root, s) for s in ["x.tif", "y.tif", "z.tif", "meta.json"]],
            )
        )
    villa._load_native()
    rows = []
    for n, cap in enumerate((1.5, 2.0, 3.0)):
        row = pair((n, root.name, root.parent), cap)
        row["cap"] = cap
        row["recall"] = row["skip"] / row["fail"] if row["fail"] else None
        for k in ("cpu", "wall"):
            row["speed_" + k] = row["base"][k] / row["trial"][k]
        rows.append(row)
        print(cap, row["fail"], row["skip"], row["parity"], file=sys.stderr, flush=True)
    a = rows[0]
    passed = bool(
        all(r["parity"] for r in rows)
        and a["recall"]
        and a["recall"] >= 0.75
        and min(a["speed_cpu"], a["speed_wall"]) >= 1.25
    )
    print(json.dumps({"passed": passed, "rows": rows}, indent=2))
