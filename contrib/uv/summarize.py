"""Publish counts only. The replay arrays contain private per-quad decisions."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(root, group, turns):
    def read(side, angle):
        with np.load(root / (side + group) / f"r{angle}.npz") as f:
            return dict(f)

    a = read("env", 0)
    b = read("post", 0)
    assert np.array_equal(a["seams"], b["seams"])
    assert np.array_equal(a["max_step"], b["max_step"])

    def stats(side, x):
        rotations = {}
        for angle in turns:
            y = read(side, angle)
            rotations[angle * 90] = {
                k: int((x[k] != y[k]).sum()) for k in ("target", "hit", "eligible")
            }
            keep_x = x["eligible"] & (x["bad"] == 0)
            keep_y = y["eligible"] & (y["bad"] == 0)
            rotations[angle * 90]["guard_gate_changes"] = int((keep_x != keep_y).sum())
            rotations[angle * 90]["conflicts"] = int(y["bad"].sum())
        return dict(eligible=int(x["eligible"].sum()), conflicts=int(x["bad"].sum()),
                    affected=int((x["bad"] > 0).sum()),
                    affected_eligible=int(((x["bad"] > 0) & x["eligible"]).sum()),
                    strict=int(x["hit"].sum()), changes=rotations)

    return dict(patches=len(a["eligible"]), seam_edges=int(a["seams"].sum()),
                max_wrapped_step_turns=float(a["max_step"].max()),
                original=stats("env", a), patched=stats("post", b),
                newly_eligible=int((~a["eligible"] & b["eligible"]).sum()),
                no_longer_eligible=int((a["eligible"] & ~b["eligible"]).sum()),
                strict_gained=int((~a["hit"] & b["hit"]).sum()),
                strict_lost=int((a["hit"] & ~b["hit"]).sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    records = {name: compare(root, name, (1,) if name.startswith("r") else (1, 2, 3))
               for name in ("1", "2", "r1", "r2", "paris")}
    print(json.dumps(records, indent=2))
