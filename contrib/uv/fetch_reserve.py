"""Fetch the last check separately from the exploratory set."""
import argparse
import concurrent.futures
from pathlib import Path

from obtain import content
from replay import reserve


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        for i, digest in enumerate(pool.map(lambda k: content(root, k), reserve(root))):
            print(i, digest, flush=True)
