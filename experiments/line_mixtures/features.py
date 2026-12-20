"""Extract local multiscale CT texture features on a regular grid."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from fetch import DEPTHS, SOURCES


def moments(v):
    h, w = v.shape
    return v.reshape(h // 4, 4, w // 4, 4).mean((1, 3))


def sample(m):
    return m[2::4, 2::4]


def filt(v, w):
    return ndi.uniform_filter(v, size=w)


def norm(v):
    return np.sqrt(np.maximum(v, 0))


def grad(v, ax):
    return v - np.roll(v, 1, axis=ax)


def extract(path, fragment):
    _, full_width, start, h, _, dtype = SOURCES[fragment]
    # Read extra source material around the requested training column for valid convolutions.
    left, right = (448, 3856) if fragment == 1 else (0, 5248)
    cols = slice(left, right)

    def binary(name):
        with Image.open(path / (name + ".png")) as im:
            region = im.crop((left, start, right, start + h))
            return np.asarray(region.convert("L")) > 127

    y, x = np.meshgrid(
        np.arange(10, h, 16), np.arange(left + 10, right, 16), indexing="ij"
    )
    valid = sample(ndi.minimum_filter(moments(binary("mask")) == 1, size=71))
    valid &= (x >= left + 140) & (x < right - 140) & (y >= 140) & (y < h - 140)
    if fragment == 1:
        valid &= (x >= 600) & (x < 3700)
    labels = binary("inklabels")[10::16, 10::16]
    out = []

    def add(v):
        out.append(sample(v)[valid].astype("f"))

    def multiscale(a, d=None):
        a2 = a * a
        gx = grad(a, 1)
        gy = grad(a, 0)
        fine = a - filt(a, 3)
        mid = filt(a, 3) - filt(a, 9)
        for w in [9, 27]:
            mu = filt(a, w)
            std = norm(filt(a2, w) - mu * mu)
            add(mu)
            add(std)
            add(filt(abs(fine), w))
            add(filt(abs(mid), w))
            for v in [gx, gy]:
                add(filt(abs(v), w))
                add(norm(filt(v * v, w)))
            var = filt(a2, w)
            add((filt(a2 * a, w) - mu * (3 * var - 2 * mu**2)) / (std + 0.03) ** 3)
            add(ndi.maximum_filter(a, w))
            add(ndi.minimum_filter(a, w))
            if d is not None:
                add(filt(d, w))
                add(ndi.maximum_filter(d, w))
        add(filt(a, 9) - filt(a, 53))
        add(filt(abs(fine), 9) - filt(abs(fine), 53))

    prev = None
    stack = []
    for i in DEPTHS:
        raw = (
            np.memmap(path / f"{i}.bin", dtype=dtype, shape=(h, full_width), mode="r")[
                :, cols
            ].astype("f")
            / 16384
        )
        a = moments(raw)
        d = norm(moments(raw * raw) - a * a)
        del raw
        multiscale(a, d)
        if prev is not None:
            multiscale(a - prev)
            for w in (9, 27):
                add(filt(a * prev, w) - filt(a, w) * filt(prev, w))
        prev = a
        stack.append(a)
    multiscale(np.max(stack, 0))
    multiscale(np.mean(stack, 0))
    f = np.column_stack(out)
    if f.shape[1] != 238 or not np.isfinite(f).all():
        raise ValueError("Invalid feature matrix")
    return {"x": x[valid], "y": y[valid], "lab": labels[valid], "f": f}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--fragment", type=int, choices=[1, 3], required=True)
    args = parser.parse_args()
    d = args.data / str(args.fragment)
    np.savez(d / "features.npz", **extract(d, args.fragment))
