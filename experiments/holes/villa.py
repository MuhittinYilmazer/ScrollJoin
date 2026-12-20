"""Thin NumPy/ctypes adapter for Villa's upstream inpaintSurfaceHoles."""

from __future__ import annotations

import ctypes
import subprocess
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_LIB = _HERE / "libvilla_inpaint.so"
_native = None


def _load_native():
    global _native
    if _native is None:
        if not _LIB.exists():
            subprocess.run(["sh", str(_HERE / "build_native.sh")], check=True)
        _native = ctypes.CDLL(str(_LIB))
        _native.scrolljoin_cpu_setup.argtypes = []
        _native.scrolljoin_cpu_setup.restype = ctypes.c_int
        _native.previous_threads = _native.scrolljoin_cpu_setup()
        _native.villa_inpaint_xyz.argtypes = [
            # XYZ, mask, dimensions and an optional iteration limit.
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        _native.villa_inpaint_xyz.restype = ctypes.c_int
    return _native


def run(xyz: np.ndarray, mask: np.ndarray, iterations=0) -> np.ndarray:
    """Fill masked interior cells and return an independent HxWx3 float32 grid.

    ``mask[r, c] == True`` marks a hole. The upstream implementation leaves
    invalid components touching the image border unchanged, matching Villa's
    outer-padding behavior.
    """
    points = np.asarray(xyz, dtype=np.float32)
    holes = np.asarray(mask, dtype=np.bool_)
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError("xyz must have shape HxWx3")
    if holes.shape != points.shape[:2]:
        raise ValueError("mask must have shape HxW matching xyz")
    if points.shape[0] == 0 or points.shape[1] == 0:
        raise ValueError("xyz must have nonzero height and width")

    points = np.array(points, dtype=np.float32, order="C", copy=True)
    holes = np.ascontiguousarray(holes, dtype=np.uint8)
    fn = _load_native().villa_inpaint_xyz

    start = time.perf_counter()
    filled = fn(
        points.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        holes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        points.shape[0],
        points.shape[1],
        iterations,
    )
    run.last_runtime_seconds = time.perf_counter() - start
    run.last_filled_cells = filled
    if filled < 0:
        raise RuntimeError("native Villa inpaint wrapper rejected the input")
    return points


run.last_runtime_seconds = 0.0
run.last_filled_cells = 0


def biharmonic(xyz):
    x = np.array(xyz, dtype="f4", order="C", copy=True)
    if x.ndim != 3 or x.shape[2] != 3:
        raise ValueError("Expect H x W x 3 float XYZ")
    func = _load_native().scrolljoin_biharmonic
    func.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int]
    func.restype = ctypes.c_int
    n = func(x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), *x.shape[:2])
    if n < 0:
        raise ValueError("Invalid or underconstrained mesh")
    return x, n


def screened(xyz, limit, steps=2000):
    """Skip only certified components. Caller must still check solved components."""
    x = np.array(xyz, dtype="f4", order="C", copy=True)
    if x.ndim != 3 or x.shape[2] != 3 or not np.isfinite(limit) or limit <= 0:
        raise ValueError("Expect H x W x 3 float XYZ, positive finite limit")
    proof = np.zeros(x.shape[0] * x.shape[1] + 1, "i4")
    func = _load_native().scrolljoin_screen
    func.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    func.restype = ctypes.c_int
    n = func(
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        *x.shape[:2],
        limit,
        proof.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        steps,
    )
    if n < 0:
        raise ValueError("Screened solver failed")
    return x, n, proof[proof > 0]
