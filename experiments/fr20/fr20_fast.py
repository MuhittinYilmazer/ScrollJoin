"""Optional C++17 inference for the flow only. Reference scores use villa."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
from pathlib import Path

import fr20
import numpy as np
import torch


def _kernel():
    src = Path(__file__).with_name("fr20_flow.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        name = Path(tmp) / "fr20_flow.so"
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(src),
                "-o",
                str(name),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(name))
        fn = lib.fr20_flow
    contiguous = np.ctypeslib.ndpointer
    f = contiguous(dtype=np.float32, flags="C_CONTIGUOUS")
    i = contiguous(dtype=np.int64, flags="C_CONTIGUOUS")
    fn.argtypes = [f, i, f, i, f, f, ctypes.c_int, ctypes.c_int]
    fn.restype = ctypes.c_int
    return fn


def load_model(seed=1, data_dir=fr20.DEFAULT_DIR, chunk_size=8192):
    """Construct a fresh read-only FR20 instance with a local flow backend."""
    model = fr20.load_model(seed, data_dir, chunk_size)
    flow = model.model.flow_field
    fn = _kernel()
    arrays = tuple(
        t.detach().numpy()
        for t in (flow.flows[0], flow._lr_offsets, flow.flows[1], flow._hr_offsets)
    )
    if [x.shape for x in arrays] != [
        (2, 3, 66, 755),
        (17,),
        (2, 3, 401, 31103),
        (101,),
    ]:
        raise ValueError("Requires the fixed FR20 tensor layout")
    for table, n in ((arrays[1], 755), (arrays[3], 31103)):
        if table[0] != 0 or table[-1] != n or np.any(np.diff(table) <= 0):
            raise ValueError("Invalid ring index")

    def integrate(y_flat, h, n_steps, reverse=False):
        if n_steps != 3 or float(h) != (-1 if reverse else 1) / 3:
            raise ValueError("Requires the complete 3-step FR20 flow")
        x = y_flat.contiguous().numpy()
        if x.ndim != 2 or x.shape[1] != 3 or len(x) > 10000000:
            raise ValueError("Bad coordinate array")
        out = np.empty_like(x)
        if fn(*arrays, x, out, len(x), int(reverse)):
            raise ValueError("Nonfinite flow inputs")
        return torch.from_numpy(out)

    flow.get_integrator = lambda: integrate
    return model
