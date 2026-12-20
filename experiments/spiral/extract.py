"""Resolve selected official fit helpers from pinned source without loading the whole service."""

import ast
import copy
from pathlib import Path

import numpy as np
import scipy.ndimage
import torch
from assets import VILLA_FILES, verified_bytes
from geom_utils import grid_sample_border, interp1d
from sample_spiral import get_theta


def load_helpers(file):
    names = ("ShellPolarMap", "_build_strip_flat_bundle", "get_or_build_unattached_pcl_flat")
    code = ast.parse(verified_bytes(Path(file), VILLA_FILES["fit_spiral.py"]).decode("utf-8"))
    nodes = [
        n for n in code.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names
    ]
    if len(nodes) != len(names):
        raise RuntimeError("Unexpected villa helpers")
    scope = {
        "np": np,
        "torch": torch,
        "scipy": scipy,
        "copy": copy,
        "interp1d": interp1d,
        "grid_sample_border": grid_sample_border,
        "get_theta": get_theta,
    }
    # Only the three named definitions from the SHA-256 verified file.
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(file), "exec"), scope)  # noqa: S102
    return tuple(scope[name] for name in names)
