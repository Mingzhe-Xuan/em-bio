"""Narrow weights-only reader for publisher metadata with NumPy string keys."""

from pathlib import Path


def load_condition_map(path: Path):
    """Read an integrity-checked map without allowing arbitrary pickle globals.

    The caller must verify the pinned publisher digest before using this reader.
    NumPy 1.x and 2.x serialize the same scalar under different module paths.
    Dynamic string dtype construction needs a separate weights-only allowlist.
    """
    import importlib

    import numpy as np
    import torch

    allowed = {
        "numpy.core.multiarray.scalar",
        "numpy._core.multiarray.scalar",
        "numpy.dtype",
    }
    unsafe = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    if unsafe - allowed:
        raise ValueError(f"Unexpected globals in condition map: {sorted(unsafe - allowed)}")
    core = "numpy._core" if np.lib.NumpyVersion(np.__version__) >= "2.0.0" else "numpy.core"
    scalar = importlib.import_module(f"{core}.multiarray").scalar
    primitives = [
        (scalar, "numpy.core.multiarray.scalar"),
        (scalar, "numpy._core.multiarray.scalar"),
        np.dtype,
        type(np.dtype("U1")),
    ]
    with torch.serialization.safe_globals(primitives):
        mapping = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Expected a nonempty condition mapping")
    if any(not isinstance(key, str) or not isinstance(value, torch.Tensor)
           for key, value in mapping.items()):
        raise ValueError("Condition mapping requires string labels and tensor values")
    return {str(key): value for key, value in mapping.items()}
