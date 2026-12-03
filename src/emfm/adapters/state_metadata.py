"""Narrow weights-only reader for publisher metadata with NumPy string keys."""

from pathlib import Path


def load_publisher_metadata(path: Path):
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
        return torch.load(path, map_location="cpu", weights_only=True)


def load_condition_map(path: Path):
    import torch

    mapping = load_publisher_metadata(path)
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Expected a nonempty condition mapping")
    if any(not isinstance(key, str) or not isinstance(value, torch.Tensor)
           for key, value in mapping.items()):
        raise ValueError("Condition mapping requires string labels and tensor values")
    return {str(key): value for key, value in mapping.items()}


def dexamethasone_condition_prior(mapping, width=1138):
    """Use published chemical identity without assuming matching dose units."""
    import numpy as np
    import torch

    control = "[('DMSO_TF', 0.0, 'uM')]"
    drugs = [f"[('Dexamethasone', {dose}, 'uM')]" for dose in (0.05, 0.5, 5.0)]
    vectors = []
    for label in [control, *drugs]:
        if label not in mapping:
            raise ValueError(f"Published exact condition label missing: {label}")
        value = mapping[label]
        if (not isinstance(value, torch.Tensor) or value.shape != (width,)
                or not torch.isfinite(value).all() or torch.count_nonzero(value) != 1
                or value.sum() != 1):
            raise ValueError("Published prior must use distinct valid one-hot conditions")
        vectors.append(value.detach().cpu().float().numpy())
    if len({int(x.argmax()) for x in vectors}) != 4:
        raise ValueError("Published prior reuses a condition index")
    prior = np.zeros((width, 4), dtype=np.float32)
    prior[:, 0] = vectors[0]
    prior[:, 3] = np.mean(vectors[1:], axis=0) - vectors[0]
    return prior, {"control_label": control, "positive_labels": drugs,
                   "positive_initialization": "mean of three published chemical condition vectors",
                   "dose_units_aligned": False,
                   "control_scope": "published generic control prior; target RNA controls retain their own vehicle"}


def load_dexamethasone_prior(model_dir, manifest_path):
    import json

    from emfm.data.download import sha256_file

    manifest = json.loads(Path(manifest_path).read_text())
    if (manifest["repository"] != "arcinstitute/ST-SE-Tahoe"
            or manifest["revision"] != "cc18b5b489d0ba0a4d1a15e8a36b0a26981e8293"):
        raise ValueError("Condition prior requires the verified ST release")
    asset = next(x for x in manifest["assets"] if x["filename"] == "pert_onehot_map.pt")
    path = Path(model_dir) / asset["filename"]
    if path.stat().st_size != asset["size"] or sha256_file(path) != asset["sha256"]:
        raise ValueError("Published condition prior failed full-file integrity")
    prior, provenance = dexamethasone_condition_prior(load_condition_map(path))
    return prior, {**provenance, "repository": manifest["repository"],
                   "revision": manifest["revision"], "source_sha256": asset["sha256"]}
