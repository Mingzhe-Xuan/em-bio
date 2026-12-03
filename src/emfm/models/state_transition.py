"""Strict native State ST loading; task-specific adaptations are separate."""

from contextlib import redirect_stdout
import copy
import importlib
import io
import json
from pathlib import Path
import sys
import time

from emfm.data.download import sha256_file


def _alias_modules(modules):
    """Bind legacy names to identical modules, refusing unrelated installed packages."""
    if any(name in sys.modules and sys.modules[name] is not module for name, module in modules.items()):
        raise ValueError("Legacy namespace conflicts with an existing imported module")
    sys.modules.update(modules)


def _verify_loaded_tensors(model, weights):
    """Also detect inconsistent checkpoint entries for shared parameter aliases."""
    import torch

    actual = model.state_dict()
    if actual.keys() != weights.keys():
        raise ValueError("Loaded checkpoint key set differs")
    for key, saved in weights.items():
        if not torch.equal(actual[key], saved):
            raise ValueError(f"Loaded tensor differs from checkpoint: {key}")


def load_state_transition(model_dir, source_dir, manifest_path, device="cuda"):
    import torch
    from importlib.metadata import version

    started = time.perf_counter()
    model_dir, source_dir = Path(model_dir).resolve(), Path(source_dir).resolve()
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    for asset in manifest["assets"]:
        path = model_dir / asset["filename"]
        if path.stat().st_size != asset["size"] or sha256_file(path) != asset["sha256"]:
            raise ValueError(f"Asset integrity failure: {asset['filename']}")
    if not (source_dir / "state/tx/models/state_transition.py").is_file():
        raise ValueError("Pinned official State source is required")
    sys.path.insert(0, str(source_dir))
    targets = ("state.emb", "state.emb.nn", "state.emb.nn.model", "state.emb.train",
               "state.emb.train.trainer", "state.emb.utils")
    modules = {}
    for name in targets:
        module = importlib.import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(source_dir):
            raise ValueError(f"Imported module outside pinned source: {name}")
        modules["vci" + name[len("state.emb"):]] = module
    # The fixed source's optional decoder imports its old vci package name eagerly.
    # These are aliases of the same official module objects, not replacement code.
    _alias_modules(modules)
    from state.tx.models.state_transition import StateTransitionPerturbationModel

    path = Path(sys.modules[StateTransitionPerturbationModel.__module__].__file__).resolve()
    if not path.is_relative_to(source_dir):
        raise ValueError("Imported ST architecture is outside pinned source")
    checkpoint = torch.load(model_dir / "final.ckpt", map_location="cpu", weights_only=True)
    weights = checkpoint["state_dict"]
    hyperparameters = copy.deepcopy(checkpoint["hyper_parameters"])
    del checkpoint
    with redirect_stdout(io.StringIO()):
        model = StateTransitionPerturbationModel(**copy.deepcopy(hyperparameters))
    model.load_state_dict(weights, strict=True)
    _verify_loaded_tensors(model, weights)
    serialized_tensors = len(weights)
    del weights
    model = model.to(device)
    model.eval()
    metadata = {"repository": manifest["repository"], "revision": manifest["revision"],
                "strict_state_dict_loaded": True, "every_saved_tensor_value_verified": True,
                "serialized_tensors": serialized_tensors,
                "unique_model_parameters": sum(p.numel() for p in model.parameters()),
                "trainable_model_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "dimensions": {k: hyperparameters[k] for k in
                               ("input_dim", "output_dim", "hidden_dim", "pert_dim", "batch_dim", "gene_dim")},
                "legacy_namespace_aliases": sorted(modules), "transformers": version("transformers"),
                "source_module": str(path), "device": str(device),
                "load_seconds_including_hash_checks": time.perf_counter() - started,
                "scope": "Native published ST before adaptation; categorical inputs/output genes not retargeted"}
    return model, hyperparameters, metadata
