"""Strict State SE loading; heavy optional dependencies are imported on demand."""

import json
from pathlib import Path
import sys
import time

from emfm.data.download import sha256_file


def _register_protein_table(model, proteins, weights, embedding_size):
    """Register the native external table before strict loading, checking row identity."""
    import torch

    if not isinstance(proteins, dict) or not proteins or any(
            not isinstance(k, str) or not isinstance(v, torch.Tensor) or v.ndim != 1
            or v.numel() != embedding_size for k, v in proteins.items()):
        raise ValueError("Unexpected published protein embedding structure")
    table = torch.vstack(list(proteins.values()))
    saved = weights.get("pe_embedding.weight")
    if not isinstance(saved, torch.Tensor) or saved.shape != table.shape:
        raise ValueError("Checkpoint protein table shape differs from the published dictionary")
    if not torch.isfinite(table).all() or not torch.isfinite(saved).all():
        raise ValueError("Protein embedding table contains nonfinite values")
    if not torch.equal(saved, table):
        raise ValueError("Checkpoint protein rows differ in values/order from the published dictionary")
    # Official State initializes this attribute to None and injects it externally.
    # Register it before strict loading so every published tensor is retained.
    model.pe_embedding = torch.nn.Embedding.from_pretrained(table)
    return {"protein_rows": len(proteins), "protein_table_elements": table.numel(),
            "checkpoint_protein_table_matches_dictionary_exactly": True}


def load_state_embedding(model_dir, source_dir, manifest_path, device="cuda"):
    """Use the pinned official architecture and native encoder, retaining every weight."""
    model_dir, source_dir = Path(model_dir).resolve(), Path(source_dir).resolve()
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    started = time.perf_counter()
    for asset in manifest["assets"]:
        path = model_dir / asset["filename"]
        if path.stat().st_size != asset["size"] or sha256_file(path) != asset["sha256"]:
            raise ValueError(f"Pretrained asset failed full integrity check: {asset['filename']}")
    if not (source_dir / "state/emb/nn/model.py").is_file():
        raise ValueError("Pinned official State source is required")
    sys.path.insert(0, str(source_dir))
    import torch
    from omegaconf import OmegaConf
    from safetensors import safe_open
    from safetensors.torch import load_file
    from state.emb.nn.model import StateEmbeddingModel
    from state.emb.inference import Inference

    module_path = Path(sys.modules[StateEmbeddingModel.__module__].__file__).resolve()
    if not module_path.is_relative_to(source_dir):
        raise ValueError("Imported State architecture is outside the pinned source directory")
    cfg = OmegaConf.load(model_dir / "config.yaml")
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as handle:
        head = handle.get_slice("dataset_encoder.4.weight").get_shape()
    dataset = cfg.dataset[cfg.dataset.current]
    original_classes, actual_classes = int(dataset.num_datasets), int(head[0])
    dataset.num_datasets = actual_classes
    emb = cfg.embeddings[cfg.embeddings.current]
    model = StateEmbeddingModel(token_dim=int(emb.size), d_model=int(cfg.model.emsize),
        nhead=int(cfg.model.nhead), d_hid=int(cfg.model.d_hid), nlayers=int(cfg.model.nlayers),
        output_dim=int(cfg.model.output_dim), dropout=0.0, compiled=False, cfg=cfg,
        max_lr=float(cfg.optimizer.max_lr), emb_size=int(emb.size))
    weights = load_file(model_dir / "model.safetensors", device="cpu")
    proteins = torch.load(model_dir / "protein_embeddings.pt", map_location="cpu", weights_only=True)
    protein_metadata = _register_protein_table(model, proteins, weights, int(emb.size))
    model.load_state_dict(weights, strict=True)
    serialized_tensors = len(weights)
    unique_model_parameters = (sum(p.numel() for p in model.parameters())
                               - protein_metadata["protein_table_elements"])
    del weights
    precision = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    model = model.to(device=device, dtype=precision)
    model.requires_grad_(False)
    model.eval()
    inferer = Inference(cfg=cfg, protein_embeds=proteins)
    inferer.init_from_model(model, protein_embeds=proteins)
    metadata = {"repository": manifest["repository"], "revision": manifest["revision"],
                "strict_state_dict_loaded": True, "serialized_tensors": serialized_tensors,
                "unique_model_parameters_excluding_protein_table": unique_model_parameters,
                **protein_metadata, "dataset_classes_in_config": original_classes,
                "dataset_classes_in_weights": actual_classes,
                "metadata_correction": "dataset.num_datasets follows serialized classifier shape; no learned weights omitted",
                "dropout_for_inference": 0.0, "precision": str(precision),
                "load_seconds_including_hash_checks": time.perf_counter() - started}
    return inferer, metadata
