"""Explicit target-task heads on an already verified native State ST model."""

import numpy as np


def adapt_state_to_dose(model, feature_symbols, gene_mean, condition_width=3, condition_prior=None,
                        condition_spec=None):
    import torch
    import copy

    if condition_spec is not None or condition_width == 7:
        from emfm.adapters.published_dose import validate_dose_prior_spec
        validate_dose_prior_spec(condition_spec, condition_width)

    names = tuple(feature_symbols)
    if not names or len(set(names)) != len(names) or any(not isinstance(x, str) or not x for x in names):
        raise ValueError("Task gene names must be nonempty unique strings")
    names = tuple(str(x) for x in names)
    mean = np.asarray(gene_mean)
    if mean.shape != (len(names),) or not np.isfinite(mean).all() or np.any(mean < 0):
        raise ValueError("Task gene means must be finite, nonnegative and ordered")
    if not isinstance(condition_width, int) or isinstance(condition_width, bool) or condition_width < 1:
        raise ValueError("A positive numeric-condition width is required")
    if getattr(model, "_emfm_dose_adapted", False):
        raise ValueError("Model has already been adapted")
    if condition_prior is not None:
        condition_prior = np.asarray(condition_prior)
        if (condition_prior.shape != (model.pert_dim, condition_width)
                or not np.isfinite(condition_prior).all()):
            raise ValueError("Condition prior must be finite and match projection dimensions")
    decoder = model.gene_decoder
    if decoder is None or decoder.residual_decoder or not isinstance(model.batch_encoder, torch.nn.Embedding):
        raise ValueError("This adapter requires the verified ST-SE native decoder/batch architecture")
    final_index = max(i for i, layer in enumerate(decoder.decoder) if isinstance(layer, torch.nn.Linear))
    original_gene = decoder.decoder[final_index]
    original_condition, original_batch = model.pert_encoder, model.batch_encoder
    device, dtype = original_gene.weight.device, original_gene.weight.dtype
    old_dimensions = {k: getattr(model, k) for k in ("pert_dim", "batch_dim", "gene_dim")}
    projection = torch.nn.Linear(condition_width, model.pert_dim, bias=False, device=device, dtype=dtype)
    task_batch = torch.nn.Embedding(1, original_batch.embedding_dim, device=device, dtype=dtype)
    task_gene = torch.nn.Linear(original_gene.in_features, len(names), device=device, dtype=dtype)
    with torch.no_grad():
        projection.weight.zero_()
        if condition_prior is not None:
            projection.weight.copy_(torch.as_tensor(condition_prior, device=device, dtype=dtype))
        task_batch.weight.copy_(original_batch.weight.mean(dim=0, keepdim=True))
        task_gene.weight.normal_(std=0.01)
        task_gene.bias.copy_(torch.as_tensor(mean, device=device, dtype=dtype))
    model.pert_encoder = torch.nn.Sequential(projection, original_condition)
    model.pert_dim = condition_width
    model.batch_encoder, model.batch_dim = task_batch, 1
    decoder.decoder[final_index] = task_gene
    model.gene_dim = model.hvg_dim = len(names)
    model.gene_names = list(names)
    model._emfm_dose_adapted = True
    model._emfm_condition_spec = copy.deepcopy(condition_spec)
    new_parameters = list(projection.parameters()) + list(task_batch.parameters()) + list(task_gene.parameters())
    metadata = {"original_dimensions": old_dimensions,
                "task_dimensions": {"pert_dim": condition_width, "batch_dim": 1, "gene_dim": len(names)},
                "feature_symbols": list(names), "original_condition_encoder_retained": True,
                'condition_spec': copy.deepcopy(condition_spec),
                "backbone_reinitialized": False,
                "new_condition_projection_initialization":
                    "zero; original condition encoder retained" if condition_prior is None else
                    "verified published chemical/control prior; original condition encoder retained",
                "task_batch_initialization": "mean of published batch embeddings",
                "task_gene_head_initialization": "normal(0,0.01) weights; training gene mean bias",
                "replaced_heads": ["batch_encoder", f"gene_decoder.decoder.{final_index}"],
                "scope": "Task-specific trained heads; not zero-shot released predictor"}
    return model, new_parameters, metadata


def load_adapted_state_task(checkpoint_path, model_dir, source_dir, manifest_path, device="cuda"):
    """Restore task heads and every saved value before running any predictions."""
    import torch
    from emfm.models.state_transition import load_state_transition, _verify_loaded_tensors

    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = saved["adaptation"]
    model, _, _ = load_state_transition(model_dir, source_dir, manifest_path, device="cpu")
    model, _, _ = adapt_state_to_dose(model, metadata["feature_symbols"],
        np.zeros(len(metadata["feature_symbols"])), metadata["task_dimensions"]["pert_dim"],
        condition_spec=metadata.get('condition_spec'))
    model.load_state_dict(saved["state_dict"], strict=True)
    _verify_loaded_tensors(model, saved["state_dict"])
    model = model.to(device)
    model.eval()
    return model, {k: v for k, v in saved.items() if k != "state_dict"}
