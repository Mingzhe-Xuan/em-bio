"""Native ST distributional training on paired training-only payloads."""

import time

import numpy as np

from emfm.adapters.conditions import DrugDoseFeatures


def condition_encoder(training_doses):
    return DrugDoseFeatures(degree=2).fit(["task"] * len(training_doses), training_doses)


def dose_covariates(training_doses, requested_doses, condition_width=3, condition_spec=None):
    requested_doses = np.asarray(requested_doses)
    features = condition_encoder(training_doses).transform(["task"] * len(requested_doses), requested_doses)
    if condition_spec is not None or condition_width == 7:
        from emfm.adapters.published_dose import published_dose_weights, validate_dose_prior_spec
        validate_dose_prior_spec(condition_spec, condition_width)
        return np.column_stack([features, published_dose_weights(requested_doses, condition_spec)])
    if condition_width == 4:
        return np.column_stack([features, (requested_doses > 0).astype(features.dtype)])
    if condition_width != 3:
        raise ValueError("Dose covariates support only numeric or published-prior features")
    return features


def predict_genes(model, training, dose, size, seed=0, set_size=256):
    import torch

    doses = training["doses"]
    if size < 1 or set_size < 1 or dose < np.min(doses) or dose > np.max(doses):
        raise ValueError("Prediction requires positive sample sizes and an interpolated dose")
    device = next(model.parameters()).device
    controls = np.flatnonzero(doses == 0)
    if not len(controls):
        raise ValueError("Training controls are required")
    basal = torch.as_tensor(training["embeddings"][controls], device=device, dtype=torch.float32)
    feature = dose_covariates(doses, [dose], model.pert_dim, getattr(model, '_emfm_condition_spec', None))[0]
    condition = torch.as_tensor(feature, device=device, dtype=torch.float32).expand(set_size, -1)
    rng = np.random.default_rng(seed)
    was_training = model.training
    model.eval()
    output = []
    try:
        with torch.inference_mode():
            for _ in range((size + set_size - 1) // set_size):
                rows = torch.as_tensor(rng.choice(len(controls), set_size), device=device)
                batch = {"ctrl_cell_emb": basal[rows], "pert_emb": condition,
                         "batch": torch.zeros(set_size, dtype=torch.long, device=device)}
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    latent = model(batch, padded=False)
                    genes = model.gene_decoder(latent)
                values = genes.detach().cpu().float().numpy()
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite predicted RNA values")
                output.append(values)
    finally:
        model.train(was_training)
    return np.concatenate(output)[:size]


def training_trace_calibration(model, training, seed=0, set_size=256):
    from emfm.data.prediction_task import project_gene_samples
    from emfm.evaluation.calibration import estimate_trace_scale

    started = time.perf_counter()
    points = project_gene_samples(training["genes"], training)
    observed, predicted = {}, {}
    for dose in np.unique(training["doses"]):
        keep = training["doses"] == dose
        observed[float(dose)] = points[keep]
        size = min(512, max(128, int(keep.sum())))
        predicted[float(dose)] = [project_gene_samples(
            predict_genes(model, training, float(dose), size, seed + draw, set_size), training)
            for draw in range(3)]
    scale, record = estimate_trace_scale(observed, predicted)
    record["calibration_seconds"] = time.perf_counter() - started
    return scale, record


def fit_state_task(model, new_parameters, training, *, learning_rate, steps,
                   seed=0, set_size=256, sets_per_step=4, warmup_steps=200, checkpoints=(), on_checkpoint=None):
    import torch

    device = next(model.parameters()).device
    embeddings = torch.as_tensor(training["embeddings"], dtype=torch.float32, device=device)
    genes = torch.as_tensor(training["genes"], dtype=torch.float32, device=device)
    doses = np.asarray(training["doses"])
    if (embeddings.shape[1] != model.input_dim or genes.shape[1] != model.gene_dim
            or len(doses) != len(embeddings) or len(genes) != len(embeddings)):
        raise ValueError("Task training dimensions differ from adapted ST")
    controls = np.flatnonzero(doses == 0)
    if not len(controls) or steps < 1 or set_size < 1 or warmup_steps < 0 or sets_per_step < 1:
        raise ValueError("Valid training controls and positive budgets are required")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    new_ids = {id(p) for p in new_parameters}
    checkpoint_steps = set(checkpoints)
    if any(step < 1 or step > steps for step in checkpoint_steps):
        raise ValueError("Validation checkpoints must be within the training budget")
    warm_started = time.perf_counter()
    model.eval()
    model.gene_decoder.train()
    warm_losses = []
    if warmup_steps:
        warm_optimizer = torch.optim.Adam(model.gene_decoder.parameters(), lr=1e-3)
        for step in range(1, warmup_steps + 1):
            index = torch.as_tensor(rng.choice(len(genes), min(128, len(genes))), device=device)
            warm_optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                reconstructed = model.gene_decoder(embeddings[index])
            loss = torch.nn.functional.mse_loss(reconstructed.float(), genes[index])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training-only decoder warmup loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.gene_decoder.parameters(), 10., error_if_nonfinite=True)
            warm_optimizer.step()
            if step in (1, warmup_steps):
                warm_losses.append({"step": step, "training_mse": float(loss.detach())})
        del warm_optimizer
    if device.type == "cuda":
        torch.cuda.synchronize()
    warm_seconds = time.perf_counter() - warm_started
    optimizer = torch.optim.Adam([
        {"params": [p for p in trainable if id(p) not in new_ids], "lr": learning_rate},
        {"params": [p for p in trainable if id(p) in new_ids], "lr": 10 * learning_rate}])
    unique = np.unique(doses)
    rows_by_dose = [np.flatnonzero(doses == dose) for dose in unique]
    covariates = dose_covariates(doses, unique, model.pert_dim, getattr(model, '_emfm_condition_spec', None))
    covariates = torch.as_tensor(covariates, dtype=torch.float32, device=device)
    model.train()
    joint_started = time.perf_counter()
    validation_seconds, curve = 0., []
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        latent_average = torch.zeros((), device=device)
        gene_average = torch.zeros((), device=device)
        for _ in range(sets_per_step):
            group = int(rng.integers(len(unique)))
            target_rows = torch.as_tensor(rng.choice(rows_by_dose[group], set_size), device=device)
            control_rows = torch.as_tensor(rng.choice(controls, set_size), device=device)
            batch = {"ctrl_cell_emb": embeddings[control_rows],
                     "pert_emb": covariates[group].expand(set_size, -1),
                     "batch": torch.zeros(set_size, dtype=torch.long, device=device)}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = model(batch, padded=False)
                decoded = model.gene_decoder(pred)
            # Keep distances in FP32 while using native distributional loss and gradients.
            latent_loss = model._compute_distribution_loss(
                pred.float().reshape(1, set_size, model.output_dim),
                embeddings[target_rows].reshape(1, set_size, model.output_dim)).mean()
            gene_loss = model._compute_distribution_loss(
                decoded.float().reshape(1, set_size, model.gene_dim),
                genes[target_rows].reshape(1, set_size, model.gene_dim)).mean()
            loss = latent_loss + model.decoder_loss_weight * gene_loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite native distributional task loss")
            (loss / sets_per_step).backward()
            latent_average += latent_loss.detach() / sets_per_step
            gene_average += gene_loss.detach() / sets_per_step
        torch.nn.utils.clip_grad_norm_(trainable, 10., error_if_nonfinite=True)
        optimizer.step()
        if step in checkpoint_steps or step == steps:
            record = {"step": step, "latent_energy": float(latent_average),
                      "gene_energy": float(gene_average)}
            if step in checkpoint_steps and on_checkpoint is not None:
                validation_started = time.perf_counter()
                record.update(on_checkpoint(model, step))
                validation_seconds += time.perf_counter() - validation_started
            curve.append(record)
    if device.type == "cuda":
        torch.cuda.synchronize()
    joint_seconds = time.perf_counter() - joint_started
    return {"learning_rate": learning_rate, "steps": steps, "warmup_steps": warmup_steps,
            "warmup_seconds": warm_seconds, "warmup_training_losses": warm_losses,
            "joint_training_seconds": joint_seconds - validation_seconds,
            "validation_seconds": validation_seconds, "curve": curve,
            "numeric_condition_degree": 2, "condition_width": model.pert_dim,
            "positive_dose_indicator": model.pert_dim == 4,
            "set_size": set_size, "sets_per_step": sets_per_step,
            "condition_sampling": "uniform over observed doses; independent control/target draws",
            "optimizer": "Adam; 10x learning rate for newly introduced heads; clip norm 10"}
