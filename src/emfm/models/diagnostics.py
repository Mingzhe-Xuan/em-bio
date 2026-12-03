"""Small fit records and numerical parameter snapshots; no pickle payloads."""

import json
from pathlib import Path

import numpy as np


def fit_record(model, seed, elapsed_seconds):
    record = {
        "seed": int(seed), "fit_seconds": float(elapsed_seconds),
        "estimator": type(model).__name__, "iterations": int(model.iterations_),
        "stop_reason": model.stop_reason_,
        "objective_history_kind": model.objective_history_kind_,
        "penalized_objective_history": [float(x) for x in model.objective_history_],
        "objective_elapsed_seconds": [float(x) for x in model.objective_elapsed_seconds_],
        "phase_seconds": {k: float(v) for k, v in model.phase_seconds_.items()},
        "gate_optimizer_reports": model.gate_optimizer_reports_,
        "rejected_iteration": bool(model.rejected_iteration_),
    }
    if hasattr(model, "optimization_success_"):
        record.update(optimization_success=bool(model.optimization_success_),
                      optimization_message=model.optimization_message_,
                      optimization_evaluations=int(model.optimization_evaluations_))
    # Reject invalid numerical records rather than emitting nonstandard JSON.
    json.dumps(record, allow_nan=False)
    return record


def write_fit_artifacts(directory, stem, models, seeds, fit_seconds, selected_index):
    if Path(stem).name != stem or not stem:
        raise ValueError("Artifact stem must be a filename")
    if not (len(models) == len(seeds) == len(fit_seconds)) or not models:
        raise ValueError("Fit records must have matching nonempty lengths")
    if not 0 <= selected_index < len(models):
        raise ValueError("Selected fit index is invalid")
    directory = Path(directory)
    record = {"selection": "maximum_training_penalized_objective",
              "selected_index": int(selected_index),
              "initializations": [fit_record(m, s, t) for m, s, t in zip(models, seeds, fit_seconds)]}
    (directory / f"{stem}.fits.json").write_text(
        json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    model = models[selected_index]
    arrays = (model.parameter_arrays() if hasattr(model, "parameter_arrays") else
              dict(coefficients=model.coefficients_, variances=model.variances_, gate=model.gate_,
                   dose_scale=np.asarray(model.dose_scale_), degree=np.asarray(model.degree),
                   components=np.asarray(model.components)))
    np.savez_compressed(directory / f"{stem}.parameters.npz", **arrays)
    return record
