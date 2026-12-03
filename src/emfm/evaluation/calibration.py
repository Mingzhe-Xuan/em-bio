"""Condition-balanced trace calibration from training populations only."""

import numpy as np


def _trace(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or min(values.shape) < 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Calibration requires finite matrices with at least two cells")
    return float(np.var(values, axis=0, ddof=1).sum())


def estimate_trace_scale(observed_groups, predicted_groups):
    if not observed_groups or observed_groups.keys() != predicted_groups.keys():
        raise ValueError("Calibration must cover identical nonempty training conditions")
    rows = []
    dimensions = set()
    for condition in sorted(observed_groups):
        observed = np.asarray(observed_groups[condition])
        observed_trace = _trace(observed)
        dimensions.add(observed.shape[1])
        draws = predicted_groups[condition]
        if len(draws) != 3:
            raise ValueError("Three independent training-condition prediction draws required")
        traces = []
        for draw in draws:
            traces.append(_trace(draw))
            dimensions.add(np.asarray(draw).shape[1])
        rows.append({"dose_encoded": float(condition), "observed_trace": observed_trace,
                     "predicted_traces": traces, "predicted_trace_mean": float(np.mean(traces))})
    if len(dimensions) != 1:
        raise ValueError("Calibration populations use different feature spaces")
    target = float(np.mean([x["observed_trace"] for x in rows]))
    prediction = float(np.mean([x["predicted_trace_mean"] for x in rows]))
    if prediction <= 0:
        raise ValueError("Cannot trace-calibrate a zero-variance predictor")
    scale = float(np.sqrt(target / prediction))
    return scale, {"scale": scale, "observed_trace_equal_condition_mean": target,
                   "predicted_trace_equal_condition_mean": prediction, "training_conditions": rows,
                   "method": "global scalar; equal weight per observed training dose; preserve forecast means"}


def scale_about_sample_mean(values, scale):
    values = np.asarray(values, dtype=float)
    _trace(values)
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("A finite nonnegative scale is required")
    mean = values.mean(axis=0, keepdims=True)
    return mean + scale * (values - mean)
