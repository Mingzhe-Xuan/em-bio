"""Observation-space dispersion diagnostics, without modifying predictions."""

import numpy as np

from emfm.evaluation.distributions import _samples, rmse


def covariance_diagnostics(observed, predicted):
    observed, predicted = _samples(observed, predicted)
    if min(len(observed), len(predicted)) < 2:
        raise ValueError("Covariance diagnosis requires at least two cells per sample")
    target = np.atleast_2d(np.cov(observed, rowvar=False, ddof=1))
    forecast = np.atleast_2d(np.cov(predicted, rowvar=False, ddof=1))

    def spectrum(matrix):
        eigenvalues = np.maximum(np.linalg.eigvalsh(matrix), 0.)[::-1]
        trace = float(eigenvalues.sum())
        probabilities = eigenvalues[eigenvalues > 0] / trace if trace > 0 else np.array([])
        rank = float(np.exp(-np.sum(probabilities * np.log(probabilities)))) if trace > 0 else 0.
        return trace, eigenvalues.tolist(), rank

    observed_trace, observed_values, observed_rank = spectrum(target)
    predicted_trace, predicted_values, predicted_rank = spectrum(forecast)
    norm = float(np.linalg.norm(target, ord="fro"))
    error = float(np.linalg.norm(forecast - target, ord="fro"))
    return {"observed_covariance_trace": observed_trace, "predicted_covariance_trace": predicted_trace,
            "predicted_to_observed_trace_ratio": predicted_trace / observed_trace if observed_trace > 0 else None,
            "observed_covariance_eigenvalues": observed_values,
            "predicted_covariance_eigenvalues": predicted_values,
            "observed_covariance_effective_rank": observed_rank,
            "predicted_covariance_effective_rank": predicted_rank,
            "covariance_frobenius_error": error,
            "relative_covariance_frobenius_error": error / norm if norm > 0 else None,
            "mean_rmse_latent": rmse(observed.mean(0), predicted.mean(0))}
