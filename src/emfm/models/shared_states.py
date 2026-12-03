"""Stable Gaussian states with dose-specific proportions, fitted by exact EM."""

from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp


class SharedStateDoseEM:
    """Interpolate proportions of shared states; do not extrapolate state locations."""

    def __init__(self, components=2, covariance_type="full", variance_floor=0.02,
                 max_iter=150, tolerance=1e-6, seed=0):
        if components < 1 or int(components) != components or max_iter < 0:
            raise ValueError("Invalid component or iteration count")
        if covariance_type not in ("full", "diagonal"):
            raise ValueError("Unknown covariance type")
        if not np.isfinite(variance_floor) or variance_floor <= 0 or not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Invalid covariance floor or tolerance")
        self.components = int(components)
        self.covariance_type = covariance_type
        self.variance_floor = float(variance_floor)
        self.max_iter = int(max_iter)
        self.tolerance = float(tolerance)
        self.seed = int(seed)

    @staticmethod
    def _doses(values):
        values = np.asarray(values, dtype=float).reshape(-1)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Doses must be finite and nonnegative")
        return values

    def _constrain(self, covariance):
        if self.covariance_type == "diagonal":
            return np.diag(np.maximum(np.diag(covariance), self.variance_floor))
        values, vectors = np.linalg.eigh((covariance + covariance.T) / 2)
        return (vectors * np.maximum(values, self.variance_floor)) @ vectors.T

    def _normal_log_prob(self, target):
        target = np.asarray(target, dtype=float)
        if target.ndim != 2 or target.shape[1] != self.means_.shape[1] or not np.isfinite(target).all():
            raise ValueError("Targets must be finite and match the fitted dimension")
        result = np.empty((len(target), self.components))
        for k in range(self.components):
            chol = np.linalg.cholesky(self.covariances_[k])
            normalized = solve_triangular(chol, (target - self.means_[k]).T, lower=True,
                                          check_finite=False)
            result[:, k] = -0.5 * (target.shape[1] * np.log(2 * np.pi)
                                  + 2 * np.log(np.diag(chol)).sum() + (normalized**2).sum(axis=0))
        return result

    @staticmethod
    def _log_weights(weights):
        result = np.full_like(weights, -np.inf)
        np.log(weights, out=result, where=weights > 0)
        return result

    def weights(self, doses):
        doses = self._doses(doses)
        if (doses < self.observed_doses_[0]).any() or (doses > self.observed_doses_[-1]).any():
            raise ValueError("Shared states support interpolation only, inside observed doses")
        x, observed = np.log1p(doses), np.log1p(self.observed_doses_)
        weights = np.column_stack([np.interp(x, observed, self.dose_weights_[:, k])
                                   for k in range(self.components)])
        return weights / weights.sum(axis=1, keepdims=True)

    def log_prob(self, doses, target):
        weights = self.weights(doses)
        normal = self._normal_log_prob(target)
        if len(weights) != len(normal):
            raise ValueError("Dose and target row counts must agree")
        return logsumexp(self._log_weights(weights) + normal, axis=1)

    def mean(self, doses):
        return self.weights(doses) @ self.means_

    def sample(self, dose, count, seed=0):
        if count < 1 or int(count) != count:
            raise ValueError("Sample count must be positive")
        weights = self.weights([dose])[0]
        rng = np.random.default_rng(seed)
        states = rng.choice(self.components, size=int(count), p=weights)
        output = np.empty((int(count), self.means_.shape[1]))
        for k in range(self.components):
            rows = np.flatnonzero(states == k)
            if len(rows):
                output[rows] = rng.normal(size=(len(rows), output.shape[1])) @ np.linalg.cholesky(
                    self.covariances_[k]).T + self.means_[k]
        return output

    def fit(self, doses, target):
        started = perf_counter()
        doses, target = self._doses(doses), np.asarray(target, dtype=float)
        if target.ndim != 2 or len(target) != len(doses) or len(target) < self.components or not target.shape[1]:
            raise ValueError("Invalid dose/target dimensions or insufficient cells")
        if not np.isfinite(target).all():
            raise ValueError("Targets must be finite")
        self.observed_doses_, groups = np.unique(doses, return_inverse=True)
        group_counts = np.bincount(groups)
        rng = np.random.default_rng(self.seed)
        chosen = [target[rng.integers(len(target))]]
        closest_distance = ((target - chosen[0])**2).sum(axis=1)
        for _ in range(1, self.components):
            total_distance = closest_distance.sum()
            index = (rng.choice(len(target), p=closest_distance / total_distance)
                     if total_distance > 0 else rng.integers(len(target)))
            chosen.append(target[index])
            closest_distance = np.minimum(closest_distance, ((target - target[index])**2).sum(axis=1))
        self.means_ = np.asarray(chosen).copy()
        for _ in range(20):
            closest = ((target[:, None, :] - self.means_)**2).sum(axis=2).argmin(axis=1)
            for k in range(self.components):
                if np.any(closest == k):
                    self.means_[k] = target[closest == k].mean(axis=0)
        centered = target - target.mean(axis=0)
        covariance = self._constrain(centered.T @ centered / len(target))
        self.covariances_ = np.repeat(covariance[None, :, :], self.components, axis=0)
        self.dose_weights_ = np.full((len(group_counts), self.components), 1 / self.components)
        self.phase_seconds_ = {k: 0.0 for k in ["e_step", "component_m_step", "gate_m_step", "objective"]}
        self.phase_seconds_["initialization"] = perf_counter() - started
        self.gate_optimizer_reports_ = []
        self.rejected_iteration_ = False
        self.iterations_ = 0
        self.stop_reason_ = "iteration_limit"
        self.objective_history_kind_ = "initialization_and_accepted_EM_iterations"

        def joint():
            return self._log_weights(self.dose_weights_[groups]) + self._normal_log_prob(target)

        phase = perf_counter()
        log_joint = joint()
        objective = float(logsumexp(log_joint, axis=1).sum())
        if not np.isfinite(objective):
            raise ValueError("Nonfinite initial likelihood")
        self.phase_seconds_["objective"] += perf_counter() - phase
        self.objective_history_ = [objective]
        self.objective_elapsed_seconds_ = [perf_counter() - started]
        for _ in range(self.max_iter):
            previous = (self.means_.copy(), self.covariances_.copy(), self.dose_weights_.copy())
            phase = perf_counter()
            responsibility = np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))
            self.phase_seconds_["e_step"] += perf_counter() - phase
            phase = perf_counter()
            for k in range(self.components):
                mass = responsibility[:, k].sum()
                if mass > 0:
                    self.means_[k] = responsibility[:, k] @ target / mass
                    residual = target - self.means_[k]
                    covariance = (residual * responsibility[:, k, None]).T @ residual / mass
                    self.covariances_[k] = self._constrain(covariance)
            self.phase_seconds_["component_m_step"] += perf_counter() - phase
            phase = perf_counter()
            totals = np.zeros_like(self.dose_weights_)
            np.add.at(totals, groups, responsibility)
            self.dose_weights_ = totals / group_counts[:, None]
            self.phase_seconds_["gate_m_step"] += perf_counter() - phase
            phase = perf_counter()
            next_joint = joint()
            updated = float(logsumexp(next_joint, axis=1).sum())
            self.phase_seconds_["objective"] += perf_counter() - phase
            if not np.isfinite(updated) or updated < objective:
                self.means_, self.covariances_, self.dose_weights_ = previous
                self.rejected_iteration_ = True
                self.stop_reason_ = "numerical_objective_decrease_rejected"
                break
            improvement = (updated - objective) / (1 + abs(objective))
            objective, log_joint = updated, next_joint
            self.objective_history_.append(objective)
            self.objective_elapsed_seconds_.append(perf_counter() - started)
            self.iterations_ += 1
            if improvement <= self.tolerance:
                self.stop_reason_ = "relative_objective_tolerance"
                break
        self.phase_seconds_["total_fit"] = perf_counter() - started
        return self

    def parameter_arrays(self):
        return {"means": self.means_, "covariances": self.covariances_,
                "observed_doses": self.observed_doses_, "dose_weights": self.dose_weights_,
                "components": np.asarray(self.components), "covariance_type": np.asarray(self.covariance_type)}
