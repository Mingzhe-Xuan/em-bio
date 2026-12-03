"""A small conditional diagonal Gaussian mixture fitted with generalized EM."""

from time import perf_counter

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import minimize
from scipy.special import logsumexp


class DoseMixtureEM:
    def __init__(self, components=2, degree=2, variance_floor=0.02,
                 gate_penalty=0.1, max_iter=150, tolerance=1e-6, seed=0):
        if components < 1 or degree < 0 or variance_floor <= 0 or gate_penalty < 0:
            raise ValueError("Invalid mixture hyperparameters")
        self.components = int(components)
        self.degree = int(degree)
        self.variance_floor = float(variance_floor)
        self.gate_penalty = float(gate_penalty)
        self.max_iter = int(max_iter)
        self.tolerance = float(tolerance)
        self.seed = int(seed)

    def _design(self, doses):
        doses = np.asarray(doses, dtype=float).reshape(-1)
        if not np.all(np.isfinite(doses)) or np.any(doses < 0):
            raise ValueError("Doses must be finite and nonnegative")
        x = np.log1p(doses) / self.dose_scale_
        return np.stack([x**power for power in range(self.degree + 1)], axis=1)

    def _log_weights(self, design, gate=None):
        gate = self.gate_ if gate is None else gate
        logits = np.column_stack([design @ gate, np.zeros(len(design))])
        return logits - logsumexp(logits, axis=1, keepdims=True)

    def _joint(self, design, target):
        means = np.einsum("np,kpq->nkq", design, self.coefficients_)
        residual = target[:, None, :] - means
        log_normal = -0.5 * np.sum(
            np.log(2 * np.pi * self.variances_)[None, :, :]
            + residual**2 / self.variances_[None, :, :], axis=2)
        return self._log_weights(design) + log_normal

    def _objective(self, design, target):
        return float(logsumexp(self._joint(design, target), axis=1).sum()
                     - 0.5 * self.gate_penalty * np.sum(self.gate_**2))

    def _update_components(self, design, target, responsibilities):
        for component in range(self.components):
            weights = responsibilities[:, component]
            mass = weights.sum()
            if mass < 1e-8:
                continue
            root = np.sqrt(weights)[:, None]
            coefficient = np.linalg.lstsq(design * root, target * root, rcond=1e-10)[0]
            residual = target - design @ coefficient
            variance = np.sum(weights[:, None] * residual**2, axis=0) / mass
            self.coefficients_[component] = coefficient
            self.variances_[component] = np.maximum(variance, self.variance_floor)

    def _update_gate(self, design, responsibilities):
        if self.components == 1:
            return

        def loss(vector):
            gate = vector.reshape(self.gate_.shape)
            log_weights = self._log_weights(design, gate)
            value = -np.sum(responsibilities * log_weights) + 0.5 * self.gate_penalty * np.sum(gate**2)
            gradient = design.T @ (np.exp(log_weights) - responsibilities)[:, :-1] + self.gate_penalty * gate
            return float(value), gradient.ravel()

        initial = self.gate_.ravel().copy()
        fitted = minimize(loss, initial, jac=True, method="L-BFGS-B",
                          options={"maxiter": 80, "ftol": 1e-11})
        accepted = bool(np.isfinite(fitted.fun) and fitted.fun <= loss(initial)[0] + 1e-10)
        self.gate_optimizer_reports_.append({
            "iterations": int(fitted.nit), "evaluations": int(fitted.nfev),
            "success": bool(fitted.success), "message": str(fitted.message),
            "accepted": accepted})
        if accepted:
            self.gate_ = fitted.x.reshape(self.gate_.shape)

    def fit(self, doses, target):
        started = perf_counter()
        doses = np.asarray(doses, dtype=float).reshape(-1)
        target = np.asarray(target, dtype=float)
        if target.ndim != 2 or len(target) != len(doses) or len(target) < self.components:
            raise ValueError("Target must be a matching N x D matrix with enough observations")
        if not np.all(np.isfinite(target)):
            raise ValueError("Targets must be finite")
        if not np.all(np.isfinite(doses)) or np.any(doses < 0):
            raise ValueError("Doses must be finite and nonnegative")
        self.phase_seconds_ = {"initialization": 0., "e_step": 0.,
                               "component_m_step": 0., "gate_m_step": 0., "objective": 0.}
        self.gate_optimizer_reports_ = []
        self.objective_history_kind_ = "initialization_and_accepted_EM_iterations"
        self.stop_reason_ = "iteration_budget" if self.max_iter else "initialization_only"
        self.dose_scale_ = max(float(np.log1p(doses).max()), 1.0)
        design = self._design(doses)
        self.coefficients_ = np.zeros((self.components, design.shape[1], target.shape[1]))
        self.variances_ = np.ones((self.components, target.shape[1]))
        self.gate_ = np.zeros((design.shape[1], self.components - 1))
        if self.components == 1:
            responsibilities = np.ones((len(target), 1))
        else:
            _, labels = kmeans2(target, self.components, iter=15, minit="++", seed=self.seed)
            responsibilities = np.eye(self.components)[labels] * 0.98 + 0.02 / self.components
        self.phase_seconds_["initialization"] = perf_counter() - started
        before = perf_counter()
        self._update_components(design, target, responsibilities)
        self.phase_seconds_["component_m_step"] += perf_counter() - before
        before = perf_counter()
        self._update_gate(design, responsibilities)
        self.phase_seconds_["gate_m_step"] += perf_counter() - before
        before = perf_counter()
        self.objective_history_ = [self._objective(design, target)]
        self.phase_seconds_["objective"] += perf_counter() - before
        self.objective_elapsed_seconds_ = [perf_counter() - started]
        self.rejected_iteration_ = False
        for _ in range(self.max_iter):
            before = perf_counter()
            joint = self._joint(design, target)
            responsibilities = np.exp(joint - logsumexp(joint, axis=1, keepdims=True))
            self.phase_seconds_["e_step"] += perf_counter() - before
            previous = tuple(value.copy() for value in (self.coefficients_, self.variances_, self.gate_))
            before = perf_counter()
            self._update_components(design, target, responsibilities)
            self.phase_seconds_["component_m_step"] += perf_counter() - before
            before = perf_counter()
            self._update_gate(design, responsibilities)
            self.phase_seconds_["gate_m_step"] += perf_counter() - before
            before = perf_counter()
            value = self._objective(design, target)
            self.phase_seconds_["objective"] += perf_counter() - before
            if not np.isfinite(value) or value < self.objective_history_[-1] - 1e-7:
                self.coefficients_, self.variances_, self.gate_ = previous
                self.rejected_iteration_ = True
                self.stop_reason_ = "rejected_update"
                break
            improvement = value - self.objective_history_[-1]
            self.objective_history_.append(value)
            self.objective_elapsed_seconds_.append(perf_counter() - started)
            if improvement < self.tolerance * (1 + abs(value)):
                self.stop_reason_ = "relative_objective_tolerance"
                break
        self.iterations_ = len(self.objective_history_) - 1
        self.phase_seconds_["total_fit"] = perf_counter() - started
        return self

    def mean(self, doses):
        design = self._design(doses)
        means = np.einsum("np,kpq->nkq", design, self.coefficients_)
        return np.sum(np.exp(self._log_weights(design))[:, :, None] * means, axis=1)

    def log_prob(self, doses, target):
        target = np.asarray(target, dtype=float)
        design = self._design(doses)
        if target.ndim != 2 or len(target) != len(design) or target.shape[1] != self.variances_.shape[1]:
            raise ValueError("Prediction target dimensions do not match fitted model")
        return logsumexp(self._joint(design, target), axis=1)

    def sample(self, dose, count, seed=0):
        if count < 1:
            raise ValueError("Sample count must be positive")
        design = self._design([dose])
        rng = np.random.default_rng(seed)
        components = rng.choice(self.components, size=count, p=np.exp(self._log_weights(design)[0]))
        means = np.einsum("np,kpq->nkq", design, self.coefficients_)[0]
        return means[components] + rng.normal(size=(count, means.shape[1])) * np.sqrt(self.variances_[components])
