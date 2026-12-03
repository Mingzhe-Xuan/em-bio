"""Direct optimization control for exactly the same conditional mixture family."""

from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .mixture_regression import DoseMixtureEM


class DoseMixtureDirect(DoseMixtureEM):
    def _pack(self):
        return np.concatenate([self.coefficients_.ravel(), np.log(self.variances_).ravel(),
                               self.gate_.ravel()])

    def _unpack(self, vector):
        first = self.coefficients_.size
        second = first + self.variances_.size
        self.coefficients_ = vector[:first].reshape(self.coefficients_.shape)
        self.variances_ = np.exp(vector[first:second].reshape(self.variances_.shape))
        self.gate_ = vector[second:].reshape(self.gate_.shape)

    def _loss_and_gradient(self, vector, design, target):
        self._unpack(vector)
        joint = self._joint(design, target)
        normalizer = logsumexp(joint, axis=1, keepdims=True)
        responsibilities = np.exp(joint - normalizer)
        means = np.einsum("np,kpq->nkq", design, self.coefficients_)
        residual = target[:, None, :] - means
        coefficient_gradient = -np.einsum(
            "np,nk,nkq->kpq", design, responsibilities,
            residual / self.variances_[None, :, :])
        variance_gradient = 0.5 * np.sum(
            responsibilities[:, :, None] * (1 - residual**2 / self.variances_[None, :, :]), axis=0)
        gate_gradient = (design.T @ (np.exp(self._log_weights(design)) - responsibilities)[:, :-1]
                         + self.gate_penalty * self.gate_)
        gradient = np.concatenate([coefficient_gradient.ravel(), variance_gradient.ravel(),
                                   gate_gradient.ravel()])
        value = -float(normalizer.sum()) + 0.5 * self.gate_penalty * np.sum(self.gate_**2)
        return float(value), gradient

    def fit(self, doses, target):
        started = perf_counter()
        budget = self.max_iter
        self.max_iter = 0
        try:
            super().fit(doses, target)
        finally:
            self.max_iter = budget
        design, target = self._design(doses), np.asarray(target, dtype=float)
        initial = self._pack().copy()
        bounds = ([(None, None)] * self.coefficients_.size
                  + [(np.log(self.variance_floor), None)] * self.variances_.size
                  + [(None, None)] * self.gate_.size)
        before = perf_counter()
        fitted = minimize(self._loss_and_gradient, initial, args=(design, target), jac=True,
                          method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": budget, "ftol": self.tolerance})
        self.phase_seconds_["direct_optimize"] = perf_counter() - before
        initial_loss = self._loss_and_gradient(initial, design, target)[0]
        if np.isfinite(fitted.fun) and fitted.fun <= initial_loss:
            self._unpack(fitted.x)
        else:
            self._unpack(initial)
        self.objective_history_.append(self._objective(design, target))
        self.iterations_ = int(fitted.nit)
        self.optimization_success_ = bool(fitted.success)
        self.optimization_message_ = str(fitted.message)
        self.optimization_evaluations_ = int(fitted.nfev)
        self.objective_history_kind_ = "initial_and_final_only"
        self.objective_elapsed_seconds_.append(perf_counter() - started)
        self.stop_reason_ = self.optimization_message_
        self.phase_seconds_["total_fit"] = perf_counter() - started
        return self
