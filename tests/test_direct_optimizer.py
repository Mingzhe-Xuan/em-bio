import unittest

import numpy as np
from scipy.optimize import check_grad

from emfm.models.direct_regression import DoseMixtureDirect


class DirectOptimizerTests(unittest.TestCase):
    def test_observed_likelihood_gradient_and_same_initialization_objective(self):
        rng = np.random.default_rng(7)
        doses = np.repeat([0., 1., 5.], 10)
        target = rng.normal(size=(len(doses), 2)) + np.log1p(doses)[:, None]
        model = DoseMixtureDirect(components=2, degree=1, max_iter=0, seed=0).fit(doses, target)
        design, initial = model._design(doses), model._pack().copy()
        error = check_grad(lambda v: model._loss_and_gradient(v, design, target)[0],
                           lambda v: model._loss_and_gradient(v, design, target)[1], initial)
        self.assertLess(error, 1e-4)
        fitted = DoseMixtureDirect(components=2, degree=1, max_iter=40, seed=0).fit(doses, target)
        self.assertGreaterEqual(fitted.objective_history_[-1] + 1e-7, fitted.objective_history_[0])
        self.assertTrue(np.isfinite(fitted.sample(2., 20)).all())
