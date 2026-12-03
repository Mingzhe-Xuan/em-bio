import tempfile
from pathlib import Path
import unittest

import numpy as np

from emfm.models.shared_states import SharedStateDoseEM
from emfm.models.diagnostics import write_fit_artifacts


class SharedStateTests(unittest.TestCase):
    @staticmethod
    def population():
        rng = np.random.default_rng(9)
        doses = np.repeat([0., 3., 15.], 600)
        probabilities = np.repeat([0.1, 0.6, 0.9], 600)
        state = rng.random(len(doses)) < probabilities
        noise = rng.multivariate_normal([0., 0.], [[0.15, 0.09], [0.09, 0.2]], size=len(doses))
        target = noise + np.column_stack([np.where(state, 2., -2.), np.zeros(len(doses))])
        return doses, target

    def test_recovers_proportions_and_intermediate_mean_with_nondecreasing_likelihood(self):
        doses, target = self.population()
        for covariance in ("diagonal", "full"):
            model = SharedStateDoseEM(covariance_type=covariance, max_iter=80).fit(doses, target)
            order = model.means_[:, 0].argsort()
            np.testing.assert_allclose(model.weights([0, 3, 15])[:, order[1]], [0.1, 0.6, 0.9], atol=0.07)
            np.testing.assert_allclose(model.mean([7])[0], [1., 0.], atol=0.16)
            self.assertTrue(np.all(np.diff(model.objective_history_) >= 0))
            self.assertEqual(len(model.objective_history_), model.iterations_ + 1)
            self.assertEqual(len(model.objective_elapsed_seconds_), len(model.objective_history_))
            self.assertTrue(all(x >= 0 for x in model.phase_seconds_.values()))
            self.assertAlmostEqual(model.log_prob(doses, target).sum(), model.objective_history_[-1], places=7)
            self.assertGreaterEqual(np.linalg.eigvalsh(model.covariances_).min(), model.variance_floor - 1e-12)

    def test_sampling_moments_and_numerical_artifact_replay(self):
        doses, target = self.population()
        model = SharedStateDoseEM(max_iter=80, seed=3).fit(doses, target)
        weights = model.weights([7])[0]
        mean = model.mean([7])[0]
        residual = model.means_ - mean
        covariance = np.einsum("k,kij->ij", weights, model.covariances_)
        covariance += np.einsum("k,ki,kj->ij", weights, residual, residual)
        sampled = model.sample(7, 20000, seed=17)
        np.testing.assert_allclose(sampled.mean(axis=0), mean, atol=0.05)
        np.testing.assert_allclose(np.cov(sampled, rowvar=False), covariance, rtol=0.12, atol=0.04)
        with tempfile.TemporaryDirectory() as directory:
            write_fit_artifacts(directory, "shared", [model], [3], [0.1], 0)
            with np.load(Path(directory) / "shared.parameters.npz", allow_pickle=False) as arrays:
                replay = SharedStateDoseEM(components=int(arrays["components"]),
                                           covariance_type=str(arrays["covariance_type"]))
                replay.means_ = arrays["means"]
                replay.covariances_ = arrays["covariances"]
                replay.observed_doses_ = arrays["observed_doses"]
                replay.dose_weights_ = arrays["dose_weights"]
            np.testing.assert_array_equal(replay.sample(7, 40, seed=4), model.sample(7, 40, seed=4))
            np.testing.assert_array_equal(replay.mean([0, 7]), model.mean([0, 7]))
            np.testing.assert_allclose(replay.log_prob(doses, target), model.log_prob(doses, target))

    def test_degenerate_single_state_and_interpolation_boundary(self):
        for covariance in ("diagonal", "full"):
            model = SharedStateDoseEM(components=1, covariance_type=covariance,
                                      variance_floor=0.05).fit([0, 0, 10, 10], np.zeros((4, 2)))
            np.testing.assert_array_equal(model.mean([0, 3, 10]), np.zeros((3, 2)))
            np.testing.assert_allclose(model.covariances_[0], np.eye(2) * 0.05)
            self.assertTrue(np.isfinite(model.log_prob([0], [[0, 0]])).all())
            for dose in [-1, 11, np.nan]:
                with self.assertRaises(ValueError):
                    model.mean([dose])
            with self.assertRaises(ValueError):
                model.sample(3, 0)

    def test_invalid_inputs_are_rejected(self):
        for kwargs in [{"components": 0}, {"components": 1.5}, {"covariance_type": "unknown"},
                       {"variance_floor": 0}, {"tolerance": np.inf}, {"max_iter": -1}]:
            with self.assertRaises(ValueError):
                SharedStateDoseEM(**kwargs)
        for doses, target in [([0], [[1]]), ([-1, 0], [[1], [2]]), ([0, 1], [[1], [np.nan]]),
                              ([0, 1, 2], [[1], [2]])]:
            with self.assertRaises(ValueError):
                SharedStateDoseEM().fit(doses, target)
