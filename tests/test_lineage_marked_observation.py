import math
import itertools
import unittest

import numpy as np
from scipy.special import gammaln
from emfm.models.lineage_marked_observation import component_posterior, log_observation_mass, lost_mark_means, passing_mass
from emfm.models.lineage_marked_observation.bounds import two_component_forecast_envelope, two_component_retention_envelope


def brute_lost(x, b, alpha, keep, maximum=48):
    masses, lost = [], []
    for first in range(maximum + 1):
        for second in range(maximum + 1):
            loss = np.array([first, second])
            source = x + loss
            n = int(source.sum())
            mass = (1 - b) * b**(n - 2)
            mass *= math.factorial(n) / (math.factorial(int(source[0])) * math.factorial(int(source[1])))
            mass *= float(np.prod(alpha**source))
            for observed, full, rate in zip(x, source, keep):
                mass *= math.comb(int(full), int(observed)) * rate**observed * (1 - rate)**(full - observed)
            masses.append(mass)
            lost.append(loss)
    return np.asarray(masses), np.asarray(lost)


class MarkedObservationTests(unittest.TestCase):
    def test_two_component_box_envelope_matches_all_vertices(self):
        rng = np.random.default_rng(61206)
        for dimension in (2, 4, 7):
            alpha = rng.dirichlet(np.ones(dimension), size=2)
            lower = rng.uniform(.05, .25, dimension)
            upper = rng.uniform(.65, 1., dimension)
            counts = rng.integers(0, 3, dimension)
            counts[0] += 2
            envelope = two_component_retention_envelope(counts, [.4, .6], [.35, .7], alpha, lower, upper)
            corners = np.array(list(itertools.product(*zip(lower, upper))))
            posterior = component_posterior(np.broadcast_to(counts, corners.shape), [.4, .6], [.35, .7], alpha, corners)[:, 0]
            self.assertAlmostEqual(envelope['component0_lower'], posterior.min(), places=12)
            self.assertAlmostEqual(envelope['component0_upper'], posterior.max(), places=12)
            self.assertFalse(envelope['confidence_interval'])
            for name, target in [('argmin_retention', 'component0_lower'), ('argmax_retention', 'component0_upper')]:
                witness = component_posterior(counts[None], [.4, .6], [.35, .7], alpha, envelope[name])[0, 0]
                self.assertAlmostEqual(witness, envelope[target], places=12)

    def test_forecast_envelope_reverses_endpoints_for_decreasing_component_value(self):
        alpha = np.array([[.9, .1], [.1, .9]])
        envelope = two_component_retention_envelope([1, 1], [.5, .5], [.65, .65], alpha, [.1, .8], [.2, 1.])
        forecast = two_component_forecast_envelope(envelope, [.1, .8])
        self.assertLess(forecast['lower'], forecast['upper'])
        self.assertAlmostEqual(forecast['lower'], .8-.7*envelope['component0_upper'], places=12)
        fixed = two_component_retention_envelope([1, 1], [.5, .5], [.65, .65], alpha, [.1, 1.], [.1, 1.])
        self.assertAlmostEqual(fixed['component0_lower'], fixed['component0_upper'], places=13)

    def test_exact_mass_matches_independent_latent_count_enumeration(self):
        x = np.array([1, 1])
        b, alpha, keep = .45, np.array([.7, .3]), np.array([.2, .8])
        masses, _ = brute_lost(x, b, alpha, keep)
        actual = np.exp(log_observation_mass(x[None], [b], alpha[None], keep))[0, 0]
        self.assertAlmostEqual(actual, masses.sum(), places=13)

    def test_lost_state_posterior_means_match_enumeration(self):
        x = np.array([2, 1])
        b, alpha, keep = .45, np.array([.7, .3]), np.array([.2, .8])
        masses, loss = brute_lost(x, b, alpha, keep)
        expected = masses @ loss / masses.sum()
        actual = lost_mark_means(x[None], [b], alpha[None], keep)[0, 0]
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_total_probability_equals_passing_mass_without_component_renormalization(self):
        b, alpha = np.array([.3, .6]), np.array([[.9, .1], [.1, .9]])
        counts = np.array([[a, n-a] for n in range(2, 65) for a in range(n+1)])
        for keep in ([.1, 1.], [1., 1.]):
            actual = np.exp(log_observation_mass(counts, b, alpha, keep)).sum(axis=0)
            np.testing.assert_allclose(actual, passing_mass(b, alpha, keep)[0], rtol=0, atol=1e-10)

    def test_uniform_retention_reduces_to_scalar_total_transport(self):
        b, alpha, rate, n = .6, np.array([.3, .7]), .4, 5
        counts = np.array([[i, n-i] for i in range(n+1)])
        actual = np.exp(log_observation_mass(counts, [b], alpha[None], [rate, rate])).sum()
        expected = (1-b) * b**(n-2) * rate**n / (1-b*(1-rate))**(n+1)
        self.assertAlmostEqual(actual, expected, places=13)

    def test_equal_observed_composition_still_needs_state_dependent_compensator(self):
        alpha = np.array([[.9, .1], [.1, .9]])
        correct = component_posterior([[1, 1]], [.5, .5], [.65, .65], alpha, [.1, 1.])[0]
        naive = component_posterior([[1, 1]], [.5, .5], [.65, .65], alpha, [.55, .55])[0]
        np.testing.assert_allclose(naive, [.5, .5], atol=1e-14)
        self.assertGreater(correct[0], .88)
        self.assertLess(correct[0], .90)

    def test_batched_retention_and_invalid_observations(self):
        alpha = np.array([[.4, .6]])
        np.testing.assert_allclose(component_posterior([[2, 0], [0, 2]], [1.], [.4], alpha, [[1., 0.], [0., 1.]]), 1.)
        for counts, keep in [([[1, 1]], [0., 1.]), ([[1, 0]], [1., 1.]), ([[1.5, 1.]], [1., 1.])]:
            with self.assertRaises(ValueError):
                log_observation_mass(counts, [.4], alpha, keep)


if __name__ == '__main__':
    unittest.main()
