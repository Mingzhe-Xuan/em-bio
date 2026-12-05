"""Independent tiny checks of a proposed identity, not a full method fitter."""
from fractions import Fraction as F
from itertools import product
import math
import unittest

import numpy as np
from scipy.linalg import eigvals, logm


def exact_sampling_expectations():
    G, H, naive, K = [[[F(0) for _ in range(2)] for _ in range(2)] for _ in range(4)]
    B = [[F(9, 10), F(3, 10)], [F(3, 10), F(9, 10)]]
    h, q, later = F(1, 2), F(2, 5), F(21, 50)
    mean = [F(0), F(0)]
    for counts, weight in [((2, 0), F(3, 5)), ((0, 3), F(2, 5))]:
        types = [0]*counts[0]+[1]*counts[1]
        for a in range(2):
            mean[a] += weight*counts[a]
            for b in range(2):
                K[a][b] += weight*(counts[a]*counts[b]-(counts[a] if a == b else 0))
        for events in product(range(3), repeat=len(types)):
            probability = weight
            for event in events: probability *= (h*q, h*(1-q), 1-h)[event]
            observed, remaining = [F(0), F(0)], [F(0), F(0)]
            for state, event in zip(types, events):
                if event == 0: observed[state] += 1
                elif event == 2: remaining[state] += 1
            expected_late = [later*sum(B[a][b]*remaining[b] for b in range(2)) for a in range(2)]
            for a in range(2):
                for b in range(2):
                    pair = observed[a]*observed[b]
                    G[a][b] += probability*(pair-(observed[a] if a == b else 0))
                    naive[a][b] += probability*pair
                    H[a][b] += probability*expected_late[a]*observed[b]
    return G, H, naive, K, B, mean, h, q, later


def spectral_gap(values):
    values = np.asarray(values)
    if np.max(np.abs(values.imag)) > 1e-12 or np.any(values.real <= 0):
        raise ValueError('Positive real eigenvalues required for this two-state check')
    values = np.sort(values.real)
    return float(np.log(values[-1]/values[0]))


class ObservableOperatorIdentityTests(unittest.TestCase):
    def test_independently_enumerated_destructive_pair_identity_and_naive_control(self):
        G, H, naive, K, B, mean, h, q, later = exact_sampling_expectations()
        self.assertEqual(mean[0], mean[1])
        for a in range(2):
            for b in range(2):
                self.assertEqual(G[a][b], (h*q)**2*K[a][b])
                self.assertEqual(H[a][b], later*(1-h)*h*q*sum(B[a][j]*K[j][b] for j in range(2)))
        G, H, naive, B = map(lambda v: np.asarray(v, dtype=float), (G, H, naive, B))
        observable = np.linalg.solve(G.T, H.T).T
        np.testing.assert_allclose(observable, float(later*(1-h)/(h*q))*B, atol=1e-14)
        self.assertAlmostEqual(spectral_gap(np.linalg.eigvals(observable)), math.log(2), places=12)
        self.assertGreater(abs(spectral_gap(np.linalg.eigvals(H@np.linalg.inv(naive)))-math.log(2)), .1)

    def test_scalar_gauge_fixed_type_bias_feature_basis_and_drifting_bias_boundary(self):
        G, H, _, _, B, *_ = exact_sampling_expectations()
        G, H, B = map(lambda v: np.asarray(v, dtype=float), (G, H, B))
        observable = np.linalg.solve(G.T, H.T).T
        def centered_log(value):
            result = logm(value)
            self.assertLess(np.max(np.abs(result.imag)), 1e-12)
            return result.real-np.trace(result.real)*np.eye(2)/2
        np.testing.assert_allclose(centered_log(3.7*observable), centered_log(B), atol=1e-12)
        Q = np.diag([1., .4])
        stable = Q@observable@np.linalg.inv(Q)
        self.assertAlmostEqual(spectral_gap(np.linalg.eigvals(stable)), math.log(2), places=12)
        self.assertGreater(abs(logm(stable).real[0, 1]-logm(B).real[0, 1]), .1)
        self.assertGreater(abs(spectral_gap(np.linalg.eigvals(Q@observable))-math.log(2)), .1)
        features = np.array([[1., .1], [.2, .8], [.3, .6]])
        feature_G, feature_H = features@G@features.T, features@H@features.T
        U = np.linalg.svd(feature_G)[0][:, :2]
        self.assertAlmostEqual(spectral_gap(eigvals(U.T@feature_H@U, U.T@feature_G@U)), math.log(2), places=12)


if __name__ == '__main__':
    unittest.main()
