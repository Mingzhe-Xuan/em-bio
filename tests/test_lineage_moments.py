from fractions import Fraction as F
import math
import unittest

import numpy as np

from emfm.models.lineage_moments import (LineageMomentSettings, clone_factorial_moments,
                                        estimate_mode, estimate_symmetric_rates, growth_from_observed_totals)


H = [F(1, 2), F(3, 10), F(1)]


def exact_modes(multiplier, constant, start):
    v = [start]
    for i in range(2):
        v.append(multiplier*(1-H[i])*v[-1]+constant)
    return [float(h*x) for h, x in zip(H, v)]


class LineageMomentTests(unittest.TestCase):
    def test_distinct_cell_pairs_and_zero_catalog_invariance(self):
        counts = [[2, 0], [0, 2], [1, 1], [1, 0]]
        base = clone_factorial_moments(counts)
        extra_zeros = clone_factorial_moments(counts+[[0, 0]]*5)
        self.assertEqual(base, extra_zeros)
        np.testing.assert_allclose(base['factorial_tensor'], [[2/7, 1/7], [1/7, 2/7]])
        self.assertAlmostEqual(base['total_mode'], 3/7)
        self.assertAlmostEqual(base['contrast_mode'], 1/7)
        self.assertEqual(base['positive_clones'], 4)
        self.assertEqual(clone_factorial_moments([[1], [1]])['total_mode'], 0.)

    def test_destructive_harvest_and_common_capture_cancel(self):
        modes = np.asarray(exact_modes(F(3, 2), F(3, 10), F(1, 4)))
        settings = LineageMomentSettings()
        first = estimate_mode([2, 4, 6], H, modes, settings=settings)
        second = estimate_mode([2, 4, 6], H, 1.7*modes, settings=settings)
        self.assertEqual(first['status'], 'ok')
        self.assertAlmostEqual(first['multiplier'], 1.5, places=12)
        self.assertAlmostEqual(first['rate'], math.log(1.5)/2, places=12)
        self.assertAlmostEqual(second['rate'], first['rate'], places=12)
        corrected = modes/np.asarray(H, dtype=float)
        naive = (corrected[2]-corrected[1])/(corrected[1]-corrected[0])
        self.assertGreater(abs(naive-1.5), .1)

    def test_relative_capture_requires_explicit_calibration(self):
        modes = np.asarray(exact_modes(F(3, 2), F(3, 10), F(1, 4)))
        drift = np.array([1., .9, 1.2])
        calibrated = estimate_mode([2, 4, 6], H, modes*drift,
                       settings=LineageMomentSettings(capture_model='known_relative'), relative_capture=drift)
        self.assertAlmostEqual(calibrated['multiplier'], 1.5, places=12)
        uncorrected = estimate_mode([2, 4, 6], H, modes*drift, settings=LineageMomentSettings())
        self.assertGreater(abs(uncorrected['multiplier']-1.5), .1)
        with self.assertRaises(ValueError):
            estimate_mode([2, 4, 6], H, modes, settings=LineageMomentSettings(), relative_capture=drift)

    def test_simpler_total_count_control_already_identifies_net_growth(self):
        means = [F(100), F(75), F(315, 4)]
        observed = [float(F(2, 5)*h*m) for h, m in zip(H, means)]
        result = growth_from_observed_totals([0, 1, 2], H, observed, settings=LineageMomentSettings())
        np.testing.assert_allclose(result['interval_multipliers'], [1.5, 1.5], atol=1e-14)
        np.testing.assert_allclose(result['interval_net_growth_rates'], [math.log(1.5)]*2, atol=1e-14)

    def test_two_modes_recover_growth_and_state_switching(self):
        plus = exact_modes(F(3, 2), F(3, 10), F(1, 4))
        minus = exact_modes(F(2, 3), F(1, 5), F(1, 10))
        settings = LineageMomentSettings(rate_model='two_type_symmetric_constant')
        result = estimate_symmetric_rates([0, 1, 2], H, plus, minus, settings=settings)
        self.assertEqual(result['status'], 'ok')
        self.assertAlmostEqual(result['net_growth_rate'], math.log(1.5), places=12)
        self.assertAlmostEqual(result['switching_rate'], math.log(1.5)/2, places=12)
        self.assertIn('individual_death_rate', result['unidentified'])
        reversed_result = estimate_symmetric_rates([0, 1, 2], H, minus, plus, settings=settings)
        self.assertEqual(reversed_result['status'], 'negative_switching_rate')
        self.assertIsNone(reversed_result['switching_rate'])
        self.assertLess(reversed_result['unconstrained_switching_rate'], 0)

    def test_weak_and_negative_estimates_are_not_clipped_or_replaced(self):
        h = np.asarray(H, dtype=float)
        weak = estimate_mode([0, 1, 2], H, h*np.array([1.4, 1., 2.]), settings=LineageMomentSettings())
        negative = estimate_mode([0, 1, 2], H, h*np.array([.1, .2, .1]), settings=LineageMomentSettings())
        self.assertEqual(weak['status'], 'weak_numerical_denominator')
        self.assertIsNone(weak['rate'])
        self.assertEqual(negative['status'], 'nonpositive_or_nonfinite_multiplier')
        self.assertIsNone(negative['rate'])

    def test_independent_jump_generator_verifies_two_mode_differential_equations(self):
        birth, death, switch = F(3, 2), F(1, 2), F(1, 4)
        distribution = [((1, 0), F(1, 8)), ((0, 1), F(1, 8)),
                        ((2, 0), F(1, 4)), ((0, 2), F(1, 4)), ((1, 1), F(1, 4))]
        total = lambda n: sum(n)
        plus = lambda n: F(total(n)*(total(n)-1), 2)
        minus = lambda n: F((n[0]-n[1])**2-total(n), 2)
        contrast = lambda n: n[0]-n[1]
        def generator(function, n):
            result = F(0)
            for k in range(2):
                for rate, change in [(birth, (1, 0)), (death, (-1, 0)), (switch, (-1, 1))]:
                    following = list(n); following[k] += change[0]; following[1-k] += change[1]
                    if n[k]: result += n[k]*rate*(function(following)-function(n))
            return result
        mean = sum(weight*total(n) for n, weight in distribution)
        net = birth-death
        for function, mode_rate in [(plus, net), (minus, net-4*switch)]:
            value = sum(weight*function(n) for n, weight in distribution)/mean
            derivative = sum(weight*generator(function, n) for n, weight in distribution)/mean-net*value
            self.assertEqual(derivative, mode_rate*value+birth)
        self.assertEqual(sum(weight*contrast(n) for n, weight in distribution), 0)
        self.assertEqual(sum(weight*generator(contrast, n) for n, weight in distribution), 0)

    def test_input_and_unimplemented_assumptions_refused(self):
        for field, value in [('capture_model', 'arbitrary_unknown'), ('clone_inclusion', 'large_clones_only'),
                             ('cell_dynamics', 'heterogeneous_clone_rates'), ('state_assignment', 'latent_measurement')]:
            with self.assertRaises(NotImplementedError):
                LineageMomentSettings(**{field: value}).validate()
        with self.assertRaises(ValueError):
            estimate_mode([0, 1, 3], H, [1, 2, 3], settings=LineageMomentSettings())
        with self.assertRaises(ValueError):
            estimate_mode([0, 1, 2], [1, .5, 1], [1, 2, 3], settings=LineageMomentSettings())
        for invalid in ([[0, 0]], [[1.2, 0]], [[-1, 2]]):
            with self.assertRaises(ValueError): clone_factorial_moments(invalid)


if __name__ == '__main__':
    unittest.main()
