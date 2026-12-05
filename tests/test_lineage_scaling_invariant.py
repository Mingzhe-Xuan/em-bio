import unittest
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.linalg import expm
from emfm.models.lineage_operator import fit_pair_operator
from emfm.models.lineage_operator.scaling_invariant import ScalingInvariantSettings, two_state_scaling_invariant, two_lag_scaling_gap


class ScalingInvariantTests(unittest.TestCase):
    def test_arbitrary_two_time_type_bias_and_optional_equal_diagonal_point(self):
        B = np.array([[.9, .3], [.3, .9]])
        C = np.diag([.6, .24])@B@np.diag([1/.4, 1/.7])
        default = two_state_scaling_invariant(C, 1.)
        self.assertEqual(default['status'], 'ok_conditional_bound')
        self.assertAlmostEqual(default['spectral_gap_lower_bound'], np.log(2), places=12)
        self.assertIsNone(default['gap_if_equal_generator_diagonal'])
        point = two_state_scaling_invariant(C, 1., settings=ScalingInvariantSettings('equal_generator_diagonal'))
        self.assertAlmostEqual(point['gap_if_equal_generator_diagonal'], np.log(2), places=12)
        self.assertFalse(point['general_gap_point_identified'])

    def test_same_invariant_and_capture_equivalent_operator_different_true_gap(self):
        k = np.log(2)/2; B1 = expm(np.array([[0., k], [k, 0.]]))
        omega = 1.; b = omega/(np.sqrt(8)*np.sinh(omega)); diagonal = np.sqrt(omega**2-b**2)
        A2 = np.array([[diagonal, b], [b, -diagonal]]); B2 = expm(A2)
        v = B2[0, 0]/B1[0, 0]
        self.assertGreater(v, 1.)
        np.testing.assert_allclose(np.diag([1., 1/v])@B1@np.diag([v, 1.]), B2, atol=1e-12)
        bound1 = two_state_scaling_invariant(B1, 1.)['spectral_gap_lower_bound']
        bound2 = two_state_scaling_invariant(B2, 1.)['spectral_gap_lower_bound']
        self.assertAlmostEqual(bound1, bound2, places=12)
        self.assertAlmostEqual(np.ptp(np.linalg.eigvals(A2)), 2., places=12)
        self.assertLess(bound2, 2.)

    def test_mixed_state_factorial_gram_requires_correction_for_invariant(self):
        K = np.array([[4., 2.], [2., 4.]])
        B = np.array([[.9, .3], [.3, .9]])
        G = .04*K; H = .028*B@K
        corrected = fit_pair_operator(G, H, 1.)['observable_operator']
        naive = fit_pair_operator(G+.4*np.eye(2), H, 1.)['observable_operator']
        true = two_state_scaling_invariant(corrected, 1.)['spectral_gap_lower_bound']
        biased = two_state_scaling_invariant(naive, 1.)['spectral_gap_lower_bound']
        self.assertAlmostEqual(true, np.log(2), places=12)
        self.assertAlmostEqual(biased, np.log(4.5), places=12)

    def test_zero_negative_and_nonpositive_determinant_are_failures(self):
        for matrix, status in [(np.eye(2), 'nonpositive_entry_no_finite_association'),
                               ([[1., 2.], [2., 1.]], 'nonpositive_determinant'),
                               ([[1., 1.], [1., 1.]], 'nonpositive_determinant')]:
            result = two_state_scaling_invariant(matrix, 1.)
            self.assertEqual(result['status'], status)
            self.assertIsNone(result['spectral_gap_lower_bound'])
        with self.assertRaises(ValueError):
            two_state_scaling_invariant(np.eye(2), 0.)

    def test_two_lags_identify_gap_with_unequal_diagonals_and_arbitrary_type_scales(self):
        A = np.array([[.7, .3], [.6, -.4]])
        early = np.diag([1/.2, 1/.7])
        first = .8*np.diag([.9, .3])@expm(A)@early
        second = .3*np.diag([.1, .8])@expm(2*A)@early
        result = two_lag_scaling_gap(first, second, 1., 2.)
        self.assertEqual(result['status'], 'ok_two_lag_conditional')
        self.assertAlmostEqual(result['spectral_gap'], np.ptp(np.linalg.eigvals(A)), places=12)
        self.assertLess(result['relative_coupling_fraction'], 1.)
        self.assertGreater(two_state_scaling_invariant(first, 1.)['spectral_gap_lower_bound'], 0)

    def test_two_lag_failures_and_unequal_lag_unsupported(self):
        B = np.array([[.9, .3], [.3, .9]])
        result = two_lag_scaling_gap(B, B, 1., 2.)
        self.assertEqual(result['status'], 'inconsistent_or_weak_temporal_ratio')
        self.assertIsNone(result['spectral_gap'])
        with self.assertRaises(NotImplementedError):
            two_lag_scaling_gap(B, B, 1., 3.)

    def test_mixed_zero_dynamics_observation_conserves_disjoint_cells_tiny_fixture(self):
        directory = Path(__file__).resolve().parents[1]/'scripts/lineage_operator'
        sys.path.insert(0, str(directory))
        try:
            spec = importlib.util.spec_from_file_location('tiny_mixed', directory/'simulate_mixed.py')
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        finally:
            sys.path.pop(0)
        plan = {'initial_compositions': [[4, 0], [0, 4], [2, 2]], 'initial_probabilities': [.25, .25, .5],
                'early_harvest': .5, 'late_harvest': 1., 'delta': 1., 'birth': 0., 'death': 0., 'switch': 0.}
        arrays, diagnostic = module.simulate_mixed_clones(5, {'early_capture': [1., 1.], 'late_capture': [1., 1.]}, plan, 1)
        np.testing.assert_array_equal(arrays['early']+arrays['late'], arrays['initial'])
        np.testing.assert_array_equal(arrays['early'], arrays['removed'])
        self.assertEqual(diagnostic['branching_events'], 0)

    def test_second_entry_rejects_non_slurm_execution(self):
        env = dict(os.environ); env.pop('SLURM_JOB_ID', None); env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        command = [sys.executable, 'scripts/lineage_operator/run_invariant_finite.py', '--storage-root', 'not-read',
                   '--run-id', 'not-created', '--expected-source', 'not-used']
        result = subprocess.run(command, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('require Slurm', result.stderr)


if __name__ == '__main__':
    unittest.main()
