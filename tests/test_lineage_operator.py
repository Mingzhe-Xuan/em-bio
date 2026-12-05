import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np

from emfm.models.lineage_operator import (OperatorSettings, clone_pair_matrices,
                                         fit_clone_operator, fit_pair_operator)
from test_lineage_operator_identity import exact_sampling_expectations


class LineageOperatorTests(unittest.TestCase):
    def test_independent_enumerated_fixture_and_control(self):
        G, H, naive, *_ = exact_sampling_expectations()
        fit = fit_pair_operator(G, H, 1.)
        self.assertEqual(fit['status'], 'ok_conditional')
        self.assertAlmostEqual(fit['spectral_gap'], np.log(2), places=12)
        self.assertAlmostEqual(fit['trace_free_physical_generator'][0][1], np.log(2)/2, places=12)
        control = fit_pair_operator(naive, H, 1., settings=OperatorSettings(self_pair_correction=False))
        self.assertGreater(abs(control['spectral_gap']-np.log(2)), .1)
        self.assertIsNone(control['trace_free_physical_generator'])

    def test_zero_global_singleton_invariance_and_intersection_failure(self):
        early = np.array([[2, 0], [0, 2], [1, 0], [0, 1]])
        late = np.array([[0, 0], [0, 0], [1, 1], [1, 1]])
        base = clone_pair_matrices(early, late)
        changed = clone_pair_matrices(np.vstack((early, [0, 0], [1, 0], [0, 0])),
                                     np.vstack((late, [0, 0], [0, 0], [0, 1])))
        np.testing.assert_array_equal(base['G'], changed['G'])
        np.testing.assert_array_equal(base['H'], changed['H'])
        selected = fit_clone_operator(early, late, 1., settings=OperatorSettings(clone_selection='observed_at_both_times'))
        self.assertEqual(selected['status'], 'rank_deficient_early_pairs')
        self.assertEqual(selected['count_summary']['retained_rows'], 2)

    def test_fixed_type_bias_spectrum_and_physical_rate_withheld(self):
        G, H, *_ = exact_sampling_expectations(); G, H = np.array(G, float), np.array(H, float)
        Q = np.diag([1., .4])
        fit = fit_pair_operator(Q@G@Q, Q@H@Q, 1.,
                               settings=OperatorSettings(capture_model='fixed_type_bias_times_time_scalar'))
        self.assertEqual(fit['status'], 'ok_conditional')
        self.assertAlmostEqual(fit['spectral_gap'], np.log(2), places=12)
        self.assertIsNone(fit['trace_free_physical_generator'])

    def test_failures_retained_and_indefinite_gram_allowed(self):
        cases = [(np.zeros((2, 2)), np.eye(2), 'rank_deficient_early_pairs'),
                 (np.eye(2), np.array([[0., -1.], [1., 0.]]), 'complex_spectrum'),
                 (np.eye(2), np.diag([1., -1.]), 'nonpositive_spectrum'),
                 (np.eye(2), np.array([[2., -1.], [0., 1.]]), 'negative_operator_entry')]
        for G, H, status in cases:
            with self.subTest(status=status):
                fit = fit_pair_operator(G, H, 1.)
                self.assertEqual(fit['status'], status)
                self.assertIsNone(fit['spectral_gap'])
        indefinite = np.array([[0., 1.], [1., 0.]])
        B = np.array([[.9, .3], [.3, .9]])
        fit = fit_pair_operator(indefinite, B@indefinite, 1.)
        self.assertEqual(fit['status'], 'ok_conditional')

    def test_invalid_counts_and_unsupported_settings(self):
        for bad in ([[.5, 0]], [[-1, 2]], [[np.nan, 0]], [[1, 2, 3]]):
            with self.assertRaises(ValueError):
                fit_clone_operator(bad, bad, 1.)
        with self.assertRaises(NotImplementedError):
            OperatorSettings(state_model='latent_emission').validate()
        with self.assertRaises(ValueError):
            OperatorSettings(self_pair_correction='false').validate()

    def test_simulation_zero_dynamics_and_resource_guard_tiny_fixture(self):
        path = Path(__file__).resolve().parents[1]/'scripts/lineage_operator/simulation.py'
        spec = importlib.util.spec_from_file_location('operator_simulation', path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        counts, events = module.advance_clone([2, 3], 1., 0., 0., 0., np.random.default_rng(1))
        np.testing.assert_array_equal(counts, [2, 3]); self.assertEqual(events, 0)
        with self.assertRaises(ValueError):
            module.advance_clone([2, 3], 1., 1., 1., 1., np.random.default_rng(1), max_cells=4)
        with self.assertRaises(ValueError):
            module.advance_clone([.5, 1], 1., 0., 0., 0., np.random.default_rng(1))

    def test_batch_requires_slurm_before_data_or_output_access(self):
        env = dict(os.environ); env.pop('SLURM_JOB_ID', None); env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        command = [sys.executable, 'scripts/lineage_operator/run_finite.py', '--storage-root', 'not-read',
                   '--run-id', 'not-created', '--expected-source', 'not-used']
        completed = subprocess.run(command, env=env, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 2)
        self.assertIn('require Slurm', completed.stderr)


if __name__ == '__main__':
    unittest.main()
