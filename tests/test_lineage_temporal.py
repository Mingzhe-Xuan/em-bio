import importlib.util
from pathlib import Path
import os
import subprocess
import sys
import unittest
import numpy as np
from scipy.linalg import expm
from emfm.models.lineage_temporal import TemporalMomentSettings, fit_temporal_moment_control
from emfm.models.lineage_operator.scaling_invariant import two_lag_scaling_gap

directory = Path(__file__).resolve().parents[1]/'scripts/lineage_temporal'
spec = importlib.util.spec_from_file_location('temporal_fixture_simulation', directory/'simulation.py')
simulation = importlib.util.module_from_spec(spec); spec.loader.exec_module(simulation)


class TemporalLineageTests(unittest.TestCase):
    def test_general_rates_generator_and_two_independent_exact_controls(self):
        A = simulation.mean_generator({'birth': [.9, .55], 'death': [.3, .45], 'switch': [.25, .5]})
        np.testing.assert_allclose(A, [[.35, .5], [.25, -.4]])
        Q0 = np.diag([1/.65, 1/.25])
        C1 = .2*np.diag([.25, .8])@expm(A)@Q0
        C2 = .7*np.diag([.8, .15])@expm(2*A)@Q0
        true_gap = np.ptp(np.linalg.eigvals(A))
        invariant = two_lag_scaling_gap(C1, C2, 1., 2.)
        control = fit_temporal_moment_control([C1, C2], [1., 2.])
        self.assertEqual(invariant['status'], 'ok_two_lag_conditional')
        self.assertEqual(control['status'], 'ok_constrained_moment_fit')
        self.assertAlmostEqual(invariant['spectral_gap'], true_gap, places=10)
        self.assertAlmostEqual(control['spectral_gap'], true_gap, places=8)
        self.assertLess(control['squared_residual'], 1e-15)

    def test_fixed_budget_and_nonpositive_failures_are_preserved(self):
        A = np.array([[.35, .5], [.25, -.4]])
        result = fit_temporal_moment_control([expm(A), expm(2*A)], [1., 2.],
                                           settings=TemporalMomentSettings(max_nfev=1))
        self.assertEqual(result['status'], 'optimizer_budget_exhausted')
        self.assertEqual(len(result['starts']), 3)
        self.assertIsNone(result['spectral_gap'])
        result = fit_temporal_moment_control([np.eye(2), np.eye(2)], [1., 2.])
        self.assertEqual(result['status'], 'nonpositive_operator_entry')

    def test_single_event_birth_death_switch_with_independent_schedule(self):
        class Schedule:
            def __init__(self): self.steps = iter([.1, 10.])
            def exponential(self, ignored): return next(self.steps)
            def random(self): return .1
        for event, expected in [('birth', [2, 0]), ('death', [0, 0]), ('switch', [0, 1])]:
            rates = {key: [int(key == event), 0.] for key in ('birth', 'death', 'switch')}
            final, events = simulation.advance([1, 0], 1., rates, Schedule())
            np.testing.assert_array_equal(final, expected); self.assertEqual(events, 1)

    def test_serial_observation_disjointness_without_dynamics_tiny_fixture(self):
        plan = {'initial_compositions': [[4, 0], [2, 2]], 'initial_probabilities': [.5, .5],
                'intervals': [1., 1.], 'harvest': [.5, .3, 1.]}
        case = {'capture': [[1., 1.]]*3, 'rates': {'birth': [0., 0.], 'death': [0., 0.], 'switch': [0., 0.]}}
        arrays, diagnostic = simulation.simulate_serial(5, case, plan, 1)
        np.testing.assert_array_equal(arrays['observed_0']+arrays['observed_1']+arrays['observed_2'], arrays['actual_0'])
        self.assertEqual(diagnostic['branching_events'], 0)

    def test_finite_cli_slurm_guard(self):
        env = dict(os.environ); env.pop('SLURM_JOB_ID', None); env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        result = subprocess.run([sys.executable, 'scripts/lineage_temporal/run_finite.py', '--storage-root', 'not-read',
            '--run-id', 'not-created', '--expected-source', 'not-used'], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('require Slurm', result.stderr)


if __name__ == '__main__': unittest.main()
