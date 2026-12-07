import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from scipy.optimize._numdiff import approx_derivative

from emfm.models.measurement_order.power import PowerObservation
from emfm.evaluation.measurement_order.study import fold_diagnostic, summarize


class MeasurementOrderTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(321)
        self.reference = rng.lognormal(0, 1.5, (17, 3))
        self.reference /= self.reference.sum(axis=0)
        self.model = PowerObservation(self.reference)

    def test_linear_and_pure_equivalence(self):
        eta = np.array([.3, -.2, 0.])
        theta = np.array([.2, .3, .5])
        p = self.reference @ (theta * np.exp(eta))
        p /= p.sum()
        np.testing.assert_allclose(np.exp(self.model.components(theta, eta, 1.)[0]), p, atol=1e-14)
        for k in range(3):
            for beta in [.2, 1., 4.]:
                log_p, _, derivative = self.model.components(np.eye(3)[k], eta, beta)
                np.testing.assert_allclose(np.exp(log_p), self.reference[:, k], atol=1e-14)
                np.testing.assert_allclose(derivative, 0., atol=1e-14)

    def test_analytic_calibration_gradients(self):
        labels = np.array([[1/3]*3, [.1, .6, .3]])
        counts = np.arange(1, 35).reshape(2, 17)
        for nonlinear, x in [(False, np.array([.2, -.4])), (True, np.array([.2, -.4, np.log(.65)]))]:
            function = lambda a: self.model.loss_gradient(a, counts, labels, nonlinear=nonlinear)
            derivative = approx_derivative(lambda a: function(a)[0], x).ravel()
            np.testing.assert_allclose(function(x)[1], derivative, atol=2e-9, rtol=2e-7)

    def test_mixed_anchor_information_and_no_information_cases(self):
        a = self.model.information(np.ones(3)/3, np.zeros(3), .8)
        self.assertTrue(a['locally_informative'])
        self.assertEqual(a['nuisance_rank'], 2)
        b = self.model.information(np.eye(3)[0], np.zeros(3), .8)
        self.assertFalse(b['locally_informative'])
        identical = PowerObservation(np.tile(self.reference[:, :1], (1, 3)))
        self.assertFalse(identical.information(np.ones(3)/3, np.zeros(3), 1.)['locally_informative'])

    def test_known_anchor_can_recover_power_and_type_scales(self):
        theta, eta, beta = np.ones(3)/3, np.array([.18, -.3, 0.]), .7
        counts = 1e6*np.exp(self.model.components(theta, eta, beta)[0])[None, :]
        fit = self.model.fit(counts, theta[None, :], nonlinear=True)
        self.assertTrue(fit.qualified, fit.trials)
        np.testing.assert_allclose(fit.eta, eta, atol=1e-5)
        self.assertAlmostEqual(fit.beta, beta, places=5)
        self.assertLess(self.model.information(theta, fit.eta, fit.beta)['conditional_log_beta_information_per_RNA'], 1.)

    def test_pooling_identical_known_compositions_is_exact(self):
        counts = np.arange(1, 52, dtype=float).reshape(3, 17)
        labels = np.tile([1/3]*3, (3, 1))
        x = np.array([.1, -.2, np.log(1.3)])
        a = self.model.loss_gradient(x, counts, labels, nonlinear=True)
        b = self.model.loss_gradient(x, counts.sum(axis=0)[None], labels[:1], nonlinear=True)
        np.testing.assert_allclose(a[0], b[0], atol=1e-14)
        np.testing.assert_allclose(a[1], b[1], atol=1e-14)

    def test_zero_budget_is_not_qualified_and_missing_fold_mean_stays_missing(self):
        labels = np.ones((1, 3))/3
        fit = self.model.fit(np.arange(1, 18)[None], labels, nonlinear=True, max_iter=0)
        self.assertFalse(fit.qualified)
        self.assertFalse(self.model.predict(fit, np.ones((1, 17)), labels)['qualified'])
        records = [{'methods': {'power_MLE_calibration': {'validation': {'qualified': False}},
                                'linear_MLE_calibration': {'validation': {'qualified': True, 'equal_well_NLL': 1.}}}}]
        summary = summarize(records)
        self.assertIsNone(next(m for m in summary['methods'] if m['method'] == 'power_MLE_calibration')['mean_equal_well_NLL'])
        self.assertFalse(summary['power_vs_linear']['complete_comparison'])
        self.assertFalse(summary['power_parameters'][0]['fit_qualified'])
        self.assertIsNone(summary['power_parameters'][0]['beta'])

    def test_evaluation_counts_and_truth_do_not_change_known_anchor_diagnostic(self):
        counts = np.tile(np.arange(1., 18.), (12, 1))
        counts[:6] = np.vstack([self.reference[:, k]*1000 for k in [0, 0, 1, 1, 2, 2]])
        task = {'reference': np.arange(6), 'calibration': np.arange(6, 10), 'evaluation': np.arange(10, 12),
                'counts': counts, 'labels': np.ones((12, 3))/3, 'pure': np.array([0, 0, 1, 1, 2, 2]+[-1]*6),
                'fold': 'tiny', 'source': 'celseq2', 'ids': np.array([str(i) for i in range(12)])}
        records = [{'source_metadata': {'mix': m}} for m in ['4', '4', '3', '3', '5', '5', '1', '1', '2', '2', '6', '7']]
        a = fold_diagnostic(task, records, .5, {'max_iter': 100, 'tolerance': 1e-7})
        changed = copy.deepcopy(task)
        changed['counts'][10:] = 1e9
        changed['labels'][10:] = [1., 0., 0.]
        b = fold_diagnostic(changed, records, .5, {'max_iter': 100, 'tolerance': 1e-7})
        for name in a['methods']:
            if 'fit' in a['methods'][name]:
                a['methods'][name]['fit'].pop('seconds')
                b['methods'][name]['fit'].pop('seconds')
        self.assertEqual(a, b)
        json.dumps(a, allow_nan=False)
        self.assertEqual(a['new_query_fits'], 0)

    def test_cli_rejects_non_slurm_before_data_loading(self):
        env = {k: v for k, v in os.environ.items() if k not in ('SLURM_JOB_ID', 'EMFM_JOB_SOURCE_COMMIT')}
        result = subprocess.run([sys.executable, str(Path('scripts/measurement_order/run.py')),
                                 '--storage-root', 'missing', '--run-id', 'test', '--expected-source', 'fake'],
                                capture_output=True, text=True, env=env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('require Slurm', result.stderr)
        self.assertNotIn('FileNotFoundError', result.stderr)


if __name__ == '__main__':
    unittest.main()
