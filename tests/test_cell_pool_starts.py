import math
import unittest

import numpy as np
from scipy.stats import binom

from emfm.models.cell_pool import CellPoolSettings, DiscreteCellLoads
from emfm.models.cell_pool.calibrated_starts import calibrated_pair_starts, fit_calibrated_pair_from_moments


def data(distribution,a=4.,omega=(.64,.32,.04),depth=3):
    u=np.asarray(distribution.relative_loads[0]);rho=np.asarray(distribution.probabilities[0])
    r=a*u/(a*u+1)
    phi=np.array([[.85,.2],[.15,.8]])
    shares=np.r_[0.,r,1.];weights=np.r_[omega[0],omega[1]*rho,omega[2]]
    q=phi[0,1]+(phi[0,0]-phi[0,1])*shares
    y=np.arange(depth+1)
    return np.c_[y,depth-y],phi,binom.pmf(y[:,None],depth,q)@weights


class CalibratedStartTests(unittest.TestCase):
    def test_same_model_moments_recover_start_without_population_labels(self):
        loads=DiscreteCellLoads(((.25,1.75),(1.,)),((.5,.5),(1.,)))
        counts,phi,weights=data(loads)
        report=calibrated_pair_starts(counts,phi,loads,weights=weights)
        self.assertIsNone(report['failure'])
        self.assertEqual(len(report['candidates']),1)
        start=report['candidates'][0]
        np.testing.assert_allclose(start['cell_fractions'],[.2,.8],atol=2e-11)
        np.testing.assert_allclose(start['count_probabilities'],[.64,.32,.04],atol=2e-11)
        self.assertAlmostEqual(start['log_yields'][0],math.log(4),places=10)
        for prior in ('multinomial','unrestricted'):
            result=fit_calibrated_pair_from_moments(counts,phi,loads,weights=weights,
                  settings=CellPoolSettings(rna_yield_variation='cell_specific',cell_count_prior=prior))
            self.assertFalse(result.multiple_equivalent_candidates)
            self.assertIsNotNone(result.selected_fit)
            self.assertTrue(result.selected_fit.converged)
            self.assertLessEqual(result.selected_fit.iterations,3)
            np.testing.assert_allclose(result.selected_fit.cell_fractions,[.2,.8],atol=2e-10)

    def test_multiple_calibrated_roots_retain_identification_ambiguity(self):
        loads=DiscreteCellLoads(((.01,1.99),(1.,)),((.5,.5),(1.,)))
        a=1/math.sqrt(.01*1.99)
        counts,phi,weights=data(loads,a,omega=(.3,.4,.3))
        report=calibrated_pair_starts(counts,phi,loads,weights=weights)
        self.assertGreaterEqual(len(report['candidates']),3)
        result=fit_calibrated_pair_from_moments(counts,phi,loads,weights=weights,
                     settings=CellPoolSettings(rna_yield_variation='cell_specific',cell_count_prior='unrestricted'))
        self.assertTrue(result.multiple_equivalent_candidates)
        self.assertIsNone(result.selected_fit)
        self.assertGreaterEqual(len(result.training_equivalent_indices),3)

    def test_four_reads_resolve_this_three_read_ambiguity(self):
        loads=DiscreteCellLoads(((.01,1.99),(1.,)),((.5,.5),(1.,)))
        a=1/math.sqrt(.01*1.99)
        counts,phi,weights=data(loads,a,omega=(.3,.4,.3),depth=4)
        result=fit_calibrated_pair_from_moments(counts,phi,loads,weights=weights,max_iterations=2,
                     settings=CellPoolSettings(rna_yield_variation='cell_specific',cell_count_prior='unrestricted'))
        self.assertFalse(result.multiple_equivalent_candidates)
        self.assertIsNotNone(result.selected_fit)
        np.testing.assert_allclose(result.selected_fit.cell_fractions,[.5,.5],atol=2e-9)
        self.assertAlmostEqual(result.selected_fit.relative_rna_yields[0],a,places=7)

    def test_uninformative_or_invalid_moments_do_not_silently_fall_back(self):
        loads=DiscreteCellLoads(((1.,),(1.,)),((1.,),(1.,)))
        report=calibrated_pair_starts([[3,0],[0,3]],np.eye(2),loads)
        self.assertFalse(report['candidates'])
        with self.assertRaises(ValueError):
            fit_calibrated_pair_from_moments([[3,0],[0,3]],np.eye(2),loads)
        with self.assertRaises(ValueError):
            calibrated_pair_starts([[1,1]],np.eye(2),loads)
