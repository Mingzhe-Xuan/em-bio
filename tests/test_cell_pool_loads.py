"""Tiny deterministic tests of an optional calibrated cell-level RNA layer."""
import math
import unittest

import numpy as np
from scipy.stats import binom

from emfm.models.cell_pool import (CellPoolSettings, DiscreteCellLoads,
                                  expectation_step, fit_cell_pool_em)
from emfm.models.cell_pool.cell_loads import _negative_load_yield_q


def population(omega=(.64,.32,.04),depth=12,phi=None):
    phi=np.eye(2) if phi is None else np.asarray(phi)
    r=np.array([0.,.5,.875,1.])
    weights=np.array([omega[0],omega[1]/2,omega[1]/2,omega[2]])
    q=phi[0,1]+(phi[0,0]-phi[0,1])*r
    y=np.arange(depth+1)
    return np.c_[y,depth-y],phi,binom.pmf(y[:,None],depth,q[None,:])@weights


class CellLoadTests(unittest.TestCase):
    def setUp(self):
        self.loads=DiscreteCellLoads(((.25,1.75),(1.,)),((.5,.5),(1.,)))
        self.settings=CellPoolSettings(rna_yield_variation='cell_specific')

    def test_calibrated_likelihood_and_latent_conservation(self):
        counts,phi,weights=population()
        stats=expectation_step(counts,phi,2,[.2,.8],[math.log(4),0],weights=weights,
                               settings=self.settings,load_distribution=self.loads)
        self.assertAlmostEqual(stats.log_likelihood,float(weights@np.log(weights)),places=12)
        np.testing.assert_allclose(stats.expected_cells.sum(axis=1),2.,atol=1e-12)
        np.testing.assert_allclose(stats.expected_reads.sum(axis=1),12.,atol=1e-12)
        np.testing.assert_allclose(weights@stats.expected_cells,[.4,1.6],atol=1e-12)
        support=stats.supports[2]
        for index in range(len(support.type_states)):
            self.assertAlmostEqual(np.exp(support.log_load_prior[support.type_state_indices==index]).sum(),1.,places=12)
        shifted=expectation_step(counts,phi,2,[.2,.8],[math.log(4)+7,7],weights=weights,
                                 settings=self.settings,load_distribution=self.loads)
        self.assertAlmostEqual(stats.log_likelihood,shifted.log_likelihood,places=12)

    def test_iid_calibrated_layer_recovers_mean_yield_and_cells(self):
        counts,phi,weights=population()
        fit=fit_cell_pool_em(counts,phi,2,weights=weights,settings=self.settings,load_distribution=self.loads)
        self.assertTrue(fit.converged)
        np.testing.assert_allclose(fit.cell_fractions,[.2,.8],atol=3e-5)
        np.testing.assert_allclose(fit.relative_rna_yields,[4,1],atol=8e-4)
        self.assertGreaterEqual(min(np.diff(fit.log_likelihood_trace)),-1e-10)
        self.assertEqual(fit.load_distribution['relative_loads'],[[.25,1.75],[1.]])

    def test_free_coarse_count_law_and_fixed_yield_switch(self):
        counts,phi,weights=population((.56,.28,.16))
        settings=CellPoolSettings(rna_yield_variation='cell_specific',cell_count_prior='unrestricted')
        fit=fit_cell_pool_em(counts,phi,2,weights=weights,settings=settings,load_distribution=self.loads)
        self.assertTrue(fit.converged)
        np.testing.assert_allclose(fit.cell_fractions,[.3,.7],atol=8e-5)
        np.testing.assert_allclose(fit.relative_rna_yields,[4,1],atol=2e-3)
        np.testing.assert_allclose(fit.count_probabilities_by_size[2],[.56,.28,.16],atol=8e-5)
        fixed=fit_cell_pool_em(counts,phi,2,weights=weights,load_distribution=self.loads,
                               initial_log_yields=[math.log(4),0],
                               settings=CellPoolSettings(rna_yield_variation='cell_specific',
                                                        cell_count_prior='unrestricted',learn_rna_yields=False))
        np.testing.assert_allclose(fixed.relative_rna_yields,[4,1],atol=1e-12)

    def test_degenerate_loads_reduce_to_shared_branch(self):
        counts,phi,weights=population()
        degenerate=DiscreteCellLoads(((1.,),(1.,)),((1.,),(1.,)))
        shared=fit_cell_pool_em(counts,phi,2,weights=weights)
        extended=fit_cell_pool_em(counts,phi,2,weights=weights,
                                  settings=self.settings,load_distribution=degenerate)
        self.assertAlmostEqual(shared.log_likelihood_trace[-1],extended.log_likelihood_trace[-1],places=10)
        np.testing.assert_allclose(shared.cell_fractions,extended.cell_fractions,atol=2e-5)
        np.testing.assert_allclose(shared.relative_rna_yields,extended.relative_rna_yields,atol=2e-4)

    def test_concave_load_yield_mstep(self):
        counts,phi,weights=population()
        stats=expectation_step(counts,phi,2,[.4,.6],[0,0],weights=weights,
                               settings=self.settings,load_distribution=self.loads)
        reads=weights@stats.expected_reads
        objective=lambda v:_negative_load_yield_q(np.array([v]),stats,reads)[0]
        self.assertLessEqual(objective(.4),.5*(objective(-.1)+objective(.9))+1e-12)
        numerical=(objective(.4+1e-5)-objective(.4-1e-5))/2e-5
        analytic=_negative_load_yield_q(np.array([.4]),stats,reads)[1][0]
        self.assertAlmostEqual(analytic,numerical,places=8)

    def test_explicit_calibration_and_expanded_state_contracts(self):
        counts,phi,weights=population()
        with self.assertRaisesRegex(ValueError,'calibration'):
            fit_cell_pool_em(counts,phi,2,weights=weights,settings=self.settings)
        with self.assertRaises(ValueError):
            fit_cell_pool_em(counts,phi,2,load_distribution=self.loads)
        for bad in (DiscreteCellLoads(((1.,),(2.,)),((1.,),(1.,))),
                    DiscreteCellLoads(((0.,2.),(1.,)),((.5,.5),(1.,))),
                    DiscreteCellLoads(((1.,),(1.,)),((.5,),(1.,)))):
            with self.assertRaises(ValueError):
                fit_cell_pool_em(counts,phi,2,settings=self.settings,load_distribution=bad)
        with self.assertRaisesRegex(ValueError,'enumeration'):
            fit_cell_pool_em(counts,phi,4,settings=self.settings,load_distribution=self.loads,max_states=10)
        with self.assertRaises(ValueError):
            fit_cell_pool_em(counts,phi,2,load_distribution=self.loads,
                             settings=CellPoolSettings(observation_model='mean_only',rna_yield_variation='cell_specific',learn_rna_yields=False))
