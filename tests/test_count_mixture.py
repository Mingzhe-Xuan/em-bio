import unittest

import numpy as np

from emfm.models.count_mixture import (
    _objective_gradient, fit_count_mixture, rna_fractions_from_read_weights)


class CountMixtureTests(unittest.TestCase):
    def setUp(self):
        self.profiles=np.array([[.7,.1,.1],[.1,.6,.1],[.1,.2,.7],[.1,.1,.1]])
        self.truth=np.array([.2,.3,.5])
        self.counts=10000*(self.profiles@self.truth)

    def test_EM_recovers_identifiable_shares_monotonically_and_is_count_scale_invariant(self):
        fit=fit_count_mixture(self.counts,self.profiles,max_iter=1000,tol=1e-11)
        self.assertTrue(fit['converged'])
        np.testing.assert_allclose(fit['weights'],self.truth,atol=1e-9)
        self.assertTrue(np.all(np.diff(fit['objective_history_per_read'])<=1e-12))
        scaled=fit_count_mixture(self.counts*3,self.profiles,max_iter=1000,tol=1e-11)
        np.testing.assert_allclose(scaled['weights'],fit['weights'],atol=1e-12)
        unfinished=fit_count_mixture(self.counts,self.profiles,max_iter=1,tol=1e-15)
        self.assertFalse(unfinished['converged'])

    def test_matched_direct_control_and_analytic_gradient(self):
        fit=fit_count_mixture(self.counts,self.profiles,solver='slsqp',tol=1e-13)
        self.assertTrue(fit['converged']);np.testing.assert_allclose(fit['weights'],self.truth,atol=1e-6)
        weights=np.array([.25,.35,.4]);relative=self.counts/self.counts.sum()
        value,gradient=_objective_gradient(weights,relative,self.profiles)
        numeric=np.empty(3);eps=1e-6
        for j in range(3):
            delta=np.eye(3)[j]*eps
            numeric[j]=(_objective_gradient(weights+delta,relative,self.profiles)[0]
                        -_objective_gradient(weights-delta,relative,self.profiles)[0])/(2*eps)
        np.testing.assert_allclose(gradient,numeric,atol=1e-8)
        em=fit_count_mixture(self.counts,self.profiles,tol=1e-11)
        self.assertAlmostEqual(em['objective_history_per_read'][-1],fit['objective_history_per_read'][-1],places=11)

    def test_read_shares_do_not_equal_RNA_mass_without_source_yields(self):
        yields=np.array([1.,2.,4.]);read=self.truth*yields;read/=read.sum()
        self.assertGreater(np.max(np.abs(read-self.truth)),.1)
        np.testing.assert_allclose(rna_fractions_from_read_weights(read,yields),self.truth)
        for bad in ([1,0,4],[1,np.nan,4],[-1,2,4]):
            with self.assertRaises(ValueError):rna_fractions_from_read_weights(read,bad)
        with self.assertRaises(ValueError):rna_fractions_from_read_weights([1e-300],[1e300])

    def test_boundary_solution_keeps_EM_budget_exhaustion_visible(self):
        counts=10000*self.profiles[:,0]
        em=fit_count_mixture(counts,self.profiles,max_iter=100,tol=1e-13)
        direct=fit_count_mixture(counts,self.profiles,solver='slsqp',max_iter=100,tol=1e-13)
        self.assertFalse(em['converged']);self.assertEqual(em['iterations'],100)
        self.assertTrue(direct['converged'])
        np.testing.assert_allclose(direct['weights'],[1,0,0],atol=1e-7)
        self.assertLess(direct['objective_history_per_read'][-1],em['objective_history_per_read'][-1])

    def test_invalid_support_count_initialization_and_solver_are_refused(self):
        for counts,profiles,kwargs in [
            (self.counts*0,self.profiles,{}),(-self.counts,self.profiles,{}),
            (self.counts,self.profiles*2,{}),(self.counts,self.profiles,{'initial':[1,0,0]}),
            (self.counts,self.profiles,{'solver':'unknown'}),
            (self.counts,self.profiles,{'max_iter':0})]:
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):fit_count_mixture(counts,profiles,**kwargs)

    def test_squared_EM_preserves_likelihood_and_reduces_maps_on_identifiable_case(self):
        accelerated=fit_count_mixture(self.counts,self.profiles,solver='squarem',max_iter=2000,tol=1e-10)
        ordinary=fit_count_mixture(self.counts,self.profiles,max_iter=2000,tol=1e-10)
        self.assertTrue(accelerated['converged'])
        np.testing.assert_allclose(accelerated['weights'],self.truth,atol=1e-8)
        self.assertTrue(np.all(np.diff(accelerated['objective_history_per_read'])<=1e-12))
        self.assertLess(accelerated['em_map_evaluations'],ordinary['em_map_evaluations'])
        self.assertLess(accelerated['frank_wolfe_gap_per_read'],1e-8)

    def test_squared_EM_budget_boundary_and_near_collinear_controls(self):
        unfinished=fit_count_mixture(self.counts,self.profiles,solver='squarem',max_iter=1,tol=1e-15)
        self.assertFalse(unfinished['converged']);self.assertEqual(unfinished['em_map_evaluations'],1)
        for profiles,truth in ((self.profiles,np.array([1.,0,0])),
                (np.column_stack([self.profiles[:,0],.98*self.profiles[:,0]+.02*self.profiles[:,1],self.profiles[:,2]]),self.truth)):
            counts=10000*(profiles@truth)
            accelerated=fit_count_mixture(counts,profiles,solver='squarem',max_iter=2000,tol=1e-10)
            direct=fit_count_mixture(counts,profiles,solver='slsqp',max_iter=2000,tol=1e-13)
            self.assertLessEqual(accelerated['em_map_evaluations'],2000)
            self.assertTrue(np.all(accelerated['weights']>=0));self.assertAlmostEqual(accelerated['weights'].sum(),1)
            self.assertTrue(np.all(np.diff(accelerated['objective_history_per_read'])<=1e-12))
            self.assertLess(accelerated['objective_history_per_read'][-1]-direct['objective_history_per_read'][-1],1e-8)
            self.assertLess(accelerated['frank_wolfe_gap_per_read'],1e-7)
