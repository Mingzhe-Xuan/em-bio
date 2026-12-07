import unittest
import numpy as np
from scipy.special import gammaln
from scipy.optimize import minimize
from emfm.models.count_supported_programs import ConditionalPrograms, fit_programs, hard_partition, source_prediction


class CountSupportedProgramTests(unittest.TestCase):
    def test_poisson_conditional_eliminates_gene_baseline(self):
        x=np.array([2.,1.,3.]);exposure=np.array([2.,5.,3.]);effect=np.array([.5,-.2,.1])
        rate=exposure*np.exp(effect);pi=rate/rate.sum();total=x.sum()
        expected=gammaln(total+1)-gammaln(x+1).sum()+x@np.log(pi)
        for alpha in (.3,4.):
            lam=alpha*rate
            joint=float(x@np.log(lam)-lam.sum()-gammaln(x+1).sum())
            log_total=total*np.log(lam.sum())-lam.sum()-gammaln(total+1)
            self.assertAlmostEqual(joint-log_total,expected,places=12)

    def test_EM_MAP_mstep_matches_constrained_optimization(self):
        x=np.array([[12.,3.],[2.,9.],[6.,5.],[4.,20.]])
        m=ConditionalPrograms([x],2,profile_prior=2.,weight_prior=3.)
        z=np.array([[.9,.1],[.2,.8],[.7,.3],[.1,.9]])
        profiles,weights=m.m_step(z)
        c=z.T@x+2*m.baselines[0][None,:]
        for j in range(2):
            fit=minimize(lambda p:-float(c[j]@np.log(p)),[.5,.5],method='SLSQP',bounds=[(.00001,.99999)]*2,
                         constraints={'type':'eq','fun':lambda p:p.sum()-1},options={'ftol':1e-12})
            self.assertTrue(fit.success)
            np.testing.assert_allclose(fit.x,profiles[0][j],atol=1e-7)
        np.testing.assert_allclose(weights,(z.sum(axis=0)+1.5)/7.)

    def test_count_depth_changes_membership_confidence(self):
        p=[np.array([[.8,.2],[.2,.8]])];omega=np.array([.5,.5])
        small=ConditionalPrograms([np.eye(2)],2).evaluate(p,omega)['responsibilities']
        deep=ConditionalPrograms([np.eye(2)*20],2).evaluate(p,omega)['responsibilities']
        self.assertAlmostEqual(small[0,0],.8)
        self.assertGreater(deep[0,0],.999999)
        self.assertEqual(int(small[0].argmax()),int(deep[0].argmax()))

    def test_opposing_type_responses_and_monotone_fixedpoints(self):
        a=np.array([[90.,10.],[80.,20.],[10.,90.],[20.,80.]])
        b=a[:,::-1].copy();m=ConditionalPrograms([a,b],2)
        answer=fit_programs(m,[('coherent',np.array([0,0,1,1])),('mixed',np.array([0,1,0,1]))])
        self.assertTrue(answer['converged'])
        self.assertEqual(answer['labels'][0],answer['labels'][1])
        self.assertEqual(answer['labels'][2],answer['labels'][3])
        self.assertNotEqual(answer['labels'][0],answer['labels'][2])
        for trial in answer['trials']:
            h=trial['objective_history']
            self.assertTrue(all(v<=u+1e-11 for u,v in zip(h,h[1:])))
        self.assertFalse(answer['global_optimum_claim'])

    def test_ragged_sources_zero_gene_and_explicit_fractional_contract(self):
        a=np.array([[5.,1.,2.],[1.,5.,2.],[0.,0.,0.]])
        b=np.array([[1.],[4.],[0.]])
        m=ConditionalPrograms([a,b],2)
        result=fit_programs(m,[('fixed',np.array([0,1,0]))])
        self.assertTrue(result['converged']);self.assertEqual(result['actual_source_widths'],[3,1])
        self.assertEqual(result['uninformative_genes'],1)
        np.testing.assert_allclose(result['responsibilities'][-1],result['weights'])
        with self.assertRaises(ValueError):ConditionalPrograms([a+.1,b],2)
        f=ConditionalPrograms([a+.1,b],2,allow_fractional_counts=True)
        self.assertFalse(f.integer_input)
        for bad in ([np.zeros((3,2))],[np.array([[1.,-1.],[2.,2.]])],[np.ones((2,2)),np.ones((3,2))]):
            with self.assertRaises(ValueError):ConditionalPrograms(bad,2)

    def test_empty_program_is_failure_not_repaired(self):
        with self.assertRaises(ValueError):hard_partition(np.full((6,2),.5))
        x=np.tile(np.array([3.,7.]),(6,1));m=ConditionalPrograms([x],2)
        answer=fit_programs(m,[('balanced',np.array([0,0,0,1,1,1]))])
        self.assertFalse(answer['converged'])
        self.assertTrue(answer['trials'][0]['EM_fixed_point_passed'])
        self.assertFalse(answer['trials'][0]['all_hard_programs_present'])

    def test_independent_prediction_exposure_offsets_and_no_mutation(self):
        x=np.array([[8.,2.],[4.,1.]])
        m=ConditionalPrograms([x],1);fit=fit_programs(m,[('single',np.zeros(2,int))])
        self.assertTrue(fit['converged'])
        old=fit['profiles'][0].copy();z=fit['responsibilities'].copy()
        b=np.array([[1.,9.],[2.,18.]])
        pred=source_prediction([b],fit,training_exposures=m.exposures)
        expected=-float(np.sum(b*np.log([.1,.9])))/b.sum()
        self.assertAlmostEqual(pred['hard_partition_NLL_per_RNA'],expected)
        self.assertAlmostEqual(pred['soft_gene_predictive_NLL_per_RNA'],expected)
        np.testing.assert_array_equal(old,fit['profiles'][0]);np.testing.assert_array_equal(z,fit['responsibilities'])
        self.assertFalse(pred['validation_used_for_learning'])


if __name__=='__main__':unittest.main()
