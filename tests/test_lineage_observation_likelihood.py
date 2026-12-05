from fractions import Fraction as F
from itertools import product
import unittest
import numpy as np
from emfm.models.lineage_observation_likelihood import ObservationSettings,enrollment_probability,joint_probability,thin_offspring_pmf
from emfm.models.lineage_observation_likelihood import WeightEMSettings,population_to_selected_weights,selected_responsibilities,fit_selected_weights


class ObservationLikelihoodTests(unittest.TestCase):
    def identity(self):return [{(1,0):1.},{(0,1):1.}]

    def test_exhaustive_destructive_categories_and_single_cell_exclusivity(self):
        h=F(1,2);q=(F(1,2),F(1,4));settings=ObservationSettings(early_harvest=float(h),early_capture=tuple(map(float,q)))
        distribution={}
        for events in product(range(3),repeat=3):
            X=[0,0];Y=[0,0];probability=F(1)
            for state,event in zip((0,0,1),events):
                probability*=(h*q[state],h*(1-q[state]),1-h)[event]
                if event==0:X[state]+=1
                if event==2:Y[state]+=1
            key=tuple(X+Y);distribution[key]=distribution.get(key,F(0))+probability
        for key,p in distribution.items():
            self.assertAlmostEqual(joint_probability(key[:2],key[2:],(2,1),self.identity(),settings=settings),float(p),places=14)
        self.assertEqual(joint_probability((1,0),(1,0),(1,0),self.identity(),settings=settings),0.)
        self.assertAlmostEqual(joint_probability((1,0),(1,0),(2,0),self.identity(),settings=settings),.25)

    def test_endpoint_thinning_and_full_joint_mass(self):
        pmf=thin_offspring_pmf({(2,0):.5,(0,2):.5},(.25,.75))
        self.assertAlmostEqual(sum(pmf.values()),1.,places=14)
        self.assertAlmostEqual(sum(k[0]*v for k,v in pmf.items()),.25)
        self.assertAlmostEqual(sum(k[1]*v for k,v in pmf.items()),.75)
        settings=ObservationSettings(early_capture=(.5,.5));mass=selected=0.
        for x,y0,y1 in product(range(3),range(5),range(5)):
            p=joint_probability((x,0),(y0,y1),(2,0),[pmf,pmf],settings=settings)
            mass+=p
            if x>=2:selected+=p
        self.assertAlmostEqual(mass,1.,places=13)
        self.assertAlmostEqual(selected,enrollment_probability((2,0),settings=settings),places=13)

    def test_early_selection_changes_mixture_weights_and_correct_posterior(self):
        settings=ObservationSettings(early_capture=(.5,.5));roots=[(2,0),(3,0)]
        selection=np.array([enrollment_probability(n,settings=settings) for n in roots])
        np.testing.assert_allclose(selection,[.0625,.15625])
        selected=population_to_selected_weights([.5,.5],selection)
        np.testing.assert_allclose(selected,[2/7,5/7])
        joint=np.array([joint_probability((2,0),(0,0),n,self.identity(),settings=settings) for n in roots])
        result=selected_responsibilities(np.log((joint/selection)[None,:]),selected)
        np.testing.assert_allclose(result['responsibilities'][0],[4/7,3/7])
        np.testing.assert_allclose(result['responsibilities'][0],joint/joint.sum())
        wrong=selected_responsibilities(np.log((joint/selection)[None,:]),[.5,.5])
        self.assertGreater(abs(wrong['responsibilities'][0,0]-4/7),.1)

    def test_fixed_component_EM_monotonic_and_analytic_MLE(self):
        L=np.log([[.9,.1],[.9,.1],[.1,.9]])
        fit=fit_selected_weights(L,[.2,.8],settings=WeightEMSettings(weight_tolerance=1e-11,loglik_tolerance=1e-12))
        self.assertEqual(fit['status'],'ok_fixed_component_weights')
        self.assertTrue(all(b>=a-1e-12 for a,b in zip(fit['log_likelihood_trace'],fit['log_likelihood_trace'][1:])))
        np.testing.assert_allclose(fit['selected_weights'],[17/24,7/24],atol=1e-8)
        np.testing.assert_allclose(fit['population_weights_conditional_on_positive_enrollment_support'],[68/75,7/75],atol=1e-8)
        self.assertFalse(fit['true_branching_rates_estimated']);self.assertFalse(fit['unseen_zero_selection_population_mass_identified'])

    def test_budget_nonidentification_support_and_no_tail_renormalization(self):
        L=np.log([[.9,.1],[.9,.1],[.1,.9]])
        fit=fit_selected_weights(L,[.2,.8],settings=WeightEMSettings(max_iterations=1))
        self.assertEqual(fit['status'],'iteration_budget_exhausted');self.assertEqual(len(fit['log_likelihood_trace']),2)
        fit=fit_selected_weights(L,[0.,.8]);self.assertEqual(fit['status'],'zero_enrollment_components_not_identifiable')
        result=selected_responsibilities([[-np.inf,-np.inf]],[.5,.5])
        self.assertEqual(result['status'],'observation_outside_component_support');self.assertEqual(result['unsupported_rows'],[0])
        flat=fit_selected_weights(np.log([[.5,.5],[.5,.5]]),[1.,1.])
        self.assertFalse(flat['unique_weights_on_observed_likelihoods'])
        with self.assertRaises(ValueError):thin_offspring_pmf({(0,0):.9},(.5,.5))
        with self.assertRaises(ValueError):joint_probability((0,0),(0,0),(100,0),self.identity())


if __name__=='__main__':unittest.main()
