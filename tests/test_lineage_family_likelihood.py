from dataclasses import replace
import unittest
import numpy as np
from emfm.models.lineage_family_likelihood import FamilyModelSettings,PreparedFamily,observed_score,predictive_log_probabilities,FamilyFitSettings,fit_family


class FamilyLikelihoodTests(unittest.TestCase):
    def test_unbounded_coefficient_and_joint_mass_with_analytic_tail_bound(self):
        model=FamilyModelSettings(initial_counts=(2,),early_capture_by_design=(.5,),minimum_early_observed=0)
        prepared=PreparedFamily([1,1,1],[0,1,2],[0,0,0],settings=model);theta=prepared.parameter_vector(.6,.3)
        probability=np.exp(prepared.evaluate(theta)['pattern_log_probabilities'])
        np.testing.assert_allclose(probability,[.225,.105,.0315],atol=1e-14)
        x=[x for x in (0,1) for y in range(61)]+[2];y=list(range(61))*2+[0]
        full=PreparedFamily(x,y,[0]*len(x),settings=model)
        self.assertAlmostEqual(np.exp(full.evaluate(theta)['pattern_log_probabilities']).sum(),1.,places=13)
        self.assertLess(3.0625/2**61,1e-17)
        with self.assertRaises(ValueError):PreparedFamily([2],[1],[0],settings=model)

    def test_selected_mass_each_capture_design_and_complete_cohort_equivalence(self):
        model=FamilyModelSettings(initial_counts=(2,3),early_capture_by_design=(.4,.8))
        for design in (0,1):
            X=[2]*81+[3];Y=list(range(81))+[0]
            data=PreparedFamily(X,Y,[design]*len(X),settings=model)
            theta=data.parameter_vector(.6,.3,[.2])
            self.assertAlmostEqual(np.exp(data.evaluate(theta)['pattern_log_probabilities']).sum(),1.,places=12)
        complete=replace(model,minimum_early_observed=0)
        a=PreparedFamily([0,1,2],[1,0,2],[0,1,0],settings=complete)
        b=PreparedFamily([0,1,2],[1,0,2],[0,1,0],settings=replace(complete,selection_model='ignore_enrollment_negative_control'))
        theta=a.parameter_vector(.5,.2,[.1])
        np.testing.assert_array_equal(observed_score(a,theta)[1],observed_score(b,theta)[1])
        self.assertEqual(observed_score(a,theta)[0],observed_score(b,theta)[0])

    def test_analytic_observed_gradient_for_both_selection_settings(self):
        model=FamilyModelSettings(initial_counts=(2,3,4,5),early_capture_by_design=(.4,.8))
        for selection in ('early_enrollment','ignore_enrollment_negative_control'):
            data=PreparedFamily([2,2,3,2,3,4,2,3],[0,2,1,1,3,0,4,2],[0,1,0,1,1,0,0,1],settings=replace(model,selection_model=selection))
            theta=data.parameter_vector(.6,.3,[.2,-.3,.1]);value,gradient=observed_score(data,theta);numeric=[]
            for j in range(len(theta)):
                plus,minus=theta.copy(),theta.copy();plus[j]+=1e-6;minus[j]-=1e-6
                numeric.append((observed_score(data,plus)[0]-observed_score(data,minus)[0])/2e-6)
            np.testing.assert_allclose(gradient,numeric,atol=1e-7,rtol=1e-6)
            self.assertTrue(np.isfinite(predictive_log_probabilities(data,theta)).all())

    def test_unknown_offspring_EM_and_same_likelihood_direct_agree(self):
        model=FamilyModelSettings(initial_counts=(4,),early_capture_by_design=(.4,.8))
        data=PreparedFamily([2,2,3,3,2,2,3,2],[0,2,0,1,3,1,2,0],[0,1,0,1,1,0,0,1],settings=model)
        settings=FamilyFitSettings(max_iterations=1000,score_tolerance=1e-6)
        em,direct=[fit_family(data,optimizer=name,settings=settings) for name in ('em','direct')]
        self.assertEqual(em['status'],'ok_observed_likelihood');self.assertEqual(direct['status'],'ok_observed_likelihood')
        self.assertAlmostEqual(em['log_likelihood'],direct['log_likelihood'],places=6)
        for start in em['starts']:
            values=[start['initial_log_likelihood']]+[row['log_likelihood'] for row in start['trace']]
            self.assertTrue(all(b>=a-1e-9 for a,b in zip(values,values[1:])))
        np.testing.assert_allclose(em['theta'],direct['theta'],atol=1e-4)

    def test_unknown_root_budget_early_enrollment_and_zero_outcome_guards(self):
        model=FamilyModelSettings(initial_counts=(2,3,4,5),early_capture_by_design=(.4,.8))
        data=PreparedFamily([2,2,3,2],[0,2,1,3],[0,1,0,1],settings=model)
        fit=fit_family(data,settings=FamilyFitSettings(max_iterations=1))
        self.assertEqual(fit['status'],'iteration_budget_exhausted');self.assertIsNone(fit['theta'])
        self.assertEqual(len(fit['starts']),2)
        for start in fit['starts']:
            self.assertLessEqual(start['trace'][0]['weight_mstep']['negative_Q_after'],start['trace'][0]['weight_mstep']['negative_Q_before']+1e-10)
        zero=PreparedFamily([2,2],[0,0],[0,1],settings=model)
        self.assertEqual(fit_family(zero)['status'],'all_late_zero_nonidentification')
        with self.assertRaises(ValueError):PreparedFamily([1],[2],[0],settings=model)
        with self.assertRaises(ValueError):PreparedFamily([2],[0],[0],settings=replace(model,initial_counts=(1,2)))


if __name__=='__main__':unittest.main()
