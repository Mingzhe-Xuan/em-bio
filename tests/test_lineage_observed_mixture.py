import math
import unittest
import numpy as np
from emfm.models.lineage_observed_mixture import ObservedModelSettings,PreparedObserved,ObservedFitSettings,fit_mixture,parameter_vector,predictive,observed_score,initial_parameters
from emfm.models.lineage_observed_mixture.regression import RegressionSettings,features,regression_score,predictive_regression,fit_regression


class ObservedMixtureTests(unittest.TestCase):
    def test_joint_mass_with_explicit_geometric_tail(self):
        settings=ObservedModelSettings(components=2)
        theta=parameter_vector([.3,.7],[.2,.6],[.4,.2],[.3,.5],settings)
        x=np.repeat(np.arange(2,32),32);y=np.tile(np.arange(32),30)
        data=PreparedObserved(x,y,settings=settings);logp,_=data.evaluate(theta)
        mass=np.exp(logp).sum();missing=.6**30+.5**31
        self.assertLessEqual(abs(1-mass),missing)
        self.assertGreater(mass,1-missing)
        with self.assertRaises(ValueError):PreparedObserved([1],[0],settings=settings)

    def test_analytic_observed_gradient_matches_finite_differences(self):
        settings=ObservedModelSettings(components=2)
        data=PreparedObserved([2,2,3,4,3,2],[0,1,2,4,0,3],settings=settings)
        theta=parameter_vector([.4,.6],[.3,.6],[.2,.5],[.4,.7],settings)
        _,gradient=observed_score(data,theta);numeric=[]
        for j in range(len(theta)):
            plus,minus=theta.copy(),theta.copy();plus[j]+=1e-6;minus[j]-=1e-6
            numeric.append((observed_score(data,plus)[0]-observed_score(data,minus)[0])/2e-6)
        np.testing.assert_allclose(gradient,numeric,atol=1e-7,rtol=1e-6)

    def test_EM_and_direct_identified_one_component_same_likelihood(self):
        model=ObservedModelSettings(components=1)
        data=PreparedObserved([2,2,3,4,3,2],[0,1,2,4,0,3],settings=model)
        settings=ObservedFitSettings(start_seeds=(11,22),max_iterations=200,score_tolerance=1e-6)
        starts=initial_parameters(data,settings.start_seeds)
        em,direct=[fit_mixture(data,optimizer=name,settings=settings,starts=starts) for name in ('em','direct')]
        self.assertEqual(em['status'],'ok_observed_mixture');self.assertEqual(direct['status'],'ok_observed_mixture')
        self.assertAlmostEqual(em['log_likelihood'],direct['log_likelihood'],places=8)
        np.testing.assert_allclose(em['theta'],[.4,1/3,.6],atol=1e-8)
        np.testing.assert_allclose(em['theta'],direct['theta'],atol=1e-5)
        for start in em['starts']:
            ll=[start['initial_log_likelihood']]+[r['log_likelihood'] for r in start['trace']]
            self.assertTrue(all(b>=a-1e-9 for a,b in zip(ll,ll[1:])))
        self.assertEqual([v['initial_theta'] for v in em['starts']],[v['initial_theta'] for v in direct['starts']])

    def test_exact_unbounded_transport_against_independent_finite_sum(self):
        settings=ObservedModelSettings(components=2)
        w,b,a,r=np.array([.3,.7]),np.array([.2,.6]),np.array([.4,.2]),np.array([.3,.5])
        theta=parameter_vector(w,b,a,r,settings)
        for s in (.25,.75,1.):
            for x,y in [(2,0),(3,1),(5,4)]:
                g=np.array([math.fsum((1-bz)*bz**(t-2)*math.comb(t,x)*s**x*(1-s)**(t-x) for t in range(x,161)) for bz in b])
                h=a if y==0 else (1-a)*(1-r)*r**(y-1)
                reference=float((w*g)@h/(w@g))
                prediction=predictive(theta,[x],[y],s,settings=settings)
                self.assertAlmostEqual(math.exp(prediction['log_probability'][0]),reference,places=13)
                self.assertAlmostEqual(prediction['posterior_components'].sum(),1.,places=13)
        at_one=predictive(theta,[2,4],[0,1],1.,settings=settings)
        ignored=predictive(theta,[2,4],[0,1],.25,settings=settings,mode='ignore_retention')
        np.testing.assert_array_equal(at_one['log_probability'],ignored['log_probability'])
        self.assertFalse(np.allclose(ignored['mean'],predictive(theta,[2,4],[0,1],.25,settings=settings)['mean']))
        other_outcomes=predictive(theta,[2,4],[99,100],1.,settings=settings)
        np.testing.assert_array_equal(at_one['mean'],other_outcomes['mean'])
        np.testing.assert_array_equal(at_one['posterior_components'],other_outcomes['posterior_components'])

    def test_budget_and_parameter_constraints_do_not_hide_failures(self):
        model=ObservedModelSettings(components=2)
        data=PreparedObserved([2,2,3,4,3,2],[0,1,2,4,0,3],settings=model)
        answer=fit_mixture(data,settings=ObservedFitSettings(max_iterations=1))
        self.assertIsNone(answer['theta']);self.assertEqual(answer['status'],'iteration_budget_exhausted')
        self.assertEqual(len(answer['starts']),3);self.assertTrue(np.isfinite(answer['best_candidate']['log_likelihood']))
        with self.assertRaises(ValueError):parameter_vector([0.,1.],[.2,.3],[.2,.3],[.2,.3],model)
        with self.assertRaises(ValueError):predictive(answer['best_candidate']['theta'],[2],[0],0.,settings=model)
        with self.assertRaises(ValueError):ObservedFitSettings(empty_positive_policy='silent_floor').validate()

    def test_weighted_regression_gradients_and_full_support(self):
        X,Y,s=[2,3,4,2,3],[0,1,4,2,0],[1.,.5,.25,.75,1.]
        A,B,Y=features(X,Y,s);W=np.array([.1,.2,.3,.15,.25]);settings=RegressionSettings()
        for kind,theta in [('nb',np.array([.2,.1,-.1,.2,-.1,.1,-3.,.1,-.2])),
                           ('hurdle_geometric',np.linspace(-.3,.3,12))]:
            _,gradient=regression_score(theta,A,B,Y,W,kind,settings);numeric=[]
            for j in range(len(theta)):
                plus,minus=theta.copy(),theta.copy();plus[j]+=1e-6;minus[j]-=1e-6
                numeric.append((regression_score(plus,A,B,Y,W,kind,settings)[0]-regression_score(minus,A,B,Y,W,kind,settings)[0])/2e-6)
            np.testing.assert_allclose(gradient,numeric,atol=1e-7,rtol=1e-5)
            result=predictive_regression(theta,X,Y,s,kind=kind)
            self.assertTrue(np.isfinite(result['log_probability']).all())
            self.assertTrue(np.all((result['late_zero_probability']>0)&(result['late_zero_probability']<1)))

    def test_nontrivial_two_component_EM_likelihood_monotonicity(self):
        data=PreparedObserved([2,2,2,3,3,4,5,6],[0,0,1,0,2,1,4,5],settings=ObservedModelSettings(components=2))
        result=fit_mixture(data,settings=ObservedFitSettings(start_seeds=(11,22),max_iterations=25))
        for start in result['starts']:
            values=[start['initial_log_likelihood']]+[row['log_likelihood'] for row in start['trace']]
            self.assertGreater(len(values),2)
            self.assertTrue(all(b>=a-1e-9 for a,b in zip(values,values[1:])))

    def test_hurdle_optimizer_integration_and_regression_budget_failure(self):
        X=[2,3,4,5,2,3,4,5,3,4,2,5];Y=[0,2,1,4,1,0,3,2,0,2,4,1]
        s=[1.]*4+[.75]*4+[.5]*4;W=np.ones(12)/12
        result=fit_regression(X,Y,s,W,kind='hurdle_geometric')
        self.assertEqual(result['status'],'ok_augmented_regression')
        A,B,y=features(X,Y,s)
        for start in result['starts']:
            initial=regression_score(np.array(start['initial_theta']),A,B,y,W,'hurdle_geometric',RegressionSettings())[0]
            self.assertGreaterEqual(start['weighted_log_likelihood'],-initial-1e-10)
        failed=fit_regression(X,Y,s,W,kind='nb',settings=RegressionSettings(max_iterations=1))
        self.assertIsNone(failed['theta']);self.assertEqual(len(failed['starts']),2)
        self.assertEqual(failed['status'],'iteration_budget_exhausted')
        self.assertEqual(fit_regression(X,[0]*12,s,W,kind='nb')['status'],'all_late_zero_positive_tail_nonidentified')


if __name__=='__main__':unittest.main()
