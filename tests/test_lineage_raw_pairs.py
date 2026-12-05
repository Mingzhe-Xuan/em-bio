import unittest
import numpy as np
from scipy.linalg import expm,expm_frechet
from scipy.special import xlogy
from emfm.models.lineage_raw_pairs import RawPairSettings,fit_raw_pairs
from emfm.models.lineage_raw_pairs.kernel import generator_kernel
from emfm.models.lineage_raw_pairs.working import PairProblem


G=np.array([[4.,2.],[2.,4.]])
H=np.array([[[3.,1.],[1.,3.]],[[4.,2.],[2.,4.]]])


class RawPairTests(unittest.TestCase):
    def test_kernel_and_jacobians_against_independent_frechet_including_small_limit(self):
        for p in ([.375,np.log(.5),np.log(.25)],[1e-9,np.log(1e-8),np.log(2e-8)]):
            p=np.array(p);b,c=np.exp(p[1:]);A=np.array([[p[0],b],[c,-p[0]]])
            directions=[np.diag([1.,-1.]),np.array([[0.,b],[0.,0.]]),np.array([[0.,0.],[c,0.]])]
            B,jac=generator_kernel(p,[.7,1.4])
            for l,t in enumerate((.7,1.4)):
                np.testing.assert_allclose(B[l],expm(t*A),atol=2e-14,rtol=1e-13)
                for j,direction in enumerate(directions):
                    np.testing.assert_allclose(jac[l,j],expm_frechet(t*A,t*direction,compute_expm=False),atol=2e-14,rtol=1e-12)

    def test_complete_and_observed_objective_gradients_and_independent_scalar_value(self):
        problem=PairProblem(G,H,[1.,2.]);x=problem.initialize((.1,.3,.4))
        value,gradient=problem.value_gradient(x);p,D,K=problem.unpack(x);B,_=generator_kernel(p,[1.,2.])
        independent=-sum(xlogy(problem.G[u,b],K[u,b])-K[u,b] for u in range(2) for b in range(u,2))
        for l in range(2):
            for a in range(2):
                for b in range(2):
                    mean=D[l,a]*sum(B[l,a,u]*K[u,b] for u in range(2))
                    independent-=xlogy(problem.H[l,a,b],mean)-mean
        self.assertAlmostEqual(value,independent,places=13)
        eps=1e-6
        for j in range(len(x)):
            step=np.zeros(len(x));step[j]=eps
            numerical=(problem.value_gradient(x+step)[0]-problem.value_gradient(x-step)[0])/(2*eps)
            self.assertAlmostEqual(gradient[j],numerical,delta=2e-8)
        z=problem.allocations(x);np.testing.assert_allclose(z.sum(axis=2),problem.H,atol=1e-16)
        q,qgrad=problem.A_complete_value_gradient(p,z,D,K)
        for j in range(3):
            step=np.zeros(3);step[j]=eps
            numerical=(problem.A_complete_value_gradient(p+step,z,D,K)[0]-problem.A_complete_value_gradient(p-step,z,D,K)[0])/(2*eps)
            self.assertAlmostEqual(qgrad[j],numerical,delta=2e-8)

    def test_conditional_blocks_and_gem_monotonicity_with_negative_inverse_input(self):
        self.assertLess(np.linalg.solve(G.T,H[0].T).T[0,1],0)
        settings=RawPairSettings(starts=((0.,.3,.3),),max_iterations=5)
        problem=PairProblem(G,H,[1.,2.],settings);x=problem.initialize(settings.starts[0]);before=problem.value_gradient(x)[0]
        updated,hits=problem.conditional_K_D(x,problem.allocations(x))
        self.assertLessEqual(problem.value_gradient(updated)[0],before+1e-12)
        fit=fit_raw_pairs(G,H,[1.,2.],settings=settings)
        self.assertIn('best_candidate',fit)
        self.assertNotEqual(fit['status'],'working_objective_decreased')
        trace=fit['starts'][0]['trace']
        self.assertGreaterEqual(len(trace),2)
        self.assertTrue(all(b['objective']>=a['objective']-1e-12 for a,b in zip(trace,trace[1:])))

    def test_direct_population_target_without_oracle_inputs(self):
        A=np.array([[.375,.5],[.25,-.375]]);K=np.array([[.04,.02],[.02,.04]])
        exposure=np.array([[.5,1.3],[1.2,.3]])
        cross=np.array([exposure[l,:,None]*(expm(A*t)@K) for l,t in enumerate((1.,2.))])
        settings=RawPairSettings(starts=((0.,.3,.3),),initial_pair_smoothing=1e-4,score_tolerance=1e-6)
        fit=fit_raw_pairs(K,cross,[1.,2.],optimizer='direct',settings=settings)
        self.assertEqual(fit['status'],'ok_conditional_working_fit')
        self.assertAlmostEqual(fit['spectral_gap'],float(np.ptp(np.linalg.eigvals(A))),delta=1e-3)

    def test_budget_rank_and_fixed_indefinite_gram_controls(self):
        fit=fit_raw_pairs(G,H,[1.,2.],optimizer='direct',settings=RawPairSettings(direct_iterations=1))
        self.assertEqual(fit['status'],'direct_budget_or_solver_failure')
        self.assertIsNone(fit['spectral_gap']);self.assertEqual(len(fit['starts']),3)
        rank=fit_raw_pairs(np.ones((2,2)),H,[1.,2.])
        self.assertEqual(rank['status'],'empirical_rank_reporting_gate')
        with self.assertRaises(NotImplementedError):RawPairSettings(capture_model='known_oracle').validate()
        indefinite=np.array([[0.,2.],[2.,0.]])
        problem=PairProblem(indefinite,H,[1.,2.],RawPairSettings(gram_model='fixed_empirical'))
        x=problem.initialize((0.,.3,.3));self.assertTrue(np.isfinite(problem.value_gradient(x)[0]))
        _,_,K=problem.unpack(x);np.testing.assert_array_equal(K,indefinite/problem.scale)
        after,_=problem.conditional_K_D(x,problem.allocations(x))
        np.testing.assert_array_equal(problem.unpack(after)[2],K)


if __name__=='__main__':unittest.main()
