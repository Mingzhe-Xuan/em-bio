"""A separate population fixed-point check; it does not rescue budget failures."""
import unittest
import numpy as np
from scipy.linalg import expm
from emfm.models.lineage_raw_pairs.working import PairProblem


class RawPairFixedPointTests(unittest.TestCase):
    def test_population_conditional_blocks_and_complete_score_are_fixed(self):
        p=np.array([.375,np.log(.5),np.log(.25)])
        A=np.array([[.375,.5],[.25,-.375]]);K=np.array([[4.,2.],[2.,4.]])
        D=np.array([[.5,1.3],[1.2,.3]])
        H=np.array([D[l,:,None]*(expm(t*A)@K) for l,t in enumerate((1.,2.))])
        problem=PairProblem(K,H,[1.,2.]);x=problem.pack(p,D,K/problem.scale)
        _,score=problem.value_gradient(x);np.testing.assert_allclose(score,0.,atol=1e-14)
        updated,hits=problem.conditional_K_D(x,problem.allocations(x))
        np.testing.assert_allclose(updated,x,atol=1e-14);self.assertEqual(hits,0)
        _,complete_score=problem.A_complete_value_gradient(p,problem.allocations(x),D,K/problem.scale)
        np.testing.assert_allclose(complete_score,0.,atol=1e-14)


if __name__=='__main__':unittest.main()
