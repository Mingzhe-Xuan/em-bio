from fractions import Fraction as F
from itertools import product
import unittest
import numpy as np
from emfm.models.lineage_instruments import InstrumentSettings,bounded_clone_pairs


class InstrumentTests(unittest.TestCase):
    def test_exact_destructive_sampling_identity_with_type_capture_and_naive_control(self):
        B=[[F(9,10),F(3,10)],[F(3,10),F(9,10)]]
        hi,hj=F(1,2),F(7,10);qi=[F(2,5),F(1,5)];qj=[F(3,5),F(3,10)]
        expected=np.diag([float(v) for v in qj])@np.array(B,float)@np.diag([1/float(v) for v in qi])*float(hj*(1-hi)/hi)
        for offset in (0,1,4):
            G,H,naive=[[[F(0) for _ in range(2)] for _ in range(2)] for _ in range(3)]
            for types,weight in [([0,0],F(3,5)),([1,1,1],F(2,5))]:
                for events in product(range(3),repeat=len(types)):
                    probability=weight;X=[0,0];R=[0,0]
                    for state,event in zip(types,events):
                        probability*= (hi*qi[state],hi*(1-qi[state]),1-hi)[event]
                        if event==0:X[state]+=1
                        elif event==2:R[state]+=1
                    T=sum(X);Y=[hj*qj[a]*sum(B[a][u]*R[u] for u in range(2)) for a in range(2)]
                    for a in range(2):
                        for b in range(2):
                            pair=X[a]*(X[b]-int(a==b))
                            if T>=2:
                                G[a][b]+=probability*F(pair,offset+T-1)
                                naive[a][b]+=probability*F(pair,offset+T)
                            if T:H[a][b]+=probability*Y[a]*F(X[b],offset+T)
            G,H,naive=np.array(G,float),np.array(H,float),np.array(naive,float)
            np.testing.assert_allclose(np.linalg.solve(G.T,H.T).T,expected,atol=1e-13)
            self.assertGreater(np.linalg.norm(np.linalg.solve(naive.T,H.T).T-expected),.01)

    def test_vectorized_statistic_matches_manual_sum_and_linear_contribution_bound(self):
        X=np.array([[2,0],[0,3],[2,2],[1,0],[0,0]])
        Y=np.array([[1,2],[3,0],[2,1],[1,1],[2,0]])
        for offset in (0,1,4):
            result=bounded_clone_pairs(X,Y,settings=InstrumentSettings(offset=offset))
            G,H=np.zeros((2,2)),np.zeros((2,2))
            for x,y in zip(X,Y):
                t=int(x.sum())
                if t>=2:G+=(np.outer(x,x)-np.diag(x))/(offset+t-1)
                if t:H+=np.outer(y,x)/(offset+t)
            np.testing.assert_allclose(result['G'],G,atol=1e-14)
            np.testing.assert_allclose(result['H'],H,atol=1e-14)
            self.assertLessEqual(result['G'].sum(),X.sum()+1e-12)
            self.assertLessEqual(result['H'].sum(),Y.sum()+1e-12)

    def test_zero_and_global_singleton_invariance_and_explicit_controls(self):
        X=np.array([[2,0],[0,2]]);Y=np.array([[1,1],[1,1]])
        base=bounded_clone_pairs(X,Y)
        added=bounded_clone_pairs(np.vstack((X,[0,0],[1,0],[0,0])),np.vstack((Y,[0,0],[0,0],[0,1])))
        np.testing.assert_array_equal(base['G'],added['G']);np.testing.assert_array_equal(base['H'],added['H'])
        control=bounded_clone_pairs(X,Y,settings=InstrumentSettings(gram_denominator='shared_count_negative_control'))
        self.assertFalse(control['identity_applicable_if_sampling_assumptions_hold'])
        control=bounded_clone_pairs(X,Y,settings=InstrumentSettings(physical_harvest='state_dependent_negative_control'))
        self.assertFalse(control['identity_applicable_if_sampling_assumptions_hold'])
        with self.assertRaises(ValueError):InstrumentSettings(offset=-1).validate()


if __name__=='__main__':unittest.main()
