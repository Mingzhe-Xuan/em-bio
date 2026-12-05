from dataclasses import replace
from fractions import Fraction as F
from itertools import product
import unittest
import numpy as np
from emfm.models.lineage_consistency import ConsistencySettings,clone_contributions,diagnose_common_operator,fit_shared_operator
from emfm.models.lineage_instruments import bounded_clone_pairs,InstrumentSettings


def exact_moments(heterogeneous=False):
    """Exhaustive independent destructive-thinning fixture, no simulated dataset."""
    small=np.array([[F(9,10),F(3,10)],[F(1,10),F(9,10)]],object)
    large=small.copy();large[1,0]=F(8,10)
    hi,hj=F(1,2),F(7,10);qi=[F(1,2),F(1,4)];qj=[F(3,10),F(4,5)]
    expected=float(hj*(1-hi)/hi)*np.diag(np.array(qj,float))@np.array(small,float)@np.diag(1/np.array(qi,float))
    grams,crosses=[],[]
    for offset in (0,1,4):
        G,H=np.full((2,2),F(0),object),np.full((2,2),F(0),object)
        for types in ([0,0],[1,1],[0,0,0,0],[1,1,1,1]):
            B=large if heterogeneous and len(types)==4 else small
            for events in product(range(3),repeat=len(types)):
                probability=F(1,4);X=np.zeros(2,int);R=np.zeros(2,int)
                for state,event in zip(types,events):
                    probability*=(hi*qi[state],hi*(1-qi[state]),1-hi)[event]
                    if event==0:X[state]+=1
                    if event==2:R[state]+=1
                T=int(X.sum());Y=[hj*qj[a]*sum(B[a,u]*R[u] for u in range(2)) for a in range(2)]
                for a,b in product(range(2),repeat=2):
                    if T>=2:G[a,b]+=probability*F(int(X[a]*(X[b]-int(a==b))),offset+T-1)
                    if T:H[a,b]+=probability*Y[a]*F(int(X[b]),offset+T)
        grams.append(np.array(G,float));crosses.append(np.array(H,float))
    return np.array(grams),np.array(crosses),expected


class ConsistencyTests(unittest.TestCase):
    def fixture(self):
        X=np.array([[2,0],[0,2],[3,1],[1,3],[2,2],[4,0],[0,4],[1,1]])
        Y=np.array([[1,1],[1,2],[2,1],[1,2],[2,3],[2,1],[1,2],[1,1]])
        return X,Y

    def settings(self,**kw):return replace(ConsistencySettings(),minimum_active_clones=4,bootstrap_replicates=9,**kw)

    def test_exact_shared_mean_under_arbitrary_type_capture(self):
        G,H,M=exact_moments();answer=fit_shared_operator(G,H)
        self.assertEqual(answer['status'],'ok_shared_projection')
        np.testing.assert_allclose(answer['operator'],M,rtol=1e-12,atol=1e-12)
        self.assertLess(answer['residual_squared_norm'],1e-28)

    def test_size_correlated_propagation_has_no_common_mean_operator(self):
        G,H,_=exact_moments(True);answer=fit_shared_operator(G,H)
        self.assertEqual(answer['status'],'ok_shared_projection')
        self.assertGreater(answer['residual_squared_norm'],1e-7)
        operators=[h@np.linalg.inv(g) for g,h in zip(G,H)]
        self.assertGreater(np.linalg.norm(operators[0]-operators[-1]),.01)

    def test_per_clone_arrays_equal_existing_aggregate(self):
        X,Y=self.fixture();G,H,info=clone_contributions(X,Y)
        self.assertTrue(info['sampling_declaration_supported'])
        for j,c in enumerate((0,1,4)):
            old=bounded_clone_pairs(X,Y,settings=InstrumentSettings(offset=c))
            np.testing.assert_allclose(G[:,j].sum(axis=0),old['G'])
            np.testing.assert_allclose(H[:,j].sum(axis=0),old['H'])

    def test_reproducible_bootstrap_all_draws_and_inactive_catalog_invariance(self):
        X,Y=self.fixture();settings=self.settings()
        first=diagnose_common_operator(X,Y,settings=settings)
        self.assertEqual(first['status'],'ok_asymptotic_wild_bootstrap_diagnostic')
        self.assertEqual(len(first['bootstrap_statistics']),9)
        self.assertEqual(first,diagnose_common_operator(X,Y,settings=settings))
        second=diagnose_common_operator(np.vstack((X,[0,0],[1,0],[0,0])),np.vstack((Y,[0,0],[0,0],[0,1])),settings=settings)
        self.assertEqual(second['inactive_rows_omitted'],3)
        self.assertEqual(first['bootstrap_statistics'],second['bootstrap_statistics'])
        self.assertEqual(first['p_value'],second['p_value'])
        self.assertFalse(first['finite_sample_level_guaranteed'])

    def test_negative_declarations_preserve_statistic_but_suppress_inference(self):
        X,Y=self.fixture()
        for name,value in [('gram_denominator','shared_count_negative_control'),
            ('clone_selection','intersection_negative_control'),('capture_assumption','endogenous_negative_control'),
            ('physical_harvest','state_dependent_negative_control'),('catalogue','unknown_filter_negative_control'),
            ('independence','dependence_negative_control')]:
            result=diagnose_common_operator(X,Y,settings=self.settings(**{name:value}))
            self.assertEqual(result['status'],'control_without_sampling_guarantee')
            self.assertIsNone(result['p_value']);self.assertEqual(len(result['bootstrap_statistics']),9)

    def test_rank_sample_size_and_settings_guards(self):
        X,Y=self.fixture()
        result=diagnose_common_operator(X,Y)
        self.assertEqual(result['status'],'insufficient_active_clones');self.assertIsNone(result['p_value'])
        result=diagnose_common_operator(np.array([[2,0]]*8),np.array([[1,0]]*8),settings=self.settings())
        self.assertEqual(result['status'],'rank_deficient');self.assertIsNone(result['p_value'])
        for update in ({'offsets':(1,1)},{'bootstrap_seed':True},{'alpha':1},{'minimum_active_clones':0}):
            with self.assertRaises(ValueError):replace(ConsistencySettings(),**update).validate()
        with self.assertRaises(ValueError):clone_contributions(X+.1,Y)


if __name__=='__main__':unittest.main()
