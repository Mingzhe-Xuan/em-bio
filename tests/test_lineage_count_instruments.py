from dataclasses import replace
from fractions import Fraction as F
from itertools import product
import unittest
import numpy as np
from emfm.models.lineage_count_instruments import CountBinSettings,count_bin_contributions
from emfm.models.lineage_instruments import InstrumentSettings,bounded_clone_pairs


class CountInstrumentTests(unittest.TestCase):
    def test_exact_thinning_identity_requires_bin_shift_not_just_denominator_shift(self):
        Xs,Ys,weights=[],[],[];B=np.array([[1,1],[1,2]])
        hi=F(1,2);q=[F(1,2),F(1,4)]
        for types in ([0,0],[1,1],[0,0,0,0],[1,1,1,1]):
            for events in product(range(3),repeat=len(types)):
                probability=F(1,4);X=np.zeros(2,int);R=np.zeros(2,int)
                for state,event in zip(types,events):
                    probability*=(hi*q[state],hi*(1-q[state]),1-hi)[event]
                    if event==0:X[state]+=1
                    if event==2:R[state]+=1
                Xs.append(X);Ys.append(B@R);weights.append(float(probability))
        expected=B@np.diag([2.,4.]);weights=np.array(weights)
        G,H,info=count_bin_contributions(Xs,Ys)
        Gbar,Hbar=np.einsum('n,njab->jab',weights,G),np.einsum('n,njab->jab',weights,H)
        for g,h in zip(Gbar,Hbar):np.testing.assert_allclose(h,expected@g,atol=1e-14)
        self.assertTrue(info['identity_applicable_if_sampling_assumptions_hold'])
        G,H,info=count_bin_contributions(Xs,Ys,settings=CountBinSettings(gram_bin_rule='unshifted_negative_control'))
        Gbar,Hbar=np.einsum('n,njab->jab',weights,G),np.einsum('n,njab->jab',weights,H)
        self.assertGreater(np.linalg.norm(Hbar-np.einsum('ab,jbc->jac',expected,Gbar)),.01)
        self.assertFalse(info['identity_applicable_if_sampling_assumptions_hold'])

    def test_partition_c0_sum_zero_singleton_invariance_and_configuration_guards(self):
        X=np.array([[2,0],[0,2],[1,2],[2,2]]);Y=np.array([[1,1],[1,2],[2,1],[3,2]])
        G,H,info=count_bin_contributions(X,Y)
        old=bounded_clone_pairs(X,Y,settings=InstrumentSettings(offset=0))
        np.testing.assert_allclose(G.sum(axis=(0,1)),old['G']);np.testing.assert_allclose(H.sum(axis=(0,1)),old['H'])
        moreG,moreH,_=count_bin_contributions(np.vstack((X,[0,0],[1,0],[0,0])),np.vstack((Y,[0,0],[0,0],[0,1])))
        np.testing.assert_array_equal(moreG[:len(X)],G);np.testing.assert_array_equal(moreH[:len(X)],H)
        np.testing.assert_array_equal(moreG[len(X):],0);np.testing.assert_array_equal(moreH[len(X):],0)
        for bins in (((1,1),(3,None)),((1,2),(2,None)),((1,1),(2,4)),((True,1),(2,None))):
            with self.assertRaises(ValueError):CountBinSettings(bins=bins).validate()
        result=count_bin_contributions(X,Y,settings=replace(CountBinSettings(),physical_harvest='state_dependent_negative_control'))
        self.assertFalse(result[2]['identity_applicable_if_sampling_assumptions_hold'])


if __name__=='__main__':unittest.main()
