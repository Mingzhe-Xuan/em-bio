import unittest
import numpy as np
from emfm.data.independent_task import generic_reference_profiles,logratio_source_yields,nested_composition_roles


class IndependentTaskTests(unittest.TestCase):
    def test_six_source_profiles_and_yield_recovery_with_uneven_groups(self):
        x=np.eye(6)*100;profiles=generic_reference_profiles(x,np.arange(6),np.arange(6),6,.5)
        np.testing.assert_allclose(profiles.sum(axis=0),1)
        true_yield=np.exp(np.arange(6)/3);true_yield/=np.exp(np.log(true_yield).mean())
        rng=np.random.default_rng(1);t=rng.dirichlet(np.ones(6),size=7);q=t*true_yield;q/=q.sum(axis=1,keepdims=True)
        result=logratio_source_yields(q,t,['a']*5+['b','c'],1e-8)
        np.testing.assert_allclose(result['relative_source_yields'],true_yield,rtol=1e-12)
        noisy=q.copy();noisy[0]=np.full(6,1/6)
        first=logratio_source_yields(noisy,t,['a']*5+['b','c'],1e-8)
        # Duplicating the entire first group leaves a group-balanced estimate unchanged.
        second=logratio_source_yields(np.vstack([noisy,noisy[:5]]),np.vstack([t,t[:5]]),['a']*5+['b','c']+['a']*5,1e-8)
        np.testing.assert_allclose(first['relative_source_yields'],second['relative_source_yields'])
        with self.assertRaises(ValueError):generic_reference_profiles(x,np.arange(5),np.arange(6),6,.5)
        with self.assertRaises(ValueError):logratio_source_yields(q,np.eye(6)[[0]*7],['a']*7,1e-8)

    def test_inner_compositions_and_outer_queries_never_overlap(self):
        groups=np.asarray(['pure']*6+['M1']*3+['M2']*3+['M3']*3)
        fold={'reference':np.arange(6),'training_mixture':np.arange(6,12),'evaluation':np.arange(12,15)}
        roles=nested_composition_roles(fold,groups);self.assertEqual(len(roles),2)
        for g,train,val in roles:
            self.assertFalse(set(train)&set(val));self.assertFalse(set(train)&set(fold['evaluation']))
            self.assertEqual(set(groups[val]),{g});self.assertNotIn(g,groups[train])
        with self.assertRaises(ValueError):nested_composition_roles({**fold,'evaluation':np.arange(10,15)},groups)
