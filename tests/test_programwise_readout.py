import unittest
from unittest.mock import patch
import numpy as np
from emfm.models.programwise_rna.model import type_readout_identification
from emfm.models.programwise_rna.readout import feasible_type_bounds,dual_lower_bound


def signatures():
    return np.array([[.8,.5,.5,.5],[.1,.4,.1,.25],[.1,.1,.4,.25]])


class PhysicalReadoutTests(unittest.TestCase):
    def test_boundary_is_physically_unique_even_with_cross_type_ambient_alias(self):
        p=signatures();positive=np.ones(3,bool)
        self.assertFalse(type_readout_identification(p,2,2,positive)['numerical_support_type_readout_identified'])
        out=feasible_type_bounds(p,np.array([1.,0,0,0]),positive,types=2,templates=2)
        self.assertTrue(out['converged'],out);self.assertLessEqual(out['types'][0]['lower'],1.);self.assertGreater(out['types'][0]['lower'],1-1e-7)
        self.assertTrue(out['not_statistical_confidence_intervals']);self.assertFalse(out['population_global_identification_claim'])

    def test_interior_alias_and_unsupported_genes_are_not_false_identification(self):
        p=signatures();w=np.array([0.,.5,.5,0.])
        out=feasible_type_bounds(p,w,np.ones(3,bool),types=2,templates=2);self.assertFalse(out['converged'])
        self.assertGreater(out['types'][0]['width'],.49)
        no_support=feasible_type_bounds(p,w,np.zeros(3,bool),types=2,templates=2);self.assertFalse(no_support['converged']);self.assertGreater(no_support['types'][0]['width'],.99)
        alias=np.repeat(p[:,:1],4,axis=1);bad=feasible_type_bounds(alias,w,np.ones(3,bool),types=2,templates=2)
        self.assertFalse(bad['converged']);self.assertGreater(bad['types'][0]['width'],.99)

    def test_random_fitted_fractions_are_enclosed_and_arbitrary_duals_remain_lower_bounds(self):
        rng=np.random.default_rng(74);p=signatures();a=np.row_stack([np.ones(4),p]);c=np.array([1.,1.,0,0])
        for _ in range(20):
            w=rng.dirichlet(np.ones(4));out=feasible_type_bounds(p,w,np.ones(3,bool),types=2,templates=2)
            for k,r in enumerate(out['types']):self.assertLessEqual(r['lower'],w.reshape(2,2).sum(axis=1)[k]+1e-12);self.assertGreaterEqual(r['upper'],w.reshape(2,2).sum(axis=1)[k]-1e-12)
            b=a@w;dual=rng.normal(size=4)*1e4
            bound=dual_lower_bound(a,b,c,dual,np.full(4,1e-12))
            self.assertLessEqual(bound['lower_bound'],float(c@w)+1e-9)
        with self.assertRaises(ValueError):dual_lower_bound(a,b,c,np.full(4,np.nan),np.zeros(4))


if __name__=='__main__':unittest.main()
