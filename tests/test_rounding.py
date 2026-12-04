import itertools
import unittest
import numpy as np
from emfm.evaluation.rounding import shared_rounding_mse_bounds


class RoundingTests(unittest.TestCase):
    def test_bounds_equal_joint_vertex_enumeration_with_shared_labels(self):
        rng=np.random.default_rng(42);a=rng.dirichlet(np.ones(3),size=5);b=rng.dirichlet(np.ones(3),size=5)
        groups=np.asarray(['x','x','x','y','y']);truth=np.asarray([[.2,.3,.5]]*3+[[.6,.2,.2]]*2)
        weights=np.asarray([1/6]*3+[1/4]*2);delta=.005
        result=shared_rounding_mse_bounds(a,b,truth,groups,weights,delta)
        vertices=[np.asarray(v) for v in itertools.permutations((delta,-delta,0))]
        values=[]
        for x,y in itertools.product(vertices,vertices):
            perturbed=truth+np.asarray([x]*3+[y]*2)
            values.append(float(np.sum(weights*np.mean((a-perturbed)**2-(b-perturbed)**2,axis=1))))
        self.assertAlmostEqual(result['minimum_mse_difference'],min(values),places=14)
        self.assertAlmostEqual(result['maximum_mse_difference'],max(values),places=14)
        zero=shared_rounding_mse_bounds(a,b,truth,groups,weights,0)
        self.assertEqual(zero['minimum_mse_difference'],zero['maximum_mse_difference'])

    def test_cancelling_wells_share_truth_and_invalid_axes_are_rejected(self):
        a=np.asarray([[.8,.1,.1],[.1,.8,.1]]);b=a[::-1];t=np.full((2,3),1/3);w=np.full(2,.5)
        result=shared_rounding_mse_bounds(a,b,t,['same']*2,w,.005)
        self.assertEqual(result['minimum_mse_difference'],result['maximum_mse_difference'])
        for kwargs in ({'nominal':np.asarray([[.1,.2,.7],[.2,.1,.7]])},{'delta':.5},{'weights':np.ones(2)}):
            parameters=dict(first=a,second=b,nominal=t,groups=['same']*2,weights=w,delta=.005);parameters.update(kwargs)
            with self.assertRaises(ValueError):shared_rounding_mse_bounds(**parameters)
