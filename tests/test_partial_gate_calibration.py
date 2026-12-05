import copy
import unittest
import numpy as np

from emfm.models.partial_gate_calibration import gate_arrays,measure_gates,fit_partial_gate_yields
from emfm.models.count_mixture import rna_fractions_from_read_weights


class PartialGateTests(unittest.TestCase):
    def fixture(self):
        pi=np.asarray([[.2,.3,.5],[.5,.2,.3]]);gain=np.asarray([1.,2.,4.]);q=pi*gain;q/=q.sum(axis=1,keepdims=True)
        gates=[{'key':'parent12','numerator':[0,1],'denominator':[0,1,2]}]
        y,mask=measure_gates(pi,gates)
        return pi,gain,q,gates,y,mask

    def test_two_aggregate_labels_identify_three_source_yields_and_heldout_fractions(self):
        pi,gain,q,gates,y,mask=self.fixture()
        for method in ('algebraic','gate-residual'):
            fit=fit_partial_gate_yields(q,y,mask,gates,['one','two'],method=method)
            expected=(1/gain);expected/=expected.sum()
            np.testing.assert_allclose(fit['relative_inverse_yields'],expected,atol=2e-7)
            self.assertEqual(fit['ideal_constraint_rank'],2);self.assertTrue(fit['exact_positive_ray_certificate'])
            held=np.asarray([[.1,.6,.3]]);read=held*gain;read/=read.sum(axis=1,keepdims=True)
            np.testing.assert_allclose(rna_fractions_from_read_weights(read,fit['relative_source_yields']),held,atol=2e-7)
            self.assertEqual(fit['observed_scalar_readouts'],2)

    def test_technical_repeats_do_not_receive_unique_ray_certificate(self):
        pi,gain,q,gates,y,mask=self.fixture()
        fit=fit_partial_gate_yields(np.repeat(q[:1],6,axis=0),np.repeat(y[:1],6,axis=0),
                                    np.repeat(mask[:1],6,axis=0),gates,['same-recipe']*6)
        self.assertEqual(fit['ideal_constraint_rank'],1);self.assertEqual(fit['ideal_nullity'],2)
        self.assertFalse(fit['exact_positive_ray_certificate']);self.assertEqual(fit['distinct_composition_labels'],1)
        self.assertEqual(fit['identifiability_status'],'nonunique-under-exact-model')

    def test_missing_entries_are_ignored_and_zero_parent_has_no_fabricated_label(self):
        pi,gain,q,gates,y,mask=self.fixture()
        gates=gates+[{'key':'within12','numerator':[0],'denominator':[0,1]}]
        truth=np.r_[pi,[[0,0,1]]];read=truth*gain;read/=read.sum(axis=1,keepdims=True)
        values,seen=measure_gates(truth,gates);self.assertTrue(np.isnan(values[-1,-1]));self.assertFalse(seen[-1,-1])
        baseline=fit_partial_gate_yields(read,values,seen,gates,['a','b','c'])
        changed=values.copy();changed[~seen]=123456
        after=fit_partial_gate_yields(read,changed,seen,gates,['a','b','c'])
        np.testing.assert_array_equal(baseline['relative_inverse_yields'],after['relative_inverse_yields'])
        invalid=seen.copy();invalid[-1,-1]=True;changed[-1,-1]=.5
        with self.assertRaisesRegex(ValueError,'zero parent'):fit_partial_gate_yields(read,changed,invalid,gates,['a','b','c'])

    def test_noisy_constraint_rank_is_not_a_population_certificate(self):
        rng=np.random.default_rng(8);pi=rng.dirichlet(np.ones(3),10);gain=np.array([1,2,4]);q=pi*gain;q/=q.sum(axis=1,keepdims=True)
        gates=[{'key':'12','numerator':[0,1],'denominator':[0,1,2]}];y,seen=measure_gates(pi,gates)
        y=np.clip(y+rng.normal(0,.005,y.shape),0,1)
        fit=fit_partial_gate_yields(q,y,seen,gates,np.arange(10),method='gate-residual')
        self.assertFalse(fit['exact_positive_ray_certificate']);self.assertEqual(fit['ideal_constraint_rank'],3)
        self.assertLessEqual(fit['weighted_gate_mse'],fit['algebraic_initial_gate_mse']+1e-10)
        self.assertGreaterEqual(np.min(fit['relative_inverse_yields']),1e-8)

    def test_bad_relations_axes_masks_and_unobserved_dataset_refuse(self):
        pi,gain,q,gates,y,mask=self.fixture()
        for changes in ({'numerator':[0,3]},{'denominator':[0]},{'numerator':[0,1,2]},{'numerator':[0,0]}):
            bad=copy.deepcopy(gates);bad[0].update(changes)
            with self.assertRaises(ValueError):gate_arrays(bad,3)
        for bad_y,bad_mask,groups in ((y,mask.astype(int),['a','b']),(y,np.zeros_like(mask),['a','b']),
                                      (y[:,0],mask,['a','b']),(y,mask,['a'])):
            with self.assertRaises(ValueError):fit_partial_gate_yields(q,bad_y,bad_mask,gates,groups)


if __name__=='__main__':unittest.main()
