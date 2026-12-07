import unittest
import numpy as np
from emfm.models.programwise_rna import ProgramwiseRNA,fit_programwise,response_partition
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from emfm.models.program_profile import ProgramProfile,fit_program_profile
from emfm.models.program_profile.partition import source_partition


def example():
    reference=np.array([[.56,.04],[.14,.16],[.12,.16],[.18,.64]])
    counts=np.array([57000.,18000.,18000.,67000.]);groups=np.array([0,0,1,1])
    return counts,reference,groups


class ProgramwiseRNATests(unittest.TestCase):
    def test_type_specific_program_amount_counterexample_recovers_original_RNA_target(self):
        y,r,g=example();original=np.array([.4,.6]);amplitude=np.array([[3.,.5],[.5,2.]])
        contribution=r*original*amplitude[:,g].T;truth=contribution.sum(axis=0)/contribution.sum()
        np.testing.assert_allclose(contribution.sum(axis=1)/contribution.sum(),y/y.sum(),atol=1e-14)
        fit=fit_programwise(ProgramwiseRNA(y,r,g));self.assertTrue(fit['converged'],fit['status'])
        np.testing.assert_allclose(fit['weights'],truth,atol=1e-7);self.assertAlmostEqual(fit['weights'][0],.46875,places=7)
        whole=fit_strict_free(TemplateGeneContext(y,r[:,:,None],np.empty((4,0))))
        shared=fit_program_profile(ProgramProfile(y,r,g),[np.array([.5,.5]),np.array([.2,.8]),np.array([.8,.2])])
        self.assertGreater(abs(whole['weights'][0]-truth[0]),.01)
        self.assertGreater(abs(shared['weights'][0]-truth[0]),.01)
        self.assertLess(fit['negative_log_score_per_read'],whole['negative_log_score_per_read'])
        self.assertFalse(fit['target_truth_used_for_inference']);self.assertFalse(fit['novel_algorithm_claim'])

    def test_single_program_exactly_replays_old_full_reference_count_MLE(self):
        y,r,_=example();r=np.repeat(r[:,:,None],2,axis=2)
        old=fit_strict_free(TemplateGeneContext(y,r,np.empty((4,0))));new=fit_programwise(ProgramwiseRNA(y,r,np.zeros(4,int)))
        self.assertTrue(new['converged']);np.testing.assert_array_equal(new['weights'],old['weights'])
        self.assertAlmostEqual(new['negative_log_score_per_read'],old['negative_log_score_per_read'],places=14)

    def test_flat_masked_signature_likelihood_and_weighted_convex_certificate(self):
        y,r,g=example();model=ProgramwiseRNA(y,r,g);fit=fit_programwise(model);columns=[];joint=[]
        for block,w in zip(model.blocks,fit['conditional_component_weights']):
            masked=np.zeros_like(model.reference);masked[block['gene_mask']]=block['reference'];columns.append(masked);joint.append(block['observed_fraction']*w)
        flat=np.column_stack(columns);w=np.concatenate(joint);prob=flat@w;gradient=-flat.T@(model.frequency/prob)
        np.testing.assert_allclose(prob,fit['probability'],atol=1e-15)
        self.assertAlmostEqual(-float(model.frequency@np.log(prob)),fit['negative_log_score_per_read'],places=14)
        # The observed group masses are already at their exact optimum. The
        # product-simplex bound can be tighter than a flat-simplex FW bound.
        self.assertGreaterEqual(float(gradient@w-gradient.min())+1e-12,fit['global_convex_gap_per_read'])
        weighted=sum(b['observed_fraction']*gap for b,gap in zip(model.blocks,fit['block_gaps']))
        self.assertAlmostEqual(weighted,fit['global_convex_gap_per_read'],places=14)
        optimum=-float(model.frequency@np.log(model.frequency));self.assertLessEqual(fit['global_objective_lower_bound_per_read'],optimum+1e-12)
        self.assertGreaterEqual(fit['negative_log_score_per_read'],optimum-1e-12)
        trial=model.evaluate([np.array([.3,.7]),np.array([.2,.8])])
        self.assertLessEqual(trial['negative_log_score_per_read']-trial['global_convex_gap_per_read'],optimum+1e-12)

    def test_same_family_EM_and_squared_EM_match_direct_with_monotone_losses(self):
        y,r,g=example();model=ProgramwiseRNA(y,r,g);direct=fit_programwise(model)
        for solver in ['em','squarem']:
            fit=fit_programwise(model,solver=solver);self.assertTrue(fit['converged'],fit['status'])
            np.testing.assert_allclose(fit['weights'],direct['weights'],atol=2e-7)
            self.assertAlmostEqual(fit['negative_log_score_per_read'],direct['negative_log_score_per_read'],places=11)
            for b in fit['blocks']:self.assertLessEqual(float(np.max(np.diff(b['fit']['objective_history_per_read']),initial=0)),1e-10)

    def test_zero_count_group_has_no_fabricated_RNA_and_uses_all_genes(self):
        y,r,g=example();y[2:]=0;fit=fit_programwise(ProgramwiseRNA(y,r,g));self.assertTrue(fit['converged'])
        self.assertEqual(fit['blocks'][1]['observed_fraction'],0);self.assertEqual(fit['blocks'][1]['fit']['status'],'zero_observed_group_has_zero_target_contribution')
        np.testing.assert_array_equal(fit['probability'][2:],np.zeros(2));self.assertAlmostEqual(fit['weights'].sum(),1.,places=14)

    def test_redundant_templates_allowed_but_aliasing_types_rejected(self):
        y,r,g=example();duplicated=np.repeat(r[:,:,None],2,axis=2);fit=fit_programwise(ProgramwiseRNA(y,duplicated,g));self.assertTrue(fit['converged'])
        alias=np.column_stack([r[:,0],r[:,0]]);unidentified=fit_programwise(ProgramwiseRNA(y,alias,g))
        self.assertFalse(unidentified['converged']);self.assertTrue(all(not b['identification']['numerical_support_type_readout_identified'] for b in unidentified['blocks']))
        singletons=fit_programwise(ProgramwiseRNA(y,r,np.arange(4)));self.assertFalse(singletons['converged'])

    def test_type_response_partition_retains_opposing_responses_lost_by_common_mean(self):
        a=np.array([1.,-1.,2.,-2.]);type_sign=np.array([1.,-1.]);donor=np.array([-1.,1.])
        r=np.exp(a[:,None,None]*type_sign[None,:,None]*donor[None,None,:]);r/=r.sum(axis=0)
        with self.assertRaises(ValueError):source_partition(r,2)
        groups,audit=response_partition(r,2);self.assertEqual(len(np.unique(groups)),2);self.assertFalse(audit['target_used'])
        self.assertEqual(groups[0],groups[2]);self.assertEqual(groups[1],groups[3]);np.testing.assert_array_equal(groups,response_partition(r,2)[0])
        np.testing.assert_array_equal(response_partition(r,1,mode='common')[0],source_partition(r,1)[0])

    def test_fractional_working_likelihood_requires_explicit_option_and_defaults_strict(self):
        y,r,g=example();fractional=y+.125
        with self.assertRaises(ValueError):ProgramwiseRNA(fractional,r,g)
        with self.assertRaises(ValueError):ProgramProfile(fractional,r,g)
        fit=fit_programwise(ProgramwiseRNA(fractional,r,g,allow_fractional_counts=True));self.assertTrue(fit['converged']);self.assertFalse(fit['integer_counts_input'])
        with self.assertRaises(ValueError):ProgramwiseRNA(y,r,np.array([0,0,2,2]))
        working=ProgramProfile(fractional,r,g,allow_fractional_counts=True)
        self.assertTrue(np.isfinite(working.evaluate(np.array([.5,.5]))['objective']))

    def test_ragged_source_grouping_ignores_padding_instead_of_counting_it_as_data(self):
        rng=np.random.default_rng(42);r=rng.dirichlet(np.ones(12),size=(2,3)).transpose(2,0,1)
        r[:,0,2]=r[:,0,0];groups,audit=response_partition(r,2,actual_template_counts=[2,3])
        padded=np.concatenate([r,r[:,:,:1]],axis=2)
        again=response_partition(padded,2,actual_template_counts=[2,3])[0]
        np.testing.assert_array_equal(groups,again);self.assertFalse(audit['duplicate_padding_used_as_source_evidence'])


if __name__=='__main__':unittest.main()
