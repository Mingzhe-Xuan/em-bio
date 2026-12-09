import copy
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from scipy import sparse
from test_state_mixture import fixture
from emfm.evaluation.state_mixture.generation import make_builder
from emfm.evaluation.fixed_rna_mechanism.inference import InferenceContext,infer_query


class StrongBlendPlanTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(__file__).resolve().parents[1]
        self.old=json.loads((self.root/'configs/deconvolution-state-mixture-v1.json').read_text())
        self.new=json.loads((self.root/'configs/deconvolution-state-mixture-strong-blend-v1.json').read_text())

    def test_original_generating_axes_parent_pins_and_fitting_budgets_unchanged(self):
        changed={'version','methods','external_methods','baseline_manifest_sha256','scope'}
        self.assertEqual({k:v for k,v in self.old.items() if k not in changed},
                         {k:v for k,v in self.new.items() if k not in changed})
        added=['blend-default-full-rna','blend-emmap-full-rna']
        self.assertEqual(self.new['methods'],self.old['methods']+added)
        self.assertEqual(self.new['external_methods'],self.old['external_methods']+added)
        self.assertEqual(len(set(self.new['methods'])),8)
        for name,digest in self.old['baseline_manifest_sha256'].items():self.assertEqual(self.new['baseline_manifest_sha256'][name],digest)
        name='configs/external-baseline-author-sources-v1.json'
        published_bytes=(self.root/name).read_bytes().replace(b'\r\n',b'\n')
        self.assertEqual(self.new['baseline_manifest_sha256'][name],hashlib.sha256(published_bytes).hexdigest())

    def test_appended_methods_leave_all_200_synthetic_queries_and_rna_quotas_identical(self):
        *_,splits,audit,arguments=fixture()
        builder=make_builder(splits,self.old['paired_conditions'],pseudocount=self.old['pseudocount'])
        total=0
        for donor in self.old['donors']:
            left=list(arguments);right=list(arguments)
            left[7]=self.old;right[7]=self.new;left[8]=right[8]=donor+'|ctrl'
            first,_=builder(*left);second,_=builder(*right)
            self.assertEqual(len(first),25);self.assertEqual(len(first),len(second));total+=len(first)
            for before,after in zip(first,second):
                np.testing.assert_array_equal(before['counts'],after['counts'])
                self.assertEqual(before['counts_sha256'],after['counts_sha256'])
                self.assertEqual(before['truth'],after['truth'])
                self.assertEqual(before['actual_type_counts'],after['actual_type_counts'])
                self.assertEqual(before['actual_state_counts'],after['actual_state_counts'])
                self.assertFalse(after['learned_programs_used_by_generator'])
        self.assertEqual(total,200)

    def test_both_strong_providers_receive_single_query_and_identical_allowed_source_metadata(self):
        context=InferenceContext(np.full((6,2,3),1/6),dict(count=np.arange(6)%4,count_random=np.arange(6)%4),
            np.full((6,2),1/6),sparse.csr_matrix(np.ones((6,6),int)),np.array([0,0,0,1,1,1]),
            np.array(['sourceA']*3+['sourceB']*3),np.array(['g'+str(i) for i in range(6)]))
        queries=[]
        class ShadowProvider:
            def infer(self,y,pooled,source,types,seed,metadata):
                self_check.assertEqual(y.shape,(1,6));self_check.assertIs(source,context.source_counts)
                self_check.assertEqual(set(metadata),{'dataset','source_unit','source_groups','gene_ids'})
                np.testing.assert_array_equal(metadata['source_groups'],context.source_groups)
                np.testing.assert_array_equal(metadata['gene_ids'],context.gene_ids)
                self_check.assertNotIn('q',metadata['source_groups'])
                queries.append(y.copy())
                return np.array([[.4,.6]]),np.array([True]),{},0.
        self_check=self
        providers={name:ShadowProvider() for name in self.new['external_methods']}
        raw=dict(weights=np.array([.4,.6]),joint_weights=np.full((2,3),1/6),converged=True,status='synthetic')
        with patch('emfm.evaluation.fixed_rna_mechanism.inference.fit_strict_free',return_value=copy.deepcopy(raw)),patch('emfm.evaluation.fixed_rna_mechanism.inference.fit_case',return_value=copy.deepcopy(raw)):
            fits=infer_query(np.ones(6,dtype=int),context,{'fit_settings':{}},providers,seed=11)
        self.assertEqual(set(fits),set(self.new['methods']));self.assertEqual(len(queries),5)
        self.assertTrue(all(r['fit']['converged'] for r in fits.values()))


if __name__=='__main__':unittest.main()
