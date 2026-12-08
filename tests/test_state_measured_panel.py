from types import SimpleNamespace as NS
import unittest
import numpy as np
import torch
from emfm.models.biological_fm.state_panel import MeasuredPanelInferenceCollator


def native(genes,pad=8):
    return NS(training=False,cfg=NS(dataset=NS(pad_length=pad,cls_token_idx=0)),valid_gene_mask=None,
        dataset_to_protein_embeddings={'d':list(range(11,11+genes))},precision=None,use_dataset_info=False,
        is_raw_integer_counts=lambda x:bool(x.max()>35))


class MeasuredPanelTests(unittest.TestCase):
    def test_fullypositive_narrow_measured_panel_keeps_every_gene_without_added_zero(self):
        c=MeasuredPanelInferenceCollator(native(3));x=torch.tensor([[100.,200.,300.]])
        actual=c([(x,7,'d',0)])
        self.assertEqual(actual[0].shape,(1,4));self.assertEqual(set(actual[0][0,1:].tolist()),{11,12,13})
        self.assertEqual(actual[3].tolist(),[7]);self.assertFalse(actual[5].any());self.assertIsNone(actual[2])
        local=actual[0][0].long()-11;expected=100*torch.log1p(x[0]);expected/=torch.log1p(x).sum()
        torch.testing.assert_close(actual[7][0],expected[local]);self.assertEqual(actual[0][0,0],11)

    def test_wide_panel_keeps_native_top_rank_and_limit(self):
        x=torch.tensor([[100.,200.,300.,400.,500.,600.,700.,800.]])
        actual=MeasuredPanelInferenceCollator(native(8,pad=4))([(x,0,'d',0)])
        self.assertEqual(actual[0].tolist(),[[11,18,17,16]])

    def test_measured_zero_genes_are_kept_and_get_zero_weight(self):
        x=torch.tensor([[100.,0.,300.]])
        actual=MeasuredPanelInferenceCollator(native(3))([(x,0,'d',0)])
        zero=actual[0]==12;self.assertEqual(int(zero.sum()),1);self.assertEqual(actual[7][zero].item(),0)

    def test_explicit_log_branch_and_native_valid_gene_mask(self):
        n=native(4);n.valid_gene_mask={'d':np.array([True,False,True,True])}
        x=torch.log1p(torch.tensor([[4.,100.,2.,8.]]))
        actual=MeasuredPanelInferenceCollator(n)([(x,0,'d',0)])
        self.assertEqual(set(actual[0][0,1:].tolist()),{11,13,14})
        weight=100*x[0,0]/x[0,[0,2,3]].sum();torch.testing.assert_close(actual[7][0,0],weight)

    def test_training_invalid_counts_and_zero_libraries_rejected(self):
        n=native(3);n.training=True
        with self.assertRaisesRegex(ValueError,'inference-only'):MeasuredPanelInferenceCollator(n)
        c=MeasuredPanelInferenceCollator(native(3))
        for x in [torch.zeros((1,3)),torch.tensor([[1.,-1,3]]),torch.tensor([[1.,float('nan'),2]])]:
            with self.assertRaises(ValueError):c([(x,0,'d',0)])


if __name__=='__main__':unittest.main()
