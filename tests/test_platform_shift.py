import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from emfm.data.cross_platform import matched_platform_cases,common_platform_data
from emfm.models.compact_readout import pack_readout,restore_readout
from emfm.models.deconvolution_baselines import fit_ridge_path,fit_rbf_path,predict_ridge,predict_rbf
from emfm.models.native_view_readout import fit_native_views
import test_cross_platform_design as design_fixture
from test_cellbench_task import protocol


def fixture():
    data=design_fixture.CrossPlatformDesignTests().data();original=protocol()
    # One absent pure group must remain absent on both matched reference sides.
    item=data['sortseq'];keep=np.array([not (r['source_metadata']['mix']=='4' and
        float(r['source_metadata']['mRNA_amount'])==15) for r in item['records']])
    item['records']=[r for r,k in zip(item['records'],keep) if k]
    item['counts']=item['counts'][keep];item['fractions']=item['fractions'][keep]
    arrays=common_platform_data(data,original)
    plan={'common_gene_axis':{'genes':arrays['audit']['exact_shared_genes'],
        'sorted_exact_ids_sha256':arrays['audit']['exact_shared_gene_axis_sha256']},
        'allocation_seeds':[0,1,2,3,4],'inner_validation_pure_fraction':.25}
    return data,original,plan


class PlatformShiftRoleTests(unittest.TestCase):
    def test_complete_matched_cases_missing_group_and_original_queries(self):
        data,original,plan=fixture();arrays,cases,allocation=matched_platform_cases(data,original,plan)
        self.assertEqual(len(cases),80);self.assertEqual(sum(len(c['queries']) for c in cases),160)
        np.testing.assert_array_equal(arrays['gene_ids'],['ENSG2','ENSG3'])
        np.testing.assert_array_equal(arrays['counts'][:2].toarray(),data['celseq2']['counts'][:2,[1,2]].toarray())
        self.assertTrue(all(not row['selected_ids'] for row in allocation if row['amount_pg']==15 and row['mix_id']=='4'))
        for seed in plan['allocation_seeds']:
            for amount in original['held_amounts_pg']:
                for mix in ('1','2','3','4','5'):
                    rows=[r for r in allocation if r['seed']==seed and r['amount_pg']==amount and r['mix_id']==mix]
                    self.assertEqual(len(rows[0]['selected_ids']),len(rows[1]['selected_ids']))
        for case in cases:
            train,val=case['inner'][0];final=case['final'];query=case['query']
            self.assertFalse(set(train)&set(val));self.assertEqual(set(train)|set(val),set(final))
            self.assertFalse(set(final)&set(query));self.assertTrue(np.all(arrays['amounts_pg'][final]!=case['held_amount_pg']))
            self.assertTrue(set(arrays['mix_ids'][final])<=set('12345'))
            self.assertTrue(np.all(arrays['platforms'][case['reference']]==case['reference_platform']))
            self.assertTrue(np.all(arrays['platforms'][case['calibration']]==case['calibration_platform']))
            for tech,q in case['queries'].items():
                expected=np.flatnonzero((arrays['platforms']==tech)&(arrays['amounts_pg']==case['held_amount_pg'])&
                    np.isin(arrays['mix_ids'],['6','7','8']))
                np.testing.assert_array_equal(q,expected)
        again=matched_platform_cases(data,original,plan)
        self.assertEqual(allocation,again[2])
        self.assertNotEqual([r['selected_ids'] for r in allocation if r['seed']==0],
                            [r['selected_ids'] for r in allocation if r['seed']==1])

    def test_reject_common_support_drift_invalid_seed_and_zero_common_library(self):
        for fault in ('support','seed','counts'):
            data,original,plan=fixture()
            if fault=='support':plan['common_gene_axis']['genes']+=1
            elif fault=='seed':plan['allocation_seeds']=[0,0]
            else:data['celseq2']['counts'][0,:]=0
            with self.assertRaises(ValueError):matched_platform_cases(data,original,plan)


class CompactReadoutTests(unittest.TestCase):
    def test_both_heads_npz_replay_and_wrong_source_rows_refused(self):
        rng=np.random.default_rng(3);x=rng.normal(size=(18,7));x[:,-1]=1
        y=rng.dirichlet(np.ones(3),size=18);train=np.arange(12);q=np.arange(12,18)
        for model,predict in [(fit_ridge_path(x[train],y[train],[.1])[0],predict_ridge),
                              (fit_rbf_path(x[train],y[train],[.1],[1])[0],predict_rbf)]:
            packed=pack_readout(model,x,train);self.assertNotIn('training_features_standardized',packed)
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'head.npz';np.savez_compressed(path,**packed)
                with np.load(path,allow_pickle=False) as saved:loaded={k:saved[k] for k in saved.files}
            restored=restore_readout(loaded,x,train)
            np.testing.assert_allclose(predict(x[q],restored),predict(x[q],model),rtol=1e-10,atol=1e-10)
            with self.assertRaises(ValueError):restore_readout(loaded,x,train[::-1])
            bad=x.copy();bad[train[0],0]+=.01
            with self.assertRaises(ValueError):restore_readout(loaded,bad,train)

    def test_changing_outer_labels_cannot_change_selected_heads(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(24,5));y=rng.dirichlet(np.ones(3),size=24)
        groups=np.tile(['a','b','c'],8);inner=[(np.arange(12),np.arange(12,18))];final=np.arange(18);q=np.arange(18,24)
        a=fit_native_views({'tiny':x},y,groups,inner,final,q,[.1,1],[.5,1])
        changed=y.copy();changed[q]=np.nan
        b=fit_native_views({'tiny':x},changed,groups,inner,final,q,[.1,1],[.5,1])
        self.assertEqual(a[2],b[2]);np.testing.assert_array_equal(a[0]['native-inner-selected'],b[0]['native-inner-selected'])


if __name__=='__main__':unittest.main()
