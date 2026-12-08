from copy import deepcopy
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np
from scipy import sparse

from emfm.data.biological_fm import biological_task


def tiny():
    rows=[];types=[];donors=[]
    for d in range(3):
        for k in range(2):
            for cell in range(2):
                rows.append([d+1,k+1,cell+1,1]);types.append(k);donors.append('source'+str(d))
    args=[sparse.csr_matrix(rows),np.asarray(types),np.asarray(donors),np.array([[8,9,7,6]]),
          np.array(['ENSG1','GENE2','GENE2',''])]
    keywords={'dataset':'kang','fold':'query|ctrl','donor':'query','condition':'ctrl',
        'source_donors':['source0','source1','source2'],'components':['typeA','typeB'],
        'query_ids':['query|ctrl'],'seed':0}
    return args,keywords


class BiologicalFMRolesTests(unittest.TestCase):
    def test_actual_donor_type_pools_conserve_counts_and_original_feature_query_axes(self):
        args,kw=tiny();task=biological_task(*args,**kw)
        self.assertEqual(task['counts'].shape,(7,4))
        for index,audit in enumerate(task['audit']['reference_pools']):
            expected=np.asarray(args[0][audit['source_row_indices']].sum(0))
            np.testing.assert_array_equal(task['counts'][index].toarray(),expected)
            self.assertEqual(audit['observed_source_cells'],2)
        np.testing.assert_array_equal(task['counts'][:6].sum(0),args[0].sum(0))
        np.testing.assert_array_equal(task['counts'][6:].toarray(),args[3])
        np.testing.assert_array_equal(task['gene_ids'],args[4])
        self.assertEqual(task['sample_ids'][-1],kw['query_ids'][0])
        self.assertEqual(task['audit']['source_cell_measurements'],12)

    def test_only_known_pure_labels_query_nan_and_no_truth_interface(self):
        args,kw=tiny();task=biological_task(*args,**kw)
        np.testing.assert_array_equal(task['labels'][:6],np.tile(np.eye(2),(3,1)))
        self.assertTrue(np.isnan(task['labels'][task['query']]).all())
        self.assertEqual(task['pure_components'][-1],-1)
        self.assertFalse(task['audit']['evaluation_truth_seen_by_preparation'])
        self.assertEqual(task['audit']['real_mixture_training_or_calibration_labels'],0)
        self.assertNotIn('truth',inspect.signature(biological_task).parameters)
        with self.assertRaises(TypeError):biological_task(*args,**kw,truth=np.array([[1,0]]))

    def test_whole_inner_donor_disjoint_roles_and_empty_calibration(self):
        args,kw=tiny();t=biological_task(*args,**kw)
        inner=set(t['inner_training']);val=set(t['inner_validation']);final=set(t['final_training']);query=set(t['evaluation'])
        self.assertFalse(inner&val);self.assertEqual(inner|val,final);self.assertFalse(final&query)
        self.assertEqual(len(set(t['sample_donors'][t['inner_training']])),2)
        self.assertEqual(set(t['sample_donors'][t['inner_validation']]),{t['audit']['inner_validation_donor']})
        self.assertNotIn('query',t['sample_donors'][t['final_training']])
        for name in ['inner_calibration','final_calibration']:self.assertEqual(len(t[name]),0)
        for a,b in [('inner_reference','inner_training'),('validation','inner_validation'),('final_reference','final_training'),('query','evaluation')]:
            np.testing.assert_array_equal(t[a],t[b])

    def test_condition_counts_and_source_order_cannot_choose_validation_donor(self):
        args,kw=tiny();original=biological_task(*args,**kw)
        changed=deepcopy(args);changed[0]=changed[0]*7;changed[3]=changed[3]*3
        paired=biological_task(*changed,**{**kw,'fold':'query|stim','condition':'stim','query_ids':['query|stim'],
            'source_donors':list(reversed(kw['source_donors']))})
        self.assertEqual(original['audit']['inner_validation_donor'],paired['audit']['inner_validation_donor'])
        for name in ['inner_training','inner_validation','final_training','evaluation']:
            self.assertEqual(set(original['sample_donors'][original[name]]),set(paired['sample_donors'][paired[name]]))

    def test_inputs_not_mutated_and_returned_fitting_arrays_readonly(self):
        args,kw=tiny();x=args[0].copy();others=[a.copy() for a in args[1:]];prior=deepcopy(kw)
        t=biological_task(*args,**kw)
        np.testing.assert_array_equal(x.toarray(),args[0].toarray())
        for before,after in zip(others,args[1:]):np.testing.assert_array_equal(before,after)
        self.assertEqual(kw,prior)
        for name,value in t.items():
            if isinstance(value,np.ndarray):self.assertFalse(value.flags.writeable,name)

    def test_query_donor_leak_and_too_few_actual_sources_fail(self):
        args,kw=tiny()
        with self.assertRaisesRegex(ValueError,'three actual'):biological_task(*args,**{**kw,'source_donors':['query','source1','source2']})
        with self.assertRaisesRegex(ValueError,'three actual'):biological_task(*args,**{**kw,'source_donors':['source0','source1']})
        bad=deepcopy(args);bad[2][0]='query'
        with self.assertRaisesRegex(ValueError,'axes'):biological_task(*bad,**kw)

    def test_missing_or_zero_donor_type_support_never_acquires_fake_counts(self):
        args,kw=tiny();mask=~((args[1]==1)&(args[2]=='source0'))
        bad=[args[0][mask],args[1][mask],args[2][mask],*args[3:]]
        with self.assertRaisesRegex(ValueError,'observed source cells'):biological_task(*bad,**kw)
        bad=deepcopy(args);bad[0]=bad[0].toarray();bad[0][2:4]=0
        with self.assertRaisesRegex(ValueError,'fabricated counts'):biological_task(*bad,**kw)

    def test_invalid_counts_axes_and_id_collisions_are_rejected(self):
        args,kw=tiny()
        for value in [-1,.5,np.nan,np.inf]:
            bad=deepcopy(args);bad[0]=bad[0].toarray().astype(float);bad[0][0,0]=value
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,'integer counts'):biological_task(*bad,**kw)
        bad=deepcopy(args);bad[3]=bad[3].astype(float);bad[3][0,0]=.5
        with self.assertRaisesRegex(ValueError,'integer counts'):biological_task(*bad,**kw)
        with self.assertRaisesRegex(ValueError,'axes'):biological_task(*[args[0],*args[1:4],np.array(['A'])],**kw)
        with self.assertRaisesRegex(ValueError,'disjoint'):biological_task(*args,**{**kw,'query_ids':['query|ctrl|reference|source0|type0']})
        with self.assertRaisesRegex(ValueError,'integer seed'):biological_task(*args,**{**kw,'seed':-1})

    def test_original_input_profile_is_pinned_and_not_a_fitted_result(self):
        settings=json.loads(Path('configs/deconvolution-biological-fm-inputs-v1.json').read_text())
        old=json.loads(Path('configs/deconvolution-paired-analysis-statistical-complete-v1.json').read_text())
        self.assertEqual(settings['input_parent'],old['parents']['input-bundle'])
        self.assertEqual(settings['expected_cases'],{'kang':16,'baron':4});self.assertEqual(settings['real_mixture_label_budget'],0)

    def test_real_cli_rejects_missing_or_wrong_slurm_source_before_reading_files(self):
        command=[sys.executable,'scripts/biological_fm/prepare.py','--input','absent','--input-status','absent',
            '--storage-root','absent','--input-source','x','--input-manifest-sha256','x','--expected-source','x','--run-id','tiny']
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        for extra in [{},{'SLURM_JOB_ID':'123','EMFM_JOB_SOURCE_COMMIT':'wrong'}]:
            r=subprocess.run(command,env={**env,**extra},capture_output=True,text=True,encoding='utf-8')
            self.assertNotEqual(r.returncode,0);self.assertIn('requires Slurm',r.stderr)
            self.assertNotIn('FileNotFoundError',r.stderr)


if __name__=='__main__':unittest.main()
