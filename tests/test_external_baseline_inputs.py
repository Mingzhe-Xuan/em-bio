import copy
import json
from pathlib import Path
import tempfile
import unittest
import os,subprocess,sys
import numpy as np
from scipy import sparse
from emfm.data.external_baselines.inputs import assemble,native_folds,save_folds


class ExternalInputsTest(unittest.TestCase):
    def fixture(self):
        return assemble('tiny','fold',[[sparse.csr_matrix([[10,2,0],[5,1,0]])],
                         [sparse.csr_matrix([[0,3,12],[0,1,4]])]],[['donor1'],['donor1']],
                         ['g1','g2','g3'],['a','b'],np.array([[5,2,6],[9,2,1]]),['cal','test'],
                         [[.5,.5]],[[.8,.2]],['composition'],pseudocount=.5,
                         source_unit='tiny actual source cells',target='RNA')

    def test_source_pooled_profile_and_separate_evaluation_truth(self):
        one=self.fixture()
        expected=np.array([[15.5,.5],[3.5,4.5],[.5,16.5]]);expected/=expected.sum(axis=0)
        np.testing.assert_allclose(one['pooled_profile'],expected)
        with tempfile.TemporaryDirectory() as folder:
            save_folds([one],folder)
            with np.load(Path(folder)/'tiny_0/input.npz',allow_pickle=False) as z:
                self.assertNotIn('evaluation_truth',z.files);self.assertNotIn('truth',z.files)
                np.testing.assert_array_equal(z['calibration_labels'],[[.5,.5]])
            with np.load(Path(folder)/'tiny_0/evaluation.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(z['truth'],[[.8,.2]])

    def test_query_truth_changes_do_not_change_signatures_or_inference_inputs(self):
        a=self.fixture();b=self.fixture();b['evaluation_truth'][:]=[.1,.9]
        for key in ['source_types','source_groups','queries','calibration_labels','pooled_profile']:
            np.testing.assert_array_equal(a[key],b[key])

    def test_all_native_roles_and_technical_semantics_remain(self):
        counts=sparse.csr_matrix([[10,2,0],[0,3,12],[5,2,6],[9,2,1.]])
        task={'reference':np.array([0,1]),'calibration':np.array([2]),'evaluation':np.array([3]),
              'counts':counts,'labels':np.array([[1,0],[0,1],[.5,.5],[.8,.2]]),
              'pure':np.array([0,1,-1,-1]),'genes':np.array(['g1','g2','g3']),
              'ids':np.array(['a','b','cal','test']),'groups':np.array(['p1','p2','c','q']),
              'source':'platform','fold':'fold'}
        tasks=[{**task,'fold':str(i)} for i in range(8)]
        result=native_folds(tasks,'cellbench',{'pseudocount':.5,'target':'RNA'})
        self.assertEqual(len(result),8);self.assertIn('Technical',result[0]['source_unit'])
        np.testing.assert_array_equal(result[0]['source_types'],[0,1])
        self.assertEqual(result[0]['query_ids'],['cal','test'])
        changed=copy.deepcopy(tasks);changed[0]['evaluation']=np.array([2])
        with self.assertRaises(ValueError):native_folds(changed,'cellbench',{'pseudocount':.5,'target':'RNA'})

    def test_prepare_requires_slurm_before_any_parent_is_read(self):
        args=[sys.executable,'scripts/external_baselines/prepare.py','--storage-root','missing','--run-id','tiny','--expected-source','fake']
        for name in ['raw','baseline','kang','baron','pancreas','profile','coherent','program']:
            args+=['--'+name+'-input','missing','--'+name+'-status','missing']
        env={k:v for k,v in os.environ.items() if k not in ('SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT')}
        r=subprocess.run(args,capture_output=True,text=True,env=env)
        self.assertNotEqual(r.returncode,0);self.assertIn('requires Slurm',r.stderr);self.assertNotIn('FileNotFoundError',r.stderr)


if __name__=='__main__':unittest.main()
