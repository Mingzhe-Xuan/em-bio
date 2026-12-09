import io,json,os,subprocess,sys,tempfile,unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy import sparse
from emfm.evaluation.external_baselines.study import run


class Provider:
    method='blade';seed=7;batch_dependent=True
    def __init__(self,fail):self.fail=fail;self.calls=[]
    def infer(self,*args):
        self.calls.append(args)
        if self.fail:
            try:raise ModuleNotFoundError('synthetic inner deserialization cause')
            except ModuleNotFoundError as cause:raise RuntimeError('synthetic pool wrapper') from cause
        return np.array([[.25,.75]]),np.array([True]),{'native':True},.1


def fixture(root):
    index=[]
    for i in range(8):
        name='fold_'+str(i);folder=root/name;folder.mkdir()
        np.savez(folder/'input.npz',queries=[[1.,3.]],pooled_profile=np.eye(2),calibration_labels=np.empty((0,2)),
                 source_types=[0,0,1,1],source_groups=['a','b','c','d'],gene_ids=['g1','g2'])
        sparse.save_npz(folder/'source-counts.npz',sparse.csr_matrix([[1,2],[2,1],[3,4],[4,3]]))
        np.savez(folder/'evaluation.npz',truth=[[.2,.8]],groups=['composition'])
        index.append(dict(dataset='cellbench',fold='synthetic_'+str(i),directory=name,calibration_rows=0,
                          query_ids=['query_'+str(i)],source_unit='synthetic',target='panel-RNA'))
    return index


class ExternalErrorTraceTests(unittest.TestCase):
    def compare(self,fail,first,second):
        with tempfile.TemporaryDirectory() as temporary,patch('emfm.evaluation.external_baselines.study.perf_counter',return_value=0.),redirect_stdout(io.StringIO()):
            root=Path(temporary);index=fixture(root);a=root/'a';b=root/'b';a.mkdir();b.mkdir()
            one,two=Provider(fail),Provider(fail)
            run(root,index,one,a,['cellbench'],**first);run(root,index,two,b,['cellbench'],**second)
            return ({p.name:p.read_bytes() for p in a.iterdir()},{p.name:p.read_bytes() for p in b.iterdir()},one.calls,two.calls)

    def test_default_false_retains_identical_all_fold_failure_records(self):
        one,two,_,_=self.compare(True,{},dict(save_error_tracebacks=False))
        self.assertEqual(one,two);self.assertFalse(any(name.endswith('-error.txt') for name in one))

    def test_complete_exception_chain_is_saved_for_every_failed_fold(self):
        one,two,_,_=self.compare(True,{},dict(save_error_tracebacks=True))
        traces={name:value.decode() for name,value in two.items() if name.endswith('-error.txt')}
        self.assertEqual(len(traces),8)
        for value in traces.values():
            self.assertIn('ModuleNotFoundError',value);self.assertIn('synthetic inner deserialization cause',value)
            self.assertIn('synthetic pool wrapper',value)
        records=json.loads(two['folds.json']);self.assertEqual(len(records),8)
        self.assertTrue(all(not row['qualified'] and row['MSE'] is None and row['error_traceback_file'] in traces for row in records))
        summary=json.loads(two['summary.json'])['metrics'][0]
        self.assertEqual((summary['folds'],summary['qualified_folds'],summary['RMSE']),(8,0,None))

    def test_successful_native_calls_source_roles_and_predictions_are_unchanged(self):
        one,two,first,second=self.compare(False,dict(save_error_tracebacks=False),dict(save_error_tracebacks=True))
        self.assertEqual(one,two);self.assertEqual(len(first),8);self.assertEqual(len(second),8)
        for a,b in zip(first,second):
            np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[3],b[3])
            self.assertEqual(a[4],b[4]);self.assertEqual(a[5]['query_ids'],b[5]['query_ids'])
        self.assertEqual(json.loads(one['summary.json'])['metrics'][0]['qualified_folds'],8)

    def test_explicit_false_never_adds_a_traceback_filename(self):
        one,_,_,_=self.compare(True,dict(save_error_tracebacks=False),dict(save_error_tracebacks=False))
        self.assertTrue(all('error_traceback_file' not in row for row in json.loads(one['folds.json'])))

    def test_nonboolean_option_fails_before_reading_any_data(self):
        for value in [1,'true',None]:
            with self.assertRaisesRegex(ValueError,'Boolean'):run('missing',[],None,Path('missing'),[],save_error_tracebacks=value)

    def test_actual_cli_flag_is_guarded_by_slurm_before_data_access(self):
        env={**os.environ,'PYTHONPATH':'src','PYTHONIOENCODING':'utf-8'};env.pop('SLURM_JOB_ID',None)
        args=[sys.executable,'scripts/external_baselines/run.py','--method','blade','--save-error-tracebacks']
        for key in ['input','input-status','source-cache','archive-cache','rscript','storage-root']:args+=['--'+key,'missing']
        for key in ['input-source','input-manifest-sha256','run-id','expected-source']:args+=['--'+key,'unit']
        result=subprocess.run(args,capture_output=True,encoding='utf-8',env=env,timeout=20)
        self.assertNotEqual(result.returncode,0);self.assertIn('Slurm and exact source',result.stderr)
        self.assertNotIn('FileNotFoundError',result.stderr)


if __name__=='__main__':unittest.main()
