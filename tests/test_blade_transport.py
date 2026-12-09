import hashlib,os,subprocess,sys,unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import numpy as np
from emfm.infrastructure.external_baselines.blade_transport import in_memory,svr_initialization


def inspect_array(value):
    return os.getpid(),isinstance(value,np.memmap),value.shape,hashlib.sha256(value.tobytes()).hexdigest()


class BladeArrayTransportTests(unittest.TestCase):
    def test_only_array_transport_setting_changes_and_arguments_preserved(self):
        events=[];token=object();original=RuntimeError('original failure')
        @contextmanager
        def context(**kwargs):
            events.append(('enter',kwargs))
            try:yield
            finally:events.append(('exit',kwargs))
        def call(value,*,Njob):
            self.assertIs(value,token);self.assertEqual(Njob,12);return token
        with patch('joblib.parallel_config',side_effect=context):
            self.assertIs(in_memory(call,token,Njob=12),token)
            def fail():raise original
            with self.assertRaises(RuntimeError) as caught:in_memory(fail)
        self.assertIs(caught.exception,original)
        self.assertEqual(events,[('enter',{'max_nbytes':None}),('exit',{'max_nbytes':None})]*2)

    def test_actual_child_processes_receive_complete_large_arrays_without_memmap(self):
        from joblib import Parallel,delayed
        values=np.arange(200000,dtype=np.float64).reshape(100000,2)
        self.assertGreater(values.nbytes,2**20)
        result=in_memory(lambda:Parallel(n_jobs=2,backend='loky',timeout=30)(delayed(inspect_array)(values) for _ in range(4)))
        for pid,mapped,shape,digest in result:
            self.assertNotEqual(pid,os.getpid());self.assertFalse(mapped);self.assertEqual(shape,values.shape)
            self.assertEqual(digest,hashlib.sha256(values.tobytes()).hexdigest())

    def fixture(self):
        return np.array([[1.,2.],[3.,4.],[5.,6.]]),np.array([[1.,2.],[0.,1.],[2.,3.]]),np.array([[1.,2.,7.],[3.,4.,3.]])

    def test_native_svr_sees_all_queries_original_mask_full_depth_and_twelve_workers(self):
        mean,var,queries=self.fixture();calls=[]
        def native(x,y,**kwargs):
            calls.append(kwargs);np.testing.assert_array_equal(x,mean[[0,2]])
            np.testing.assert_array_equal(y,np.array([[1.,3.],[7.,3.]])*1e5)
            return np.array([[.25,.75],[.75,.25]]),np.ones(2,bool)
        fractions,selected,proof=svr_initialization(native,mean,var,queries,workers=12)
        self.assertEqual(calls,[dict(Nus=[.25,.5,.75],Njob=12)])
        self.assertEqual(fractions.shape,(2,2));self.assertTrue(selected.all())
        self.assertEqual(proof['original_queries'],2);self.assertEqual(proof['source_variable_genes'],2)
        self.assertFalse(proof['full_framework_or_baseline_accuracy_completed'])

    def test_smaller_worker_counts_cannot_pass_original_worker_diagnostic(self):
        for workers in [1,2,11]:
            with self.assertRaises(ValueError):svr_initialization(lambda *a,**k:None,*self.fixture(),workers=workers)

    def test_invalid_original_axes_depth_or_variance_rejected(self):
        mean,var,queries=self.fixture()
        for args in [(mean,var,queries[:,:2]),(mean,var,queries[:0]),(mean,var,np.zeros_like(queries)),(mean,np.full_like(var,-1),queries)]:
            with self.assertRaises(ValueError):svr_initialization(lambda *a,**k:None,*args,workers=12)

    def test_native_output_must_retain_full_type_query_axes_fsel_and_simplexes(self):
        valid=np.array([[.25,.75],[.75,.25]])
        for fractions,selected in [(valid[:,:1],np.ones(2,bool)),(valid,np.array([True,False])),(valid,np.array([0,1])),(valid*2,np.ones(2,bool)),(np.full((2,2),np.nan),np.ones(2,bool))]:
            with self.assertRaises(ValueError):
                svr_initialization(lambda *a,**k:(fractions,selected),*self.fixture(),workers=12)

    def run_arguments(self,method):
        args=['--method',method,'--blade-in-memory-joblib']
        for key in ['input','input-status','source-cache','archive-cache','rscript','storage-root','input-source','input-manifest-sha256','run-id','expected-source']:
            args+=['--'+key,'absent']
        return args

    def test_run_flag_rejects_other_methods_and_is_slurm_guarded_before_data(self):
        script=Path(__file__).resolve().parents[1]/'scripts/external_baselines/run.py'
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        for method,expected in [('emixed-rna','applies only to native BLADE'),('blade','requires Slurm and exact source')]:
            result=subprocess.run([sys.executable,str(script),*self.run_arguments(method)],capture_output=True,text=True,env=env)
            self.assertEqual(result.returncode,2);self.assertIn(expected,result.stderr)

    def test_real_svr_diagnostic_is_slurm_guarded_before_any_data(self):
        script=Path(__file__).resolve().parents[1]/'scripts/external_baselines/diagnose_blade_svr.py';args=[]
        for key in ['input','input-status','source-cache','archive-cache','rscript','storage-root','input-source','input-manifest-sha256','case-directory','expected-source','run-id']:
            args+=['--'+key,'absent']
        args+=['--expected-selected-genes','13514']
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,str(script),*args],capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm and exact source',result.stderr)


if __name__=='__main__':unittest.main()
