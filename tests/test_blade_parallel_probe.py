import os
from pathlib import Path
import subprocess,sys,unittest
import numpy as np
from emfm.infrastructure.external_baselines.blade_parallel import probe,worker_environment


def native(values,k):return values/values.sum(axis=1,keepdims=True)


class Executor:
    def __init__(self,*,failure=None,wrong=False,missing=False):
        self.calls=[];self.failure=failure;self.wrong=wrong;self.missing=missing

    def __call__(self,calls,**kwargs):
        self.calls.append((calls,kwargs))
        if calls[0][0] is worker_environment:
            if self.failure=='environment':raise RuntimeError('worker bootstrap failed')
            return [{'pid':987,'literal_python':sys.executable} for _ in calls]
        values=calls[0][1][0]
        if self.failure=='memory-map' and values.nbytes>2**20 and kwargs['max_nbytes'] is not None:
            try:raise ModuleNotFoundError('synthetic inner worker import failure')
            except ModuleNotFoundError as cause:raise RuntimeError('synthetic outer unserialize error') from cause
        if self.wrong:return [np.zeros_like(values) for _ in calls]
        if self.missing:return [calls[0][0](*calls[0][1])]
        return [function(*args) for function,args in calls]


class BladeParallelProbeTests(unittest.TestCase):
    def test_all_native_outputs_and_both_transport_controls_are_checked(self):
        executor=Executor();result=probe(native,large_rows=70000,executor=executor)
        self.assertTrue(result['all_software_probes_passed'])
        self.assertEqual([r['phase'] for r in result['phases']],['small','large-memory-map','large-without-memory-map'])
        self.assertEqual([r['joblib_max_nbytes'] for r in result['phases']],['1M','1M',None])
        self.assertTrue(all(r['requested_calls']==2 and r['full_native_outputs_checked'] for r in result['phases']))
        self.assertTrue(result['no_biological_data_loaded']);self.assertTrue(result['no_deconvolution_fits'])
        self.assertTrue(result['no_baseline_accuracy_or_efficiency_claim'])
        self.assertLess(result['phases'][0]['input_bytes'],2**20);self.assertGreater(result['phases'][1]['input_bytes'],2**20)

    def test_chained_worker_failure_and_all_phases_are_preserved(self):
        result=probe(native,large_rows=70000,executor=Executor(failure='memory-map'))
        self.assertFalse(result['all_software_probes_passed']);self.assertEqual(len(result['phases']),3)
        self.assertEqual([r['software_check_passed'] for r in result['phases']],[True,False,True])
        trace=result['phases'][1]['traceback']
        self.assertIn('ModuleNotFoundError',trace);self.assertIn('synthetic inner worker import failure',trace)
        self.assertIn('synthetic outer unserialize error',trace)

    def test_worker_bootstrap_failure_cannot_be_hidden_by_native_successes(self):
        result=probe(native,large_rows=70000,executor=Executor(failure='environment'))
        self.assertFalse(result['all_software_probes_passed']);self.assertIn('worker bootstrap failed',result['environment_traceback'])
        self.assertTrue(all(r['software_check_passed'] for r in result['phases']))

    def test_serial_fallback_or_different_interpreter_is_not_a_passed_parallel_probe(self):
        for extra in [dict(pid=os.getpid()),dict(literal_python='different-python')]:
            delegate=Executor()
            def serial(calls,**kwargs):
                result=delegate(calls,**kwargs)
                if calls[0][0] is worker_environment:result=[{**r,**extra} for r in result]
                return result
            result=probe(native,large_rows=70000,executor=serial)
            self.assertFalse(result['all_software_probes_passed'])
            self.assertIn('Actual child workers',result['environment_traceback'])

    def test_invalid_native_values_remain_failed(self):
        result=probe(native,large_rows=70000,executor=Executor(wrong=True))
        self.assertFalse(result['all_software_probes_passed']);self.assertTrue(all(not r['software_check_passed'] for r in result['phases']))

    def test_one_returned_call_does_not_complete_a_two_call_phase(self):
        result=probe(native,large_rows=70000,executor=Executor(missing=True))
        self.assertFalse(result['all_software_probes_passed'])
        self.assertTrue(all('Both actual native-call' in r['traceback'] for r in result['phases']))

    def test_single_worker_and_unbounded_arrays_are_rejected_before_dispatch(self):
        for workers in [True,1,5]:
            with self.assertRaises(ValueError):probe(native,workers=workers)
        for rows in [True,16,70001,300000]:
            with self.assertRaises(ValueError):probe(native,large_rows=rows)

    def test_temporary_memory_mapping_files_are_reclaimed_after_failures(self):
        executor=Executor(failure='memory-map');probe(native,large_rows=70000,executor=executor)
        self.assertTrue(all(not call[1]['temp_folder'].parent.exists() for call in executor.calls))

    def test_real_entry_new_kind_rejects_without_slurm_before_native_import(self):
        env={**os.environ,'PYTHONPATH':'src','PYTHONIOENCODING':'utf-8'};env.pop('SLURM_JOB_ID',None)
        run=subprocess.run([sys.executable,'scripts/external_baselines/diagnose_runtime.py','--kind','blade-parallel',
            '--expected-source','a'*40,'--run-id','unit'],capture_output=True,encoding='utf-8',env=env,timeout=20)
        self.assertNotEqual(run.returncode,0);self.assertIn('Slurm and exact source',run.stderr)
        self.assertNotIn('ModuleNotFoundError',run.stderr)


if __name__=='__main__':unittest.main()
