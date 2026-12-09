import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from emfm.evaluation.external_baselines.completion import complete_blade_replay


class CompleteReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.status=self.root/'status.json'
        self.source='a'*40;self.input_manifest='b'*64
        self.index=[dict(dataset=d,fold=str(i),directory=d+'_'+str(i))
                    for d,n in [('kang',16),('baron',4),('cellbench',8),('gse220605',6)] for i in range(n)]
        self.rows=[dict(dataset=r['dataset'],fold=r['fold'],method='blade',qualified=True,MSE=.01) for r in self.index]
        self.trace=self.index[20]['directory']+'-error.txt'
        self.rows[20].update(qualified=False,MSE=None,error='RuntimeError: worker cause',error_traceback_file=self.trace)
        (self.root/self.trace).write_text('Traceback (most recent call last):\nRuntimeError: 完整 worker cause\n',encoding='utf-8')
        self.parent=dict(complete=True,job_id='4000',source_commit=self.source,method='blade',
                         input_manifest_sha256=self.input_manifest,exception_tracebacks_requested=True)
        self.terminal=dict(job_id='4000',source_commit=self.source,exit_code=0)
        self.write()

    def write(self):
        (self.root/'folds.json').write_text(json.dumps(self.rows),encoding='utf-8')
        self.parent['artifacts']={p.name:dict(size=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                                  for p in [self.root/'folds.json',self.root/self.trace] if p.exists()}
        (self.root/'completed.json').write_text(json.dumps(self.parent),encoding='utf-8')
        self.status.write_text(json.dumps(self.terminal),encoding='utf-8')

    def resolve(self):
        return complete_blade_replay(self.root,self.status,self.index,job_id='4000',source=self.source,input_manifest=self.input_manifest)

    def test_complete_proof_keeps_all_folds_and_utf8_trace(self):
        proof=self.resolve()
        self.assertEqual(proof['original_folds'],34);self.assertEqual(proof['exception_traceback_files'],[self.trace])
        self.assertTrue(proof['all_parent_artifacts_verified']);self.assertTrue(proof['no_refit'])
        self.assertFalse(proof['successful_subset_used'])
        self.assertEqual(proof['manifest_sha256'],hashlib.sha256((self.root/'completed.json').read_bytes()).hexdigest())
        self.assertEqual(self.rows[20]['MSE'],None)

    def test_pending_status_is_not_a_completed_parent(self):
        self.status.unlink()
        with self.assertRaises(FileNotFoundError):self.resolve()

    def test_wrong_job_source_or_nonzero_status_rejected(self):
        original=copy.deepcopy(self.terminal)
        for key,value in [('job_id','9999'),('source_commit','c'*40),('exit_code',1)]:
            with self.subTest(key=key):
                self.terminal={**original,key:value};self.write()
                with self.assertRaises(ValueError):self.resolve()

    def test_wrong_parent_method_input_or_missing_trace_request_rejected(self):
        original=copy.deepcopy(self.parent)
        for key,value in [('method','emixed-rna'),('input_manifest_sha256','d'*64),('exception_tracebacks_requested',False),('job_id','9999'),('complete',False)]:
            with self.subTest(key=key):
                self.parent={**original,key:value};self.write()
                with self.assertRaises(ValueError):self.resolve()

    def test_missing_duplicate_or_reordered_fold_rejected(self):
        original=copy.deepcopy(self.rows)
        for rows in [original[:-1],original[:-1]+[original[0]],list(reversed(original))]:
            self.rows=copy.deepcopy(rows);self.write()
            with self.assertRaises(ValueError):self.resolve()

    def test_incomplete_or_duplicate_input_axis_rejected(self):
        original=self.index
        for index in [original[:-1],original[:-1]+[original[0]]]:
            self.index=index
            with self.assertRaises(ValueError):self.resolve()
        self.index=original

    def test_corrupt_artifact_rejected_without_subset_fallback(self):
        (self.root/self.trace).write_text('corrupt',encoding='utf-8')
        with self.assertRaises(ValueError):self.resolve()

    def test_exception_requires_listed_full_trace(self):
        (self.root/self.trace).unlink();self.write()
        with self.assertRaises(ValueError):self.resolve()

    def test_trace_must_be_actual_traceback_not_only_short_error(self):
        (self.root/self.trace).write_text('RuntimeError: short',encoding='utf-8');self.write()
        with self.assertRaises(ValueError):self.resolve()

    def test_nonconvergence_without_exception_retains_null(self):
        self.rows[20].pop('error');self.rows[20].pop('error_traceback_file');self.write()
        self.assertEqual(self.resolve()['exception_traceback_files'],[])

    def test_unqualified_numeric_score_or_nonboolean_qualification_rejected(self):
        self.rows[20]['MSE']=.1;self.write()
        with self.assertRaises(ValueError):self.resolve()
        self.rows[20]['MSE']=None;self.rows[20]['qualified']=0;self.write()
        with self.assertRaises(ValueError):self.resolve()

    def arguments(self):
        args=[]
        for name,value in dict(input=self.root,input_status=self.status,parent=self.root,parent_status=self.status,
                               audit=self.root,audit_status=self.status,storage_root=self.root,input_source='e'*40,
                               input_manifest_sha256=self.input_manifest,parent_source=self.source,parent_job='4000',
                               audit_source='f'*40,audit_manifest_sha256='c'*64,expected_source='d'*40,run_id='new-readout').items():
            args.extend(['--'+name.replace('_','-'),str(value)])
        return args

    def test_cli_rejects_without_slurm_before_reading_data(self):
        script=Path(__file__).resolve().parents[1]/'scripts/external_baselines/blade_readouts_after_complete.py'
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,str(script),*self.arguments()],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm and exact source',result.stderr)

    def test_cli_forwards_original_readout_pins_with_frozen_completed_hash(self):
        script=Path(__file__).resolve().parents[1]/'scripts/external_baselines/blade_readouts_after_complete.py'
        spec=importlib.util.spec_from_file_location('complete_blade_test_entry',script)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with patch.dict(os.environ,SLURM_JOB_ID='4001',EMFM_JOB_SOURCE_COMMIT='d'*40),patch.object(sys,'argv',[str(script),*self.arguments()]),patch('emfm.evaluation.external_baselines.io.validated_bundle',return_value=(self.index,{})),patch.object(module.subprocess,'run') as execute:
            module.main()
        command=execute.call_args.args[0]
        self.assertEqual(Path(command[1]).name,'blade_readouts.py')
        self.assertEqual(command[command.index('--parent-manifest-sha256')+1],self.resolve()['manifest_sha256'])
        self.assertEqual(command[command.index('--input-manifest-sha256')+1],self.input_manifest)
        self.assertEqual(command[command.index('--parent-source')+1],self.source)
        self.assertNotIn('--parent-job',command);execute.assert_called_once_with(command,check=True)


if __name__=='__main__':unittest.main()
