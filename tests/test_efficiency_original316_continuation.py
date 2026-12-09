import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('original316_continuation',Path('scripts/efficiency/prepare_original316.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class Original316ContinuationTests(unittest.TestCase):
    def test_no_replacement_of_full_original_predeclared_producer(self):
        extension=json.loads(Path('configs/deconvolution-efficiency-original316-v1.json').read_text())
        fixed=extension['producer'];producer={**fixed,'directory':'/owned/'+fixed['run_id'],
            'status':'/owned/job-'+fixed['job_id']+'-status.json'}
        module.check_declared_producer(extension,producer)
        for name in ['job_id','source','directory','status']:
            with self.assertRaisesRegex(ValueError,'predeclared'):module.check_declared_producer(extension,{**producer,name:'replacement'})

    def test_immutable_request_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'request.json';value={'source':'a'*40}
            module.immutable(path,value);module.immutable(path,value)
            with self.assertRaisesRegex(ValueError,'Frozen'):module.immutable(path,{'source':'b'*40})
            self.assertEqual(json.loads(path.read_text()),value)

    def test_actual_chain_requires_both_warm_workloads_before_twelve_formal_blocks(self):
        from emfm.data.download import sha256_file
        with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,SLURM_JOB_ID='10'):
            cache=Path(directory);root=cache/'root';repo=cache/'repo';calls=[]
            def submit(*args):
                calls.append(args);return str(10+len(calls))
            original={'job_id':'3688','source':'original','directory':'original-directory'}
            result=module.queue_chain(submit=submit,cache=cache,label='extra316',source='new-source',
                root=root,repo=repo,layout_path=cache/'layout.json',layout_sha='a'*64,input_spec=original)
            self.assertEqual([c[3] for c in calls],['afterok:10','afterok:11','afterok:12'])
            self.assertEqual([c[4] for c in calls],[True,True,False])
            for call in calls[:2]:
                flags=call[2];self.assertEqual(flags[flags.index('--native-extension-profile')+1],'original316-v1')
                self.assertEqual(flags[flags.index('--layout-sha256')+1],'a'*64)
                self.assertNotIn('--blade-stochastic-profile',flags);self.assertNotIn('--state-lora-stochastic-profile',flags)
            self.assertEqual(calls[0][2][-3:],['--diagnostic-only','--diagnostic-mode','warm'])
            plan=json.loads((cache/'diagnostics.json').read_text())
            self.assertEqual(plan,[dict(job_id='11',source='new-source',directory=str(root/'runs/deconvolution-efficiency/extra316-warm'),
                status=str(repo/'logs/job-11-status.json'),methods=['geneformer-original316|frozen'])])
            formal_flags=calls[1][2]
            self.assertEqual(formal_flags[formal_flags.index('--diagnostics-plan-sha256')+1],sha256_file(cache/'diagnostics.json'))
            finish=json.loads((cache/'finish-request.json').read_text())
            self.assertEqual(finish['input'],original);self.assertEqual(finish['formal']['job_id'],'12')
            self.assertEqual(result['formal_expected_blocks'],12)
            self.assertEqual(result['methods'],['geneformer-original316|frozen'])
            self.assertFalse(result['actual_efficiency_results_completed'])

    def test_preparer_refuses_before_native_data_read_without_slurm(self):
        env={**os.environ,'PYTHONPATH':'src','PYTHONIOENCODING':'utf-8'};env.pop('SLURM_JOB_ID',None)
        run=subprocess.run([sys.executable,'scripts/efficiency/prepare_original316.py','--request','missing',
            '--request-sha256','a'*64,'--storage-root','missing','--expected-source','b'*40,'--run-id','tiny'],
            capture_output=True,encoding='utf-8',env=env,timeout=20)
        self.assertNotEqual(run.returncode,0);self.assertIn('Slurm and exact source',run.stderr)
        self.assertNotIn('FileNotFoundError',run.stderr)


if __name__=='__main__':unittest.main()
