import os,subprocess,sys,unittest


class LoRAProbeTests(unittest.TestCase):
    def test_no_original_fit_or_torch_import_before_slurm_and_source_guard(self):
        command=[sys.executable,'scripts/efficiency/lora_probe.py','--layout','unused','--layout-sha256','a'*64,
            '--storage-root','unused','--expected-source','b'*40,'--run-id','unused','--model','state100m']
        for slurm,source in [(None,None),('1','wrong')]:
            env={**os.environ,'PYTHONPATH':'src'};env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
            if slurm:env['SLURM_JOB_ID']=slurm;env['EMFM_JOB_SOURCE_COMMIT']=source
            result=subprocess.run(command,env=env,capture_output=True,encoding='utf-8',timeout=20)
            self.assertNotEqual(result.returncode,0);self.assertIn('requires Slurm and exact submitted source',result.stderr)
            self.assertNotIn('FileNotFoundError',result.stderr)
