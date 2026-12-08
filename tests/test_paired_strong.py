import copy,json,os,subprocess,sys,unittest
from pathlib import Path
from emfm.evaluation.paired_analysis.strong import validate_comparator


class StrongPairedTests(unittest.TestCase):
    def setUp(self):self.plan=json.loads(Path('configs/deconvolution-paired-strong-neighbors-v1.json').read_text())

    def record(self,method):
        spec=self.plan['parents'][method]
        record={k:spec[k] for k in ['method','job_id','protocol_sha256']}
        record.update(source_commit=spec['source'],input_source=self.plan['parents']['input-bundle']['source'],input_manifest_sha256=self.plan['parents']['input-bundle']['manifest_sha256'])
        if method=='blade-source-panel-rna':
            record.pop('input_source');record.pop('protocol_sha256')
            for k in ['parent_manifest_sha256','audit_manifest_sha256']:record[k]=spec[k]
        return record

    def test_every_actual_frozen_method_and_full_original_axes(self):
        self.assertEqual(self.plan['expected_folds'],{'kang':16,'baron':4,'cellbench':8,'gse220605':6})
        self.assertEqual(len(self.plan['comparators']),4);self.assertEqual(self.plan['sensitivity_repeats'],2000)
        for method in self.plan['comparators']:validate_comparator(method,self.plan['parents'][method],self.record(method),self.plan['parents']['input-bundle'])

    def test_altered_input_source_protocol_or_job_rejected(self):
        method='blend-default-full-rna';spec=self.plan['parents'][method]
        for key in ['input_manifest_sha256','input_source','protocol_sha256','job_id','source_commit','method']:
            r=self.record(method);r[key]='wrong'
            with self.assertRaises(ValueError):validate_comparator(method,spec,r,self.plan['parents']['input-bundle'])

    def test_blade_requires_both_exact_parent_hashes_not_fabricated_protocol(self):
        method='blade-source-panel-rna';spec=self.plan['parents'][method]
        for key in ['parent_manifest_sha256','audit_manifest_sha256']:
            r=self.record(method);r[key]='wrong'
            with self.assertRaisesRegex(ValueError,'both exact'):validate_comparator(method,spec,r,self.plan['parents']['input-bundle'])
        s=copy.deepcopy(spec);s['protocol_sha256']='fabricated'
        with self.assertRaises(ValueError):validate_comparator(method,s,self.record(method),self.plan['parents']['input-bundle'])

    def test_all_failed_tasks_are_frozen_null_replays(self):
        for method in ['blade-source-panel-rna','mead-native-weighted']:
            self.assertIsNone(self.plan['replay_RMSE'][method]['cellbench']);self.assertIsNone(self.plan['replay_RMSE'][method]['gse220605'])

    def test_cli_needs_real_slurm_before_reading_paths(self):
        env={**os.environ,'PYTHONPATH':'src'};env.pop('SLURM_JOB_ID',None)
        r=subprocess.run([sys.executable,'scripts/paired_analysis/strong.py','--layout','x','--layout-sha256','0'*64,
            '--storage-root','x','--run-id','x','--expected-source','a'*40],env=env,capture_output=True,encoding='utf-8',timeout=20)
        self.assertNotEqual(r.returncode,0);self.assertIn('Slurm and exact source',r.stderr)


if __name__=='__main__':unittest.main()
