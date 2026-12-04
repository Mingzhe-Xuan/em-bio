from contextlib import redirect_stdout
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from emfm.data.cross_platform import common_platform_data
from emfm.data.download import sha256_file
from test_platform_shift import fixture


REPOSITORY=Path(__file__).resolve().parents[1]


class PlatformShiftEntryTests(unittest.TestCase):
    def run_fixture(self,family,fault=None,volatile=False):
        spec=importlib.util.spec_from_file_location('tiny_platform_controller',REPOSITORY/'scripts/run_platform_shift.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        data,original,matching=fixture();plan=json.loads((REPOSITORY/'configs/cellbench-platform-shift-v1.json').read_text())
        plan.update(matching);plan['alphas']=[.1];plan['rbf_bandwidths']=[1.]
        plan['classical']['max_iter']=80;plan['classical']['tolerance']=1e-6
        with tempfile.TemporaryDirectory() as temporary:
            previous=Path.cwd()
            try:
                os.chdir(temporary);Path('configs').mkdir();counts=Path(plan['counts_protocol'])
                counts.write_text(json.dumps(original));plan['counts_protocol_sha256']=sha256_file(counts)
                audit=Path('audit');audit.mkdir();Path('logs').mkdir()
                cfg={'commit':'a'*40,'job_id':'audit','protocol_sha256':sha256_file(counts),'source_config_sha256':'tiny-source'}
                (audit/'config.json').write_text(json.dumps(cfg));(audit/'audit.json').write_text('{}')
                done={**cfg,'config_sha256':sha256_file(audit/'config.json'),
                    'artifacts':{'audit.json':{'size':2,'sha256':sha256_file(audit/'audit.json')}}}
                (audit/'completed.json').write_text(json.dumps(done))
                Path('logs/job-audit-status.json').write_text(json.dumps({'exit_code':1 if fault=='audit' else 0,
                    'source_commit':cfg['commit'],'job_id':'audit'}))
                plan['design_audit']={'directory':'audit','config_sha256':done['config_sha256'],
                    'report_sha256':sha256_file(audit/'audit.json')}
                if fault=='protocol':plan['counts_protocol_sha256']='0'*64
                if family.startswith('geneformer'):
                    asset=Path(plan['families'][family]['asset_manifest']);asset.write_text('{}')
                if family.startswith('state-'):
                    plan['families'][family].update(cell_width=3,dataset_width=2)
                protocol=Path('configs/transfer.json');protocol.write_text(json.dumps(plan))
                arrays=common_platform_data(data,original);n=len(arrays['sample_ids']);rng=np.random.default_rng(9)
                features={'mean-last':rng.normal(size=(n,5)),'mean-penultimate':rng.normal(size=(n,5))}
                axes={'sample_ids':arrays['sample_ids'],'kinds':np.array(['measured']*n)}
                encoding={'dataset':'cellbench','model_version':'V1','source':{'protocol_sha256':sha256_file(counts),
                    'source_config_sha256':'tiny-source'},'asset_manifest_sha256':sha256_file(asset) if family.startswith('geneformer') else None}
                if fault=='family':encoding['asset_manifest_sha256']='wrong'
                args=['transfer','--protocol',str(protocol),'--family',family,'--run-id','tiny']
                from emfm.infrastructure.audit_workspace import shared_task_output
                ram=Path('ram');ram.mkdir()
                def reserve(repo,run_id,category,**kwargs):
                    return shared_task_output(repo,run_id,category,**kwargs,shm_root=ram,owner_id=ram.stat().st_uid)
                if volatile:args.append('--shared-memory-output')
                with patch.dict(os.environ,{'SLURM_JOB_ID':'tiny','EMFM_JOB_SOURCE_COMMIT':'b'*40}),\
                     patch('sys.argv',args),redirect_stdout(io.StringIO()),\
                     patch('emfm.data.cellbench_task.load_cellbench_cache',return_value=(data,
                        {'author_git_commit':original['source_design']['author_commit']},{'config_sha256':'tiny-source'})),\
                     patch('emfm.data.geneformer_embeddings.load_embedding_cache',return_value=(features,axes,encoding,
                        {'config_sha256':plan['families'].get(family,{}).get('config_sha256','tiny-representation')})),\
                     patch('emfm.data.cellbench_embedding.load_representation_cache',return_value=(
                        {'embeddings':features['mean-last']},None,{},
                        {'config_sha256':plan['families'].get(family,{}).get('config_sha256','tiny-representation')})),\
                     patch('emfm.infrastructure.audit_workspace.shared_task_output',side_effect=reserve),\
                     patch('shutil.disk_usage',return_value=shutil._ntuple_diskusage(2**40,0,0 if fault=='space' else 2**40)):
                    if fault:
                        with self.assertRaises((ValueError,RuntimeError)):module.main()
                        self.assertFalse(Path('runs/platform-shift/tiny').exists());return
                    module.main()
                output=ram/f'em-bio-{ram.stat().st_uid}-platform-shift/tiny' if volatile else Path('runs/platform-shift/tiny')
                done=json.loads((output/'completed.json').read_text())
                self.assertEqual(done['ephemeral_output'],volatile)
                self.assertEqual(done['output_directory'],str(output.resolve()))
                self.assertEqual(done['trained_cases'],80);self.assertEqual(done['target_folds'],160)
                self.assertEqual(done['unique_count_reference_fits'],40 if family=='classical' else 0)
                metrics=[json.loads(s) for s in (output/'metrics.jsonl').read_text().splitlines()]
                expected_models=6 if family=='classical' else 4
                self.assertEqual(len(metrics),160*expected_models)
                self.assertEqual(len({(r['case'],r['query_platform']) for r in metrics}),160)
                self.assertTrue(all(np.isfinite(r['nominal_fraction_macro_mse']) for r in metrics))
                if family!='classical':self.assertTrue(all(r['checkpoint_replay_verified'] for r in metrics))
                self.assertEqual(len(list(output.glob('seed*/predictions.npz'))),80)
                for path in output.glob('seed*/*_model.npz'):
                    with np.load(path,allow_pickle=False) as model:self.assertNotIn('training_features_standardized',model.files)
                for name,record in done['artifacts'].items():
                    path=output/name;self.assertEqual(path.stat().st_size,record['size'])
                    self.assertEqual(sha256_file(path),record['sha256'])
            finally:os.chdir(previous)

    def test_all_classical_cases_deduplicate_counts_and_replay_compact_heads(self):self.run_fixture('classical')

    def test_all_native_cases_keep_fixed_views_and_inner_selection(self):self.run_fixture('geneformer-v1',volatile=True)

    def test_all_state_cases_keep_cell_full_dataset_views_and_inner_selection(self):self.run_fixture('state-se600m')

    def test_protocol_audit_family_and_space_fail_before_output(self):
        for fault in ('protocol','audit','family','space'):self.run_fixture('geneformer-v1',fault)


if __name__=='__main__':unittest.main()
