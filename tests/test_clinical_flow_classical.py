import importlib.util
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
from scipy import sparse

from emfm.data.download import sha256_file
from emfm.data.clinical_flow import prospective_donor_roles
from emfm.models.author_emixed import author_emixed_rna
from emfm.infrastructure.clinical_evidence import bundle_clinical_classical

ROOT=Path(__file__).resolve().parents[1]


class ClinicalClassicalTests(unittest.TestCase):
    def test_complete_six_donor_folds_all_label_budgets_and_checkpoints(self):
        spec=importlib.util.spec_from_file_location('tiny_clinical_classical',ROOT/'scripts/run_clinical_flow_classical.py')
        entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
        previous=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory);Path('logs').mkdir();parent=Path('inputs');parent.mkdir()
                protocol=json.loads((ROOT/'configs/clinical-flow-observables-v1.json').read_text())
                protocol['expected_counts']['paired_subjects']=12;protocol['targets']=['first','second']
                protocol['outer_split']['expected_query_subjects_per_fold']=2
                protocol['label_budget'].update(primary=10,secondary=[6,8])
                protocol['head'].update(ridge_alphas=[1e-4,.1],rbf_bandwidths=[1])
                Path('protocol.json').write_text(json.dumps(protocol))
                ids=np.asarray(['S'+str(i) for i in range(12)]);roles=prospective_donor_roles(dict(zip(ids,['person'+str(i) for i in range(12)])),protocol)
                rng=np.random.default_rng(71);q=rng.dirichlet(np.ones(6),12);phi=(np.eye(6)+.2)/2.2
                counts=np.rint(100000*q@phi.T).astype(int);targets=np.column_stack([.5+.2*q[:,0],.7-.1*q[:,1]])
                sparse.save_npz(parent/'rna-counts.npz',sparse.csr_matrix(counts))
                np.savez_compressed(parent/'axes.npz',sample_ids=ids,observed_flow=targets,target_names=np.asarray(protocol['targets']))
                np.savez_compressed(parent/'reference-model.npz',rna_common_columns=np.arange(6),reference_signature=phi)
                (parent/'donor-roles.json').write_text(json.dumps(roles))
                config={'commit':'a'*40,'job_id':'input','protocol_sha256':sha256_file('protocol.json')}
                (parent/'config.json').write_text(json.dumps(config))
                artifacts={f.name:{'size':f.stat().st_size,'sha256':sha256_file(f)} for f in parent.iterdir() if f.name!='config.json'}
                done={**config,'config_sha256':sha256_file(parent/'config.json'),'artifacts':artifacts,'count_cache_replay_verified':True,'model_prediction_fit_performed':False}
                (parent/'completed.json').write_text(json.dumps(done));Path('logs/job-input-status.json').write_text(json.dumps({'job_id':'input','source_commit':'a'*40,'exit_code':0}))
                plan=json.loads((ROOT/'configs/clinical-flow-classical-v1.json').read_text())
                plan.update(protocol='protocol.json',protocol_sha256=sha256_file('protocol.json'),input_directory='inputs',input_config_sha256=done['config_sha256'])
                Path('plan.json').write_text(json.dumps(plan));output=Path('external/result')
                def reserve(*args,**kwargs):
                    output.mkdir(parents=True);return output,{'reserve_bytes':8*1024**3}
                def native(*args,**kwargs):
                    self.assertEqual(kwargs['scratch_directory'],output)
                    return {'native_read_fractions':q,'paper_cell_size_corrected_fractions':q,'source':{'mock_R_boundary':True,'core_executed_without_edits':True}}
                argv=['clinical','--plan','plan.json','--storage-root',str(Path('external').resolve()),'--rscript','Rscript','--run-id','tiny']
                with patch.dict(os.environ,SLURM_JOB_ID='tiny',EMFM_JOB_SOURCE_COMMIT='b'*40),patch('sys.argv',argv), \
                     patch('emfm.infrastructure.persistent_workspace.persistent_task_output',side_effect=reserve), \
                     patch('emfm.models.author_emixed.author_emixed_rna',side_effect=native),patch('builtins.print'):
                    entry.main()
                actual=json.loads((output/'completed.json').read_text());rows=json.loads((output/'metrics.json').read_text())
                self.assertEqual(actual['metrics_rows'],90);self.assertEqual(actual['eligible_folds'],6)
                self.assertEqual(actual['label_budgets'],[6,8,10]);self.assertTrue(actual['all_numeric_heads_replayed'])
                self.assertTrue(all(r['checkpoint_replay_verified'] for r in rows))
                self.assertEqual(len(list(output.glob('*/*/predictions.npz'))),18)
                for name,a in actual['artifacts'].items():self.assertEqual(sha256_file(output/name),a['sha256'])
                Path('logs/job-tiny-status.json').write_text(json.dumps({'job_id':'tiny','source_commit':'b'*40,'exit_code':0}))
                receipt=Path('receipt.json');receipt.write_text(json.dumps({'job_id':'tiny','source_commit':'b'*40,'output':str(output)}))
                bundle=bundle_clinical_classical(receipt,Path('complete.zip'),persistent_reserve=0)
                with zipfile.ZipFile('complete.zip') as archive:
                    self.assertIn('inputs/rna-counts.npz',archive.namelist())
                    self.assertIn('producer/features.npz',archive.namelist())
                    self.assertIn('producer/donor-5/10/raw-expression-head.npz',archive.namelist())
                    self.assertEqual(bundle['records'],len(archive.namelist())-1)
                original_metrics=(output/'metrics.json').read_text();changed=json.loads(original_metrics)[:-1]
                (output/'metrics.json').write_text(json.dumps(changed))
                updated=json.loads((output/'completed.json').read_text())
                updated['artifacts']['metrics.json']={'size':(output/'metrics.json').stat().st_size,'sha256':sha256_file(output/'metrics.json')}
                (output/'completed.json').write_text(json.dumps(updated))
                with self.assertRaises(ValueError):bundle_clinical_classical(receipt,Path('incomplete.zip'),persistent_reserve=0)
                (output/'metrics.json').write_text(original_metrics);(output/'completed.json').write_text(json.dumps(actual))
                done['count_cache_replay_verified']=False;(parent/'completed.json').write_text(json.dumps(done))
                with patch.dict(os.environ,SLURM_JOB_ID='bad',EMFM_JOB_SOURCE_COMMIT='b'*40),patch('sys.argv',argv), \
                     patch('emfm.infrastructure.persistent_workspace.persistent_task_output') as reserve:
                    with self.assertRaises(ValueError):entry.main()
                    reserve.assert_not_called()
            finally:os.chdir(previous)

    def test_author_wrapper_uses_requested_reserved_scratch_and_removes_only_own_temp(self):
        q=np.asarray([[.2,.3,.5],[.1,.4,.5]]);phi=np.asarray([[.4,.1,.2],[.3,.6,.2],[.3,.3,.6]])
        with tempfile.TemporaryDirectory() as directory:
            scratch=Path(directory)
            def run(command,**kwargs):
                self.assertEqual(Path(command[3]).parent.parent,scratch)
                np.savetxt(command[7],q,delimiter='\t');return types.SimpleNamespace(returncode=0,stdout='tiny',stderr='')
            with patch('emfm.models.author_emixed.verified_emixed_core',return_value=(b'# opaque R fixture',{'mock':True})), \
                 patch('emfm.models.author_emixed.subprocess.run',side_effect=run):
                actual=author_emixed_rna(1000*q@phi.T,phi,'unused','Rscript',scratch_directory=scratch)
            np.testing.assert_array_equal(actual['native_read_fractions'],q)
            self.assertFalse(list(scratch.iterdir()))


if __name__=='__main__':unittest.main()
