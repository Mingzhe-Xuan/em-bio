import contextlib
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from emfm.evaluation.programwise_rna import run_programwise_study
from emfm.evaluation.programwise_rna.native import run_native_programwise
from emfm.evaluation.programwise_rna.fitting import prepare_programs
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from test_affine_cone_studies import native_tiny
from test_affine_reference_cone import example


def plan():
    p=json.loads(Path('configs/deconvolution-programwise-rna-v1.json').read_text());p['program_groups']=1
    return p


class ProgramwiseStudyTests(unittest.TestCase):
    def test_original_native_roles_complete_metrics_and_reconstructed_probabilities(self):
        task,g,_,meta=native_tiny();p=plan()
        for dataset in ['cellbench','gse220605']:
            p['native_datasets'][dataset]={'folds':1,'original_pooled_RMSE':0.}
            with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
                result=run_native_programwise([task],dataset,meta,p,folder,reference_groups={'tiny':g})
                self.assertTrue(result['pooled_baseline_replay_passed']);self.assertEqual(result['unique_count_cases'],4)
                self.assertTrue(all(v==4 for v in result['fit_attempts'].values()))
                self.assertTrue(all(m['certified_folds']==1 for m in result['metrics']),result['metrics'])
                cal=json.loads((Path(folder)/'calibrations.json').read_text());self.assertTrue(all(r['calibration_ids']==['c0','c1'] for r in cal))
                with gzip.open(Path(folder)/'fit-traces.jsonl.gz','rt') as f:records=[json.loads(line) for line in f]
                with np.load(Path(folder)/'program-references.npz') as z:r=z['geometry0_reference'];groups=z['geometry0_type']
                for row in records:
                    if row['method']!='rna_type4':continue
                    fit=row['fit'];self.assertNotIn('probability',fit);weights=np.zeros(2);prob=np.zeros(4)
                    for block,w in zip(fit['blocks'],fit['conditional_component_weights']):
                        mask=groups==block['group'];conditional=r[mask].reshape(mask.sum(),-1);conditional/=conditional.sum(axis=0)
                        prob[mask]=block['observed_fraction']*(conditional@np.asarray(w));weights+=block['observed_fraction']*np.asarray(w).reshape(2,2).sum(axis=1)
                    np.testing.assert_allclose(weights,fit['weights'],atol=1e-14);self.assertAlmostEqual(prob.sum(),1.,places=14)
                self.assertEqual(len(records),4*len(p['native_methods']))

    def test_failed_program_models_keep_whole_fold_unavailable(self):
        task,g,_,meta=native_tiny();p=plan();p['native_datasets']['cellbench']={'folds':1,'original_pooled_RMSE':0.}
        with tempfile.TemporaryDirectory() as folder,patch('emfm.evaluation.programwise_rna.native.fit_program_case',return_value={'converged':False,'status':'injected_unidentified'}),contextlib.redirect_stdout(io.StringIO()):
            result=run_native_programwise([task],'cellbench',meta,p,folder,reference_groups={'tiny':g})
            self.assertTrue(all(r['RMSE_all_folds'] is None for r in result['metrics'] if r['method'] not in ['pooled_squarem','template_strict']))
            self.assertEqual(result['fit_attempts']['rna_type4'],4)

    def test_unaligned_common_groups_fail_only_that_control_full_type_preserves_real_sources(self):
        task,g,_,meta=native_tiny();task={**task,'reference':np.array([0,1,2])}
        from emfm.evaluation.coherent_reference_cone.inputs import complete_group_profiles
        r,_,_,common,audit=complete_group_profiles(task,g,.5)
        parts,records=prepare_programs(r,plan(),'ragged',common_reference=common,actual_template_counts=[len(v) for v in audit['actual_groups_by_type']])
        self.assertNotIn('common',parts);self.assertFalse(records['common']['eligible']);self.assertIn('type',parts)
        self.assertEqual(len(parts['type']),r.shape[0])

    def test_biological_control_replay_all_cases_and_truth_perturbation_invariance(self):
        y,r=example();p=plan();raw=fit_strict_free(TemplateGeneContext(y,r,np.empty((4,0))))
        profiles={('tiny','case',m):{'fit':raw,'attempt_wall_seconds':1.} for m in p['profile_controls']}
        coherent={('tiny','case',m):{'fit':raw,'attempt_wall_seconds':1.} for m in p['coherent_controls']}
        p.update(expected_pools=1,datasets={'tiny':{'expected_pools':1,'expected_donors':1}});p['new_methods']=p['new_methods'][:4];p['methods']=p['controls']+p['new_methods']
        case={'dataset':'tiny','case_id':'case','donor':'d','condition':'c','types':['a','b'],'reference':r,'observed':y,'genes':np.arange(4),'parent_free_fit':raw};pred=[]
        for truth in [np.array([.5,.5]),np.array([.1,.9])]:
            with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
                result=run_programwise_study([{**case,'truth':truth}],p,folder,parent_profile_fits=profiles,parent_coherent_fits=coherent)
                self.assertTrue(result['all_original_control_replays']);self.assertEqual(result['new_fit_calls'],4)
                rows=[json.loads(v) for v in (Path(folder)/'predictions.jsonl').read_text().splitlines()];self.assertEqual(len(rows),len(p['methods']))
                pred.append(next(v['prediction'] for v in rows if v['method']=='rna_type4'))
        np.testing.assert_array_equal(*pred)

    def test_both_real_CLIs_require_Slurm_before_any_data_access(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        for script in ['run.py','run_native.py']:
            args=[sys.executable,'scripts/programwise_rna/'+script,'--storage-root','missing','--run-id','tiny','--expected-source','x']
            if script=='run.py':
                for prefix in ['raw','baseline','kang','baron','pancreas','profile','coherent']:args+=['--'+prefix+'-input','missing','--'+prefix+'-status','missing']
            else:args+=['--dataset','cellbench']
            result=subprocess.run(args,env=env,capture_output=True,text=True);self.assertNotEqual(result.returncode,0);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
