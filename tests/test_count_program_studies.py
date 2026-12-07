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
from scipy import sparse
from emfm.evaluation.count_supported_programs.study import run_count_program_study
from emfm.evaluation.count_supported_programs.native import run_native_count_programs
from emfm.evaluation.count_supported_programs.inputs import biological_source_halves,native_source_counts,native_source_halves,source_reference
from emfm.evaluation.count_supported_programs.validation import validation_summary
from emfm.evaluation.coherent_reference_cone.inputs import complete_group_profiles
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from test_affine_cone_studies import native_tiny
from test_affine_reference_cone import example


def plan():
    p=json.loads(Path('configs/deconvolution-count-supported-programs-v1.json').read_text());p['program_groups']=1
    return p


def tiny_case():
    y,r=example();training=np.transpose(np.rint(r*10000).astype(int)*4,(2,0,1))
    counts=[training[:,:,k].T for k in range(2)];reference,_=source_reference(counts,[.5,.5])
    cells=[[sparse.csr_matrix(np.repeat((training[d,:,k]//4)[None,:],4,axis=0)) for k in range(2)] for d in range(2)]
    raw=fit_strict_free(TemplateGeneContext(y,reference,np.empty((4,0))))
    return {'dataset':'tiny','case_id':'case','donor':'held','condition':'c','types':['a','b'],
            'observed':y,'reference':reference,'training_counts':training,'source_cells':cells,
            'truth':np.array([.5,.5]),'genes':np.arange(4),'parent_free_fit':raw},raw


class CountProgramStudyTests(unittest.TestCase):
    def test_fractional_wide_range_reference_replays_vector_arithmetic_exactly(self):
        task,g,_,meta=native_tiny();genes=2048
        values=np.full((8,genes),.00001);values[:,0]=1e12
        task={**task,'counts':sparse.csr_matrix(values),'genes':np.arange(genes)}
        r,_,_,_,audit=complete_group_profiles(task,g,meta['pseudocount'])
        counts,_=native_source_counts(task,audit)
        rebuilt,_=source_reference(counts,[.25,.25],group_names=audit['actual_groups_by_type'])
        np.testing.assert_array_equal(rebuilt,r)

    def test_actual_ragged_counts_exclude_padding_and_query_libraries(self):
        task,g,_,meta=native_tiny();task={**task,'reference':np.array([0,1,2])}
        r,_,_,_,audit=complete_group_profiles(task,g,meta['pseudocount'])
        counts,units=native_source_counts(task,audit)
        self.assertEqual([x.shape[1] for x in counts],[2,1])
        rebuilt,_=source_reference(counts,[.25,.5],group_names=audit['actual_groups_by_type'])
        np.testing.assert_allclose(rebuilt,r,atol=1e-15)
        halves,split=native_source_halves(task,units,identity='tiny',seed=4)
        self.assertIsNone(halves);self.assertFalse(split['eligible'])
        broken={**audit,'source_libraries':[dict(x) for x in audit['source_libraries']]}
        broken['source_libraries'][0]['source_ids']=['q0']
        with self.assertRaises(ValueError):native_source_counts(task,broken)

    def test_disjoint_cells_replay_original_and_do_not_depend_on_query(self):
        case,_=tiny_case();halves,audit=biological_source_halves(case,seed=43)
        self.assertTrue(audit['disjoint_full_coverage']);self.assertFalse(audit['query_cells_used'])
        for k in range(2):np.testing.assert_array_equal(halves['A'][k]+halves['B'][k],case['training_counts'][:,:,k].T)
        changed={**case,'truth':np.array([.9,.1]),'observed':case['observed']*5}
        again,_=biological_source_halves(changed,seed=43)
        for side in ('A','B'):
            for a,b in zip(halves[side],again[side]):np.testing.assert_array_equal(a,b)

    def test_native_real_library_split_coverage(self):
        task,g,_,meta=native_tiny();order=np.r_[np.repeat(np.arange(4),2),np.arange(4,8)]
        doubled={**task,'counts':task['counts'][order],'pure':task['pure'][order],
                 'ids':np.array(['lib'+str(i) for i in range(12)]),'groups':task['groups'][order],
                 'labels':task['labels'][order],'reference':np.arange(8),'calibration':np.array([8,9]),'evaluation':np.array([10,11])}
        group=g[order];_,_,_,_,audit=complete_group_profiles(doubled,group,meta['pseudocount'])
        raw,units=native_source_counts(doubled,audit);halves,split=native_source_halves(doubled,units,identity='libs',seed=9)
        self.assertTrue(split['eligible'])
        for k in range(2):np.testing.assert_array_equal(halves['A'][k]+halves['B'][k],raw[k])
        for r in split['splits']:
            a,b=[set(r['library_ids'][s]) for s in ('A','B')]
            self.assertFalse(a&b);self.assertEqual(len(a|b),2)

    def test_original_native_calibration_and_failed_denominators(self):
        task,g,_,meta=native_tiny();p=plan()
        for dataset in ('cellbench','gse220605'):
            p['native_datasets'][dataset]={'folds':1,'original_pooled_RMSE':0.}
            with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
                result=run_native_count_programs([task],dataset,meta,p,folder,reference_groups={'tiny':g})
                self.assertTrue(result['pooled_baseline_replay_passed'])
                self.assertTrue(all(m['certified_folds']==1 for m in result['metrics']))
                self.assertEqual(result['source_validation']['units_with_independent_validation'],0)
                cal=json.loads((Path(folder)/'calibrations.json').read_text())
                self.assertTrue(all(r['calibration_ids']==['c0','c1'] for r in cal))
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()),patch('emfm.evaluation.count_supported_programs.native.fit_program_case',return_value={'converged':False,'status':'injected'}):
            result=run_native_count_programs([task],'cellbench',meta,p,folder,reference_groups={'tiny':g})
            self.assertEqual(result['fit_attempts']['shared_count4'],4)
            self.assertTrue(all(m['RMSE_all_folds'] is None for m in result['metrics'] if m['method'].startswith('shared_')))

    def test_biological_all_cases_original_reference_and_truth_invariance(self):
        case,raw=tiny_case();p=plan();p.update(expected_pools=1,datasets={'tiny':{'expected_pools':1,'expected_donors':1}})
        p['biological_reference_pseudocount']['tiny']=.5
        parents=[{('tiny','case',m):{'fit':raw,'attempt_wall_seconds':1.} for m in p[key]} for key in ('profile_controls','coherent_controls','program_controls')]
        predictions=[]
        for truth in (np.array([.5,.5]),np.array([.8,.2])):
            with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
                result=run_count_program_study([{**case,'truth':truth}],p,folder,parent_profile_fits=parents[0],parent_coherent_fits=parents[1],parent_program_fits=parents[2])
                self.assertTrue(result['all_original_references_and_controls_replayed']);self.assertEqual(result['new_fit_calls'],2)
                self.assertEqual(result['source_validation']['tiny']['metrics'][2]['qualified_directions'],2)
                rows=[json.loads(s) for s in (Path(folder)/'predictions.jsonl').read_text().splitlines()]
                predictions.append(next(r['prediction'] for r in rows if r['method']=='shared_count4'))
                with gzip.open(Path(folder)/'source-validation.jsonl.gz','rt') as stream:v=json.loads(stream.readline())
                self.assertFalse(v['validation']['query_truth_used']);self.assertIn('training_count_fit',v['validation']['directions'][0])
        np.testing.assert_array_equal(*predictions)

    def test_validation_keeps_failed_comparisons_and_no_new_donor_claim(self):
        records=[{'directions':[{'scores':{'count':{'eligible':True,'hard_partition_NLL_per_RNA':1.,'type_equal_hard_NLL':2.}}},{'eligible':False}]}]
        summary=validation_summary(records);metric=next(r for r in summary['metrics'] if r['partition']=='count')
        self.assertEqual(metric['directions'],2);self.assertEqual(metric['qualified_directions'],1)
        self.assertIsNone(metric['mean_hard_NLL_per_RNA']);self.assertFalse(summary['new_independent_biological_donor_claim'])

    def test_real_CLIs_require_Slurm_before_data_access(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        for script in ('run.py','run_native.py'):
            command=[sys.executable,'scripts/count_supported_programs/'+script,'--storage-root','missing','--run-id','tiny','--expected-source','x']
            if script=='run.py':
                for prefix in ('raw','baseline','kang','baron','pancreas','profile','coherent','program'):
                    command+=['--'+prefix+'-input','missing','--'+prefix+'-status','missing']
            else:command+=['--dataset','cellbench']
            run=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertNotEqual(run.returncode,0);self.assertIn('Slurm',run.stderr)


if __name__=='__main__':unittest.main()
