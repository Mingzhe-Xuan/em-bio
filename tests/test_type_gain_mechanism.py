import contextlib
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from emfm.evaluation.type_gain_programs.mechanism import evaluate_source_unit,summarize_units,program_counts
from emfm.evaluation.type_gain_programs.replay import validated_parent
from emfm.evaluation.type_gain_programs.study import run_biological,run_native
from emfm.evaluation.count_supported_programs.study import run_count_program_study
from emfm.evaluation.count_supported_programs.native import run_native_count_programs
from test_type_gain_source import fixture
from test_count_program_studies import tiny_case,plan as old_plan
from test_affine_cone_studies import native_tiny


def source_plan():
    return {'seed':17,'type_gain_prior_strength':1.,'type_gain_fit':{
        'max_outer_iterations':100,'max_inner_iterations':1000,'gradient_tolerance':1e-7,'objective_tolerance':1e-11}}


class TypeGainMechanismTests(unittest.TestCase):
    def test_failed_original_partition_retained_and_no_validation_training(self):
        _,_,_,_,raw=fixture();p=source_plan();g=np.arange(3);halves={'A':raw,'B':raw}
        frozen={'directions':[{'direction':'A->B','training_count_fit':{'converged':False}},
            {'direction':'B->A','training_count_fit':{'converged':True},'training_partitions':{'count':g}}]}
        answer=evaluate_source_unit(raw,[list('abcde')]*3,g,halves,frozen,p,semantics='same_donor',seed=17)
        result=summarize_units([{'dataset':'tiny','result':answer}]);metric=next(m for m in result['datasets'][0]['metrics'] if m['method']=='type_gain')
        self.assertEqual(metric['directions'],2);self.assertEqual(metric['qualified_directions'],1)
        self.assertIsNone(metric['mean_program_NLL_per_RNA']);self.assertEqual(result['new_query_fits'],0)
        self.assertFalse(result['independent_new_biological_population_confirmation'])
        before=answer['directions'][1]['training']['fits']['type_gain']['gains']
        again=evaluate_source_unit(raw,[list('abcde')]*3,g,{'A':[x*3 for x in raw],'B':raw},frozen,p,semantics='same_donor',seed=17)
        np.testing.assert_array_equal(before,again['directions'][1]['training']['fits']['type_gain']['gains'])
        np.testing.assert_array_equal(program_counts(raw,g)[0],raw[0])
        with self.assertRaises(ValueError):program_counts(raw,np.array([0,0,2]))

    def test_complete_original_biological_fixture_replays_frozen_partitions(self):
        case,raw=tiny_case();case={**case,'training_audit':{'training_donors':['train_a','train_b']}}
        old=old_plan();old.update(expected_pools=1,datasets={'tiny':{'expected_pools':1,'expected_donors':1}})
        old['biological_reference_pseudocount']['tiny']=.5
        parents=[{('tiny','case',m):{'fit':raw,'attempt_wall_seconds':1.} for m in old[key]} for key in ('profile_controls','coherent_controls','program_controls')]
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            root=Path(folder);parent=root/'old';parent.mkdir();(root/'old-protocol.json').write_text(json.dumps(old))
            run_count_program_study([case],old,parent,parent_profile_fits=parents[0],parent_coherent_fits=parents[1],parent_program_fits=parents[2])
            p={**source_plan(),'original_count_protocol':str(root/'old-protocol.json')}
            summaries=[]
            for i,changed in enumerate([case,{**case,'observed':case['observed']*9,'truth':np.array([.9,.1])}]):
                output=root/str(i);output.mkdir();r=run_biological([changed],parent,p,output);summaries.append(r['datasets'])
                self.assertTrue(r['original_partitions_replayed']);self.assertEqual(r['datasets'][0]['source_units'],1)
                self.assertEqual(r['datasets'][0]['metrics'][0]['qualified_directions'],2)
            self.assertEqual(summaries[0],summaries[1])

    def test_original_native_geometry_availability_and_all_folds_required(self):
        task,g,_,metadata=native_tiny();old=old_plan();old['native_datasets']['cellbench']={'folds':1,'original_pooled_RMSE':0.}
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            root=Path(folder);parent=root/'old';parent.mkdir();output=root/'new';output.mkdir()
            run_native_count_programs([task],'cellbench',metadata,old,parent,reference_groups={'tiny':g})
            (root/'old-protocol.json').write_text(json.dumps(old))
            p={**source_plan(),'original_count_protocol':str(root/'old-protocol.json'),'original_native_folds':{'cellbench':1}}
            r=run_native([task],'cellbench',metadata,parent,p,output,reference_groups={'tiny':g})
            self.assertEqual(r['original_folds'],1);self.assertEqual(r['datasets'][0]['units_with_validation'],0)
            self.assertIsNone(r['datasets'][0]['metrics'][0]['mean_program_NLL_per_RNA'])
            with self.assertRaises(ValueError):run_native([task,task],'cellbench',metadata,parent,p,output,reference_groups={'tiny':g})

    def test_parent_integrity_requires_every_exact_artifact(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);parent=root/'runs'/'test'/'case';parent.mkdir(parents=True)
            protocol=root/'protocol.json';protocol.write_text('{}');artifact=parent/'data.json';artifact.write_text('{"x":1}')
            digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            done={'complete':True,'job_id':'1','source_commit':'abc','protocol_sha256':digest(protocol),
                'artifacts':{'data.json':{'size':artifact.stat().st_size,'sha256':digest(artifact)}}}
            (parent/'completed.json').write_text(json.dumps(done));status=root/'status.json';status.write_text(json.dumps({'exit_code':0,'job_id':'1','source_commit':'abc'}))
            pin={'category':'test','manifest_sha256':digest(parent/'completed.json'),'status_sha256':digest(status),'source_commit':'abc','protocol':str(protocol)}
            self.assertTrue(validated_parent(parent,status,pin,root)['complete'])
            artifact.write_text('{"x":2}')
            with self.assertRaises(ValueError):validated_parent(parent,status,pin,root)

    def test_actual_CLIs_require_Slurm_before_reading_any_parent(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        for script in ('run.py','run_native.py'):
            command=[sys.executable,'scripts/type_gain_programs/'+script,'--storage-root','missing','--run-id','tiny','--expected-source','x']
            names=['raw','baseline','kang','baron','pancreas','profile','coherent','program','count'] if script=='run.py' else ['count']
            for name in names:command+=['--'+name+'-input','missing','--'+name+'-status','missing']
            if script=='run_native.py':command+=['--dataset','cellbench']
            r=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertNotEqual(r.returncode,0);self.assertIn('requires Slurm',r.stderr)


if __name__=='__main__':unittest.main()
