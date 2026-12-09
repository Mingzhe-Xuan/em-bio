import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch
import numpy as np
import torch
from emfm.evaluation.efficiency.original316 import (
    MODEL,METHOD,PROFILE,VIEWS,worker_options,owned_directory,validate_producer,validate_timing_declaration)
from emfm.evaluation.efficiency.diagnostics import check_runtime_modes


def producer_fixture():
    extension=json.loads(Path('configs/deconvolution-efficiency-original316-v1.json').read_text())
    native=json.loads(Path(extension['native_plan']).read_text());prepared=native['input_parent'];fixed=extension['producer']
    spec=dict(source=fixed['source'],directory='/owned/'+fixed['run_id'],status='/owned/job-'+fixed['job_id']+'-status.json')
    directory='/owned/models/geneformer-v2-316m-external-v1'
    done=dict(job_id=fixed['job_id'],source_commit=fixed['source'],model=MODEL,extra_model_profile=PROFILE,
        protocol_sha256=extension['native_plan_sha256'],original_cases=20,evaluation_truth_loaded=False,
        real_mixture_training_labels=0,native_loader_replay_verified=True,checkpoint_replay_verified=True,
        input_source=prepared['source'],input_manifest_sha256=prepared['manifest_sha256'],
        model_directory=directory,state_panel_policy='publisher-default')
    index=[dict(dataset=d,fold=str(i),directory=d+'_'+str(i)) for d,n in [('kang',16),('baron',4)] for i in range(n)]
    encoded=[dict(**r,checkpoint_replay_verified=True,native_views=sorted(VIEWS)) for r in index]
    return extension,spec,done,encoded,index,prepared,directory


class Original316EfficiencyTests(unittest.TestCase):
    def test_default_models_keep_no_extension_options(self):
        for model,adaptation in [('state100m','frozen'),('state600m','lora'),('geneformer-v1','pseudo'),('geneformer-cancer104m','frozen')]:
            self.assertEqual(worker_options(model,adaptation),{})
        with self.assertRaisesRegex(ValueError,'explicit'):worker_options(MODEL,'frozen')
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary)/'models/geneformer-v2-316m-external-v1';directory.mkdir(parents=True)
            self.assertEqual(owned_directory(directory,Path(temporary)),str(directory))
            self.assertEqual(worker_options(MODEL,'frozen',PROFILE,directory),dict(extra_model_profile=PROFILE,model_directory=directory))
            for model,adaptation in [(MODEL,'pseudo'),(MODEL,'lora'),('geneformer-v1','frozen'),('state600m','frozen')]:
                with self.assertRaises(ValueError):worker_options(model,adaptation,PROFILE,directory)
            with self.assertRaises(ValueError):owned_directory(directory,Path(temporary)/'other')
            with self.assertRaises(ValueError):worker_options('geneformer-v1','frozen',None,directory)

    def test_original_full20_producer_and_all_views_required(self):
        validate_producer(*producer_fixture())
        for key,value in [('job_id','wrong'),('source_commit','wrong'),('model','wrong'),('extra_model_profile',None),
                          ('protocol_sha256','wrong'),('original_cases',19),('evaluation_truth_loaded',True),
                          ('real_mixture_training_labels',1),('native_loader_replay_verified',False),
                          ('checkpoint_replay_verified',False),('input_source','wrong'),('input_manifest_sha256','wrong'),
                          ('model_directory','wrong'),('state_panel_policy','measured-panel-v1')]:
            args=list(producer_fixture());args[2][key]=value
            with self.assertRaises(ValueError):validate_producer(*args)
        for change in ['missing','duplicate','view','duplicate-view']:
            args=list(producer_fixture())
            if change=='missing':args[3].pop()
            elif change=='duplicate':args[3][-1]=copy.deepcopy(args[3][0])
            elif change=='view':args[3][0]['native_views'].pop()
            else:args[3][0]['native_views'].append(args[3][0]['native_views'][0])
            with self.assertRaisesRegex(ValueError,'original20'):validate_producer(*args)

    def test_diagnostic_must_match_exact_extension_directory_and_protocol(self):
        config=dict(native_extension_profile=PROFILE,native_extension_protocol_sha256='a'*64,native_extension_model_directory='/owned/model')
        layout=dict(original316_model_directory='/owned/model')
        check_runtime_modes([METHOD],config,layout,False,False,PROFILE,'a'*64)
        for key in ['native_extension_profile','native_extension_protocol_sha256','native_extension_model_directory']:
            altered=copy.deepcopy(config);altered[key]='wrong'
            with self.assertRaisesRegex(ValueError,'prior diagnostic'):check_runtime_modes([METHOD],altered,layout,False,False,PROFILE,'a'*64)
        with self.assertRaises(ValueError):check_runtime_modes([METHOD],config,layout,False)

    def test_report_extension_cannot_hide_missing_flag_or_mix_methods(self):
        config=dict(native_extension_profile=PROFILE,native_extension_protocol_sha256='a'*64,native_extension_model_directory='/owned/model')
        validate_timing_declaration([METHOD],config);validate_timing_declaration(['shared_count4'],{})
        for methods,cfg in [([METHOD],{}),(['shared_count4',METHOD],config),(['shared_count4'],config)]:
            with self.assertRaises(ValueError):validate_timing_declaration(methods,cfg)

    def test_complete_report_requires_exact_native316_model_and_view_declaration(self):
        from test_efficiency_reporting import fixture
        from emfm.evaluation.efficiency.reporting import validate_design
        cfg,all_rows,all_schedule,settings=fixture();rows=copy.deepcopy(all_rows[6:]);schedule=copy.deepcopy(all_schedule[6:])
        cfg['methods']=[METHOD];cfg['complete_prior_diagnostic_proof']['method_query_pairs']=1
        cfg.update(native_extension_profile=PROFILE,native_extension_protocol_sha256='a'*64,native_extension_model_directory='/owned/model')
        for i,(r,s) in enumerate(zip(rows,schedule)):
            r['method']=s['method']=r['report']['method']=METHOD;r['trial']='trial-'+str(i).zfill(4)
            r['report'].update(native_extension_profile=PROFILE,native_extension_model_directory='/owned/model',
                               native_model_loading={'variant':'Geneformer-V2-316M'},all_fixed_views_retained=sorted(VIEWS))
        validate_design(cfg,rows,schedule,settings)
        rows[0]['report']['native_model_loading']['variant']='Geneformer-V2-104M_CLcancer'
        with self.assertRaisesRegex(ValueError,'Original316 native model'):validate_design(cfg,rows,schedule,settings)

    def test_real_worker_recomputes_queries_and_preserves_default_encoder_kwargs(self):
        from test_biological_native_frozen import task as tiny_task
        from emfm.evaluation.efficiency.native import run_native
        from emfm.evaluation.efficiency.telemetry import StageRecorder
        task,counts=tiny_task();code=Path(__file__).resolve().parents[1]
        for model in ['geneformer-v1',MODEL]:
            with tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);output=root/'output';output.mkdir();directory=root/'models/geneformer-v2-316m-external-v1';directory.mkdir(parents=True)
                names=['mean-last','mean-penultimate']+(['cls-last','cls-penultimate'] if model==MODEL else [])
                width=1152 if model==MODEL else 256
                def encode(x,genes,ids):
                    views={name:np.ones((len(ids),width),dtype=np.float32) for name in names}
                    views['concatenated-native-views']=np.concatenate([views[k] for k in sorted(views)],axis=1)
                    return views,{},{}
                views=encode(counts,task['gene_ids'],task['sample_ids'])[0]
                predictions={name:np.array([[.4,.6]]) for name in [*views,'native-inner-selected']}
                selections={name:{'selected':{'kernel':'linear'}} for name in views}
                selections['native-inner-selected']={'selected_feature_space':names[0]}
                encoder=Mock();encoder.encode.side_effect=encode;encoder.loading={'variant':'Geneformer-V2-316M' if model==MODEL else 'Geneformer-V1-10M'}
                cuda=Mock();cuda.is_available.return_value=True;cuda.max_memory_allocated.return_value=128;cuda.max_memory_reserved.return_value=256
                cuda.get_device_name.return_value='tiny';cuda.get_device_capability.return_value=(12,0);cuda.get_rng_state_all.return_value=[]
                cuda._is_in_bad_fork.return_value=False
                kwargs=dict(native_extension_profile=PROFILE,native_extension_model_directory=directory) if model==MODEL else {}
                with patch.object(torch,'cuda',cuda),patch('emfm.evaluation.efficiency.native.load_task',return_value=(counts,task)),\
                     patch('emfm.evaluation.efficiency.native.StageRecorder',side_effect=lambda **kw:StageRecorder(**kw,sampler_factory=None)),\
                     patch('emfm.models.biological_fm.encoding.BiologicalNativeEncoder',return_value=encoder) as factory,\
                     patch('emfm.models.biological_fm.readouts.fit_frozen',return_value=(predictions,{},selections,{})) as fit,\
                     patch('emfm.evaluation.efficiency.native.ridge_predictions',return_value=predictions):
                    report=run_native(root,{'directory':'tiny','dataset':'kang','fold':'tiny'},model,'frozen',0,code,mode='warm',output=output,**kwargs)
                self.assertEqual(encoder.encode.call_count,7);self.assertEqual(len(report['calls']),7)
                self.assertEqual(fit.call_args.args[-2:],([.01,.1,1,10,100,1000],[.3,1,3]))
                self.assertFalse(report['query_truth_loaded'])
                if model==MODEL:
                    self.assertEqual(factory.call_args.kwargs['extra_model_profile'],PROFILE)
                    self.assertEqual(factory.call_args.kwargs['model_directory'],directory)
                    self.assertEqual(report['native_extension_profile'],PROFILE)
                else:
                    self.assertNotIn('extra_model_profile',factory.call_args.kwargs)
                    self.assertNotIn('native_extension_profile',report)

    def test_cli_extension_still_refuses_without_slurm(self):
        env={**os.environ,'PYTHONPATH':'src','PYTHONIOENCODING':'utf-8'};env.pop('SLURM_JOB_ID',None)
        command=[sys.executable,'scripts/efficiency/run.py','--layout','missing','--layout-sha256','0'*64,
                 '--storage-root','missing','--run-id','tiny','--expected-source','a'*40,'--native-extension-profile',PROFILE]
        result=subprocess.run(command,env=env,capture_output=True,encoding='utf-8',timeout=20)
        self.assertNotEqual(result.returncode,0);self.assertIn('Slurm and exact source',result.stderr);self.assertNotIn('FileNotFoundError',result.stderr)


if __name__=='__main__':unittest.main()
