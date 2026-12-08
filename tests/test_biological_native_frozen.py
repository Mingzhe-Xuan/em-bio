from copy import deepcopy
from contextlib import redirect_stdout
import hashlib,importlib.util,io,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock
import numpy as np
from scipy import sparse
from emfm.data.biological_fm.roles import biological_task
from emfm.data.biological_fm.cache import load_prepared,validate_task
from emfm.data.download import sha256_file
from emfm.models.biological_fm.encoding import MODELS,validated_views
from emfm.models.biological_fm.readouts import fit_frozen
from emfm.evaluation.external_baselines.frozen import merged_gene_axis
from emfm.models.deconvolution_baselines import predict_ridge,predict_rbf

REPO=Path(__file__).resolve().parents[1]


def task():
    counts=np.array([[8,2,1],[1,8,2],[9,1,1],[2,9,1],[7,2,2],[1,7,3]])
    t=biological_task(counts,np.tile([0,1],3),np.repeat(['d1','d2','d3'],2),np.array([[5,4,2]]),
        ['A','B','C'],dataset='kang',fold='tiny',donor='d4',condition='ctrl',source_donors=['d1','d2','d3'],
        components=['a','b'],query_ids=['q'])
    return {k:v for k,v in t.items() if k not in ['counts','audit']},t['counts']


def views(model,n=7):
    rng=np.random.default_rng(17)
    if model.startswith('state'):
        width=2048 if model=='state600m' else 1024
        a=rng.normal(size=(n,width)).astype(np.float32);b=rng.normal(size=(n,10)).astype(np.float32)
        return {'cell':a,'dataset':b,'full':np.c_[a,b]}
    width=256 if model=='geneformer-v1' else 768
    names=['mean-last','mean-penultimate']+(['cls-last','cls-penultimate'] if width==768 else [])
    result={k:rng.normal(size=(n,width)).astype(np.float32) for k in names}
    result['concatenated-native-views']=np.concatenate([result[k] for k in sorted(result)],axis=1)
    return result


def prepared(root):
    root.mkdir(parents=True);index=[]
    for dataset,n in [('kang',16),('baron',4)]:
        for i in range(n):index.append({'dataset':dataset,'fold':str(i),'directory':dataset+'_'+str(i)})
    (root/'index.json').write_text(json.dumps(index))
    (root/'summary.json').write_text(json.dumps({'original_cases':20,'by_dataset':{'kang':16,'baron':4},
        'real_mixture_training_labels':0,'evaluation_truth_loaded':False,'original_queries_and_gene_axes_preserved':True}))
    for item in index:
        folder=root/item['directory'];folder.mkdir();t,x=task()
        np.savez_compressed(folder/'task.npz',**t);sparse.save_npz(folder/'counts.npz',x)
    done={'source_commit':'a'*40,'job_id':'tiny','complete':True,'protocol_sha256':'b'*64,
        'artifacts':{p.relative_to(root).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)}
                     for p in root.rglob('*') if p.is_file()}}
    (root/'completed.json').write_text(json.dumps(done))
    status=root.parent/'status.json';status.write_text(json.dumps({'source_commit':'a'*40,'job_id':'tiny','exit_code':0}))
    return status,sha256_file(root/'completed.json')


class BiologicalNativeFrozenTests(unittest.TestCase):
    def test_all_four_native_full_widths_and_exact_fixed_concat(self):
        for model in MODELS:
            x=views(model);self.assertEqual(set(validated_views(x,model,7)),set(x))
            broken={k:v.copy() for k,v in x.items()};key='full' if model.startswith('state') else 'concatenated-native-views'
            broken[key][0,0]+=1
            with self.assertRaisesRegex(ValueError,'concatenation'):validated_views(broken,model,7)
            with self.assertRaises(ValueError):validated_views({k:v for k,v in x.items() if k!=key},model,7)
            with self.assertRaises(ValueError):validated_views(x,model,8)

    def test_identical_original_gene_columns_merge_without_losing_counts(self):
        x=sparse.csr_matrix([[2,4,3,1],[0,5,2,6]])
        actual,genes=merged_gene_axis(x,['B','A','B',''])
        np.testing.assert_array_equal(actual.toarray(),[[1,4,5],[6,5,2]])
        np.testing.assert_array_equal(genes,['','A','B'])
        np.testing.assert_array_equal(np.asarray(actual.sum(1)),np.asarray(x.sum(1)))

    def test_query_labels_and_query_donor_never_enter_fit(self):
        t,_=task();validate_task(t)
        broken={k:v.copy() for k,v in t.items()};broken['labels'][-1]=[.4,.6]
        with self.assertRaisesRegex(ValueError,'NaN query'):validate_task(broken)
        broken={k:v.copy() for k,v in t.items()};broken['sample_donors'][-1]=broken['sample_donors'][0]
        with self.assertRaisesRegex(ValueError,'donor holdout'):validate_task(broken)
        broken={k:v.copy() for k,v in t.items()};broken['inner_training']=np.r_[broken['inner_training'],broken['evaluation']]
        with self.assertRaisesRegex(ValueError,'roles'):validate_task(broken)

    def test_extreme_unlabeled_query_does_not_change_selection_or_normalization(self):
        t,_=task();x=views('geneformer-v1');a=fit_frozen(x,t,'geneformer-v1',[.1,1],[.3,1])
        altered={k:v.copy() for k,v in x.items()}
        for k in ['mean-last','mean-penultimate']:altered[k][-1]*=1e6
        altered['concatenated-native-views']=np.concatenate([altered[k] for k in sorted(altered) if k!='concatenated-native-views'],axis=1)
        b=fit_frozen(altered,t,'geneformer-v1',[.1,1],[.3,1]);self.assertEqual(a[2],b[2])
        with tempfile.TemporaryDirectory() as d:
            for key,model in a[1].items():
                for k in model:np.testing.assert_array_equal(model[k],b[1][key][k])
                p=Path(d)/(key+'.npz');np.savez_compressed(p,**model)
                function=predict_ridge if a[2][key]['selected']['kernel']=='linear' else predict_rbf
                with np.load(p,allow_pickle=False) as z:replay=function(x[key][t['evaluation']],{k:z[k] for k in z.files})
                np.testing.assert_allclose(replay,a[0][key],atol=1e-10,rtol=1e-10)

    def test_complete_20_case_successful_parent_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'inputs';status,sha=prepared(root)
            index,done=load_prepared(root,status,'a'*40,sha);self.assertEqual(len(index),20)
            p=root/'kang_0/task.npz';p.write_bytes(p.read_bytes()+b'corrupt')
            with self.assertRaisesRegex(ValueError,'artifact SHA'):load_prepared(root,status,'a'*40,sha)

    def test_no_successful_subset_or_unsafe_case_directory(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'inputs';status,sha=prepared(root)
            original=json.loads((root/'index.json').read_text());done=json.loads((root/'completed.json').read_text())
            for changed in [original[:-1],[{**original[0],'directory':'../escape'},*original[1:]]]:
                p=root/'index.json';p.write_text(json.dumps(changed));done['artifacts']['index.json']={'size':p.stat().st_size,'sha256':sha256_file(p)}
                (root/'completed.json').write_text(json.dumps(done))
                with self.assertRaisesRegex(ValueError,'original20'):load_prepared(root,status,'a'*40,sha256_file(root/'completed.json'))

    def test_real_cli_guard_precedes_inputs_and_model_loading(self):
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None)
        r=subprocess.run([sys.executable,str(REPO/'scripts/biological_fm/frozen.py'),'--input','absent','--input-status','absent',
            '--storage-root','absent','--model','geneformer-v1','--run-id','tiny','--expected-source','c'*40],env=env,capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0);self.assertIn('require Slurm',r.stderr);self.assertNotIn('FileNotFoundError',r.stderr)

    def test_full20_case_controller_checkpoints_axes_and_complete_hashes(self):
        spec=importlib.util.spec_from_file_location('tiny_biological_native_frozen',REPO/'scripts/biological_fm/frozen.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);repo=root/'repo';repo.mkdir();previous=Path.cwd()
            try:
                os.chdir(repo);Path('logs').mkdir();inputs=root/'runs/deconvolution-biological-fm-inputs/tiny'
                status,sha=prepared(inputs);newstatus=repo/'logs/job-tiny-status.json';newstatus.write_bytes(status.read_bytes())
                plan=json.loads((REPO/'configs/deconvolution-biological-native-frozen-v1.json').read_text())
                plan['input_parent']={'source':'a'*40,'manifest_sha256':sha,'job_id':'tiny','protocol_sha256':'b'*64,'status_sha256':sha256_file(newstatus)}
                protocol=repo/'tiny-plan.json';protocol.write_text(json.dumps(plan));output=root/'output';output.mkdir()
                encoder=Mock();encoder.loading={'strict':True};encoder.install={'native':True};encoder.native_loader_gate={'replay':True}
                encoder.encode.side_effect=lambda x,g,ids:(views('geneformer-v1',len(ids)),{}, {'sample_ids':ids})
                torch=Mock();torch.cuda.is_available.return_value=True;torch.cuda.device_count.return_value=1
                torch.cuda.max_memory_allocated.return_value=100;torch.cuda.get_device_name.return_value='tiny'
                argv=['frozen','--plan',str(protocol),'--input',str(inputs),'--input-status',str(newstatus),'--storage-root',str(root),
                    '--model','geneformer-v1','--run-id','tiny','--expected-source','c'*40]
                with patch.dict(os.environ,{'SLURM_JOB_ID':'tiny','EMFM_JOB_SOURCE_COMMIT':'c'*40}),patch.dict(sys.modules,{'torch':torch}),\
                     patch('sys.argv',argv),redirect_stdout(io.StringIO()),\
                     patch('emfm.models.biological_fm.encoding.BiologicalNativeEncoder',return_value=encoder),\
                     patch('emfm.infrastructure.persistent_workspace.validated_persistent_root',return_value=root),\
                     patch('emfm.infrastructure.persistent_workspace.persistent_task_output',return_value=(output,{})):
                    module.main()
                done=json.loads((output/'completed.json').read_text());self.assertEqual(done['original_cases'],20)
                self.assertFalse(done['evaluation_truth_loaded']);self.assertEqual(encoder.encode.call_count,20)
                self.assertEqual(len(list(output.glob('*/predictions.npz'))),20)
                for name,r in done['artifacts'].items():
                    p=output/name;self.assertEqual(p.stat().st_size,r['size']);self.assertEqual(sha256_file(p),r['sha256'])
                for p in output.glob('*/predictions.npz'):
                    with np.load(p,allow_pickle=False) as z:self.assertEqual(z['native-inner-selected'].shape,(1,2));self.assertNotIn('truth',z.files)
            finally:os.chdir(previous)


if __name__=='__main__':unittest.main()
