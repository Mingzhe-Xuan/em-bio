from contextlib import contextmanager
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from emfm.data.download import sha256_file
from emfm.data.geneformer_embeddings import native_view_names
from emfm.models.synthetic_readout import predict_synthetic_head
from emfm.models.deconvolution_baselines import source_yield_calibration,fraction_mse
from emfm.models.count_mixture import rna_fractions_from_read_weights
from emfm.evaluation.native_pseudo_results import audit_native_pseudo_results


def write(path,value):Path(path).write_text(json.dumps(value,default=lambda v:v.tolist() if hasattr(v,'tolist') else v))


def seal(root,config,extra):
    write(root/'config.json',config)
    artifacts={p.relative_to(root).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in root.rglob('*') if p.is_file() and p.name not in ('config.json','completed.json')}
    done={**config,**extra,'config_sha256':sha256_file(root/'config.json'),'artifacts':artifacts};write(root/'completed.json',done)
    write(Path('logs')/('job-'+config['job_id']+'-status.json'),{'job_id':config['job_id'],'source_commit':config['commit'],'exit_code':0})
    return done


def source_anchor(root,plan):
    directory=Path('source-evidence');directory.mkdir(exist_ok=True)
    archive=directory/'original.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for prefix,path in (('producer',root),('measured',Path('measured')),('native',Path('native'))):
            for name in ('config.json','completed.json'):z.write(path/name,prefix+'/'+name)
    config={'commit':'c'*40,'job_id':'source-evidence','submission_sha256':sha256_file('receipt.json')}
    bundle={'path':str(archive),'sha256':sha256_file(archive),'size':archive.stat().st_size,
            'source_commit':'a'*40,'all_producer_artifacts_verified':True}
    done=seal(directory,config,{'bundle':bundle})
    write('source-evidence-receipt.json',{'output':str(directory),'source_commit':'c'*40,'job_id':'source-evidence'})
    plan['source_evidence']={'cellbench':{'receipt':'source-evidence-receipt.json','bundle_sha256':bundle['sha256'],
                                      'packager_config_sha256':done['config_sha256']}}


@contextmanager
def fixture():
    previous=Path.cwd()
    with tempfile.TemporaryDirectory() as directory:
        try:
            os.chdir(directory);Path('logs').mkdir()
            roots=[Path(n) for n in ('producer','measured','native','model')]
            for root in roots:root.mkdir()
            root,parent,gate,model=roots
            (model/'model.safetensors').write_bytes(b'opaque synthetic resource')
            write('publisher.json',{'variant':'Geneformer-V2-104M_CLcancer','assets':[{'filename':'model.safetensors','size':(model/'model.safetensors').stat().st_size,'sha256':sha256_file(model/'model.safetensors')}]})
            write('pseudo.json',{'fixture':True});write('task.json',{'fixture':True})
            source={'protocol_sha256':sha256_file('task.json'),'source_config_sha256':'e'*64}
            names=native_view_names('V2');folds=[];ids=[]
            for i in range(8):
                sample_ids=np.asarray(['F'+str(i)+':s'+str(j) for j in range(7)]);ids.extend(sample_ids.tolist())
                labels=np.vstack([np.eye(3),[.3,.4,.3],[.3,.4,.3],[.2,.5,.3],[.5,.2,.3]])
                folds.append({'name':'F'+str(i),'sample_ids':sample_ids,'labels':labels,'groups':np.asarray(['p0','p1','p2','cal','cal','q1','q2']),
                    'inner_reference':np.arange(3),'inner_calibration':np.asarray([3]),'validation':np.asarray([4]),
                    'final_reference':np.arange(3),'final_calibration':np.asarray([3,4]),'query':np.asarray([5,6])})
            native_ids=np.asarray(ids+['pool0','pool1','pool2']);native_kinds=np.asarray(['measured']*len(ids)+['reference-pooled']*3)
            values={name:np.ones((len(native_ids),768),dtype=np.float32) for name in names}
            np.savez_compressed(gate/'native_replay.npz',**{n:v[:2] for n,v in values.items()})
            gd=seal(gate,{'commit':'b'*40,'job_id':'native','dataset':'cellbench','asset_manifest_sha256':sha256_file('publisher.json')},{'native_loader_replay_verified':True})
            np.savez_compressed(parent/'embeddings.npz',**values);np.savez_compressed(parent/'axes.npz',sample_ids=native_ids,kinds=native_kinds)
            write(parent/'loading.json',{'variant':'Geneformer-V2-104M_CLcancer'})
            pc={'commit':'b'*40,'job_id':'encoded','dataset':'cellbench','model_version':'V2','asset_manifest_sha256':sha256_file('publisher.json'),
                'integration_directory':str(gate),'integration_config_sha256':gd['config_sha256']}
            pd=seal(parent,pc,{'native_replay_verified':True,'total_samples':len(native_ids),'measured_samples':len(ids),'pure_reference_pools':3})
            views=[*names,'concatenated-native-views'];rows=[]
            for fold in folds:
                folder=root/fold['name'];folder.mkdir();fixed={};gains={};choices=[];query=fold['query'];cal=fold['final_calibration']
                for view in views:
                    width=3072 if view=='concatenated-native-views' else 768
                    head={'feature_mean':np.zeros(width),'feature_scale':np.ones(width),'width':2,'components':3,'steps':1,'learning_rate':.001,
                        '0.weight':np.zeros((2,width),dtype=np.float32),'0.bias':np.zeros(2,dtype=np.float32),
                        '2.weight':np.zeros((3,2),dtype=np.float32),'2.bias':np.asarray([.1,.2,.3],dtype=np.float32)}
                    np.savez_compressed(folder/(view+'_head.npz'),**head)
                    read=predict_synthetic_head(np.ones((4,width)),head)
                    gain=source_yield_calibration(read[:2],fold['labels'][cal],1e-8)
                    prediction=rna_fractions_from_read_weights(read[2:],gain['relative_source_yields'])
                    fixed[view]=prediction;fixed[view+'_read_fractions']=read[2:];gains[view]=gain
                    choices.append({'width':2,'steps':1,'learning_rate':.001,'view':view,'validation_macro_mse':0.0})
                    mse=fraction_mse(prediction,fold['labels'][query],fold['groups'][query])
                    rows.append({'fold':fold['name'],'model':view,'nominal_fraction_macro_mse':mse,'nominal_fraction_macro_rmse':float(np.sqrt(mse)),'checkpoint_replay_verified':True})
                    if view==views[0]:
                        np.savez_compressed(folder/'head.npz',**head)
                        np.savez_compressed(folder/'predictions.npz',sample_ids=fold['sample_ids'][query],nominal_fractions=fold['labels'][query],
                            composition_groups=fold['groups'][query],read_fractions=read[2:],nominal_predictions=prediction)
                        write(folder/'calibration.json',gain)
                np.savez_compressed(folder/'fixed_view_predictions.npz',**fixed)
                write(folder/'fixed_view_calibrations.json',gains)
                write(folder/'selection.json',{'choices':choices,'selected':choices[0],'per_view_selected':dict(zip(views,choices))})
                write(folder/'split.json',{k:fold['sample_ids'][fold[k]].tolist() for k in ('inner_reference','inner_calibration','validation','final_reference','final_calibration','query')})
                for stem in ('inner','final'):
                    np.savez_compressed(folder/(stem+'_recipes.npz'),fixture=np.ones(1));np.savez_compressed(folder/(stem+'_features.npz'),fixture=np.ones(1))
                rows.append({**rows[-len(views)],'model':'native-inner-selected'})
            write(root/'metrics.json',rows);write(root/'native_pseudo_gate.json',{'same_token_author_extractor_replay':True})
            np.savez_compressed(root/'native_pseudo_author_replay.npz',**{n:v[:2] for n,v in values.items()})
            c={'commit':'a'*40,'job_id':'producer','dataset':'cellbench','family':'geneformer-cancer104m','publisher_variant':'Geneformer-V2-104M_CLcancer',
                'source':source,'publisher_manifest_sha256':sha256_file('publisher.json'),'protocol_sha256':sha256_file('pseudo.json'),
                'representation_cache':str(parent),'representation_config_sha256':pd['config_sha256'],'measured_native_gate_config_sha256':gd['config_sha256'],'feature_views':views}
            d=seal(root,c,{'eligible_folds':8,'native_pseudo_author_replay_verified':True})
            write('receipt.json',{'output':str(root),'source_commit':'a'*40,'job_id':'producer'})
            plan={'publisher_assets':'publisher.json','model_directory':'model','pseudo_protocol':'pseudo.json','pseudo_protocol_sha256':sha256_file('pseudo.json'),
                'task_protocols':{'cellbench':'task.json'},'prediction_atol':1e-6,'prediction_rtol':1e-6,'metric_atol':1e-12,'maximum_payload_bytes':16*1024**2,'scope':'Synthetic independent full prediction audit; checkpoints retained'}
            source_anchor(root,plan)
            with patch('emfm.evaluation.native_pseudo_results.load_pseudomixture_task',return_value=(folds,source)):
                yield root,c,d,plan
        finally:os.chdir(previous)


class NativePredictionAuditTests(unittest.TestCase):
    def test_complete_numeric_replay_all_predictions_and_retained_checkpoint_index(self):
        with fixture() as (root,c,d,plan):
            before={p.as_posix():sha256_file(p) for p in root.rglob('*') if p.is_file()}
            bundle=audit_native_pseudo_results('receipt.json','audit',plan,persistent_reserve=0)
            self.assertEqual(bundle['numeric_checks'],48);self.assertFalse(bundle['complete_deployment_backup'])
            with zipfile.ZipFile(bundle['path']) as archive:
                names=archive.namelist();self.assertIn('producer/F7/predictions.npz',names)
                self.assertNotIn('producer/F7/mean-last_head.npz',names)
                audit=json.loads(archive.read('numeric-audit.json'));self.assertTrue(audit['every_fixed_and_selected_checkpoint_replayed'])
                for record in json.loads(archive.read('source-manifest.json')):
                    value=archive.read(record['archive']);self.assertEqual(len(value),record['size']);self.assertEqual(hashlib.sha256(value).hexdigest(),record['sha256'])
                retained=json.loads(archive.read('retained-source-index.json'))
                self.assertTrue(any(r['name']=='producer/F7/mean-last_head.npz' and not r['included'] for r in retained))
            self.assertEqual(before,{p.as_posix():sha256_file(p) for p in root.rglob('*') if p.is_file()})
            with self.assertRaises(FileExistsError):audit_native_pseudo_results('receipt.json','audit',plan,persistent_reserve=0)

    def test_resealed_prediction_tamper_and_incomplete_scope_are_independently_rejected(self):
        for fault in ('prediction','scope','truth','head'):
            with self.subTest(fault=fault),fixture() as (root,c,d,plan):
                if fault=='scope':write(root/'metrics.json',json.loads((root/'metrics.json').read_text())[:-1])
                elif fault=='head':
                    path=root/'F2/mean-last_head.npz'
                    with np.load(path) as z:values={k:z[k] for k in z.files}
                    values['2.bias']=np.asarray([5.,0.,0.],dtype=np.float32);np.savez_compressed(path,**values)
                else:
                    path=root/'F2/predictions.npz'
                    with np.load(path) as z:values={k:z[k] for k in z.files}
                    key='nominal_predictions' if fault=='prediction' else 'nominal_fractions'
                    changed=values[key][:,[1,0,2]]
                    self.assertFalse(np.array_equal(values[key],changed));values[key]=changed
                    np.savez_compressed(path,**values)
                seal(root,c,{'eligible_folds':8,'native_pseudo_author_replay_verified':True})
                # Model a fully source-consistent original producer bug, so numerical replay must still catch it.
                source_anchor(root,plan)
                with self.assertRaises((ValueError,AssertionError)):
                    audit_native_pseudo_results('receipt.json','audit',plan,persistent_reserve=0)

    def test_resealed_source_change_after_independent_package_is_rejected(self):
        with fixture() as (root,c,d,plan):
            path=root/'F2/final_features.npz';np.savez_compressed(path,fixture=np.ones(3))
            seal(root,c,{'eligible_folds':8,'native_pseudo_author_replay_verified':True})
            with self.assertRaisesRegex(ValueError,'immutable'):
                audit_native_pseudo_results('receipt.json','audit',plan,persistent_reserve=0)


if __name__=='__main__':unittest.main()
