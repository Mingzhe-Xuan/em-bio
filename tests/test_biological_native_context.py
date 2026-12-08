import json,tempfile,unittest
from pathlib import Path
import numpy as np
from emfm.data.biological_fm.native import load_native_context,load_native_case
from emfm.data.download import sha256_file
import test_biological_native_frozen as tiny


def refresh(native,code,done):
    done['artifacts']={p.relative_to(native).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)}
        for p in native.rglob('*') if p.is_file() and p.name!='completed.json'}
    (native/'completed.json').write_text(json.dumps(done))
    path=code/'configs/deconvolution-biological-native-frozen-producers-v1.json'
    value=json.loads(path.read_text());value['state100m']['manifest_sha256']=sha256_file(native/'completed.json')
    path.write_text(json.dumps(value))


def fixture(root):
    prepared=root/'prepared';status,sha=tiny.prepared(prepared);code=root/'code';(code/'configs').mkdir(parents=True)
    plan={'input_parent':{'source':'a'*40,'manifest_sha256':sha,'status_sha256':sha256_file(status),'job_id':'tiny','protocol_sha256':'b'*64}}
    planpath=code/'configs/deconvolution-biological-native-frozen-v1.json';planpath.write_text(json.dumps(plan))
    index=json.loads((prepared/'index.json').read_text());base=root/'native';native=base/'one';native.mkdir(parents=True)
    (native/'index.json').write_text(json.dumps(index));task,_=tiny.task()
    ids=np.array([[0,1,2]]*7,dtype=np.int32);weights=np.array([[0.,.4,.6]]*7,dtype=np.float32)
    token={'token_ids':ids,'weights':weights,'masks':np.zeros_like(ids,dtype=bool),'sample_ids':task['sample_ids'],'protein_rows':np.array(16)}
    for r in index:
        folder=native/r['directory'];folder.mkdir();np.savez_compressed(folder/'views.npz',full=np.zeros((7,10),np.float32))
        np.savez_compressed(folder/'native_inputs.npz',**token)
    statuses=root/'statuses';statuses.mkdir();s=statuses/'job-native-status.json'
    s.write_text(json.dumps({'job_id':'native','source_commit':'d'*40,'exit_code':0}))
    spec={'state100m':{'source':'d'*40,'job_id':'native','run_id':'one','status_sha256':sha256_file(s),
                      'state_panel_policy':'measured-panel-v1','manifest_sha256':'unknown'}}
    (code/'configs/deconvolution-biological-native-frozen-producers-v1.json').write_text(json.dumps(spec))
    done={'complete':True,'model':'state100m','job_id':'native','source_commit':'d'*40,'original_cases':20,
        'native_loader_replay_verified':True,'checkpoint_replay_verified':True,'real_mixture_training_labels':0,
        'evaluation_truth_loaded':False,'input_source':'a'*40,'input_manifest_sha256':sha,
        'protocol_sha256':sha256_file(planpath),'state_panel_policy':'measured-panel-v1'}
    refresh(native,code,done)
    return prepared,status,base,statuses,code,native,done,index,token


class BiologicalNativeContextTests(unittest.TestCase):
    def test_complete_parent_and_exact_task_token_identity_without_truth(self):
        with tempfile.TemporaryDirectory() as d:
            prepared,status,base,statuses,code,native,done,index,token=fixture(Path(d))
            cases,folder,parents=load_native_context(prepared,status,base,statuses,'state100m',code)
            self.assertEqual(len(cases),20);self.assertEqual(folder,native)
            task,views,tokens=load_native_case(prepared,native,cases[0],state_tokens=True)
            np.testing.assert_array_equal(tokens['sample_ids'],task['sample_ids']);self.assertTrue(np.isnan(task['labels'][-1]).all())
            self.assertEqual(parents['native']['source'],'d'*40)
            _,_,none=load_native_case(prepared,native,cases[0]);self.assertIsNone(none)

    def test_native_artifact_damage_cannot_pass_context(self):
        with tempfile.TemporaryDirectory() as d:
            prepared,status,base,statuses,code,native,done,index,_=fixture(Path(d))
            p=native/index[0]['directory']/'views.npz';p.write_bytes(p.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError,'artifact SHA'):load_native_context(prepared,status,base,statuses,'state100m',code)

    def test_reordered_native_cases_cannot_change_original_seeds(self):
        with tempfile.TemporaryDirectory() as d:
            prepared,status,base,statuses,code,native,done,index,_=fixture(Path(d))
            (native/'index.json').write_text(json.dumps(index[::-1]));refresh(native,code,done)
            with self.assertRaisesRegex(ValueError,'ordered original20'):load_native_context(prepared,status,base,statuses,'state100m',code)

    def test_incomplete_or_nonblind_producer_refused_even_with_valid_file_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            prepared,status,base,statuses,code,native,done,index,_=fixture(Path(d))
            for key,value in [('original_cases',19),('evaluation_truth_loaded',True),('real_mixture_training_labels',1),('native_loader_replay_verified',False)]:
                changed={**done,key:value};refresh(native,code,changed)
                with self.subTest(key=key),self.assertRaisesRegex(ValueError,'query-blind complete'):
                    load_native_context(prepared,status,base,statuses,'state100m',code)

    def test_wrong_native_token_axes_protein_ids_weights_or_cls_mask_refused(self):
        with tempfile.TemporaryDirectory() as d:
            prepared,status,base,statuses,code,native,done,index,token=fixture(Path(d));item=index[0]
            for key,value in [('sample_ids',token['sample_ids'][::-1]),('protein_rows',np.array(1)),
                              ('weights',-token['weights']),('masks',np.ones_like(token['masks'])),('token_ids',token['token_ids'].astype(float))]:
                changed={**token,key:value};np.savez_compressed(native/item['directory']/'native_inputs.npz',**changed)
                with self.subTest(key=key),self.assertRaisesRegex(ValueError,'captured native token'):
                    load_native_case(prepared,native,item,state_tokens=True)


if __name__=='__main__':unittest.main()
