from contextlib import contextmanager
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from emfm.data.download import sha256_file
from emfm.infrastructure.native_pseudo_replay import bundle_native_pseudo_replay

VIEWS={'mean-last','cls-last','mean-penultimate','cls-penultimate','concatenated-native-views'}


def seal(directory,config,extra):
    directory.mkdir(parents=True,exist_ok=True);(directory/'config.json').write_text(json.dumps(config))
    done={**config,**extra,'config_sha256':sha256_file(directory/'config.json'),
          'artifacts':{p.relative_to(directory).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in directory.rglob('*') if p.is_file() and p.name not in ('config.json','completed.json')}}
    (directory/'completed.json').write_text(json.dumps(done))
    Path('logs/job-'+config['job_id']+'-status.json').write_text(json.dumps({'job_id':config['job_id'],'source_commit':config['commit'],'exit_code':0}))
    return done


@contextmanager
def fixture():
    old=Path.cwd()
    with tempfile.TemporaryDirectory() as directory:
        try:
            os.chdir(directory);Path('logs').mkdir();Path('out').mkdir();Path('configs').mkdir()
            publisher=Path('configs/geneformer-v2-104m-cancer-assets.json');publisher.write_text('{"fixture":true}')
            protocol=Path('configs/pseudomixture-readout-v1.json');protocol.write_text('{"fixture":true}')
            native=Path('native');native.mkdir();(native/'native_replay.npz').write_bytes(b'opaque-author-replay')
            nc={'commit':'b'*40,'job_id':'native','dataset':'gse220605','asset_manifest_sha256':sha256_file(publisher)}
            nd=seal(native,nc,{'native_loader_replay_verified':True})
            parent=Path('measured');parent.mkdir()
            for name in ('embeddings.npz','axes.npz','loading.json'):(parent/name).write_bytes(b'opaque-measured-cache')
            pc={'commit':'b'*40,'job_id':'measured','dataset':'gse220605','asset_manifest_sha256':sha256_file(publisher),
                'integration_directory':'native','integration_config_sha256':nd['config_sha256']}
            pd=seal(parent,pc,{'native_replay_verified':True})
            root=Path('producer');root.mkdir();rows=[]
            for i in range(1,7):
                fold='M'+str(i);d=root/fold;d.mkdir()
                names={'head.npz','predictions.npz','split.json','selection.json','calibration.json','fixed_view_predictions.npz','fixed_view_calibrations.json'}
                names|={v+'_head.npz' for v in VIEWS}
                names|={stem+suffix for stem in ('inner','final') for suffix in ('_features.npz','_recipes.npz','_synthesis.json')}
                for name in names:(d/name).write_bytes(('opaque-'+fold+'-'+name).encode())
                rows.extend({'fold':fold,'model':view,'checkpoint_replay_verified':True,'nominal_fraction_macro_mse':.01} for view in VIEWS|{'native-inner-selected'})
            (root/'metrics.json').write_text(json.dumps(rows));(root/'native_pseudo_gate.json').write_text(json.dumps({'same_token_author_extractor_replay':True}))
            (root/'native_pseudo_author_replay.npz').write_bytes(b'opaque-generated-oracle')
            c={'commit':'a'*40,'job_id':'producer','dataset':'gse220605','family':'geneformer-cancer104m',
               'publisher_variant':'Geneformer-V2-104M_CLcancer','publisher_manifest_sha256':sha256_file(publisher),
               'protocol_sha256':sha256_file(protocol),'feature_views':sorted(VIEWS),'representation_cache':'measured',
               'representation_config_sha256':pd['config_sha256'],'measured_native_gate_config_sha256':nd['config_sha256']}
            seal(root,c,{'eligible_folds':6,'native_pseudo_author_replay_verified':True})
            receipt=Path('receipt.json');receipt.write_text(json.dumps({'output':'producer','job_id':'producer','source_commit':'a'*40,
                'dataset':'gse220605','family':'geneformer-cancer104m','protocol_sha256':sha256_file(protocol)}))
            yield root,receipt,Path('out/replay.zip')
        finally:os.chdir(old)


class NativeReplayTests(unittest.TestCase):
    def test_compact_replay_keeps_all_heads_truth_recipes_parents_and_every_member_sha(self):
        with fixture() as (root,receipt,target):
            before={p.relative_to(root).as_posix():sha256_file(p) for p in root.rglob('*') if p.is_file()}
            result=bundle_native_pseudo_replay(receipt,target)
            self.assertFalse(result['complete_producer_bytes_copied']);self.assertTrue(result['all_producer_artifacts_verified'])
            self.assertEqual(result['reconstructible_training_caches_retained_on_server'],12)
            self.assertEqual(result['sha256'],sha256_file(target))
            with zipfile.ZipFile(target) as archive:
                names=set(archive.namelist());self.assertNotIn('producer/M1/inner_features.npz',names)
                for key in ('producer/M1/head.npz','producer/M6/predictions.npz','producer/M1/inner_recipes.npz','measured/embeddings.npz','native/native_replay.npz'):
                    self.assertIn(key,names)
                policy=json.loads(archive.read('retained-source-caches.json'));self.assertEqual(len(policy['retained_reconstructible_training_features']),12)
                for row in json.loads(archive.read('source-manifest.json')):
                    value=archive.read(row['archive']);self.assertEqual(len(value),row['size']);self.assertEqual(hashlib.sha256(value).hexdigest(),row['sha256'])
            self.assertEqual(before,{p.relative_to(root).as_posix():sha256_file(p) for p in root.rglob('*') if p.is_file()})
            with self.assertRaises(FileExistsError):bundle_native_pseudo_replay(receipt,target)

    def test_omitted_cache_corruption_still_refuses_and_never_skips_source_hashes(self):
        with fixture() as (root,receipt,target):
            (root/'M4/final_features.npz').write_bytes(b'corrupted-even-though-not-in-transfer')
            with self.assertRaisesRegex(ValueError,'artifact'):bundle_native_pseudo_replay(receipt,target)
            self.assertFalse(target.exists())

    def test_missing_scope_native_gate_parent_or_failed_source_refuses(self):
        for fault in ('fold','view','oracle','parent','status','nan'):
            with self.subTest(fault=fault),fixture() as (root,receipt,target):
                if fault=='status':
                    Path('logs/job-producer-status.json').write_text(json.dumps({'job_id':'producer','source_commit':'a'*40,'exit_code':1}))
                elif fault=='parent':
                    c=json.loads((root/'config.json').read_text());c['representation_config_sha256']='0'*64
                    seal(root,c,{'eligible_folds':6,'native_pseudo_author_replay_verified':True})
                else:
                    if fault=='oracle':(root/'native_pseudo_gate.json').write_text(json.dumps({'same_token_author_extractor_replay':False}))
                    else:
                        rows=json.loads((root/'metrics.json').read_text())
                        if fault=='fold':rows=[r for r in rows if r['fold']!='M6']
                        if fault=='view':rows[0]['model']='unrecognized-view'
                        if fault=='nan':rows[0]['nominal_fraction_macro_mse']=float('nan')
                        (root/'metrics.json').write_text(json.dumps(rows))
                    c=json.loads((root/'config.json').read_text());seal(root,c,{'eligible_folds':6,'native_pseudo_author_replay_verified':True})
                with self.assertRaises(ValueError):bundle_native_pseudo_replay(receipt,target)
                self.assertFalse(target.exists())

    def test_slurm_entry_retains_budget_and_explicit_compact_scope(self):
        root=Path(__file__).resolve().parents[1];path=root/'scripts/bundle_native_pseudo_replay.py'
        spec=importlib.util.spec_from_file_location('tiny_single_replay',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with fixture() as (_,receipt,target):
            Path('phase.json').write_bytes((root/'configs/durable-output-phase-v1.json').read_bytes())
            argv=['bundle','--submission-receipt',str(receipt),'--run-id','tiny','--durable-budget','phase.json']
            with patch.dict(os.environ,SLURM_JOB_ID='pack',EMFM_JOB_SOURCE_COMMIT='c'*40),patch('sys.argv',argv), \
                 patch('shutil.disk_usage',return_value=type('Free',(),{'free':2**40})()),redirect_stdout(io.StringIO()):module.main()
            out=Path('runs/evidence/tiny');done=json.loads((out/'completed.json').read_text())
            self.assertFalse(done['all_producer_bytes_copied']);self.assertEqual(done['durable_output_budget']['reserve_bytes'],4823859200)
            self.assertEqual(done['bundle']['reconstructible_training_caches_retained_on_server'],12)
            self.assertEqual(done['config_sha256'],sha256_file(out/'config.json'))
            self.assertEqual(done['artifacts']['replay-evidence.zip']['sha256'],sha256_file(out/'replay-evidence.zip'))


if __name__=='__main__':unittest.main()
