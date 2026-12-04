from contextlib import contextmanager,redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from scipy import sparse

from emfm.data.cellbench import COMPONENTS
from emfm.data.cellbench_embedding import (
    aggregate_visible_counts,align_native_symbols,load_representation_cache,load_symbol_dictionary)
from emfm.data.cellbench_task import split_cellbench_records
from emfm.data.download import sha256_file
from emfm.models.deconvolution_baselines import reference_embedding_weights
from test_cellbench_task import fixture_data,protocol

ROOT=Path(__file__).resolve().parents[1]


@contextmanager
def working_directory(path):
    previous=Path.cwd();os.chdir(path)
    try:yield
    finally:os.chdir(previous)


def make_cache(root,plan,repeats=1):
    records,raw,counts=fixture_data();data={}
    if repeats>1:
        repeated=[]
        for record in records:
            for k in range(repeats):
                cell=record['cell_id']+'_repeat'+str(k)
                repeated.append({**record,'cell_id':cell,'source_metadata':{**record['source_metadata'],'cell_name':cell}})
        records=repeated;raw=np.repeat(raw,repeats,axis=0)
        counts=sparse.csr_matrix(np.repeat(counts.toarray(),repeats,axis=0))
    cache=root/'cache';cache.mkdir();(root/'logs').mkdir()
    ids=[];embeddings=[];pooled=[];pooled_ids=[]
    for tech in plan['platforms']:
        data[tech]={'counts':counts,'records':records,'fractions':raw,'gene_ids':np.array(['ENSG1','ENSG2','ENSG3'])}
        # Independent affine coordinate test; native coordinates may be negative.
        x=counts.toarray()/np.asarray(counts.sum(axis=1))-.4
        embeddings.extend(x);ids.extend(tech+':'+r['cell_id'] for r in records)
        for amount in plan['held_amounts_pg']:
            fold=split_cellbench_records(records,raw,amount,plan['split']);refs=fold['roles']['reference']
            for k,component in enumerate(COMPONENTS):
                pooled.append(x[refs[fold['pure_components'][refs]==k]].mean(axis=0))
                pooled_ids.append(tech+'_heldpg_'+str(amount).replace('.','p')+':'+component)
        folder=cache/tech;folder.mkdir()
        np.savez_compressed(folder/'vocabulary.npz',source_gene_ids=data[tech]['gene_ids'],
            source_gene_to_feature=np.arange(3),visible_mask=np.ones(3,dtype=bool),symbols=np.array(['A','B','C']))
    np.savez_compressed(cache/'embeddings.npz',embeddings=np.asarray(embeddings),cell_ids=np.asarray(ids),
        pooled_embeddings=np.asarray(pooled),pooled_ids=np.asarray(pooled_ids))
    (cache/'loading.json').write_text('{}')
    (root/'protocol.json').write_text(json.dumps(plan));protocol_hash=sha256_file(root/'protocol.json')
    config={'commit':'fixed','job_id':'fixture','protocol_sha256':protocol_hash}
    (cache/'config.json').write_text(json.dumps(config))
    files=['embeddings.npz','loading.json','celseq2/vocabulary.npz','sortseq/vocabulary.npz']
    done={'commit':'fixed','job_id':'fixture','config_sha256':sha256_file(cache/'config.json'),
          'artifacts':{p:{'size':(cache/p).stat().st_size,'sha256':sha256_file(cache/p)} for p in files},
          'encoding_seconds':.2,'total_seconds':.3,'peak_cuda_allocated_bytes':100}
    (cache/'completed.json').write_text(json.dumps(done))
    (root/'logs/job-fixture-status.json').write_text(json.dumps({'exit_code':0,'source_commit':'fixed'}))
    return data,cache,ids,protocol_hash


class CellbenchEmbeddingTests(unittest.TestCase):
    def test_alignment_versions_alias_ambiguity_and_count_conservation(self):
        counts=sparse.csr_matrix([[1,2,3,4,5],[4,3,2,1,6]])
        genes=np.array(['ENSG1.1','ENSG1.2','ENSG2','ENSG3','ENSG4'])
        mapping={'A':'ENSG1','B':'ENSG2','C':'ENSG2','D':'ENSG4'}
        aligned,symbols,report=align_native_symbols(counts,genes,mapping,['A','B','C'])
        np.testing.assert_array_equal(aligned.toarray(),[[3],[7]])
        self.assertEqual(symbols.tolist(),['A']);self.assertEqual(report['ambiguous_gene_ids'],['ENSG2'])
        vocabulary={**report,'symbols':symbols}
        np.testing.assert_array_equal(aggregate_visible_counts(counts,genes,vocabulary).toarray(),aligned.toarray())
        with self.assertRaises(ValueError):aggregate_visible_counts(counts,genes[::-1],vocabulary)
        with self.assertRaises(ValueError):align_native_symbols(sparse.csr_matrix([[0,3]]),['ENSG1','ENSG9'],mapping,['A'])

    def test_dictionary_archive_and_member_hashes_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);payload=pickle.dumps({'A':'ENSG1'});archive=root/'source.zip'
            with zipfile.ZipFile(archive,'w') as z:z.writestr('revision/geneformer/gene_name_id_dict_gc104M.pkl',payload)
            manifest={'revision':'revision','archive_prefix':'revision','archive_filename':'source.zip',
                'archive_size':archive.stat().st_size,'archive_sha256':sha256_file(archive),
                'assets':[{'path':'geneformer/gene_name_id_dict_gc104M.pkl','size':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}]}
            path=root/'manifest.json';path.write_text(json.dumps(manifest))
            self.assertEqual(load_symbol_dictionary(root,path)[0],{'A':'ENSG1'})
            manifest['assets'][0]['sha256']='0'*64;path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):load_symbol_dictionary(root,path)
            manifest['archive_sha256']='1'*64;path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):load_symbol_dictionary(root,path)

    def test_native_cache_rejects_order_tampering_and_unsuccessful_job(self):
        with tempfile.TemporaryDirectory() as d,working_directory(d):
            root=Path(d);_,cache,ids,sha=make_cache(root,protocol())
            arrays,_,_,_=load_representation_cache(cache,sha,ids)
            self.assertEqual(arrays['pooled_embeddings'].shape,(24,3))
            with self.assertRaises(ValueError):load_representation_cache(cache,sha,ids[::-1])
            status=root/'logs/job-fixture-status.json';status.write_text(json.dumps({'exit_code':1,'source_commit':'fixed'}))
            with self.assertRaises(ValueError):load_representation_cache(cache,sha,ids)
            status.write_text(json.dumps({'exit_code':0,'source_commit':'fixed'}));(cache/'loading.json').write_text('tampered')
            with self.assertRaises(ValueError):load_representation_cache(cache,sha,ids)

    def test_affine_native_coordinates_recover_known_simplex_weights(self):
        references=np.array([[2,-1,.5],[-2,3,1.],[0,0,-2.]])
        nominal=np.array([[.16,.68,.16],[.68,.16,.16],[1/3]*3])
        fitted,diagnostics=reference_embedding_weights(nominal@references,references,'simplex_lsq')
        np.testing.assert_allclose(fitted,nominal,atol=1e-6)
        self.assertTrue(all(r['converged'] for r in diagnostics['fits']))

    def test_common_support_count_entry_uses_saved_mask(self):
        with tempfile.TemporaryDirectory() as d,working_directory(d):
            root=Path(d);plan=protocol();data,cache,_,_=make_cache(root,plan)
            done=json.loads((cache/'completed.json').read_text())
            for tech in plan['platforms']:
                relative=tech+'/vocabulary.npz';p=cache/relative
                np.savez_compressed(p,source_gene_ids=data[tech]['gene_ids'],source_gene_to_feature=np.array([0,1,-1]),
                    visible_mask=np.array([True,True,False]),symbols=np.array(['A','B']))
                done['artifacts'][relative]={'size':p.stat().st_size,'sha256':sha256_file(p)}
            (cache/'completed.json').write_text(json.dumps(done))
            spec=importlib.util.spec_from_file_location('cellbench_counts_common',ROOT/'scripts/run_cellbench_counts.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            argv=['entry','--protocol',str(root/'protocol.json'),'--representation-cache',str(cache),'--run-id','common']
            source=({'author_git_commit':plan['source_design']['author_commit']},
                    {'config_sha256':plan['cache_config_sha256'],'job_id':'source'})
            with patch('sys.argv',argv),patch.dict(os.environ,{'SLURM_JOB_ID':'unit','EMFM_JOB_SOURCE_COMMIT':'test'}),\
                    patch('emfm.data.cellbench_task.load_cellbench_cache',return_value=(data,*source)),redirect_stdout(io.StringIO()):
                module.main()
            output=root/'runs/deconvolution/common'
            self.assertEqual(json.loads((output/'completed.json').read_text())['eligible_folds'],8)
            for p in output.glob('*/reference.npz'):
                with np.load(p,allow_pickle=False) as saved:
                    self.assertEqual(saved['profiles'].shape,(2,3));self.assertEqual(saved['gene_ids'].tolist(),['A','B'])

    def test_complete_eight_fold_embedding_readout_preserves_counts_split(self):
        with tempfile.TemporaryDirectory() as d,working_directory(d):
            root=Path(d);plan=protocol();data,cache,_,_=make_cache(root,plan)
            spec=importlib.util.spec_from_file_location('cellbench_rep_entry',ROOT/'scripts/run_cellbench_representations.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            argv=['entry','--protocol',str(root/'protocol.json'),'--representation-cache',str(cache),'--run-id','fixture']
            with patch('sys.argv',argv),patch.dict(os.environ,{'SLURM_JOB_ID':'unit','EMFM_JOB_SOURCE_COMMIT':'test'}),\
                    patch('emfm.data.cellbench_task.load_cellbench_cache',return_value=(data,{},{})),redirect_stdout(io.StringIO()):
                module.main()
            output=root/'runs/deconvolution/fixture';done=json.loads((output/'completed.json').read_text())
            rows=[json.loads(x) for x in (output/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(done['eligible_folds'],8);self.assertEqual(len(rows),72)
            for tech in plan['platforms']:
                for amount in plan['held_amounts_pg']:
                    folder=output/(tech+'_heldpg_'+str(amount).replace('.','p'))
                    actual=json.loads((folder/'split.json').read_text())['roles']
                    expected=split_cellbench_records(data[tech]['records'],data[tech]['fractions'],amount,plan['split'])['roles']
                    self.assertEqual(actual,{k:[data[tech]['records'][i]['cell_id'] for i in v] for k,v in expected.items()})
                    choice=json.loads((folder/'ridge_selection.json').read_text())
                    self.assertEqual(len(choice['choices']),len(plan['supervised_readout']['ridge_alphas']))
            self.assertTrue(all(np.isfinite(r['nominal_fraction_macro_mse']) for r in rows))


if __name__=='__main__':unittest.main()
