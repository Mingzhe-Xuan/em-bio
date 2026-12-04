import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy import sparse
from emfm.data.geneformer_inputs import prepare_ensembl_counts,verify_native_install,original_task_blocks
from test_cellbench_task import fixture_data
from emfm.data.independent_mixture import cell_number_truth,independent_sample_axes
from test_independent_truth import synthetic_table


ROOT=Path(__file__).resolve().parents[1]


class GeneformerInputTests(unittest.TestCase):
    def test_exact_mixed_ids_conserve_original_libraries_and_merge_shared_columns(self):
        x=np.asarray([[10,20,30,40,50],[1,2,3,4,5]])
        prepared,genes,total,vocab,coverage=prepare_ensembl_counts(sparse.csr_matrix(x),
            ['ENSG1.2','A','ENSG3','unknown','OLD'],{'A':'ENSG1','OLD':'ENSG4'},
            {'ENSG1':'ENSG1','ENSG3':'ENSG5','ENSG4':'ENSG5'},{'ENSG1':3,'ENSG5':4,'<cls>':1})
        self.assertEqual(genes.tolist(),['ENSG1','ENSG3','ENSG4'])
        np.testing.assert_array_equal(prepared.toarray(),[[30,30,50],[3,3,5]])
        np.testing.assert_array_equal(total,[150,15]);np.testing.assert_array_equal(vocab['source_gene_to_feature'],[0,0,1,-1,1])
        np.testing.assert_allclose(coverage['mapped_library_fraction'],[110/150,11/15])
        for values,ids in ((x,['A']*5),(x+.1,['a','b','c','d','e']),(-x,['a','b','c','d','e'])):
            with self.assertRaises(ValueError):prepare_ensembl_counts(values,ids,{}, {}, {})

    def test_native_source_tampering_refused_before_tokenizer_construction(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);base=root/'installed';base.mkdir();payload=b'publisher original';(base/'tokenizer.py').write_bytes(payload)
            manifest={'repository':'ctheodoris/Geneformer','revision':'1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5',
                'assets':[{'path':'geneformer/tokenizer.py','size':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}]}
            p=root/'manifest.json';p.write_text(json.dumps(manifest));self.assertEqual(len(verify_native_install(base,p)['verified_installed_files']),1)
            (base/'tokenizer.py').write_bytes(b'changed');
            with self.assertRaisesRegex(ValueError,'integrity'):verify_native_install(base,p)

    def test_cellbench_all_measured_rows_and_pools_use_only_fold_pure_references(self):
        records,raw,counts=fixture_data()
        data={tech:{'records':records,'fractions':raw,'counts':counts,'gene_ids':np.asarray(['ENSG1','ENSG2','ENSG3'])} for tech in ('celseq2','sortseq')}
        with patch('emfm.data.cellbench_task.load_cellbench_cache',return_value=(data,{}, {'config_sha256':'synthetic'})):
            blocks,source=original_task_blocks('cellbench')
        self.assertEqual(len(blocks),2);self.assertEqual(source['source_config_sha256'],'synthetic')
        from emfm.data.cellbench_task import split_cellbench_records
        plan=json.loads((ROOT/'configs/cellbench-counts-pilot-v1.json').read_text())
        for block in blocks:
            self.assertEqual(block['kinds'].count('measured'),32);self.assertEqual(block['kinds'].count('reference-pooled'),12)
            self.assertEqual(block['sample_ids'][:32],[block['name']+':'+r['cell_id'] for r in records])
            for i,amount in enumerate(plan['held_amounts_pg']):
                fold=split_cellbench_records(records,raw,amount,plan['split']);refs=fold['roles']['reference']
                for k in range(3):np.testing.assert_array_equal(block['counts'][32+3*i+k].toarray(),counts[refs[fold['pure_components'][refs]==k]].sum(axis=0))

    def test_independent_all_measurements_and_exact_six_training_reference_pools(self):
        plan=json.loads((ROOT/'configs/independent-cellmix-v1.json').read_text())
        samples=[c+'_'+str(i) for c in ('Jurkat','Thp1','BT474','MCF7','T47D','hMSC') for i in (1,2,3)]
        samples+=['Mix'+str(m)+'_'+r for m in range(1,7) for r in 'abc']
        axes=independent_sample_axes(samples,cell_number_truth(synthetic_table()))
        values=np.rint(axes['labels']*10000+2)
        data={**axes,'values':values,'sample_ids':np.asarray(samples),'gene_ids':np.asarray(['ENSG'+str(i) for i in range(6)])}
        with patch('emfm.data.independent_task.load_independent_cache',return_value=(data,axes['folds'],{'config_sha256':'synthetic'})):
            blocks,_=original_task_blocks('gse220605')
        block=blocks[0];self.assertEqual(block['counts'].shape,(42,6));self.assertEqual(block['sample_ids'][:36],samples)
        self.assertEqual(block['kinds'],['measured']*36+['reference-pooled']*6)
        refs=axes['folds'][plan['mixtures'][0]]['reference']
        for k in range(6):np.testing.assert_array_equal(block['counts'][36+k].toarray().ravel(),values[refs[axes['pure_components'][refs]==k]].sum(axis=0))
