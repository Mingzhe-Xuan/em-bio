import copy
import csv
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

import test_clinical_flow as flow_fixture
from emfm.data.download import sha256_file
from emfm.data.clinical_flow import prospective_donor_roles
from emfm.data.clinical_flow_inputs import read_count_export,assemble_clinical_inputs

ROOT=Path(__file__).resolve().parents[1]


def fixture():
    ids,metadata,targets,plan=flow_fixture.fixture();genes=np.asarray(['NA','001','g2','g3','g4','g5'])
    rna={'counts':sparse.csr_matrix(np.arange(42).reshape(7,6)+1),'gene_ids':genes,'sample_ids':np.asarray([r['GSM_rna'] for r in metadata])}
    ref_ids=np.asarray(['REF'+str(i) for i in range(12)]);classes=['class-'+str(i//2) for i in range(12)]
    values=np.repeat(np.eye(6,dtype=np.int64)*100+1,2,axis=0)[:,::-1]
    reference={'counts':sparse.csr_matrix(values),'gene_ids':genes[::-1],'sample_ids':ref_ids}
    labels=[{'sample':str(s),'pure_cell_type':c} for s,c in zip(ref_ids,classes)][::-1]
    plan['expected_counts'].update(reference_libraries=12,raw_genes=6,reference_genes=6)
    plan['external_reference']={'class_sample_counts':{'class-'+str(i):2 for i in range(6)}}
    return rna,reference,labels,metadata,plan


def export(path,item):
    with Path(path).open('w',newline='') as f:
        writer=csv.writer(f,delimiter='\t');writer.writerow(['gene_id',*item['sample_ids']])
        for gene,values in zip(item['gene_ids'],item['counts'].toarray().T):writer.writerow([gene,*values])


class ClinicalFlowInputTests(unittest.TestCase):
    def test_literal_gene_ids_and_exact_count_orientation_roundtrip(self):
        rna,*_=fixture()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'counts.tsv';export(path,rna);loaded=read_count_export(path)
            self.assertEqual(loaded['gene_ids'].tolist(),rna['gene_ids'].tolist())
            self.assertEqual(loaded['sample_ids'].tolist(),rna['sample_ids'].tolist())
            np.testing.assert_array_equal(loaded['counts'].toarray(),rna['counts'].toarray())

    def test_invalid_count_values_duplicate_gene_and_duplicate_sample_axes_refuse(self):
        for text in ('gene_id\ta\ta\ng\t1\t2\n','gene_id\ta\ng\t1\ng\t2\n','gene_id\ta\ng\t-1\n','gene_id\ta\ng\t1.5\n','gene_id\ta\ng\tNaN\n',
                     'gene_id\ta\tb\ng\t1\n','gene_id\ta\ng\t9007199254740992\n',''):
            with self.subTest(text=text),tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'bad.tsv';path.write_text(text)
                with self.assertRaises(ValueError):read_count_export(path)

    def test_r_integer_scientific_notation_and_literal_ids_without_dataframe_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'counts.tsv';path.write_text('"gene_id"\t"sample"\n"NA"\t1e+06\n"001"\t0\n')
            result=read_count_export(path)
            self.assertEqual(result['gene_ids'].tolist(),['NA','001'])
            np.testing.assert_array_equal(result['counts'].toarray(),[[1000000,0]])

    def test_exact_reference_classes_common_gene_features_and_query_target_independence(self):
        rna,reference,labels,metadata,plan=fixture()
        x,r,axes,signature,roles=assemble_clinical_inputs(rna,reference,labels,metadata,plan)
        self.assertEqual(x.shape,(6,6));self.assertEqual(r.shape,(12,6));self.assertEqual(axes['observed_flow'].shape,(6,2))
        self.assertTrue(np.all(axes['observed_flow'].sum(axis=1)>1))
        np.testing.assert_allclose(signature['reference_signature'].sum(axis=0),1,atol=1e-15)
        self.assertTrue(np.all(signature['reference_signature']>0));self.assertEqual(len(roles),3)
        changed=copy.deepcopy(metadata)
        for row in changed:row['first']=10;row['second']=20
        other=assemble_clinical_inputs(rna,reference,labels,changed,plan)
        for key in signature:np.testing.assert_array_equal(signature[key],other[3][key])
        np.testing.assert_array_equal(x.toarray(),other[0].toarray());self.assertEqual(roles,other[4])
        self.assertFalse(np.array_equal(axes['observed_flow'],other[2]['observed_flow']))
        bad=copy.deepcopy(labels);bad[0]['pure_cell_type']='unknown'
        with self.assertRaises(ValueError):assemble_clinical_inputs(rna,reference,bad,metadata,plan)

    def test_slurm_cache_entry_exact_gate_sources_sparse_replay_and_temp_cleanup(self):
        path=ROOT/'scripts/prepare_clinical_flow_inputs.py';spec=importlib.util.spec_from_file_location('tiny_clinical_prepare',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);previous=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory);Path('logs').mkdir();data=Path('data/tiny');data.mkdir(parents=True)
                rna,reference,labels,metadata,protocol=fixture();files=['morandini_counts.rds','morandini_facs.rds','linsley_purified_counts.rds','linsley_purified_pure_cell_type.rds']
                for name in files:(data/name).write_bytes(('opaque synthetic '+name).encode())
                with (data/'morandini_meta.tsv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(metadata[0]),delimiter='\t');writer.writeheader();writer.writerows(metadata)
                assets=[{'filename':name,'size':(data/name).stat().st_size,'sha256':sha256_file(data/name)} for name in files]
                Path('source.json').write_text(json.dumps({'assets':assets}));original={'filename':'morandini_meta.tsv','size':(data/'morandini_meta.tsv').stat().st_size,'sha256':sha256_file(data/'morandini_meta.tsv')}
                Path('metadata.json').write_text(json.dumps({'asset':original}))
                protocol.update(source_manifest='source.json',source_manifest_sha256=sha256_file('source.json'),original_metadata_manifest='metadata.json',resources=[*files,'morandini_meta.tsv'])
                Path('protocol.json').write_text(json.dumps(protocol));gate=Path('gate');gate.mkdir()
                roles=prospective_donor_roles({r['GSM_rna']:r['Subject'] for r in metadata[:6]},protocol)
                (gate/'donor-roles.json').write_text(json.dumps(roles))
                gc={'commit':'b'*40,'job_id':'gate','protocol_sha256':sha256_file('protocol.json'),'verified_source_sha256':{a['filename']:a['sha256'] for a in [*assets,original]}}
                (gate/'config.json').write_text(json.dumps(gc));gd={**gc,'config_sha256':sha256_file(gate/'config.json'),'target_link_verified':True,'donor_roles_frozen':True,'model_fit_performed':False,
                    'artifacts':{'donor-roles.json':{'size':(gate/'donor-roles.json').stat().st_size,'sha256':sha256_file(gate/'donor-roles.json')}}}
                (gate/'completed.json').write_text(json.dumps(gd));Path('logs/job-gate-status.json').write_text(json.dumps({'job_id':'gate','source_commit':'b'*40,'exit_code':0}))
                plan={'protocol':'protocol.json','protocol_sha256':sha256_file('protocol.json'),'target_gate_directory':'gate','target_gate_config_sha256':gd['config_sha256'],
                      'signature_floor':1e-12,'reserve_bytes':4823859200,'maximum_output_bytes':64*1024**2,'scratch_bytes':64*1024**2}
                Path('plan.json').write_text(json.dumps(plan))
                def fake_r(command,**kwargs):
                    folder=Path(command[-1]);export(folder/'morandini_counts.rds.tsv',rna);export(folder/'linsley_purified_counts.rds.tsv',reference)
                    with (folder/'reference-labels.tsv').open('w',newline='') as f:
                        writer=csv.DictWriter(f,fieldnames=['sample','pure_cell_type'],delimiter='\t');writer.writeheader();writer.writerows(labels)
                    return types.SimpleNamespace(stdout='',stderr='')
                argv=['prepare','--plan','plan.json','--directory','data/tiny','--rscript','Rscript','--run-id','tiny']
                with patch.dict(os.environ,SLURM_JOB_ID='tiny',EMFM_JOB_SOURCE_COMMIT='a'*40),patch('sys.argv',argv), \
                     patch('subprocess.run',side_effect=fake_r),patch('shutil.disk_usage',return_value=types.SimpleNamespace(free=2**40)),patch('builtins.print'):
                    module.main()
                out=Path('runs/clinical-flow-inputs/tiny');done=json.loads((out/'completed.json').read_text())
                self.assertTrue(done['count_cache_replay_verified']);self.assertFalse(done['model_prediction_fit_performed'])
                self.assertEqual(done['paired_subjects'],6);self.assertFalse(list(out.glob('source-counts-*')))
                np.testing.assert_array_equal(sparse.load_npz(out/'rna-counts.npz').toarray(),rna['counts'][:6].toarray())
                for name,a in done['artifacts'].items():self.assertEqual(a['sha256'],sha256_file(out/name))
                external=Path('external/clinical/tiny').resolve();external.mkdir(parents=True)
                storage={'root':str(external.parent.parent),'reserve_bytes':8*1024**3}
                storage_argv=[*argv[:-1],'external','--storage-root',str(external.parent.parent)]
                with patch.dict(os.environ,SLURM_JOB_ID='external',EMFM_JOB_SOURCE_COMMIT='a'*40),patch('sys.argv',storage_argv), \
                     patch('subprocess.run',side_effect=fake_r),patch('shutil.disk_usage',return_value=types.SimpleNamespace(free=2**40)),patch('builtins.print'), \
                     patch('emfm.infrastructure.persistent_workspace.validated_persistent_root',return_value=external.parent.parent), \
                     patch('emfm.infrastructure.persistent_workspace.persistent_task_output',return_value=(external,storage)) as reserve:
                    module.main()
                reserve.assert_called_once()
                self.assertEqual(reserve.call_args.args[2:4],('clinical-flow-inputs','external'))
                external_done=json.loads((external/'completed.json').read_text())
                self.assertEqual(external_done['persistent_storage'],storage)
                self.assertFalse(Path('runs/clinical-flow-inputs/external').exists())
                (gate/'completed.json').write_text(json.dumps({**gd,'target_link_verified':False}))
                argv[-1]='refuse'
                with patch.dict(os.environ,SLURM_JOB_ID='tiny',EMFM_JOB_SOURCE_COMMIT='a'*40),patch('sys.argv',argv),patch('subprocess.run') as run:
                    with self.assertRaises(ValueError):module.main()
                    run.assert_not_called()
            finally:os.chdir(previous)


if __name__=='__main__':unittest.main()
