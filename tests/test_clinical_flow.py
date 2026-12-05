import copy
import csv
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from emfm.data.clinical_flow import audit_original_flow_link,identifier_hash,prospective_donor_roles
from emfm.data.download import sha256_file

ROOT=Path(__file__).resolve().parents[1]


def fixture():
    ids=['GSM'+str(i) for i in range(6)];metadata=[{'GSM_rna':'GSM'+str(i),'Subject':'S'+str(i),'first':80-i,'second':70-i} for i in range(7)]
    x=np.asarray([[r['first']/100,r['second']/100] for r in metadata[:6]])
    plan={'targets':['one','two'],'original_metadata_flow_fields':['first','second'],
          'expected_counts':{'paired_subjects':6,'rna_samples':7},'expected_facs_id_sha256':identifier_hash(ids),
          'expected_rna_id_sha256':identifier_hash([r['GSM_rna'] for r in metadata]),'unpaired_rna_excluded_from_supervised_evaluation':['GSM6'],
          'target_gate':{'processed_facs_equals_original_metadata_divided_by':100,'absolute_tolerance':1e-12},
          'outer_split':{'folds':3,'namespace':'tiny|outer|','expected_query_subjects_per_fold':2},
          'inner_split':{'folds':2,'namespace':'tiny|inner|'},'label_budget':{'primary':4,'secondary':[3],'namespace':'tiny|budget|'}}
    return ids,metadata,x,plan


class ClinicalFlowTests(unittest.TestCase):
    def test_exact_units_reordering_and_non_simplex_observables_retained(self):
        ids,meta,x,plan=fixture();report,subjects=audit_original_flow_link(ids,['one','two'],x,meta,plan)
        self.assertTrue(report['original_percent_link_verified']);self.assertEqual(report['maximum_absolute_difference'],0)
        self.assertTrue(np.all(x.sum(axis=1)>1))
        perm=[4,1,5,0,3,2]
        changed,other=audit_original_flow_link([ids[i] for i in perm],['two','one'],x[perm][:,::-1],meta[::-1],plan)
        self.assertTrue(changed['original_percent_link_verified']);self.assertEqual(other,subjects)
        self.assertEqual(prospective_donor_roles(subjects,plan),prospective_donor_roles(other,plan))

    def test_source_value_mismatch_is_a_failed_gate_not_silent_renormalization(self):
        ids,meta,x,plan=fixture();x[1,0]+=.02;report,_=audit_original_flow_link(ids,['one','two'],x,meta,plan)
        self.assertFalse(report['original_percent_link_verified']);self.assertEqual(report['mismatched_scalar_readouts'],1)
        self.assertAlmostEqual(report['maximum_absolute_difference'],.02)

    def test_invalid_axes_missing_values_duplicate_subjects_and_units_refuse(self):
        for fault in ('ids','targets','nan','negative','missing','subject','unit'):
            with self.subTest(fault=fault):
                ids,meta,x,plan=fixture();names=['one','two']
                if fault=='ids':ids[1]=ids[0]
                if fault=='targets':names=['one','other']
                if fault=='nan':x[0,0]=np.nan
                if fault=='negative':x[0,0]=-.1
                if fault=='missing':meta[0]['first']='NA'
                if fault=='subject':meta[1]['Subject']=meta[0]['Subject']
                if fault=='unit':plan['target_gate']['processed_facs_equals_original_metadata_divided_by']=1
                with self.assertRaises(ValueError):audit_original_flow_link(ids,names,x,meta,plan)

    def test_every_label_budget_and_inner_split_excludes_outer_query_subjects(self):
        ids,meta,x,plan=fixture();_,subjects=audit_original_flow_link(ids,['one','two'],x,meta,plan)
        folds=prospective_donor_roles(subjects,plan);self.assertEqual(len(folds),3)
        self.assertEqual(sorted(s for f in folds for s in f['query']),sorted(ids))
        for fold in folds:
            query=set(fold['query']);self.assertEqual(len(query),2)
            for budget in fold['label_budgets']:
                selected=set(budget['selected_ids']);self.assertEqual(len(selected),budget['subjects_with_observed_labels']);self.assertFalse(query&selected)
                for split in budget['inner']:
                    train=set(split['training']);validation=set(split['validation'])
                    self.assertFalse(train&validation);self.assertEqual(train|validation,selected)
        bad=copy.deepcopy(plan);bad['label_budget']['secondary']=[5]
        with self.assertRaises(ValueError):prospective_donor_roles(subjects,bad)

    def test_slurm_entry_binds_resources_and_preserves_failed_target_gate(self):
        spec=importlib.util.spec_from_file_location('tiny_flow_entry',ROOT/'scripts/audit_clinical_flow.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);previous=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory);data=Path('data/tiny');data.mkdir(parents=True)
                ids,meta,x,plan=fixture()
                files=['morandini_counts.rds','morandini_facs.rds','linsley_purified_counts.rds','linsley_purified_pure_cell_type.rds']
                for name in files:(data/name).write_bytes(('synthetic '+name).encode())
                with (data/'morandini_meta.tsv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(meta[0]),delimiter='\t');writer.writeheader();writer.writerows(meta)
                assets=[{'filename':name,'size':(data/name).stat().st_size,'sha256':sha256_file(data/name)} for name in files]
                Path('manifest.json').write_text(json.dumps({'assets':assets}))
                metadata_asset={'filename':'morandini_meta.tsv','size':(data/'morandini_meta.tsv').stat().st_size,'sha256':sha256_file(data/'morandini_meta.tsv')}
                Path('original.json').write_text(json.dumps({'asset':metadata_asset}))
                plan.update(source_manifest='manifest.json',source_manifest_sha256=sha256_file('manifest.json'),original_metadata_manifest='original.json',
                            resources=[*files,'morandini_meta.tsv'],audit_output_reservation={'reserve_bytes':4823859200,'maximum_output_bytes':1048576,'scratch_bytes':67108864})
                Path('protocol.json').write_text(json.dumps(plan))
                for mismatch in (False,True):
                    stream=io.StringIO();writer=csv.writer(stream,delimiter='\t');writer.writerow(['sample_id','one','two'])
                    for i,s in enumerate(ids):writer.writerow([s,x[i,0]+(.01 if mismatch and i==0 else 0),x[i,1]])
                    name='bad' if mismatch else 'good';argv=['audit','--protocol','protocol.json','--directory','data/tiny','--rscript','Rscript','--run-id',name]
                    with patch.dict(os.environ,SLURM_JOB_ID='tiny',EMFM_JOB_SOURCE_COMMIT='a'*40),patch('sys.argv',argv), \
                         patch('subprocess.run',return_value=types.SimpleNamespace(stdout=stream.getvalue(),stderr='')), \
                         patch('shutil.disk_usage',return_value=types.SimpleNamespace(free=2**40)):
                        with patch('sys.stdout',io.StringIO()):module.main()
                    out=Path('runs/data-audits')/name;done=json.loads((out/'completed.json').read_text())
                    self.assertEqual(done['target_link_verified'],not mismatch);self.assertFalse(done['model_fit_performed'])
                    self.assertEqual((out/'donor-roles.json').exists(),not mismatch);self.assertEqual(done['config_sha256'],sha256_file(out/'config.json'))
                    for key,value in done['artifacts'].items():self.assertEqual(value['sha256'],sha256_file(out/key))
            finally:os.chdir(previous)


if __name__=='__main__':unittest.main()
