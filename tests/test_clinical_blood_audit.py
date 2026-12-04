from contextlib import redirect_stdout
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from emfm.data.clinical_blood_audit import inspect_resource,pair_sample_axes,summarize_clinical_inspections

ROOT=Path(__file__).resolve().parents[1]


class ClinicalBloodAuditTests(unittest.TestCase):
    def test_axis_direction_is_unambiguous_and_no_samples_or_classes_are_guessed(self):
        def item(rows,columns):
            return {'summary':{'kind':'numeric_matrix','nrow':str(len(rows)),'ncol':str(len(columns)),
                               'row_total_min':'1','row_total_max':'1'},'axes':{'rows':rows,'columns':columns}}
        counts=item(['g1','g2'],['s1','s2']);truth=item(['s2','s1'],['B','T'])
        actual=pair_sample_axes(counts,truth)
        self.assertEqual(actual['status'],'exact_sample_set');self.assertEqual(actual['facs_positions_in_count_order'],[1,0])
        self.assertEqual(actual['components'],['B','T']);self.assertFalse(actual['fraction_target_verified'])
        self.assertEqual(pair_sample_axes(counts,item(['s1','s1'],['B','T']))['status'],'invalid_or_missing_matrix_axes')
        self.assertEqual(pair_sample_axes(counts,item(['x','y'],['B','T']))['status'],'no_sample_identifiers_match')
        self.assertEqual(pair_sample_axes(counts,item(['s1','x'],['s2','T']))['status'],'ambiguous_sample_axis')
        partial=pair_sample_axes(counts,item(['s1','s3'],['B','T']))
        self.assertEqual(partial['count_samples_without_facs'],['s2']);self.assertEqual(partial['facs_samples_without_counts'],['s3'])

    def rscript(self):
        r=shutil.which('Rscript')
        if not r:self.skipTest('Native R unavailable for synthetic resource tests')
        return r

    def fixture(self,root):
        root=Path(root);data=root/'data/clinical-blood';data.mkdir(parents=True)
        script=root/'tiny_fixture.R'
        script.write_text('''args<-commandArgs(TRUE);p<-args[1]
genes<-c("ENSG1","ENSG2","ENSG3")
for (cohort in c("morandini","hoek","finotello")) {
 ids<-paste0(cohort,c("1","2"));x<-matrix(1:6,3,dimnames=list(genes,ids))
 y<-matrix(c(.2,.8,.3,.7),2,dimnames=list(c("B","T"),rev(ids)))
 if(cohort=="morandini") {saveRDS(as.data.frame(x),file.path(p,paste0(cohort,"_counts.rds")));saveRDS(y,file.path(p,paste0(cohort,"_facs.rds")))}
 else {write.csv(x,file.path(p,paste0(cohort,"_counts.csv")));write.csv(t(y)*100,file.path(p,paste0(cohort,"_facs.csv")))}
}
x<-matrix(1:6,3,dimnames=list(genes,c("pure1","pure2")))
saveRDS(x,file.path(p,"linsley_purified_counts.rds"));saveRDS(setNames(c("B","T"),colnames(x)),file.path(p,"linsley_purified_pure_cell_type.rds"))
''')
        env=dict(os.environ);env['LC_ALL']='C'
        subprocess.run([self.rscript(),'--vanilla',str(script),str(data)],check=True,capture_output=True,env=env)
        assets=[]
        for i,path in enumerate(sorted(data.iterdir())):
            value=path.read_bytes();assets.append({'filename':path.name,'size':len(value),'sha256':hashlib.sha256(value).hexdigest(),
                'publisher_md5':hashlib.md5(value).hexdigest(),'file_id':i+1,'url':f'https://ndownloader.figshare.com/files/{i+1}'})
        manifest=root/'manifest.json';manifest.write_text(json.dumps({'assets':assets}))
        return data,manifest

    def test_native_R_numeric_and_named_vector_preserve_original_data_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data,_=self.fixture(root)
            counts=inspect_resource(data/'morandini_counts.rds',self.rscript(),root/'counts-inspect')
            self.assertEqual(counts['summary']['kind'],'numeric_matrix');self.assertEqual(counts['summary']['object_class'],'data.frame')
            self.assertEqual(counts['summary']['noninteger_fraction'],'0');self.assertEqual(counts['axes']['rows'],['ENSG1','ENSG2','ENSG3'])
            labels=inspect_resource(data/'linsley_purified_pure_cell_type.rds',self.rscript(),root/'labels-inspect')
            self.assertEqual(labels['axes']['labels'],['B','T']);self.assertEqual(labels['axes']['names'],['pure1','pure2'])
            with self.assertRaises(FileExistsError):inspect_resource(data/'morandini_counts.rds',self.rscript(),root/'counts-inspect')
            path=root/'missing.csv';path.write_text('gene,s1,s2\ng1,0.5,NA\ng2,-1,2\n')
            diagnostics=inspect_resource(path,self.rscript(),root/'missing-inspect')['summary']
            self.assertEqual(diagnostics['nonfinite'],'1');self.assertEqual(diagnostics['negative'],'1')
            self.assertEqual(diagnostics['row_total_min'],'NA');self.assertGreater(float(diagnostics['noninteger_fraction']),0)

    def test_full_synthetic_controller_records_all_artifacts_and_refuses_corrupt_source(self):
        spec=importlib.util.spec_from_file_location('clinical_audit_cli',ROOT/'scripts/audit_clinical_blood.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data,manifest=self.fixture(root);previous=Path.cwd()
            try:
                os.chdir(root)
                argv=['audit','--manifest',str(manifest),'--rscript',self.rscript(),'--run-id','tiny']
                with patch.dict(os.environ,{'SLURM_JOB_ID':'synthetic','EMFM_JOB_SOURCE_COMMIT':'a'*40}),patch('sys.argv',argv),redirect_stdout(io.StringIO()):
                    with patch('emfm.data.download.curl_chunk',side_effect=AssertionError('No network with verified synthetic assets')):module.main()
                output=Path('runs/data-audits/tiny');done=json.loads((output/'completed.json').read_text());report=json.loads((output/'audit.json').read_text())
                self.assertFalse(done['benchmark_frozen']);self.assertEqual(len(done['source_resources']),8)
                self.assertEqual(report['cohorts']['morandini']['facs_sample_axis'],'columns')
                self.assertEqual(report['cohorts']['hoek']['numeric_total_hint'],'observed_totals_100')
                self.assertEqual(report['cohorts']['morandini']['numeric_total_hint'],'observed_totals_one')
                self.assertTrue(report['reference']['label_names_match_samples']);self.assertFalse(report['reference']['class_mapping_verified'])
                for name,asset in done['artifacts'].items():
                    value=(output/name).read_bytes();self.assertEqual(len(value),asset['size']);self.assertEqual(hashlib.sha256(value).hexdigest(),asset['sha256'])
                first=data/'finotello_counts.csv';value=first.read_bytes();first.write_bytes(bytes([value[0]^1])+value[1:])
                with patch.dict(os.environ,{'SLURM_JOB_ID':'synthetic','EMFM_JOB_SOURCE_COMMIT':'a'*40}),patch('sys.argv',argv[:-1]+['bad']),redirect_stdout(io.StringIO()):
                    with self.assertRaises(ValueError):module.main()
                self.assertFalse(Path('runs/data-audits/bad').exists())
            finally:os.chdir(previous)

    def test_explicit_label_table_uses_sample_column_and_rejects_missing_or_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data,_=self.fixture(root)
            script=root/'tables.R'
            script.write_text('''args<-commandArgs(TRUE);p<-args[1]
x<-data.frame(sample=c("pure2","pure1"),pure_cell_type=factor(c("T","B")),row.names=c("ignored1","ignored2"))
saveRDS(x,file.path(p,"table.rds"))
x$sample<-c("pure1","pure1");saveRDS(x,file.path(p,"duplicate.rds"))
x$sample<-c("pure1",NA);saveRDS(x,file.path(p,"missing_id.rds"))
x$sample<-c("pure1","pure2");x$pure_cell_type<-c("B",NA);saveRDS(x,file.path(p,"missing_label.rds"))
x$pure_cell_type<-c("B","");saveRDS(x,file.path(p,"empty_label.rds"))
names(x)<-c("unknown_id","unknown_label");saveRDS(x,file.path(p,"unknown.rds"))
''')
            subprocess.run([self.rscript(),'--vanilla',str(script),str(root)],check=True,capture_output=True)
            items={path.name:inspect_resource(path,self.rscript(),root/('inspect-'+path.name)) for path in data.iterdir()}
            for name in ('table','duplicate','missing_id','missing_label','empty_label','unknown'):
                item=inspect_resource(root/(name+'.rds'),self.rscript(),root/('inspect-'+name))
                items['linsley_purified_pure_cell_type.rds']=item
                report=summarize_clinical_inspections(items)['reference']
                self.assertEqual(report['label_sample_pairing_verified'],name=='table',name)
                self.assertFalse(report['class_mapping_verified'])
                if name=='table':
                    self.assertEqual(item['summary']['kind'],'label_table')
                    self.assertEqual(item['axes']['names'],['pure2','pure1'])
                    self.assertEqual(item['axes']['labels'],['T','B'])
                    self.assertEqual(report['class_sample_counts'],{'B':1,'T':1})
                elif name=='unknown':self.assertEqual(item['summary']['kind'],'unsupported_object')
                else:self.assertEqual(report['class_sample_counts'],{})

    def test_optional_original_metadata_is_checked_before_R_and_keeps_repeated_donor_groups(self):
        spec=importlib.util.spec_from_file_location('clinical_metadata_cli',ROOT/'scripts/audit_clinical_blood.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data,manifest=self.fixture(root);previous=Path.cwd()
            metadata=data/'morandini_meta.tsv';fields=['Subject','Age','Sex','GSM_rna','SRR_rna','Monocytes','Granulocytes','Lymphocytes','B_Cells','NK_Cells','T_Cells','CD4_T_Cells','CD8_T_Cells']
            with metadata.open('w',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=fields,delimiter='\t');writer.writeheader()
                for number in (1,2):writer.writerow({**{name:'10' for name in fields},'Subject':'same-donor','Age':'35','Sex':'M','GSM_rna':f'morandini{number}','SRR_rna':f'run{number}'})
            source={'revision':'a'*40,'asset':{'filename':metadata.name,'url':'https://raw.githubusercontent.com/SunScript0/ATAC-clock/'+'a'*40+'/data/meta.tsv',
                    'size':metadata.stat().st_size,'sha256':hashlib.sha256(metadata.read_bytes()).hexdigest()}}
            source_path=root/'metadata-source.json';source_path.write_text(json.dumps(source))
            try:
                os.chdir(root)
                argv=['audit','--manifest',str(manifest),'--rscript',self.rscript(),'--run-id','metadata','--original-metadata-manifest',str(source_path)]
                volatile=root/'mock-shared-memory'/'metadata'
                with patch.dict(os.environ,{'SLURM_JOB_ID':'synthetic','EMFM_JOB_SOURCE_COMMIT':'a'*40}),patch('sys.argv',argv+['--shared-memory-output']),redirect_stdout(io.StringIO()):
                    with patch('emfm.infrastructure.audit_workspace.shared_audit_output',return_value=volatile),patch('emfm.data.download.curl_chunk',side_effect=AssertionError('No actual network for tiny fixtures')):module.main()
                report=json.loads((volatile/'audit.json').read_text())
                done=json.loads((volatile/'completed.json').read_text());self.assertTrue(done['ephemeral_output'])
                for name,asset in done['artifacts'].items():
                    value=(volatile/name).read_bytes();self.assertEqual(hashlib.sha256(value).hexdigest(),asset['sha256'])
                self.assertTrue(report['cohorts']['morandini']['donor_grouping_verified'])
                self.assertEqual(report['morandini_original_metadata']['unique_donors'],1)
                self.assertEqual(report['morandini_original_metadata']['repeated_donor_ids'],['same-donor'])
                self.assertFalse(report['donor_grouping_verified']);self.assertFalse(report['benchmark_frozen'])
                metadata.write_bytes(b'x'*metadata.stat().st_size)
                argv[argv.index('metadata')]='bad-metadata'
                with patch.dict(os.environ,{'SLURM_JOB_ID':'synthetic','EMFM_JOB_SOURCE_COMMIT':'a'*40}),patch('sys.argv',argv),redirect_stdout(io.StringIO()):
                    with patch('emfm.data.clinical_blood_audit.inspect_resource',side_effect=AssertionError('No R before metadata integrity')):
                        with self.assertRaises(ValueError):module.main()
                self.assertFalse(Path('runs/data-audits/bad-metadata').exists())
            finally:os.chdir(previous)
