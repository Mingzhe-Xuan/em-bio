import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock
import h5py
import numpy as np
from scipy import sparse
from emfm.data.rna_age.assets import validate_asset,asset_directory
from emfm.data.rna_age.staging import stage_assets,fetch_range
from emfm.data.rna_age.source import verified_source
from emfm.data.rna_age.h5ad import audit_h5ad
from emfm.data.rna_age.tsv import audit_tsv_pair
from emfm.data.rna_age.matrix import relation_stats


def asset(raw):
    return {'id':'tiny','filename':'tiny.gz','bytes':len(raw),'url':'https://ftp.ncbi.nlm.nih.gov/geo/tiny.gz',
        'checksum_policy':'record_first_seen_SHA256_under_Slurm','published_sha256':None}


def writer(path,encoding='csr_matrix',*,duplicate_axis=False,fractional=False,bad_pointer=False):
    values=np.array([[2,0,1],[0,0,0],[1,3,0]],dtype=float)
    if fractional:values[0,0]=1.25
    with h5py.File(path,'w') as f:
        for name,labels in [('obs',['a','a' if duplicate_axis else 'b','c']),('var',['g1','g2','g3'])]:
            g=f.create_group(name);g.attrs['_index']='_index';g.create_dataset('_index',data=np.array(labels,dtype=h5py.string_dtype()))
        cat=f['obs'].create_group('cell_type');cat.create_dataset('categories',data=np.array(['T','B'],dtype=h5py.string_dtype()));cat.create_dataset('codes',data=[0,-1,1])
        f['obs'].create_dataset('animal',data=np.array(['mouse1']*3,dtype=h5py.string_dtype()))
        def matrix(parent,key,array):
            if encoding=='dense':parent.create_dataset(key,data=array);return
            sp=sparse.csr_matrix(array) if encoding=='csr_matrix' else sparse.csc_matrix(array)
            g=parent.create_group(key);g.attrs['encoding-type']=encoding;g.attrs['shape']=sp.shape
            g.create_dataset('data',data=sp.data);g.create_dataset('indices',data=sp.indices)
            pointers=sp.indptr.copy()
            if bad_pointer:pointers[-1]+=1
            g.create_dataset('indptr',data=pointers)
        matrix(f,'X',values);layers=f.create_group('layers');matrix(layers,'new',values*.25);matrix(layers,'total',values)
        f.create_group('uns').create_dataset('images_do_not_read',data=h5py.Empty('f'))
        f.create_group('obsm').create_dataset('ignored',data=h5py.Empty('f'))


class RnaAgeDataTests(unittest.TestCase):
    def test_frozen_asset_no_invented_checksum_or_other_host(self):
        a=asset(b'abc');validate_asset(a)
        for change in [{'url':'https://evil.example/geo/tiny.gz'},{'filename':'../tiny.gz'},{'published_sha256':'a'*64},{'bytes':0},{'id':'../outside'}]:
            with self.assertRaises(ValueError):validate_asset({**a,**change})

    def test_resumable_chunks_whole_sha_gzip_and_first_seen_are_distinct(self):
        plain=b'gene\tcell\ng1\t3\n';raw=gzip.compress(plain);a=asset(raw)
        fetch=Mock(side_effect=lambda u,s,e,t:(raw[s:e+1],{'etag':'one','last_modified':'date'}))
        with tempfile.TemporaryDirectory() as d:
            first=stage_assets(d,[a],chunk_bytes=10,byte_budget=10,fetch=fetch)
            self.assertFalse(first['all_exact_lengths_staged']);self.assertFalse((Path(d)/'tiny'/'first-seen-source.json').exists())
            second=stage_assets(d,[a],chunk_bytes=10,byte_budget=1000,fetch=fetch)
            self.assertTrue(second['all_exact_lengths_staged']);calls=fetch.call_count
            stage_assets(d,[a],chunk_bytes=10,byte_budget=1000,fetch=fetch);self.assertEqual(calls,fetch.call_count)
            p,provenance=verified_source(d,a,max_uncompressed_bytes=100)
            self.assertEqual(p.read_bytes(),plain);self.assertTrue(provenance['source']['first_seen_SHA_is_TOFU'])
            self.assertFalse(provenance['source']['independent_publisher_checksum_verified'])
            self.assertEqual(provenance['source']['source_sha256'],hashlib.sha256(raw).hexdigest())
            self.assertEqual(verified_source(d,a,max_uncompressed_bytes=100)[0],p)
            p.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'frozen SHA'):verified_source(d,a,max_uncompressed_bytes=100)

    def test_changed_validator_and_chunk_tamper_fail_closed(self):
        raw=gzip.compress(b'abc');a=asset(raw)
        with tempfile.TemporaryDirectory() as d:
            stage_assets(d,[a],chunk_bytes=10,byte_budget=10,fetch=lambda u,s,e,t:(raw[s:e+1],{'etag':'one'}))
            with self.assertRaisesRegex(ValueError,'changed'):stage_assets(d,[a],chunk_bytes=10,byte_budget=1000,fetch=lambda u,s,e,t:(raw[s:e+1],{'etag':'two'}))
            stage_assets(d,[a],chunk_bytes=10,byte_budget=1000,fetch=lambda u,s,e,t:(raw[s:e+1],{'etag':'one'}))
            p=next((Path(d)/'tiny').glob('*.chunk'));p.write_bytes(b'X'*p.stat().st_size)
            with self.assertRaisesRegex(ValueError,'chunk SHA'):verified_source(d,a,max_uncompressed_bytes=100)
            with self.assertRaisesRegex(ValueError,'refusing overwrite'):verified_source(d,a,max_uncompressed_bytes=100)

    def test_gzip_crc_and_decompression_cap_are_checked(self):
        for raw,cap in [(gzip.compress(b'abc')[:-2]+b'zz',100),(gzip.compress(b'x'*100),10)]:
            with self.subTest(cap=cap),tempfile.TemporaryDirectory() as d:
                a=asset(raw);stage_assets(d,[a],chunk_bytes=1000,byte_budget=1000,fetch=lambda u,s,e,t:(raw[s:e+1],{}))
                with self.assertRaises((OSError,EOFError,ValueError)):verified_source(d,a,max_uncompressed_bytes=cap)

    def test_exact_HTTP_range_and_TLS_guards(self):
        def response(command,**kwargs):
            self.assertEqual(command[command.index('--max-time')+1],'60')
            Path(command[command.index('--output')+1]).write_bytes(b'abc')
            Path(command[command.index('--dump-header')+1]).write_text('HTTP/1.1 206 Partial\nContent-Range: bytes 2-4/8\nETag: "one"\n')
            return subprocess.CompletedProcess(command,0,'206\thttps://ftp.ncbi.nlm.nih.gov/tiny.gz','')
        kwargs={'socks_proxy':'socks5h://127.0.0.1:1080','http_proxy':'http://127.0.0.1:7897','runner':response}
        raw,metadata=fetch_range('https://ftp.ncbi.nlm.nih.gov/tiny.gz',2,4,8,**kwargs)
        self.assertEqual(raw,b'abc');self.assertEqual(metadata['etag'],'"one"')
        with self.assertRaisesRegex(ValueError,'range'):fetch_range('https://ftp.ncbi.nlm.nih.gov/tiny.gz',1,3,8,**kwargs)
        with self.assertRaises(ValueError):fetch_range('https://ftp.ncbi.nlm.nih.gov/tiny.gz',2,4,8,**{**kwargs,'socks_proxy':'socks5h://0.0.0.0:1080'})
        def timeout(command,**kwargs):raise subprocess.CalledProcessError(28,command,stderr='timed out with 3000000 bytes received')
        with self.assertRaisesRegex(RuntimeError,'3000000 bytes'):fetch_range('https://ftp.ncbi.nlm.nih.gov/tiny.gz',2,4,8,**{**kwargs,'runner':timeout})

    def test_dense_CSR_CSC_schema_and_annotations_without_images(self):
        for encoding in ['dense','csr_matrix','csc_matrix']:
            with self.subTest(encoding=encoding),tempfile.TemporaryDirectory() as d:
                p=Path(d)/'a.h5ad';writer(p,encoding)
                r=audit_h5ad(p,relations=[{'kind':'subset','channels':['layers/new','layers/total']},{'kind':'subset','channels':['layers/missing','X']}])
                self.assertTrue(r['numeric_axes_integrity_passed']);self.assertEqual(r['matrices']['X']['zero_cell_libraries'],1)
                self.assertEqual(r['obs_columns']['cell_type']['missing'],1);self.assertEqual(r['obs_columns']['animal']['values'],['mouse1'])
                self.assertTrue(r['declared_relations'][0]['passed']);self.assertFalse(r['declared_relations'][1]['checked'])
                self.assertFalse(r['benchmark_ready']);self.assertFalse(r['labelling_calibration_verified'])

    def test_duplicate_axes_fractional_and_invalid_sparse_are_not_silently_cleaned(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.h5ad';writer(p,duplicate_axis=True,fractional=True)
            r=audit_h5ad(p);self.assertFalse(r['numeric_axes_integrity_passed']);self.assertEqual(r['cell_axis']['duplicates'],1)
            self.assertFalse(r['matrices']['X']['raw_integer_count_compatible'])
            writer(p,bad_pointer=True)
            with self.assertRaisesRegex(ValueError,'pointers'):audit_h5ad(p)
            writer(p)
            with self.assertRaisesRegex(ValueError,'memory cap'):audit_h5ad(p,max_nnz=1)

    def test_unsigned_relation_arithmetic_and_nonfinite(self):
        a=np.array([[0,2]],dtype=np.uint8);b=np.array([[1,2]],dtype=np.uint8)
        self.assertTrue(relation_stats([a,b],'subset')['passed'])
        self.assertFalse(relation_stats([b,a],'subset')['passed'])
        self.assertTrue(relation_stats([a,b,a+b],'sum')['passed'])
        self.assertTrue(relation_stats([a,b,a,a+b+a],'sum')['passed'])
        self.assertTrue(relation_stats([a,a],'equal')['passed'])
        self.assertFalse(relation_stats([a,b],'equal')['passed'])
        self.assertFalse(relation_stats([np.array([[np.nan]]),np.ones((1,1))],'subset')['passed'])

    def test_TSV_quoted_axes_fractional_and_excess_are_retained(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'new';b=Path(d)/'total'
            a.write_text('"gene"\t"c1"\t"c2"\n"g1"\t0.5\t3\n"g2"\t0\t0\n');b.write_text('gene\tc1\tc2\ng1\t1\t2\ng2\t0\t0\n')
            r=audit_tsv_pair(a,b);self.assertTrue(r['numeric_axes_integrity_passed']);self.assertEqual(r['channels']['new']['fractional_entries'],1)
            self.assertFalse(r['new_le_total']['passed']);self.assertEqual(r['new_le_total']['violations'],1)
            self.assertFalse(r['benchmark_ready'])

    def test_TSV_unmatched_genes_duplicate_barcodes_and_invalid_values(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'a';b=Path(d)/'b';a.write_text('gene\tc1\ng1\t2\n');b.write_text('gene\tc1\ng2\t3\n')
            r=audit_tsv_pair(a,b);self.assertFalse(r['new_le_total']['checked']);self.assertFalse(r['unmatched_values_filled_with_zero'])
            a.write_text('gene\tc1\tc1\ng1\t2\t3\n')
            with self.assertRaisesRegex(ValueError,'duplicate cell'):audit_tsv_pair(a,b)
            a.write_text('gene\tc1\ng1\tnan\ng1\t-2\n')
            r=audit_tsv_pair(a,b);self.assertFalse(r['numeric_axes_integrity_passed']);self.assertEqual(r['channels']['new']['duplicate_gene_ids'],1)

    def test_TSV_cells_only_header_retains_first_barcode_and_rejects_bad_layout(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'a';b=Path(d)/'b'
            a.write_text('"cell1"\t"cell2"\ngene1\t1\t0\ngene2\t0\t1\n')
            b.write_text('gene\tcell1\tcell2\ngene1\t2\t0\ngene2\t0\t3\n')
            r=audit_tsv_pair(a,b);self.assertEqual(r['cells'],2);self.assertTrue(r['new_le_total']['passed'])
            self.assertEqual(r['header_layouts'],{'new':'cells_only_header','total':'leading_gene_id_header'})
            a.write_text('cell1\ngene1\t1\t2\t3\n')
            with self.assertRaisesRegex(ValueError,'header/data width'):audit_tsv_pair(a,b)
            a.write_text('gene\tcell1\n')
            with self.assertRaisesRegex(ValueError,'Empty TSV'):audit_tsv_pair(a,b)

    def test_sparse_duplicates_reported_and_source_immutable(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.h5ad';writer(p)
            with h5py.File(p,'a') as f:
                del f['X'];g=f.create_group('X');g.attrs['encoding-type']='csr_matrix';g.attrs['shape']=(3,3)
                g.create_dataset('data',data=[1,1]);g.create_dataset('indices',data=[0,0]);g.create_dataset('indptr',data=[0,2,2,2])
            before=p.read_bytes();r=audit_h5ad(p)
            self.assertEqual(r['matrices']['X']['duplicate_sparse_entries'],1);self.assertEqual(p.read_bytes(),before)

    def test_audit_CLI_requires_Slurm_before_any_data_access(self):
        import os
        env={k:v for k,v in os.environ.items() if k not in ('SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT')}
        result=subprocess.run([__import__('sys').executable,'scripts/rna_age/audit.py','--storage-root','/unavailable','--run-id','tiny','--expected-source','a'*40],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
