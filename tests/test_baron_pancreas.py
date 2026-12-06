import copy
import csv
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
import numpy as np
from emfm.data.baron_pancreas import audit_baron_archive

ROOT=Path(__file__).resolve().parents[1]


class BaronAuditTests(unittest.TestCase):
    def archive(self,path,*,modify=None,duplicate=False,unsafe=False,truncated=False,missing=False):
        plan=json.loads((ROOT/'configs/deconvolution-baron-audit-v1.json').read_text());plan.update(minimum_source_cells=2,chunk_cells=2)
        with tarfile.open(path,'w') as output:
            for i,sample in enumerate(plan['samples']):
                if missing and i==3:continue
                header=['','barcode','assigned_cell_type','G1','G2','G3']
                rows=[['1','AA','alpha',5,1,0],['2','AA','alpha',6,0,1],['3','BB','beta',0,5,1],['4','BB','beta',0,6,1]]
                if modify is not None:modify(i,header,rows)
                text=io.StringIO(newline='');writer=csv.writer(text);writer.writerow(header);writer.writerows(rows);payload=gzip.compress(text.getvalue().encode())
                if truncated and i==0:payload=payload[:-5]
                name=sample['accession']+'_human'+str(i+1)+'_umifm_counts.csv.gz'
                if unsafe and i==0:name='../'+name
                member=tarfile.TarInfo(name);member.size=len(payload);output.addfile(member,io.BytesIO(payload))
                if duplicate and i==0:output.addfile(member,io.BytesIO(payload))
            for i in [1,2]:
                # A mouse file need not even be parseable to prove it cannot enter human counts.
                member=tarfile.TarInfo('mouse'+str(i)+'.csv.gz');member.size=3;output.addfile(member,io.BytesIO(b'bad'))
        return plan

    def test_all_human_counts_labels_support_and_bare_barcode_duplicates_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'source.tar';plan=self.archive(path)
            counts,metadata,genes,audit=audit_baron_archive(path,plan)
            self.assertEqual(counts.shape,(16,3));self.assertEqual(genes,['G1','G2','G3'])
            np.testing.assert_array_equal(counts[0].toarray(),[[5,1,0]])
            self.assertEqual((audit['nonzero_entries'],audit['total_UMIs']),(32,104))
            self.assertTrue(audit['ready_for_conditional_RNA_source_benchmark']);self.assertFalse(audit['paired_conditions'])
            self.assertEqual(audit['eligible_common_types'],['alpha','beta'])
            self.assertEqual(metadata['condition'].unique().tolist(),['unpaired_baseline'])
            self.assertEqual(metadata['cell_id'].nunique(),16);self.assertEqual(metadata['source_cell_id'].nunique(),4)
            self.assertTrue(all(r['duplicate_barcodes_beyond_first']==2 for r in audit['source_samples']))

    def test_invalid_counts_fail_instead_of_normalizing_or_rounding(self):
        for value in [-1,.5,float('nan'),float('inf'),2**54]:
            with self.subTest(value=value),tempfile.TemporaryDirectory() as temporary:
                path=Path(temporary)/'source.tar'
                def modify(i,header,rows):
                    if i==0:rows[0][3]=value
                plan=self.archive(path,modify=modify)
                with self.assertRaises(ValueError):audit_baron_archive(path,plan)

    def test_missing_labels_and_zero_libraries_retain_cells_but_block_readiness(self):
        for scenario in ['missing','zero','numeric']:
            with self.subTest(scenario=scenario),tempfile.TemporaryDirectory() as temporary:
                path=Path(temporary)/'source.tar'
                def modify(i,header,rows):
                    if scenario=='missing' and i==0:rows[0][2]=''
                    if scenario=='zero' and i==0:rows[0][3:]=[0,0,0]
                    if scenario=='numeric':
                        for row in rows:row[2]='1' if row[2]=='alpha' else '2'
                plan=self.archive(path,modify=modify);counts,metadata,_,audit=audit_baron_archive(path,plan)
                self.assertEqual((counts.shape[0],len(metadata)),(16,16));self.assertFalse(audit['ready_for_conditional_RNA_source_benchmark'])

    def test_duplicate_cell_ids_gene_names_and_changed_axes_fail(self):
        for scenario in ['cell_ids','genes','axis']:
            with self.subTest(scenario=scenario),tempfile.TemporaryDirectory() as temporary:
                path=Path(temporary)/'source.tar'
                def modify(i,header,rows):
                    if scenario=='cell_ids' and i==0:rows[1][0]=rows[0][0]
                    if scenario=='genes' and i==0:header[4]=header[3]
                    if scenario=='axis' and i==1:header[4]='different_gene'
                plan=self.archive(path,modify=modify)
                with self.assertRaises(ValueError):audit_baron_archive(path,plan)

    def test_missing_duplicate_or_unsafe_human_members_rejected_and_CRC_checked(self):
        for option in ['missing','duplicate','unsafe','truncated']:
            with self.subTest(option=option),tempfile.TemporaryDirectory() as temporary:
                path=Path(temporary)/'source.tar';plan=self.archive(path,**{option:True})
                with self.assertRaises((ValueError,EOFError,OSError)):audit_baron_archive(path,plan)

    def test_frozen_support_threshold_is_explicit_and_CLI_rejects_nonSlurm(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'source.tar';plan=self.archive(path);plan['minimum_source_cells']=3
            _,_,_,audit=audit_baron_archive(path,plan)
            self.assertEqual(audit['eligible_common_types'],[]);self.assertFalse(audit['ready_for_conditional_RNA_source_benchmark'])
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,str(ROOT/'scripts/baron_pancreas/audit.py'),'--archive','absent','--download-receipt','absent',
            '--storage-root','absent','--run-id','tiny','--expected-source','a'*40],capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
