from contextlib import redirect_stdout
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from emfm.data.cross_platform import audit_platform_design
from emfm.data.download import sha256_file
from test_cellbench_task import fixture_data,protocol
import test_cellbench_task as fixture_module


class CrossPlatformDesignTests(unittest.TestCase):
    def data(self):
        records,fractions,counts=fixture_data();result={}
        for tech,repeats,genes in [('celseq2',2,['ENSG1','ENSG2','ENSG3']),('sortseq',3,['ENSG3','ENSG2','ENSG4'])]:
            rows=[]
            for record in records:
                for k in range(repeats):
                    name=record['cell_id']+'r'+str(k)
                    rows.append({**record,'cell_id':name,'source_metadata':{**record['source_metadata'],'cell_name':name}})
            result[tech]={'records':rows,'fractions':np.repeat(fractions,repeats,axis=0),
                'counts':sparse.csr_matrix(np.repeat(counts.toarray(),repeats,axis=0)),'gene_ids':np.array(genes)}
        return result

    def test_permuted_partial_genes_and_unequal_availability_remain_explicit(self):
        data=self.data();actual=audit_platform_design(data,protocol())
        self.assertEqual(actual['exact_shared_genes'],2);self.assertEqual(actual['matched_wells_each_platform'],64)
        self.assertTrue(actual['all_original_outer_folds_eligible']);self.assertFalse(actual['benchmark_frozen'])
        self.assertEqual(len(actual['matched_availability']),32)
        self.assertTrue(all(row['available_by_platform']=={'celseq2':2,'sortseq':3} for row in actual['matched_availability']))
        self.assertTrue(all(row['matched_wells_per_platform']==2 for row in actual['matched_availability']))
        changed=copy.deepcopy(data);changed['sortseq']['gene_ids']=changed['sortseq']['gene_ids'][::-1]
        self.assertEqual(audit_platform_design(changed,protocol())['exact_shared_gene_axis_sha256'],actual['exact_shared_gene_axis_sha256'])

    def test_duplicate_axes_invalid_original_annotations_and_missing_support_refuse(self):
        for fault in ('genes','ids','annotations','support'):
            data=self.data()
            if fault=='genes':data['sortseq']['gene_ids'][1]=data['sortseq']['gene_ids'][0]
            elif fault=='ids':data['sortseq']['records'][1]['cell_id']=data['sortseq']['records'][0]['cell_id']
            elif fault=='annotations':data['sortseq']['records'][0]['source_metadata']['H1975_prop']='0.9'
            else:data['sortseq']['gene_ids']=np.array(['other1','other2','other3'])
            with self.assertRaises(ValueError):audit_platform_design(data,protocol())

    def test_complete_synthetic_controller_records_source_and_hashes_before_no_freeze(self):
        script=Path(__file__).resolve().parents[1]/'scripts/audit_cross_platform_design.py'
        spec=importlib.util.spec_from_file_location('tiny_cross_design',script)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        for bad_exit in (False,True):
            with fixture_module.CellbenchTaskEntryTests().fixture(bad_exit=bad_exit):
                with patch('sys.argv',['audit','--protocol','protocol.json','--run-id','tiny']),redirect_stdout(io.StringIO()):
                    if bad_exit:
                        with self.assertRaises(ValueError):module.main()
                        self.assertFalse(Path('runs/data-audits/tiny').exists());continue
                    module.main()
                output=Path('runs/data-audits/tiny');done=json.loads((output/'completed.json').read_text())
                report=json.loads((output/'audit.json').read_text());self.assertFalse(report['performance_observed'])
                self.assertEqual(report['exact_shared_genes'],3);self.assertFalse(done['benchmark_frozen'])
                self.assertEqual(sha256_file(output/'config.json'),done['config_sha256'])
                self.assertEqual(sha256_file(output/'audit.json'),done['artifacts']['audit.json']['sha256'])


if __name__=='__main__':unittest.main()
