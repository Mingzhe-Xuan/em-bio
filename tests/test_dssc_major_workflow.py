import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from emfm.evaluation.dssc_major.workflow import full_search,extend_predictions,original_state_rows
from emfm.evaluation.dssc_major.efficiency import gpga_geometry


class WorkflowTests(unittest.TestCase):
    def test_clinical_extension_preserves_14_type_axes_and_all_original_arrays(self):
        q=np.ones((3,14))/14
        original={'sample_ids':np.asarray(['a','b','c']),'type_names':np.asarray([str(i) for i in range(14)]),
                  'GPGA':q.copy(),'GPGA__qualified':np.ones(3,bool),'old_method':np.arange(42).reshape(3,14)}
        result=extend_predictions(original,{'DSSC-paper-pcc':(q.copy(),np.ones(3,bool))})
        for key in original:np.testing.assert_array_equal(result[key],original[key])
        result['GPGA'][0,0]=999
        self.assertEqual(original['GPGA'][0,0],1/14)
        for bad in [{'GPGA':(q,np.ones(3,bool))},{'DSSC-new':(q[:2],np.ones(3,bool))}]:
            with self.assertRaises(ValueError):extend_predictions(original,bad)

    def test_original_state_grid_replays_all_counts_and_rejects_tampering(self):
        x=np.arange(100).reshape(25,4)
        rows=[dict(strength=r,noise_seed=n,counts_sha256=hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest())
              for (r,n),a in zip([(r,n) for r in [0,.25,.5,.75,1] for n in [11,23,37,53,71]],x)]
        self.assertEqual(original_state_rows(rows,x,np.ones(25,bool)),rows)
        bad=x.copy();bad[7,0]+=1
        with self.assertRaisesRegex(ValueError,'hash'):original_state_rows(rows,bad,np.ones(25,bool))
        with self.assertRaisesRegex(ValueError,'Complete'):original_state_rows(rows[:-1],x,np.ones(25,bool))

    def test_paper_only_timing_grid_does_not_charge_code_extra_endpoint(self):
        plan=json.loads(Path('configs/dssc-major-v1.json').read_text())
        def fake(mode,author,out,seed,extra,rscript):
            out.mkdir(parents=True)
            refs=[float(s) for s in str(extra[-1]).split(',')]
            lines=['lambda1,lambda2,lambdaC,PCC.C,RMSE.T']
            for a in plan['lambda_graph']:
                for b in plan['lambda_graph']:
                    for c in refs:lines.append(f'{a},{b},{c},0.5,1')
            (out/'cv.csv').write_text('\n'.join(lines)+'\n')
            return .1
        with tempfile.TemporaryDirectory(dir='tmp') as directory,patch('emfm.evaluation.dssc_major.workflow.rscript_call',fake):
            rows,detail=full_search(Path(directory),None,Path(directory)/'search',1,plan,None,workers=2,paper_only=True)
            self.assertEqual(len(rows),216)
            self.assertEqual(detail['native_cv_fits'],1080)
            self.assertNotIn(.1,{r['lambdaC'] for r in rows})

    def test_technical_gpga_geometry_replays_actual_source_groups_and_original_partition(self):
        from scipy import sparse
        from emfm.evaluation.count_supported_programs.inputs import source_reference
        counts=[np.asarray([[3,5],[7,2],[1,4]],float),np.asarray([[2,6],[8,4],[3,9]],float)]
        groups=[['a','b'],['a','b']]
        ref,common=source_reference(counts,[.25,.25],group_names=groups)
        data={'source_types':np.asarray([0,0,1,1]),'source_groups':np.asarray(['a','b','a','b'])}
        source=sparse.csr_matrix(np.vstack([x.T for x in counts]));labels=np.asarray([0,1,0])
        item={'dataset':'gse220605','fold':'first','pseudocount':.5}
        def fake(reference,observed,plan,identity,**kwargs):
            self.assertEqual(identity,'geometry0');self.assertTrue(kwargs['allow_fractional_counts'])
            for x,y in zip(observed,counts):np.testing.assert_array_equal(x,y)
            np.testing.assert_allclose(kwargs['common_reference'],common)
            return {'count':labels.copy()},{},{'converged':True}
        with tempfile.TemporaryDirectory(dir='tmp') as directory:
            root=Path(directory)
            (root/'program-audits.json').write_text(json.dumps([{'first_fold':'first','geometry':'geometry0',
                'reference':{'actual_groups_by_type':groups}}]))
            np.savez_compressed(root/'program-references.npz',geometry0_reference=ref,geometry0_count=labels)
            with patch('emfm.evaluation.count_supported_programs.fitting.prepare_count_programs',fake):
                for learn in [True,False]:
                    r,parts=gpga_geometry(root,item,data,source,{},learn=learn)
                    np.testing.assert_array_equal(parts['count'],labels)
                    np.testing.assert_allclose(r,ref)


if __name__=='__main__':unittest.main()
