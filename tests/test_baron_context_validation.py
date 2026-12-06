import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy import sparse
from emfm.data.baron_pancreas.benchmark import training_reference
from emfm.evaluation.baron_context_validation import run_baron_context_validation

ROOT=Path(__file__).resolve().parents[1]


class BaronContextValidationTests(unittest.TestCase):
    def fixture(self):
        plan=json.loads((ROOT/'configs/deconvolution-baron-context-validation-v1.json').read_text())
        plan.update(types=['alpha','beta','delta'],minimum_source_cells=1,gene_selection={'identity_genes':4,'minimum_total':1})
        plan['fit_settings']['max_iterations']=100
        values=[];meta=[]
        for index,donor in enumerate(plan['donors']):
            for k,label in enumerate(plan['types']):
                row=np.array([3,3,3,2,2,2]);row[k]+=30;row[3+index%3]+=index+1
                values.append(row);meta.append({'donor':donor,'cell_type':label,'condition':'unpaired_baseline','cell_id':donor+'|'+label})
        return sparse.csr_matrix(values),pd.DataFrame(meta),plan,{'ready_for_conditional_RNA_source_benchmark':True,'paired_conditions':False,'eligible_common_types':plan['types'],'minimum_source_cells':1}

    def test_unpaired_training_reference_excludes_target_expression_and_has_correct_axes(self):
        counts,meta,plan,_=self.fixture();kwargs=dict(held_out='human1',types=plan['types'],**plan['gene_selection'],pseudocount=.5)
        reference,genes,audit=training_reference(counts,meta['donor'],meta['cell_type'],**kwargs)
        self.assertEqual(reference.shape,(4,3,3));self.assertNotIn('human1',audit['training_donors']);self.assertFalse(audit['paired_conditions_invented'])
        np.testing.assert_allclose(reference.sum(axis=0),1.,atol=1e-14)
        changed=counts.toarray();changed[:3]=changed[:3]*np.array([100,1,1,50,1,2])
        other=training_reference(sparse.csr_matrix(changed),meta['donor'],meta['cell_type'],**kwargs)
        np.testing.assert_array_equal(reference,other[0]);np.testing.assert_array_equal(genes,other[1])
        for bad in [{'held_out':'missing'},{'identity_genes':0},{'pseudocount':0}]:
            with self.assertRaises(ValueError):training_reference(counts,meta['donor'],meta['cell_type'],**{**kwargs,**bad})
        # Independent criterion is exactly the identity part of the old formula,
        # computed without creating a second condition or accessing the target.
        training=np.stack([counts[np.flatnonzero(meta['donor'].to_numpy()==d)].toarray().T for d in audit['training_donors']])
        normalized=training/training.sum(axis=1,keepdims=True)
        from scipy.special import xlogy
        identity=normalized.mean(axis=0);centre=identity.mean(axis=1,keepdims=True)
        score=xlogy(identity,identity/centre).sum(axis=1)
        np.testing.assert_array_equal(genes,np.sort(np.argsort(-score,kind='stable')[:4]))

    def test_complete48_attempts_all_donors_two_paid_seeds_and_failures_retained(self):
        counts,meta,plan,audit=self.fixture()
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'new';output.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):summary=run_baron_context_validation(counts,meta,plan,audit,output)
            self.assertEqual((summary['actual_fits'],summary['prediction_rows'],summary['new_paid_family_seeds']),(48,48,8));self.assertEqual(summary['fit_exceptions'],0)
            self.assertEqual(len(summary['metrics']),12);self.assertEqual(len(summary['ECME_direct_agreement']),4);self.assertFalse(summary['same_cohort_hypothesis_selection'])
            self.assertTrue(all(len(r['donors'])==4 and len(r['per_type_RMSE'])==3 and len(r['leave_one_donor_out'])==4 for r in summary['metrics']))
            seeds=json.loads((output/'strict-family-seeds.json').read_text());self.assertEqual({r['family'] for r in seeds},{'templates','mean'});self.assertTrue(all(not r['selection_uses_target_truth'] for r in seeds))
            rows=[json.loads(line) for line in (output/'predictions.jsonl').read_text().splitlines()];self.assertTrue(all(not r['oracle'] and not r['target_pure_type_inputs_used_for_fit'] for r in rows))
            failed=Path(temporary)/'failed';failed.mkdir()
            with patch('emfm.evaluation.baron_context_validation.study.fit_strict_free',side_effect=RuntimeError('controlled failure')),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'Strict family seeds unavailable'):run_baron_context_validation(counts,meta,plan,audit,failed)
            result=json.loads((failed/'summary.json').read_text());self.assertEqual((result['actual_fits'],result['prediction_rows'],result['fit_exceptions']),(48,48,48))
            self.assertTrue(all(not r['passes_independent_gate'] for r in result['exploratory_gates']))
            with self.assertRaises(FileExistsError):run_baron_context_validation(counts,meta,plan,audit,output)

    def test_source_cohort_condition_support_and_nonSlurm_guards(self):
        counts,meta,plan,audit=self.fixture()
        with tempfile.TemporaryDirectory() as temporary:
            for i,(changed,changed_audit,message) in enumerate([
                (meta.assign(condition='fake_paired'),audit,'unpaired'),
                (meta.assign(cell_id='same'),audit,'metadata'),
                (meta,{**audit,'paired_conditions':True},'source audit'),
                (meta,{**audit,'eligible_common_types':['alpha','beta']},'source audit')]):
                output=Path(temporary)/str(i);output.mkdir()
                with self.assertRaisesRegex(ValueError,message):run_baron_context_validation(counts,changed,plan,changed_audit,output)
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,str(ROOT/'scripts/baron_context_validation/run.py')]
        for prefix in ['baron','validation']:command+=['--'+prefix+'-input','absent','--'+prefix+'-status','absent']
        command+=['--storage-root','absent','--run-id','tiny','--expected-source','a'*40]
        result=subprocess.run(command,capture_output=True,text=True,env=env);self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
