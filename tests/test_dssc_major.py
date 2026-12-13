import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment

from emfm.evaluation.dssc_major.core import prepare_arrays,rscript_call,csv_rows,select_parameters,validate_candidates
from emfm.evaluation.dssc_baseline.adapter import verified_author
from emfm.evaluation.dssc_major.certified import certified_pcc_search


def rscript():
    found=shutil.which('Rscript')
    if found:return found
    path=Path('F:/R-language/R-4.5.2/bin/Rscript.exe')
    return str(path) if path.exists() else None


class MajorSelectorTests(unittest.TestCase):
    def test_source_only_selectors_and_paper_code_endpoint_difference(self):
        plan=json.loads(Path('configs/dssc-major-v1.json').read_text())
        rows=[dict(folds=5,lambda1=0,lambda2=0,lambdaC=c,**{'PCC.C':score,'RMSE.T':err,'evaluation_MSE':100-score})
              for c,score,err in [(0,.5,1),(.1,.99,2),(10000,1,3)]]
        self.assertEqual(select_parameters(rows,'paper-pcc',plan)[0]['lambdaC'],10000)
        self.assertEqual(select_parameters(rows,'code-pcc',plan)[0]['lambdaC'],.1)
        self.assertEqual(select_parameters(rows,'paper-rmse',plan)[0]['lambdaC'],0)
        changed=copy.deepcopy(rows)
        for row in changed:row['evaluation_MSE']=-9999
        self.assertEqual(select_parameters(rows,'paper-pcc',plan),select_parameters(changed,'paper-pcc',plan))

    def test_grid_coverage_keeps_invalid_scores_but_rejects_missing_or_duplicate(self):
        plan=json.loads(Path('configs/dssc-major-v1.json').read_text())
        full=[dict(folds=5,lambda1=a,lambda2=b,lambdaC=c,**{'PCC.C':float('nan'),'RMSE.T':float('nan')})
              for a in plan['lambda_graph'] for b in plan['lambda_graph'] for c in plan['lambdaC_union']]
        quick=[dict(folds=2,lambda1=a,lambda2=b,lambdaC=c) for a in [0,.001] for b in [0,.001] for c in plan['lambdaC_quick']]
        validate_candidates(full+quick,plan)
        for bad in [full[:-1]+quick,full+quick+[full[0]]]:
            with self.assertRaisesRegex(ValueError,'Complete unique'):validate_candidates(bad,plan)


class MajorNativeTests(unittest.TestCase):
    def test_polynomial_assignment_matches_scipy_for_14_types(self):
        executable=rscript()
        if executable is None:self.skipTest('R absent')
        rng=np.random.default_rng(27);cost=rng.normal(size=(14,14))
        with tempfile.TemporaryDirectory(prefix='major-assignment-',dir='tmp') as directory:
            folder=Path(directory).relative_to(Path.cwd());np.savetxt(folder/'cost.tsv',cost,delimiter='\t')
            script=folder/'check.R'
            script.write_text("source('scripts/dssc_major/helpers.R')\na<-commandArgs(TRUE)\nx<-as.matrix(read.table(a[1]))\nwrite.table(assignment(x),a[2],row.names=FALSE,col.names=FALSE)\n")
            result=subprocess.run([executable,'--vanilla',str(script),str(folder/'cost.tsv'),str(folder/'assignment.tsv')],
                capture_output=True,text=True,encoding='utf-8',errors='replace',env={**os.environ,'LC_ALL':'C','LANG':'C'})
            self.assertEqual(result.returncode,0,result.stderr)
            got=np.loadtxt(folder/'assignment.tsv',dtype=int)-1
            rows,cols=linear_sum_assignment(cost)
            self.assertAlmostEqual(cost[np.arange(14),got].sum(),cost[rows,cols].sum(),places=10)

    def test_native_mask_filter_and_chunked_cv_exactly_match_unsplit_cv(self):
        executable=rscript();cache=Path('cache/structured-baseline-audit')
        if executable is None or not (cache/'dssc').exists():self.skipTest('R/source fixture absent')
        author=verified_author(cache,json.loads(Path('configs/structured-baseline-audit-v1.json').read_text()))
        rng=np.random.default_rng(17)
        reference=np.ones((18,3))
        for j in range(3):reference[j*6:(j+1)*6,j]=np.arange(20,26)
        source=sparse.csr_matrix(np.repeat(reference.T,2,axis=0));types=np.repeat(range(3),2)
        mix=rng.uniform(.1,1,(3,17));mix/=mix.sum(axis=0)
        x=(reference@mix).T*100;x[1:,0]=0
        settings=json.loads(Path('configs/dssc-comparison-v4.json').read_text())['preprocessing']
        with tempfile.TemporaryDirectory(prefix='major-native-',dir='tmp') as directory:
            folder=Path(directory);prepared=folder/'prepared'
            meta=prepare_arrays(x,source,types,3,settings,author,prepared,17,executable)
            with np.load(prepared/'panel.npz') as z:
                self.assertNotIn(0,z['positions'])
                self.assertTrue(np.all(z['retained']>0))
                np.testing.assert_allclose(z['reference'].sum(axis=0),1e6)
            self.assertLess(meta['retained_genes'],meta['candidate_genes'])
            common=[prepared.resolve(),5,20,1e-5,'0,0.001','0,0.001']
            rscript_call('search',author,folder/'unsplit',17,[*common,'0,1000'],executable)
            native=csv_rows(folder/'unsplit/cv.csv');chunked=[]
            for c in [0,1000]:
                out=folder/('chunk'+str(c));rscript_call('search',author,out,17,[*common,str(c)],executable)
                chunked.extend(csv_rows(out/'cv.csv'))
            key=lambda r:(r['lambda1'],r['lambda2'],r['lambdaC'])
            for a,b in zip(sorted(native,key=key),sorted(chunked,key=key)):
                self.assertEqual(a.keys(),b.keys())
                for name in a:np.testing.assert_allclose(a[name],b[name],equal_nan=True,atol=1e-12)
            small=json.loads(Path('configs/dssc-major-v1.json').read_text())
            small.update(lambda_graph=[0,.001],lambdaC_paper=[0,1000],lambdaC_code=[0,1000],
                         lambdaC_union=[0,1000],cv_max_iter=20,cv_tolerance=1e-5)
            bounded,proof=certified_pcc_search(prepared,author,folder/'certified',17,small,executable,workers=2)
            full=[{**r,'folds':5} for r in native]
            for name in ['paper-pcc','code-pcc']:
                self.assertEqual(select_parameters(bounded,name,small),select_parameters(full,name,small))
            rscript_call('fit',author,folder/'fit',17,[prepared.resolve(),20,1e-5,.001,.001,1000],executable)
            rscript_call('trace',author,folder/'trace',17,[prepared.resolve(),20,1e-5,.001,.001,1000,'5,20'],executable)
            for name in ['C.tsv','P.tsv']:
                np.testing.assert_allclose(np.loadtxt(folder/'fit'/name),np.loadtxt(folder/'trace'/name),atol=1e-12)
            trace=csv_rows(folder/'trace/fit.csv')
            self.assertEqual([r['cap'] for r in trace],[5,20])
            for row in trace:
                np.testing.assert_allclose(row['total_objective'],sum(row[k] for k in ['reconstruction','reference','sample','gene']),rtol=1e-12)
            x=np.loadtxt(prepared/'bulk.tsv');ref=np.loadtxt(prepared/'reference.tsv')
            c=np.loadtxt(folder/'trace/C.tsv');p=np.loadtxt(folder/'trace/P.tsv')
            sg=1/(2-np.corrcoef(x));ss=1/(2-np.corrcoef(x.T))
            expected=np.sum((x-c@p)**2)+1000*np.sum((c-ref)**2)+.001*np.sum((ss-p.T@p)**2)+.001*np.sum((sg-c@c.T)**2)
            np.testing.assert_allclose(trace[-1]['total_objective'],expected,rtol=1e-12)


if __name__=='__main__':unittest.main()
