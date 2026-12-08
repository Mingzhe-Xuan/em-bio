import inspect,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy import sparse
from emfm.evaluation.state_mixture.generation import split_profiles,make_builder
from emfm.evaluation.fixed_rna_mechanism.generation import make_queries
from emfm.evaluation.fixed_rna_mechanism.study import run_case
from emfm.evaluation.fixed_rna_mechanism.inference import InferenceContext


def fixture():
    records=[];rows=[];genes=6
    for donor in ['q','source']:
        for state in ['ctrl','stim']:
            for label in ['a','b']:
                for replicate in range(4):
                    records.append({'cell_position':len(records),'donor':donor,'state':state,'type':label})
                    x=np.arange(1,genes+1)+replicate+int(label=='b')
                    if state=='stim':x=x.copy();x[0:2]*=4
                    rows.append(x)
    metadata=pd.DataFrame(records);matrix=sparse.csr_matrix(np.asarray(rows,np.int64))
    case={'dataset':'kang','donor':'q','case_id':'q|ctrl','genes':list(range(genes)),'types':['a','b']}
    fields={'donor':'donor','condition':'state','type':'type'}
    splits,audit=split_profiles(matrix,metadata,fields,case,['ctrl','stim'],seed=41)
    control=np.column_stack([np.asarray(matrix[np.flatnonzero((metadata.donor=='q')&(metadata.state=='ctrl')&(metadata.type==k))].sum(axis=0)).ravel() for k in case['types']])
    total=int(control.sum());truth=control.sum(axis=0)/total
    settings={'scenarios':['heldout_state_mixture'],'strengths':[0,.25,.5,.75,1],'noise_seeds':[11,23],
        'seed':20261210,'methods':['raw_free','shared_count4','shared_count_random4','emixed-rna','dwls-author-python','rna-sieve']}
    reference=np.full((genes,2,3),1/genes);labels=np.arange(genes)%4
    arguments=(reference,labels,control,control,truth,total,np.zeros(genes,int),settings,case['case_id'])
    return matrix,metadata,fields,case,splits,audit,arguments


class StateMixtureTests(unittest.TestCase):
    def test_splits_only_query_cells_disjoint_complete_and_order_invariant(self):
        matrix,metadata,fields,case,splits,audit,args=fixture()
        self.assertEqual(len(audit),4)
        for r in audit:
            a,b=set(r['response_cell_positions']),set(r['validation_cell_positions'])
            self.assertFalse(a&b);self.assertEqual(len(a),2);self.assertEqual(len(b),2)
            selected=metadata[(metadata.donor=='q')&(metadata.state==r['condition'])&(metadata.type==r['type'])]
            self.assertEqual(a|b,set(selected.cell_position));self.assertTrue(r['disjoint'])
        order=np.arange(len(metadata))[::-1]
        other,other_audit=split_profiles(matrix[order],metadata.iloc[order].reset_index(drop=True),fields,case,['ctrl','stim'],seed=41)
        self.assertEqual(audit,other_audit)
        for key in splits:self.assertTrue(np.array_equal(splits[key],other[key]))

    def test_missing_support_duplicate_identity_and_noninteger_counts_rejected(self):
        matrix,metadata,fields,case,splits,audit,args=fixture()
        bad=metadata.copy();bad.loc[0,'cell_position']=1
        with self.assertRaises(ValueError):split_profiles(matrix,bad,fields,case,['ctrl','stim'],seed=41)
        chosen=np.flatnonzero((metadata.donor=='q')&(metadata.state=='ctrl')&(metadata.type=='a'))
        keep=np.setdiff1d(np.arange(len(metadata)),chosen[1:])
        with self.assertRaisesRegex(ValueError,'Two actual cells'):split_profiles(matrix[keep],metadata.iloc[keep],fields,case,['ctrl','stim'],seed=41)
        broken=matrix.astype(float);broken.data[0]=.5
        with self.assertRaisesRegex(ValueError,'integer RNA'):split_profiles(broken,metadata,fields,case,['ctrl','stim'],seed=41)

    def test_exact_type_and_state_rna_quotas_all_strengths_and_true_endpoints(self):
        matrix,metadata,fields,case,splits,audit,args=fixture();builder=make_builder(splits,['ctrl','stim'],pseudocount=.5)
        queries,arrays=builder(*args)
        self.assertEqual(len(queries),10);budget=args[2].sum(axis=0)
        for q in queries:
            self.assertEqual(q['counts'].sum(),args[5]);self.assertEqual(q['actual_type_counts'],budget.tolist())
            states=np.asarray(q['actual_state_counts']);self.assertTrue(np.array_equal(states.sum(axis=1),budget))
            self.assertTrue(np.array_equal(np.asarray(q['truth']),budget/args[5]))
            self.assertFalse(q['learned_programs_used_by_generator']);self.assertFalse(q['response_half_used_for_query_generation'])
            rho=q['strength']
            self.assertTrue(np.all(np.abs(np.asarray(q['actual_stimulated_RNA_share_by_type'])-rho)<=1/budget))
            if rho==0:self.assertTrue(np.all(states[:,1]==0));self.assertEqual(q['expression_KL'],0)
            if rho==1:self.assertTrue(np.all(states[:,0]==0));self.assertGreater(q['expression_KL'],0)

    def test_generator_independent_of_learned_programs_and_response_measurement_half(self):
        matrix,metadata,fields,case,splits,audit,args=fixture()
        original,_=make_builder(splits,['ctrl','stim'],pseudocount=.5)(*args)
        changed={k:v.copy() for k,v in splits.items()};changed['response_stim'][0]*=99
        arguments=list(args);arguments[1]=np.array([20,10,20,10,20,10])
        new,arrays=make_builder(changed,['ctrl','stim'],pseudocount=.5)(*arguments)
        for a,b in zip(original,new):self.assertTrue(np.array_equal(a['counts'],b['counts']))
        first=make_builder(splits,['ctrl','stim'],pseudocount=.5)(*args)[1]
        self.assertFalse(np.array_equal(arrays['response_half_log2_direction'],first['response_half_log2_direction']))

    def test_generator_requires_original_type_budget_full_rho_grid_and_unique_seeds(self):
        *_,args=fixture();splits=fixture()[4];builder=make_builder(splits,['ctrl','stim'],pseudocount=.5)
        for change in ['truth','strengths','seeds']:
            values=list(args);settings=dict(args[7])
            if change=='truth':values[4]=np.array([.9,.1])
            elif change=='strengths':settings['strengths']=[0,.25,.5]
            else:settings['noise_seeds']=[11,11]
            values[7]=settings
            with self.assertRaises(ValueError):builder(*values)

    def test_optional_builder_uses_original_evaluator_and_no_generator_truth_enters_inference(self):
        matrix,metadata,fields,case,splits,audit,args=fixture()
        context=InferenceContext(args[0],{'count':args[1],'count_random':args[1]},np.full((6,2),1/6),
            sparse.csr_matrix(np.ones((6,6),int)),np.array([0,0,0,1,1,1]),np.array(['source']*6),np.array(['g'+str(i) for i in range(6)]))
        calls=[]
        def infer(y,seen,plan,providers,*,seed):
            self.assertIs(seen,context);self.assertFalse(hasattr(seen,'truth'));self.assertEqual(y.ndim,1)
            calls.append(y.copy())
            return {m:{'fit':{'converged':True,'weights':np.array([.4,.6]),'status':'synthetic'},'wall_seconds':0} for m in args[7]['methods']}
        with tempfile.TemporaryDirectory() as directory,patch('emfm.evaluation.fixed_rna_mechanism.study.infer_query',side_effect=infer):
            result=run_case(case,context,args[2],args[3],args[4],args[6],args[7],{}, {},directory,
                input_audit={'synthetic':True},query_builder=make_builder(splits,['ctrl','stim'],pseudocount=.5))
            rows=json.loads((Path(directory)/'query-results.json').read_text())
        self.assertEqual(result['queries'],10);self.assertEqual(len(rows),60)
        self.assertTrue(all(not r['query_truth_used_for_inference'] for r in rows));self.assertGreater(len(calls),0)
        self.assertIs(inspect.signature(run_case).parameters['query_builder'].default,make_queries)

    def test_new_plan_preserves_parent_method_and_budget_pins(self):
        old=json.loads(Path('configs/deconvolution-fixed-rna-mechanism-v1.json').read_text())
        new=json.loads(Path('configs/deconvolution-state-mixture-v1.json').read_text())
        for key in ['parents','methods','external_methods','noise_seeds','model_plan','model_plan_sha256','baseline_manifest_sha256','donors']:
            self.assertEqual(old[key],new[key])
        self.assertEqual(new['strengths'],[0,.25,.5,.75,1])

    def test_entry_slurm_guard_precedes_actual_data_imports(self):
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        args=[sys.executable,'scripts/state_mixture/run.py','--layout','absent','--layout-sha256','a'*64,'--donor','101',
            '--source-cache','absent','--archive-cache','absent','--rscript','absent','--storage-root','absent',
            '--expected-source','b'*40,'--run-id','tiny']
        p=subprocess.run(args,env=env,capture_output=True,encoding='utf-8')
        self.assertNotEqual(p.returncode,0);self.assertIn('require Slurm',p.stderr)


if __name__=='__main__':unittest.main()
