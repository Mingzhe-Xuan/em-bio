from copy import deepcopy
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
from scipy import sparse
from emfm.evaluation.count_supported_programs.inputs import source_reference
from emfm.evaluation.fixed_rna_mechanism.generation import (
    normalized_counts,tilt,allocate_counts,component_counts,draw_counts,weighted_kl,
    match_direction,shuffle_direction,make_queries)
from emfm.evaluation.fixed_rna_mechanism.inference import InferenceContext,infer_query
from emfm.evaluation.fixed_rna_mechanism.inputs import load_case
from emfm.evaluation.fixed_rna_mechanism.study import run_case,summarize_donors
from emfm.models.program_profile import ProgramProfile


def settings():
    return {'program_groups':2,'pseudocount':.5,'strata_bins':2,'seed':17,
        'noise_seeds':[11,23],'strengths':[0,1],
        'scenarios':['shared_program_control','heldout_paired','heldout_shuffled_matched',
                     'type_specific_program_failure','within_program_conflict_failure'],
        'methods':['raw_free','shared_count4','shared_count_random4','emixed-rna','dwls-author-python','rna-sieve'],
        'external_methods':['emixed-rna','dwls-author-python','rna-sieve'],
        'KL_match_tolerance':1e-10,'KL_maximum_scale':64.,'paired_conditions':['ctrl','stim'],
        'donors':['d0','d1']}


def artificial_case():
    rng=np.random.default_rng(42);labels=np.repeat([0,1],4)
    rows=rng.integers(5,80,size=(12,8));meta=[]
    for donor in range(3):
        for condition in ['ctrl','stim']:
            for k in range(2):meta.append({'donor':'d'+str(donor),'condition':condition,'type':'t'+str(k)})
    frame=pd.DataFrame(meta);counts=sparse.csr_matrix(rows)
    source=[rows[[4+k,8+k]].T for k in range(2)]
    reference,_=source_reference(source,[.5,.5])
    source_cells=sparse.csr_matrix(np.stack([rows[4],rows[8],rows[5],rows[9]]))
    types=np.array([0,0,1,1]);groups=np.array(['d1','d2','d1','d2'])
    pooled=np.column_stack([np.asarray(source_cells[types==k].sum(axis=0)).ravel()+.5 for k in range(2)])
    pooled/=pooled.sum(axis=0)
    context=InferenceContext(reference,{'count':labels,'count_random':labels[::-1]},
        pooled,source_cells,types,groups,np.asarray(list('ABCDEFGH')))
    case={'dataset':'kang','case_id':'d0|ctrl','donor':'d0','condition':'ctrl',
          'types':['t0','t1'],'genes':list(range(8))}
    control=rows[[0,1]].T;stimulated=rows[[2,3]].T
    truth=control.sum(axis=0)/control.sum();case['truth']=truth.tolist()
    return case,context,control,stimulated,truth,np.arange(8)%2,counts,frame


class FakeProvider:
    def __init__(self, fail=False):self.calls=[];self.fail=fail
    def infer(self,x,profile,source,types,seed,metadata):
        assert x.ndim==2 and x.shape[0]==1
        assert 0<=seed<2**32
        assert not {'truth','control','stimulated','direction','actual_type_counts','strength'} & set(metadata)
        self.calls.append(x.copy())
        value=np.array([[.4,.6]]) if not self.fail else np.array([[2.,-.1]])
        return value,np.array([True]),{'single_query_only':True},0.


class GenerationTests(unittest.TestCase):
    def test_measured_endpoint_and_zero_strength(self):
        _,_,a,b,_,_,_,_=artificial_case()
        base=normalized_counts(a,.5);end=normalized_counts(b,.5);h=np.log(end)-np.log(base)
        zero,z=tilt(base,h,0);np.testing.assert_array_equal(zero,base);np.testing.assert_array_equal(z,0)
        np.testing.assert_allclose(tilt(base,h,1)[0],end,atol=1e-15,rtol=0)
        with self.assertRaises(ValueError):normalized_counts(a+.1,.5)
        with self.assertRaises(ValueError):tilt(base,h,-1)

    def test_integer_hierarchical_budgets_are_exact_not_expected_truth(self):
        n=allocate_counts(101,[.31,.69]);self.assertEqual(int(n.sum()),101)
        comp=component_counts(n,np.array([0,0,0,1,1]))
        np.testing.assert_array_equal([comp[:3].sum(),comp[3:].sum()],n)
        base=np.array([[.2,.3,.4,.8,.1],[.8,.7,.6,.2,.9]])
        for delta in [0,.25,1]:
            p,_=tilt(base,np.array([[1,-1,2,-2,1],[-1,1,-2,2,-1]]),delta)
            for seed in [3,7]:
                generated=draw_counts(p,comp,seed=seed)
                np.testing.assert_array_equal(generated.sum(axis=0),comp)
                self.assertEqual(int(generated.sum()),101)
        self.assertNotEqual(float(n[0]/101),.31)
        with self.assertRaises(ValueError):allocate_counts(100,[.3,.8])

    def test_shared_model_post_response_readout_identity(self):
        _,context,_,_,_,_,_,_=artificial_case()
        r=context.reference;z=context.partitions['count'];flat=r.reshape(len(r),-1)
        q=np.array([.1,.2,.3,.4]);h=np.repeat(np.array([-.4,.7])[z,None],4,axis=1)
        changed,logz=tilt(flat,h,.8)
        u=q*np.exp(-logz);u/=u.sum()
        probability=changed@q
        # Expected counts are intentional here: this is a deterministic algebra check.
        answer=ProgramProfile(probability,r,z,allow_fractional_counts=True).evaluate(u)
        np.testing.assert_allclose(answer['probability'],probability,atol=1e-14,rtol=0)
        np.testing.assert_allclose(answer['post_response_weights'],q,atol=1e-14,rtol=0)
        self.assertFalse(np.allclose(u,q))

    def test_weighted_kl_matching_and_unreachable_direction(self):
        base=np.array([[.2,.5],[.3,.2],[.5,.3]]);h=np.array([[.8,-.5],[-.2,.6],[.1,-.2]])
        q=np.array([.3,.7]);target=weighted_kl(base,tilt(base,h,.7)[0],q)
        answer=match_direction(base,h,q,target,tolerance=1e-11,maximum_scale=4)
        self.assertTrue(answer['qualified']);self.assertAlmostEqual(answer['scale'],.7,places=8)
        bad=match_direction(base,np.zeros_like(h),q,target,tolerance=1e-11,maximum_scale=.2)
        self.assertFalse(bad['qualified']);self.assertEqual(bad['maximum_scale'],.2)

    def test_shuffle_preserves_source_strata_and_type_direction_vectors(self):
        h=np.arange(24).reshape(8,3);strata=np.repeat([0,1],4)
        shuffled,index=shuffle_direction(h,strata,seed=7)
        np.testing.assert_array_equal(strata[index],strata)
        np.testing.assert_array_equal(shuffled,h[index])

    def test_complete_grid_fixed_truth_anchors_and_reproducibility(self):
        c,context,a,b,q,s,_,_=artificial_case();plan=settings()
        before=context.reference.copy()
        queries,arrays=make_queries(context.reference,context.partitions['count'],a,b,q,int(a.sum()),s,plan,c['case_id'])
        self.assertEqual(len(queries),20);self.assertTrue(all(r['generator_qualified'] for r in queries))
        self.assertEqual(len({tuple(r['actual_type_counts']) for r in queries}),1)
        self.assertEqual(len({tuple(r['truth']) for r in queries}),1)
        for noise in plan['noise_seeds']:
            zero=[r for r in queries if r['strength']==0 and r['noise_seed']==noise]
            paired=[r for r in zero if r['scenario'] in ['heldout_paired','heldout_shuffled_matched']]
            np.testing.assert_array_equal(paired[0]['counts'],paired[1]['counts'])
            reference=[r for r in zero if r['scenario'] not in ['heldout_paired','heldout_shuffled_matched']]
            self.assertEqual(len({r['counts_sha256'] for r in reference}),1)
            biological=next(r for r in queries if r['scenario']=='heldout_paired' and r['strength']==1 and r['noise_seed']==noise)
            random=next(r for r in queries if r['scenario']=='heldout_shuffled_matched' and r['strength']==1 and r['noise_seed']==noise)
            self.assertAlmostEqual(biological['expression_KL'],random['expression_KL'],places=8)
        again,_=make_queries(context.reference,context.partitions['count'],a,b,q,int(a.sum()),s,plan,c['case_id'])
        self.assertEqual([r['counts_sha256'] for r in queries],[r['counts_sha256'] for r in again])
        np.testing.assert_array_equal(before,context.reference)


class InferenceAndStudyTests(unittest.TestCase):
    def test_external_providers_see_one_query_no_generator_labels(self):
        _,context,a,_,_,_,_,_=artificial_case()
        model=json.loads(Path('configs/deconvolution-count-supported-programs-v1.json').read_text())
        model['program_groups']=2
        providers={m:FakeProvider() for m in settings()['external_methods']}
        answer=infer_query(a.sum(axis=1),context,model,providers,seed=23)
        self.assertEqual(set(answer),set(settings()['methods']))
        self.assertTrue(all(answer[m]['fit']['converged'] for m in ['raw_free','shared_count4','shared_count_random4']))
        self.assertTrue(all(len(p.calls)==1 for p in providers.values()))
        bad=infer_query(a.sum(axis=1),context,model,{'rna-sieve':FakeProvider(fail=True)},seed=23)
        self.assertFalse(bad['rna-sieve']['fit']['converged'])

    def test_full_donor_summaries_keep_failed_denominators_and_cache_zero_anchors(self):
        c,context,a,b,q,s,_,_=artificial_case();plan=settings()
        model=json.loads(Path('configs/deconvolution-count-supported-programs-v1.json').read_text());model['program_groups']=2
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);directories=[]
            for i,donor in enumerate(plan['donors']):
                out=root/donor;out.mkdir();directories.append(out)
                providers={m:FakeProvider(fail=(m=='rna-sieve' and i==1)) for m in plan['external_methods']}
                case={**c,'donor':donor,'case_id':donor+'|ctrl'}
                result=run_case(case,context,a,b,q,s,plan,model,providers,out,input_audit={'synthetic':True})
                self.assertEqual(result['queries'],20);self.assertEqual(result['method_rows'],120)
                self.assertLess(result['unique_queries_fit'],20)
            output=root/'summary';output.mkdir()
            result=summarize_donors(directories,plan,output)
            self.assertEqual(result['method_rows'],240)
            curves=json.loads((output/'curves.json').read_text())
            self.assertTrue(all(r['RMSE'] is None for r in curves if r['method']=='rna-sieve'))
            self.assertTrue(all(r['MSE_increment_over_zero']==0 for r in curves
                                if r['strength']==0 and r['RMSE'] is not None))
            self.assertFalse(result['nominal_confidence_intervals'])
            with self.assertRaises(ValueError):summarize_donors(directories[:1],plan,output)
            rows=json.loads((directories[0]/'query-results.json').read_text());rows[0]['noise_seed']=999
            (directories[0]/'query-results.json').write_text(json.dumps(rows))
            with self.assertRaises(ValueError):summarize_donors(directories,plan,output)

    def test_original_input_replay_and_donor_leakage_rejection(self):
        c,context,a,_,_,_,counts,metadata=artificial_case();plan=settings()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);main=root/'main';main.mkdir();bundle=root/'bundle';bundle.mkdir();fold=bundle/'fold';fold.mkdir()
            (main/'cases.json').write_text(json.dumps([c]));np.savez_compressed(main/'program-references.npz',
                case0_reference=context.reference,case0_count=context.partitions['count'],case0_count_random=context.partitions['count_random'])
            pre=np.full(4,.25);answer=ProgramProfile(a.sum(axis=1),context.reference,context.partitions['count']).evaluate(pre)
            fit={'converged':True,'pre_response_component_weights':pre.tolist(),
                 'group_amplitudes':answer['group_amplitudes'].tolist(),'weights':answer['type_RNA_weights'].tolist()}
            with gzip.open(main/'fit-traces.jsonl.gz','wt') as f:f.write(json.dumps({**c,'method':'shared_count4','fit':fit})+'\n')
            def save(groups):np.savez_compressed(fold/'input.npz',queries=a.sum(axis=1)[None,:],
                pooled_profile=context.pooled_profile,source_types=context.source_types,source_groups=groups,gene_ids=context.gene_ids)
            save(context.source_groups);sparse.save_npz(fold/'source-counts.npz',context.source_counts)
            index=[{'dataset':'kang','fold':c['case_id'],'components':c['types'],'calibration_rows':0,'evaluation_rows':1,
                    'directory':'fold','original_case_audit':{'donor':'d0','condition':'ctrl','source_donors':['d1','d2'],
                    'gene_positions_sha256':hashlib.sha256(np.arange(8,dtype='<i8').tobytes()).hexdigest()}}]
            parents={'main-biology':main,'input-bundle':bundle};cohort={'donors':['d0','d1','d2']}
            fields={'donor':'donor','condition':'condition','type':'type'}
            result=load_case(parents,index,counts,metadata,plan,'d0',cohort,fields,pseudocount=.5)
            self.assertTrue(result[-1]['whole_query_donor_excluded'])
            save(np.array(['d0','d2','d1','d2']))
            with self.assertRaises(ValueError):load_case(parents,index,counts,metadata,plan,'d0',cohort,fields,pseudocount=.5)

    def test_real_clis_refuse_before_reading_inputs_without_slurm(self):
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        common=['--layout','missing','--layout-sha256','x','--storage-root','missing','--run-id','x','--expected-source','x']
        for name in ['run.py','summarize.py']:
            command=[sys.executable,'scripts/fixed_rna_mechanism/'+name,*common]
            if name=='run.py':command+=['--donor','d0','--source-cache','missing','--archive-cache','missing','--rscript','missing']
            result=subprocess.run(command,env=env,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0);self.assertIn('require Slurm',result.stderr)

    def test_scientific_curve_export_preserves_missing_scores(self):
        from emfm.evaluation.fixed_rna_mechanism.figures import plot_curves
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            rows=[{'scenario':'artificial','method':m,'strength':d,
                   'RMSE':None if m=='failed' else .1+d*.01,
                   'MSE_increment_over_zero':None if m=='failed' else d*.001}
                  for m in ['complete','failed'] for d in [0,.25,.5,1]]
            (root/'curves.json').write_text(json.dumps(rows));before=(root/'curves.json').read_bytes()
            (root/'summary.json').write_text(json.dumps({'independent_donors':2}))
            files=plot_curves(root)
            self.assertEqual(files,['artificial.pdf','artificial.svg'])
            self.assertTrue((root/'artificial.pdf').read_bytes().startswith(b'%PDF'))
            self.assertEqual(before,(root/'curves.json').read_bytes())

    def test_production_grid_and_original_model_are_frozen(self):
        plan=json.loads(Path('configs/deconvolution-fixed-rna-mechanism-v1.json').read_text())
        self.assertEqual(len(plan['donors']),8)
        self.assertEqual(len(plan['donors'])*len(plan['scenarios'])*len(plan['strengths'])*len(plan['noise_seeds']),800)
        self.assertEqual(len(plan['methods']),6)
        published=subprocess.check_output(['git','show','HEAD:'+plan['model_plan']])
        self.assertEqual(hashlib.sha256(published).hexdigest(),plan['model_plan_sha256'])
        self.assertEqual(plan['model_plan_sha256'],plan['parents']['main-biology']['protocol_sha256'])
        for name,expected in plan['baseline_manifest_sha256'].items():
            self.assertEqual(hashlib.sha256(subprocess.check_output(['git','show','HEAD:'+name])).hexdigest(),expected)
        self.assertEqual(plan['parents']['input-bundle']['protocol_sha256'],
                         'ee7cf0578534d4607a1ec3b8fbe6b8ccc626e35c9247145878b11e54ab9154d6')


if __name__=='__main__':unittest.main()
