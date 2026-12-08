from dataclasses import replace
import itertools,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
from emfm.evaluation.donor_bootstrap.design import checked_multiplicity,design_rows,cohort_seed,exact_support_counts,canonical_partition
from emfm.evaluation.donor_bootstrap.inputs import InferenceCase,bootstrap_reference
from emfm.evaluation.donor_bootstrap.study import score_cases,run_chunk,summarize_chunks


METHODS=['shared_count4','emixed-rna']


def tiny_cases(donors=('d0','d1','d2','d3'),conditions=('ctrl','stim')):
    cases=[];genes=8
    for i,donor in enumerate(donors):
        training=tuple(d for d in donors if d!=donor)
        for condition in conditions:
            source=tuple(np.column_stack([np.arange(1,genes+1)*(j+1)+3*(k+1) for j in range(len(training))]) for k in range(2))
            context=InferenceCase('kang',donor+'|'+condition,donor,condition,('a','b'),np.arange(10,10+genes),training,source,.5,.5)
            truth=np.array([.2+.1*i,.8-.1*i])
            cases.append({'inference':context,'truth':truth,'original_labels':np.arange(genes)%2,
                'original_predictions':{METHODS[0]:np.array([.4,.6]),METHODS[1]:np.array([.45,.55])}})
    return cases


def tiny_settings(cases,repeats=200):
    donors=list(dict.fromkeys(c['inference'].query_donor for c in cases));conditions=sorted({c['inference'].condition for c in cases})
    rmse={m:float(np.sqrt(np.mean([np.mean((c['original_predictions'][m]-c['truth'])**2) for c in cases]))) for m in METHODS}
    return {'methods':METHODS,'primary_method':METHODS[0],'pilot_repeats':repeats,'seed':142,'minimum_training_donors':2,'replay_tolerance':1e-7,
        'datasets':{'kang':{'donors':donors,'conditions_per_donor':len(conditions),'conditions':conditions}},'replay_RMSE':{'kang':rmse}}


def fake_fit(donors,calls,*,fail=False,bad_partition=False):
    def run(context,multiplicity):
        if hasattr(context,'truth'):raise AssertionError('Scoring truth must not enter inference')
        reference,source,pooled,audit=bootstrap_reference(context,donors,multiplicity)
        assert context.query_donor not in audit['source_column_original_identities']
        assert len(audit['distinct_real_training_donors'])>=2
        calls.append((tuple(multiplicity[d] for d in donors),context.case_id))
        incomplete=fail and context.query_donor==donors[0] and max(multiplicity.values())>1
        methods={METHODS[0]:{'prediction':None if incomplete else [.4,.6],'qualified':not incomplete,'status':'synthetic_ineligible' if incomplete else 'synthetic_valid'},
                 METHODS[1]:{'prediction':[.45,.55],'qualified':True,'status':'synthetic_valid'}}
        labels=np.arange(len(context.observed))%2
        if bad_partition:labels=labels.copy();labels[0]=labels[1]
        return {'methods':methods,'count_labels':labels,'source_identity_audit':audit,'synthetic_only':True}
    return run


class DonorBootstrapTests(unittest.TestCase):
    def test_exact_support_counts_equal_enumerated_ordered_draws(self):
        counts=exact_support_counts(4,2)
        unsupported=sum(len(set(draw))-1<2 for draw in itertools.product(range(4),repeat=4))
        self.assertEqual(counts['ordered_draws'],256);self.assertEqual(counts['unsupported_draws'],unsupported)
        self.assertEqual(unsupported,88);self.assertEqual(counts['unsupported_probability'],.34375)
        self.assertEqual(exact_support_counts(8,2)['unsupported_draws'],7120)

    def test_global_design_is_deterministic_and_preserves_original_identity_copies(self):
        donors=['a','b','c','d'];seed=cohort_seed(142,'kang')
        rows=design_rows(donors,200,seed)
        self.assertEqual(rows,design_rows(donors,200,seed))
        for row in rows:
            self.assertEqual(sum(row['multiplicity'].values()),4)
            self.assertEqual(row['drawn_original_donors'].count('a'),row['multiplicity']['a'])
            self.assertEqual(row['design_qualified'],len(set(row['drawn_original_donors']))>=3)
            self.assertFalse(row['replicate_copies_are_new_independent_donors'])

    def test_fractional_negative_or_incomplete_multiplicities_are_rejected(self):
        donors=['a','b','c','d']
        for values in [{'a':1.0,'b':1,'c':1,'d':1},{'a':True,'b':1,'c':1,'d':1},
                       {'a':-1,'b':2,'c':2,'d':1},{'a':1,'b':1,'c':1},{'a':2,'b':1,'c':1,'d':1}]:
            with self.assertRaises(ValueError):checked_multiplicity(donors,values)

    def test_reference_empirical_copies_exclude_every_query_copy_and_preserve_raw_inputs(self):
        cases=tiny_cases();context=cases[0]['inference'];donors=['d0','d1','d2','d3'];before=[x.copy() for x in context.source_by_type]
        weights={'d0':1,'d1':2,'d2':1,'d3':0};reference,counts,pool,audit=bootstrap_reference(context,donors,weights)
        self.assertEqual(audit['source_column_original_identities'],['d1','d1','d2'])
        self.assertEqual(audit['distinct_real_training_donors'],['d1','d2'])
        for source,original in zip(counts,before):
            self.assertTrue(np.array_equal(source[:,0],original[:,0]));self.assertTrue(np.array_equal(source[:,1],original[:,0]))
            self.assertTrue(np.array_equal(source[:,2],original[:,1]))
        expected=np.column_stack([x[:,0]*2+x[:,1]+.5 for x in before]);expected/=expected.sum(0)
        self.assertTrue(np.allclose(pool,expected,atol=1e-15));self.assertTrue(np.allclose(reference.sum(0),1))
        for original,after in zip(before,context.source_by_type):self.assertTrue(np.array_equal(original,after))

    def test_duplicate_copies_do_not_supply_independent_reference_support(self):
        context=tiny_cases()[0]['inference'];donors=['d0','d1','d2','d3']
        with self.assertRaisesRegex(ValueError,'Insufficient distinct'):
            bootstrap_reference(context,donors,{'d0':1,'d1':3,'d2':0,'d3':0})
        leaked=replace(context,source_donors=('d0','d1','d2'))
        with self.assertRaisesRegex(ValueError,'wholly excluded'):bootstrap_reference(leaked,donors,{d:1 for d in donors})
        with self.assertRaises(ValueError):bootstrap_reference(context,donors,{'d0':0,'d1':2,'d2':1,'d3':1})

    def test_scoring_keeps_conditions_paired_and_uses_global_donor_weights(self):
        cases=tiny_cases();donors=['d0','d1','d2','d3'];m={'d0':2,'d1':1,'d2':1,'d3':0};calls=[];fit=fake_fit(donors,calls)
        records={c['inference'].case_id:fit(c['inference'],m) for c in cases if m[c['inference'].query_donor]>0}
        score,rows=score_cases(cases,records,donors,m,METHODS)
        self.assertTrue(score['complete']);self.assertEqual(len(rows),12)
        expected=np.sqrt((2*(.4-.2)**2+(.4-.3)**2+(.4-.4)**2)/4)
        self.assertAlmostEqual(score['RMSE'][METHODS[0]],expected)
        self.assertAlmostEqual(sum(r['weight'] for r in rows if r['method']==METHODS[0]),1)
        self.assertFalse(any(r['donor']=='d3' for r in rows))
        changed=[{**c,'truth':np.array([.99,.01])} if c['inference'].query_donor=='d3' else c for c in cases]
        self.assertEqual(score,score_cases(changed,records,donors,m,METHODS)[0])

    def test_missing_or_failed_query_cannot_be_deleted_to_form_a_score(self):
        cases=tiny_cases();donors=['d0','d1','d2','d3'];m={d:1 for d in donors};fit=fake_fit(donors,[])
        records={c['inference'].case_id:fit(c['inference'],m) for c in cases}
        missing=dict(records);missing.pop(next(iter(missing)))
        with self.assertRaisesRegex(ValueError,'Exactly all present'):score_cases(cases,missing,donors,m,METHODS)
        records[cases[0]['inference'].case_id]['methods'][METHODS[0]].update(qualified=False,prediction=None)
        score,rows=score_cases(cases,records,donors,m,METHODS)
        self.assertIsNone(score['RMSE'][METHODS[0]]);self.assertIsNotNone(score['RMSE'][METHODS[1]])
        self.assertFalse(score['complete']);self.assertEqual(len(rows),16)

    def test_partition_replay_ignores_only_arbitrary_label_names(self):
        self.assertEqual(canonical_partition([0,0,1,1]),canonical_partition([9,9,2,2]))
        self.assertNotEqual(canonical_partition([0,0,1,1]),canonical_partition([0,1,0,1]))

    def test_all_ones_replay_failure_stops_before_any_pilot_refit(self):
        cases=tiny_cases();settings=tiny_settings(cases);calls=[]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,'all-ones'):
                run_chunk(cases,settings,'kang',directory,fake_fit(settings['datasets']['kang']['donors'],calls,bad_partition=True))
            audit=json.loads((Path(directory)/'all-ones-replay.json').read_text());self.assertFalse(audit['complete'])
            self.assertFalse((Path(directory)/'replicate-results.json').exists())
        self.assertEqual(len(calls),len(cases))

    def test_complete_pilot_keeps_structural_failures_and_refits_each_unique_input_once(self):
        cases=tiny_cases();settings=tiny_settings(cases);donors=settings['datasets']['kang']['donors'];calls=[]
        with tempfile.TemporaryDirectory() as directory:
            summary=run_chunk(cases,settings,'kang',directory,fake_fit(donors,calls))
            rows=json.loads((Path(directory)/'replicate-results.json').read_text())
        self.assertEqual(len(rows),200);self.assertEqual(summary['recorded_replicates'],200)
        self.assertLess(summary['complete_replicates'],200);self.assertGreater(summary['complete_replicates'],0)
        self.assertEqual(len(calls),len(set(calls)));self.assertGreater(summary['reused_query_fits'],0)
        for row in rows:
            if not row['design_qualified']:
                self.assertIsNone(row['delta_RMSE']);self.assertEqual(row['attempted_query_conditions'],0)
        self.assertFalse(summary['nominal_confidence_intervals'])

    def test_supported_fit_failures_survive_collection_without_subset_quantiles(self):
        cases=tiny_cases();settings=tiny_settings(cases);donors=settings['datasets']['kang']['donors']
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);chunks=[]
            for start,stop in [(0,100),(100,200)]:
                p=root/str(start);p.mkdir();chunks.append(p)
                run_chunk(cases,settings,'kang',p,fake_fit(donors,[],fail=True),start=start,stop=stop)
            output=root/'summary';output.mkdir();result=summarize_chunks(chunks,settings,'kang',output)
            self.assertEqual(result['pilot_replicates'],200);self.assertGreater(result['design_unsupported_replicates'],0)
            self.assertGreater(result['supported_but_fit_incomplete_replicates'],0)
            self.assertIsNone(result['pilot_delta_RMSE_quantiles_if_all_complete'])
            self.assertFalse(result['successful_subset_quantiles_produced']);self.assertFalse(result['nominal_population_confidence_intervals'])
            with self.assertRaisesRegex(ValueError,'Exactly all predeclared'):summarize_chunks([chunks[0],chunks[0]],settings,'kang',output)

    def test_cli_guard_precedes_actual_input_aggregation(self):
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        args=[sys.executable,'scripts/donor_bootstrap/run.py','--dataset','kang','--layout','absent','--layout-sha256','a'*64,
              '--archive-cache','absent','--rscript','absent','--storage-root','absent','--run-id','tiny','--expected-source','a'*40]
        result=subprocess.run(args,env=env,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0);self.assertIn('require Slurm',result.stderr)

    def test_native_author_receives_raw_pooled_empirical_signature_not_mean_source_profiles(self):
        from unittest.mock import patch
        from emfm.evaluation.donor_bootstrap.fitting import refit
        context=tiny_cases()[0]['inference'];donors=['d0','d1','d2','d3'];m={'d0':1,'d1':2,'d2':1,'d3':0}
        before=[x.copy() for x in context.source_by_type]
        expected=np.column_stack([x[:,0]*2+x[:,1]+.5 for x in before]);expected/=expected.sum(0)
        model=json.loads(Path('configs/deconvolution-count-supported-programs-v1.json').read_text())
        def author(counts,profile,*args,**kwargs):
            self.assertTrue(np.array_equal(counts,context.observed[None]))
            self.assertTrue(np.allclose(profile,expected,atol=1e-15,rtol=0))
            return {'native_read_fractions':np.array([[.45,.55]]),'source':{'synthetic_only':True},
                    'native_iterations_limit':500,'native_stopping_frobenius':1e-4,'seconds_including_process':0.}
        with patch('emfm.evaluation.donor_bootstrap.fitting.author_emixed_rna',side_effect=author) as native:
            result=refit(context,donors,m,model,minimum_training_donors=2,archive_cache='unused',rscript='unused',author_manifest='unused')
        native.assert_called_once();self.assertTrue(result['methods']['emixed-rna']['qualified'])
        self.assertFalse(result['query_truth_seen_by_inference'])
        for original,after in zip(before,context.source_by_type):self.assertTrue(np.array_equal(original,after))

    def test_complete_tiny_bundle_replays_axes_and_rejects_query_identity_in_reference(self):
        import hashlib
        from scipy import sparse
        from emfm.data.external_baselines.inputs import assemble,save_folds
        from emfm.evaluation.donor_bootstrap.inputs import load_cases
        cases=tiny_cases()+[{**c,'inference':replace(c['inference'],dataset='baron')} for c in tiny_cases(('b0','b1','b2','b3'),('baseline',))]
        settings=tiny_settings(cases[:8]);settings['datasets']['baron']={'donors':['b0','b1','b2','b3'],'conditions_per_donor':1,'conditions':None}
        model={'biological_reference_pseudocount':{'kang':.5,'baron':.5}}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);main=root/'main';bundle=root/'bundle';external=root/'external'
            for p in [main,bundle,external]:p.mkdir()
            originals=[];predictions=[];folds=[];arrays={}
            for i,case in enumerate(cases):
                c=case['inference'];genes=np.arange(len(c.observed));donors=settings['datasets'][c.dataset]['donors']
                reference,_,_,_=bootstrap_reference(c,donors,{d:1 for d in donors})
                originals.append({'dataset':c.dataset,'case_id':c.case_id,'donor':c.query_donor,'condition':c.condition,
                    'types':list(c.types),'genes':genes.tolist(),'truth':case['truth'].tolist()})
                predictions.append({**originals[-1],'method':METHODS[0],'converged':True,'prediction':case['original_predictions'][METHODS[0]].tolist(),
                                    'UMI_source_truth':case['truth'].tolist()})
                arrays['case'+str(i)+'_reference']=reference;arrays['case'+str(i)+'_count']=case['original_labels']
                blocks=[[sparse.csr_matrix(x[:,j][None]) for j in range(len(c.source_donors))] for x in c.source_by_type]
                f=assemble(c.dataset,c.case_id,blocks,[list(c.source_donors) for _ in c.types],['g'+str(g) for g in genes],list(c.types),
                    c.observed[None],[c.case_id],[],case['truth'][None],[c.case_id],pseudocount=.5,source_unit='Synthetic only',target='Synthetic selected-panel RNA')
                f['original_case_audit']={'donor':c.query_donor,'condition':c.condition,'source_donors':list(c.source_donors),
                    'gene_positions_sha256':hashlib.sha256(np.asarray(genes,dtype='<i8').tobytes()).hexdigest()}
                folds.append(f)
            index=save_folds(folds,bundle)
            (main/'cases.json').write_text(json.dumps(originals));(main/'predictions.jsonl').write_text('\n'.join(json.dumps(p) for p in predictions))
            np.savez_compressed(main/'program-references.npz',**arrays)
            (external/'folds.json').write_text(json.dumps([{'dataset':f['dataset'],'fold':f['fold'],'method':'emixed-rna','qualified':True} for f in index]))
            for item,case in zip(index,cases):
                np.savez_compressed(external/(item['directory']+'-predictions.npz'),ids=np.array(item['query_ids']),
                    truth=case['truth'][None],prediction=case['original_predictions'][METHODS[1]][None])
            loaded=load_cases(main,bundle,index,external,settings,model,'kang');self.assertEqual(len(loaded),8)
            self.assertFalse(hasattr(loaded[0]['inference'],'truth'));self.assertFalse(loaded[0]['inference'].observed.flags.writeable)
            path=bundle/index[0]['directory']/'input.npz'
            with np.load(path,allow_pickle=False) as z:data={key:z[key].copy() for key in z.files}
            data['source_groups'][0]=loaded[0]['inference'].query_donor;np.savez_compressed(path,**data)
            with self.assertRaisesRegex(ValueError,'reference-cell/source/type axes'):load_cases(main,bundle,index,external,settings,model,'kang')

    def test_source_learning_exception_is_retained_without_skipping_author_comparator(self):
        from unittest.mock import patch
        from emfm.evaluation.donor_bootstrap.fitting import refit
        context=tiny_cases()[0]['inference'];donors=['d0','d1','d2','d3']
        model=json.loads(Path('configs/deconvolution-count-supported-programs-v1.json').read_text())
        result={'native_read_fractions':np.array([[.45,.55]]),'source':{'synthetic_only':True},
                'native_iterations_limit':500,'native_stopping_frobenius':1e-4,'seconds_including_process':0.}
        with patch('emfm.evaluation.donor_bootstrap.fitting.prepare_count_programs',side_effect=ValueError('synthetic unsupported source')), \
             patch('emfm.evaluation.donor_bootstrap.fitting.author_emixed_rna',return_value=result) as author:
            fit=refit(context,donors,{d:1 for d in donors},model,minimum_training_donors=2,archive_cache='unused',rscript='unused',author_manifest='unused')
        self.assertFalse(fit['source_program_qualified']);self.assertFalse(fit['methods'][METHODS[0]]['qualified'])
        self.assertTrue(fit['methods'][METHODS[1]]['qualified']);author.assert_called_once()
        self.assertIn('synthetic unsupported source',fit['source_program_audit']['error'])


if __name__=='__main__':unittest.main()
