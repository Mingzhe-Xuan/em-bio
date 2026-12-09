import copy,hashlib,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
from emfm.evaluation.state_mixture.replay import replay_original_mechanism,REPLAY_ATOL


class OriginalMechanismReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        code=Path(__file__).resolve().parents[1]
        self.old=json.loads((code/'configs/deconvolution-state-mixture-v1.json').read_text())
        self.new=json.loads((code/'configs/deconvolution-state-mixture-strong-blend-v1.json').read_text())
        self.originals={};self.extended={}
        for donor in self.old['donors']:
            for branch,settings,destination in [('old',self.old,self.originals),('new',self.new,self.extended)]:
                folder=self.root/branch/donor;folder.mkdir(parents=True);destination[donor]=folder
                queries=[];counts=[];rows=[]
                for n,noise in enumerate(settings['noise_seeds']):
                    for r,rho in enumerate(settings['strengths']):
                        x=np.array([10+n+r,20-n-r,30],dtype=np.int64);counts.append(x)
                        digest=hashlib.sha256(x.tobytes()).hexdigest()
                        queries.append(dict(counts_sha256=digest,strength=rho,noise_seed=noise,truth=[.4,.6],actual_type_counts=[24,36]))
                        for method in settings['methods']:
                            qualified=not(method=='rna-sieve' and rho==0 and noise==71)
                            rows.append(dict(dataset='kang',donor=donor,scenario='heldout_state_mixture',strength=rho,noise_seed=noise,
                                method=method,qualified=qualified,generator_qualified=True,query_truth_used_for_inference=False,
                                prediction=[.45,.55],MSE=.0025 if qualified else None,counts_sha256=digest,
                                actual_type_counts=[24,36],truth=[.4,.6],seconds_new_fit=1.,status='ok' if qualified else 'author_ineligible_output'))
                np.savez_compressed(folder/'query-counts.npz',counts=np.asarray(counts),generator_qualified=np.ones(25,bool))
                np.savez_compressed(folder/'generation-arrays.npz',type_counts=np.array([24,36]),half=np.ones((3,2)))
                audit=dict(whole_query_donor_excluded=True,response_half_not_used_for_generation=True,
                           learned_programs_not_used_for_generation=True,independent_cell_split=[dict(disjoint=True,cells=[1,2])])
                for name,data in [('generation.json',queries),('query-results.json',rows),('input-audit.json',audit),('summary.json',dict(donor=donor))]:
                    (folder/name).write_text(json.dumps(data),encoding='utf-8')

    def verify(self):return replay_original_mechanism(self.originals,self.extended,self.old,self.new)
    def change(self,name,function):
        p=self.extended[self.old['donors'][0]]/name;data=json.loads(p.read_text());function(data);p.write_text(json.dumps(data))

    def test_complete_200_query_replay_preserves_all_six_old_methods_and_failures(self):
        proof=self.verify();self.assertEqual(proof['original_queries'],200);self.assertEqual(proof['original_method_rows'],1200)
        self.assertTrue(proof['all_original_query_arrays_and_metadata_exact']);self.assertTrue(proof['all_old_method_predictions_replayed'])
        self.assertEqual(proof['maximum_old_prediction_absolute_difference'],0)
        self.assertEqual(len(proof['donor_proofs']),8);self.assertEqual(proof['prediction_replay_atol'],1e-10)
        self.assertFalse(proof['population_confidence_interval'])

    def test_timing_only_changes_do_not_change_scientific_replay(self):
        self.change('query-results.json',lambda rows:[r.update(seconds_new_fit=999.) for r in rows])
        self.assertTrue(self.verify()['all_old_method_predictions_replayed'])

    def test_changed_count_array_or_dtype_is_rejected(self):
        p=self.extended[self.old['donors'][0]]/'query-counts.npz'
        with np.load(p) as z:a={k:z[k].copy() for k in z.files}
        a['counts'][0,0]+=1;np.savez_compressed(p,**a)
        with self.assertRaises(ValueError):self.verify()

    def test_changed_generation_hash_truth_or_cell_split_rejected(self):
        p=self.extended[self.old['donors'][0]]/'generation.json';original=p.read_text()
        for key,value in [('counts_sha256','changed'),('truth',[.5,.5]),('actual_type_counts',[25,35])]:
            self.change('generation.json',lambda rows:rows[0].update({key:value}))
            with self.assertRaises(ValueError):self.verify()
            p.write_text(original)
        self.change('input-audit.json',lambda audit:audit.update(independent_cell_split=[dict(disjoint=False,cells=[1,2])]))
        with self.assertRaises(ValueError):self.verify()

    def test_original_prediction_change_cannot_be_reported_as_a_baseline_gain(self):
        self.change('query-results.json',lambda rows:rows[0].update(prediction=[.6,.4]))
        with self.assertRaisesRegex(ValueError,'numerical'):self.verify()

    def test_tolerance_is_recorded_and_a_tiny_difference_remains_visible(self):
        self.change('query-results.json',lambda rows:rows[0].update(prediction=[.45+1e-12,.55-1e-12]))
        value=self.verify()['maximum_old_prediction_absolute_difference']
        self.assertGreater(value,0);self.assertLess(value,REPLAY_ATOL)

    def test_missing_duplicate_or_changed_method_cannot_form_a_subset(self):
        p=self.extended[self.old['donors'][0]]/'query-results.json';original=p.read_text()
        for change in [lambda rows:rows.pop(),lambda rows:rows.append(copy.deepcopy(rows[0])),lambda rows:rows[0].update(method='other')]:
            self.change('query-results.json',change)
            with self.assertRaises(ValueError):self.verify()
            p.write_text(original)

    def test_failed_null_eligibility_and_query_truth_visibility_must_replay(self):
        p=self.extended[self.old['donors'][0]]/'query-results.json';original=p.read_text()
        for field,value in [('MSE',None),('prediction',None),('qualified',False),('query_truth_used_for_inference',True),('qualified',1)]:
            self.change('query-results.json',lambda rows:rows[0].update({field:value}))
            with self.assertRaises(ValueError):self.verify()
            p.write_text(original)

    def test_changed_donor_or_generator_plan_rejected(self):
        donor=self.old['donors'][0];folder=self.extended.pop(donor)
        with self.assertRaises(ValueError):self.verify()
        self.extended[donor]=folder;self.new['noise_seeds']=[1,2,3]
        with self.assertRaises(ValueError):self.verify()

    def test_row_identity_alignment_allows_file_reordering_but_not_query_reordering(self):
        self.change('query-results.json',lambda rows:rows.reverse())
        self.assertTrue(self.verify()['all_old_method_predictions_replayed'])
        self.change('generation.json',lambda rows:rows.reverse())
        with self.assertRaises(ValueError):self.verify()

    def test_cli_rejects_outside_slurm_before_any_actual_data_read(self):
        script=Path(__file__).resolve().parents[1]/'scripts/state_mixture/summarize_blend.py'
        args=[]
        for name,value in [('layout','absent'),('original-layout','absent'),('storage-root','absent'),('layout-sha256','x'),
                           ('original-layout-sha256','x'),('expected-source','x'),('run-id','test')]:args+=['--'+name,value]
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,str(script),*args],capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,2);self.assertIn('require Slurm and exact source',result.stderr)


if __name__=='__main__':unittest.main()
